# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Owned eager NPU ModelRunner V2 using native vLLM model and scheduler contracts."""

from __future__ import annotations

import gc
from abc import abstractmethod
from collections.abc import Iterable, Mapping
from contextlib import ExitStack
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any, Protocol

import numpy as np
import torch

from ..attention.kv_cache import PagedKVCache
from ..graph.user_kv import AscendUserKVPrefill, supports_repeat_source
from ..models import is_qwen2_causal_lm
from .input_batch import (
    HostVector,
    RequestState,
    prepare_input_batch,
)

if TYPE_CHECKING:
    from torch.nn import Module
    from vllm.config import ModelConfig, VllmConfig
    from vllm.v1.core.sched.output import SchedulerOutput
    from vllm.v1.kv_cache_interface import KVCacheConfig, KVCacheLayerConfig

    from ..attention.metadata import AscendAttentionMetadata, BeamDecodeMetadata
    from ..graph.manager import AscendGraphManager
    from ..ops.triton.beam_kernel import BeamAdvanceWorkspace
    from ..ops.triton.candidate_topk import CandidateWorkspace
    from .input_batch import EagerInputBatch


_NUMPY_INT_DTYPES = {torch.int32: np.int32, torch.int64: np.int64}


@dataclass(frozen=True)
class EagerStepOutput:
    req_ids: tuple[str, ...]
    logits: torch.Tensor | None


def _fresh_disjoint(batch: EagerInputBatch, output: SchedulerOutput) -> bool:
    # prepare_input_batch checked every page and the full uncached suffix.
    # Reject shared pages before any graph writes, without scanning token slots.
    tables = batch.block_tables
    return (
        bool(batch.req_ids)
        and len(output.scheduled_new_reqs) == len(batch.req_ids)
        and not output.scheduled_cached_reqs.req_ids
        and not output.kv_cache_block_copies
        and not any(r.num_computed_tokens or r.replay_start for r in output.scheduled_new_reqs)
        and len({p for row in tables for p in row}) == sum(map(len, tables))
    )


def _weight_storage_signature(model):
    if not isinstance(model, torch.nn.Module):
        return None
    return tuple(
        (name, tensor.data_ptr(), tensor.shape, tensor.stride(), tensor.dtype, tensor.device)
        for name, tensor in (*model.named_parameters(), *model.named_buffers())
    )


class ConstraintProvider(Protocol):
    """Integration callbacks. The runner owns the allocated resources."""

    replay_error: type[Exception]

    def initialize_beam(self, runner, settings, options, *, output_handler, sid_token_ids): ...
    def profile_constraint_prefill(self, runner, backend): ...
    def profile_constraint_decode(self, runner, budget): ...
    def warmup(self, runner): ...
    def close_attention(self, runner): ...


class BeamSession(Protocol):
    @property
    def session(self) -> object | None: ...

    pending_fill: Any

    def prepare_weight_reload(self) -> None: ...
    def settle_correction(self, session_id, generation, dispatch_id, success) -> None: ...
    def refresh_projection_weights(self) -> None: ...
    def suffix_memory_bytes(self) -> int: ...
    def close(self) -> None: ...


class ConstraintResource(Protocol):
    def close(self) -> None: ...


class StageAdapter(Protocol):
    """Optional scheduler integration for a single native runner."""

    @abstractmethod
    def initialize(self, runner: AscendModelRunner) -> None: ...
    @abstractmethod
    def execute_model(self, runner: AscendModelRunner, scheduler_output): ...
    @abstractmethod
    def sample_tokens(self, runner: AscendModelRunner, grammar_output): ...
    @abstractmethod
    def graph_status(self, runner: AscendModelRunner): ...


class AscendModelRunner:
    """Native model execution; recommendation decisions remain caller-owned."""

    def __init__(
        self,
        vllm_config: VllmConfig,
        device: torch.device,
        *,
        stage_adapter: StageAdapter | None = None,
        beam_provider: ConstraintProvider | None = None,
        unquantized_moe: bool | None = None,
    ) -> None:
        self.vllm_config = vllm_config
        self.device = device
        self.stage_adapter = stage_adapter
        self.beam_provider = beam_provider
        self.unquantized_moe = unquantized_moe
        self._replay_error = beam_provider.replay_error if beam_provider else RuntimeError
        self.model: Module | None = None
        self.model_memory_usage = 0
        self.kv_cache: PagedKVCache | None = None
        self.requests: dict[str, RequestState] = {}
        self._causal_mask: torch.Tensor | None = None
        self.beam_execution: BeamSession | None = None
        self.candidate_workspace: CandidateWorkspace | None = None
        self.beam_workspace: BeamAdvanceWorkspace | None = None
        self.constraint_backend: ConstraintResource | None = None
        self.graph_manager: AscendGraphManager | None = None
        self._startup_repeat_routes: tuple[tuple[int, int, int], ...] | None = None
        self._weights_valid = False
        self._registered_layers: dict[str, Any] = {}

    @property
    def model_config(self) -> ModelConfig:
        return self.vllm_config.model_config

    def _validate_model(self) -> None:
        config = self.vllm_config.model_config
        if config.quantization is not None or (
            config.hf_config.model_type not in ("qwen3", "qwen3_moe")
            and not is_qwen2_causal_lm(config)
        ):
            raise NotImplementedError(
                "Ascend V2 supports unquantized Qwen2ForCausalLM, Qwen3 Dense and Qwen3 MoE"
            )
        if config.dtype not in (torch.float16, torch.bfloat16):
            raise ValueError("Ascend V2 requires an FP16 or BF16 model")

    def load_model(self, *, load_dummy_weights: bool = False) -> None:
        from vllm.config import CompilationMode
        from vllm.model_executor.model_loader import get_model_loader
        from vllm.model_executor.model_loader.utils import process_weights_after_loading
        from vllm.utils.mem_utils import DeviceMemoryProfiler
        from vllm.utils.torch_utils import set_default_torch_dtype

        from ..ops import register_model_ops
        from ..platform import AscendPlatform

        self._weights_valid = False
        self._validate_model()

        load_config = self.vllm_config.load_config
        if load_dummy_weights:
            load_config = replace(load_config, load_format="dummy")
        model_config = self.vllm_config.model_config
        target_device = self.device
        if load_config.device is not None:
            requested = torch.device(load_config.device)
            if requested.type != target_device.type or requested.index not in (
                None,
                target_device.index,
            ):
                raise ValueError("Ascend model loading requires the Worker device")
        moe = self.unquantized_moe
        register_model_ops(
            unquantized_moe=model_config.hf_config.model_type == "qwen3_moe" if moe is None else moe
        )
        loader = get_model_loader(load_config)
        context = self.vllm_config.compilation_config.static_forward_context
        existing_names = set(context)
        # Release temporary storage through the NPU allocator between loading phases.
        try:
            with (
                DeviceMemoryProfiler(self.device) as profile,
                set_default_torch_dtype(model_config.dtype),
            ):
                with target_device, ExitStack() as construction:
                    compilation = self.vllm_config.compilation_config
                    if (
                        compilation.mode == CompilationMode.VLLM_COMPILE
                        and compilation.backend == AscendPlatform.get_compile_backend()
                    ):
                        from ..compilation.compiler import jit_model_construction

                        construction.enter_context(jit_model_construction(compilation))
                    model = loader.create_model(
                        vllm_config=self.vllm_config, model_config=model_config
                    )
                loader.load_weights(model, model_config)
                gc.collect()
                torch.npu.empty_cache()
                process_weights_after_loading(model, model_config, target_device)
                gc.collect()
                torch.npu.empty_cache()
                self.model = model.eval()
        finally:
            # Construction registers layers even if loading fails before self.model is set.
            self._registered_layers.update(
                (name, layer) for name, layer in context.items() if name not in existing_names
            )
        self.model_memory_usage = profile.consumed_memory
        if self.stage_adapter is not None:
            self.stage_adapter.initialize(self)
        self._weights_valid = True

    @staticmethod
    def empty_output():
        from vllm.v1.outputs import ModelRunnerOutput

        return ModelRunnerOutput(req_ids=[])

    def execute_model(self, scheduler_output, intermediate_tensors=None):
        if not self._weights_valid:
            raise RuntimeError("Model weights are invalid; a complete model load is required")
        if self.stage_adapter is None:
            raise NotImplementedError("Ascend does not implement ordinary LLM sampling")
        return self.stage_adapter.execute_model(self, scheduler_output)

    def sample_tokens(self, grammar_output=None):
        if self.stage_adapter is None:
            raise RuntimeError("No pending GR sampling stage")
        return self.stage_adapter.sample_tokens(self, grammar_output)

    def gr_graph_status(self):
        if self.stage_adapter is None:
            return self.graph_status()
        return self.stage_adapter.graph_status(self)

    def initialize_beam(self, settings, options, *, output_handler, sid_token_ids):
        if self.beam_provider is None:
            raise RuntimeError("Beam initialization requires a constraint provider")
        self.beam_provider.initialize_beam(
            self, settings, options, output_handler=output_handler, sid_token_ids=sid_token_ids
        )

    def capture_startup_graphs(self):
        if self.graph_manager is None:
            return False
        return self.graph_manager.capture_startup(startup_routes=self._startup_repeat_routes)

    def initialize_postprocessing_workspace(
        self,
        candidate_vocab_size: int | None,
        *,
        batch: int,
        rows: int,
        width: int,
        candidates: int,
        steps: int,
    ):
        """Allocate one admitted-capacity scratch before native memory profiling."""
        if self.device.type != "npu":
            return
        from ..ops.triton.beam_kernel import BeamAdvanceWorkspace
        from ..ops.triton.candidate_topk import CandidateWorkspace

        self.beam_workspace = BeamAdvanceWorkspace(batch, width, candidates, steps, self.device)
        if candidate_vocab_size is not None:
            # A single-step engine selects from one Prefill row per request.
            # Only a later Decode would feed the expanded beams back as inputs.
            candidate_rows = min(batch, rows) if steps == 1 else rows
            self.candidate_workspace = CandidateWorkspace(
                candidate_rows, candidate_vocab_size, candidates, self.device
            )

    def postprocessing_memory_bytes(self) -> int:
        return sum(
            workspace.memory_bytes
            for workspace in (self.candidate_workspace, self.beam_workspace)
            if workspace is not None
        )

    def graph_reserved_bytes(self):
        if self.graph_manager is None:
            return 0
        return self.graph_manager.reserved_bytes(self.get_kv_cache_layer_configs())

    def graph_status(self):
        if self.graph_manager is None:
            return {"mode": "eager"}
        return self.graph_manager.status()

    def synchronize(self):
        torch.npu.synchronize(self.device)

    @torch.inference_mode()
    def reload_weights(
        self,
        weights_iterator: Iterable[tuple[str, torch.Tensor]] | None = None,
        weights_path: str | None = None,
        is_checkpoint_format: bool = True,
    ) -> None:
        """Reload drained model weights and all derived stage projections."""
        from vllm.model_executor.model_loader.reload.inplace import reload_weights

        if not self._weights_valid:
            raise RuntimeError("Model weights are invalid; a complete model load is required")
        if self.beam_execution is not None:
            self.beam_execution.prepare_weight_reload()
        self._weights_valid = False
        graphs = self.graph_manager
        signature = None
        # The scheduler reads the startup policy once. Snapshot it before the
        # first reload retires the captures, even if no routes qualified.
        qualified = getattr(graphs, "repeat_groups", {})
        if self._startup_repeat_routes is None:
            self._startup_repeat_routes = tuple(
                (full, query, anchor) for (full, query), anchor in qualified.items()
            )
        if graphs is not None:
            options = getattr(graphs, "options", {})
            # Projection plans are qualified against real weights at capture.
            if not (
                qualified
                or options.get("enable_static_kernel")
                or options.get("enable_super_kernel")
            ):
                signature = _weight_storage_signature(self.model)
            if signature is None:
                graphs.close()
            else:
                self.synchronize()
        close_on_error = signature is not None
        # Native reload keeps model parameter storage stable. Compiled FX
        # fragments receive live weights (never frozen), so their structural
        # cache remains valid; GR projections and prompt KV are refreshed
        # through the existing reload lifecycle.
        try:
            reload_weights(
                self.vllm_config, self.model, weights_iterator, weights_path, is_checkpoint_format
            )
            if self.beam_execution is not None:
                self.beam_execution.refresh_projection_weights()
            self.synchronize()
            self.requests.clear()
            if signature is None or signature != _weight_storage_signature(self.model):
                if signature is not None:
                    assert graphs is not None
                    graphs.close()
                    close_on_error = False
                self.capture_startup_graphs()
                close_on_error = True
                # Recheck startup routes with the same correction availability
                # as admission. A group split may still support every route.
                groups = getattr(self.graph_manager, "repeat_groups", {})
                if any(
                    self.graph_manager is None
                    or (full, query) not in groups
                    or not supports_repeat_source(
                        groups,
                        full,
                        query,
                        anchor,
                        delta_enabled=bool(self.graph_manager.repeat_deltas.pages),
                    )
                    for full, query, anchor in self._startup_repeat_routes
                ):
                    raise RuntimeError("Reloaded weights failed repeat Prefill qualification")
        except BaseException as error:
            if graphs is not None and close_on_error:
                try:
                    graphs.close()
                except BaseException as cleanup_error:
                    error.add_note(f"Ascend GR graph cleanup also failed: {cleanup_error!r}")
            raise
        self._weights_valid = True

    def prepare_inputs(self, scheduler_output, *, decode_token_ids):
        cache = self.kv_cache
        if cache is None:
            raise RuntimeError("Ascend KV cache has not been initialized")
        return prepare_input_batch(
            self.requests,
            scheduler_output,
            decode_token_ids,
            block_size=cache.block_size,
            num_blocks=cache.num_blocks,
        )

    def get_model(self) -> Module:
        if self.model is None:
            raise RuntimeError("The Ascend model is not loaded")
        return self.model

    def get_kv_cache_layer_configs(self) -> dict[str, KVCacheLayerConfig]:
        from vllm.config import get_layers_from_vllm_config
        from vllm.model_executor.layers.attention_layer_base import AttentionLayerBase
        from vllm.v1.worker.utils import customize_layer_config

        layers = get_layers_from_vllm_config(self.vllm_config, AttentionLayerBase)
        configs = {}
        for name, layer in layers.items():
            if layer.kv_sharing_target_layer_name:
                continue
            config = layer.get_kv_cache_config(self.vllm_config)
            if config is not None:
                configs[name] = customize_layer_config(layer.get_attn_backend(), config, name)
        return configs

    def initialize_kv_cache(self, config: KVCacheConfig) -> None:
        from vllm.v1.worker.utils import bind_kv_cache_to_layers

        extra_blocks = self.graph_manager.extra_blocks if self.graph_manager is not None else 0
        cache = PagedKVCache(config, self.device, extra_blocks=extra_blocks)
        bind_kv_cache_to_layers(
            cache.caches, self.vllm_config.compilation_config.static_forward_context
        )
        self.kv_cache = cache

    def _mask(self) -> torch.Tensor:
        from ..attention.metadata import create_causal_mask

        if self._causal_mask is None:
            self._causal_mask = create_causal_mask(self.device)
        return self._causal_mask

    def _forward_hidden(
        self, input_ids, position_ids, metadata, *, piecewise=None, use_compiled=False
    ):
        from vllm.config import CUDAGraphMode, set_current_vllm_config
        from vllm.forward_context import set_forward_context

        names = (
            self.kv_cache.caches if self.kv_cache is not None else self.get_kv_cache_layer_configs()
        )
        attn_metadata = dict.fromkeys(names, metadata)
        slot_mapping = (
            dict.fromkeys(names, metadata.slot_mapping) if metadata.slot_mapping is not None else {}
        )
        compilation = getattr(self.vllm_config, "compilation_config", None)
        piecewise_mode = getattr(CUDAGraphMode, "PIECEWISE", None)
        use_piecewise = (
            piecewise_mode is not None
            and getattr(compilation, "cudagraph_mode", None) == piecewise_mode
        )
        with (
            torch.inference_mode(),
            set_current_vllm_config(self.vllm_config),
            set_forward_context(
                attn_metadata,
                self.vllm_config,
                num_tokens=len(input_ids),
                cudagraph_runtime_mode=CUDAGraphMode.PIECEWISE
                if piecewise is not None
                else CUDAGraphMode.NONE,
                batch_descriptor=piecewise,
                skip_compiled=use_piecewise and piecewise is None and not use_compiled,
                slot_mapping=slot_mapping,
            ),
        ):
            return self.get_model()(
                input_ids=input_ids,
                positions=position_ids,
                intermediate_tensors=None,
                inputs_embeds=None,
            )

    def _upload_ints(self, values: HostVector, dtype: torch.dtype) -> torch.Tensor:
        np_dtype = _NUMPY_INT_DTYPES.get(dtype)
        if np_dtype is None:
            raise TypeError(f"Expected int32 or int64 for Ascend inputs, got {dtype}")
        if isinstance(values, np.ndarray):
            return torch.from_numpy(values).to(device=self.device, dtype=dtype)
        # Stage integer vectors in contiguous host memory instead of
        # torch.tensor(tuple, device=...), so a short input-ID upload never
        # allocates a host tensor on the request critical path. np.fromiter
        # raises OverflowError for out-of-range Python ints; surface it as
        # RuntimeError to keep the torch.tensor error contract.
        try:
            host = np.fromiter(values, dtype=np_dtype, count=len(values))
        except OverflowError as exc:
            raise RuntimeError(f"value cannot be converted to {dtype} without overflow") from exc
        return torch.from_numpy(host).to(self.device)

    def _upload_batch(self, batch: EagerInputBatch, logits_indices: tuple[int, ...]):
        """Upload Prefill inputs together, preserving native and logical row order."""
        n = len(batch.token_ids)
        rows = len(batch.req_ids)
        cols = max(map(len, batch.block_tables))
        # Token IDs, positions and last-token indices are int64. Store the
        # int32 slots and zero-padded page table in the remaining whole words.
        split = 2 * n + rows
        host = np.zeros(split + (n + rows * cols + 1) // 2, dtype=np.int64)
        host[:n] = batch.token_ids
        host[n : 2 * n] = batch.positions
        host[2 * n : split] = logits_indices
        tail = host[split:].view(np.int32)
        tail[:n] = batch.slot_mapping
        table = tail[n : n + rows * cols].reshape(rows, cols)
        for i, pages in enumerate(batch.block_tables):
            table[i, : len(pages)] = pages

        packed = torch.from_numpy(host).to(self.device)
        words = packed[split:].view(torch.int32)
        return (
            packed[:n],
            packed[n : 2 * n],
            packed[2 * n : split],
            words[:n],
            words[n : n + rows * cols].view(rows, cols),
        )

    def _forward(
        self,
        token_ids: HostVector | torch.Tensor,
        positions: HostVector | torch.Tensor,
        logits_indices: tuple[int, ...],
        metadata: AscendAttentionMetadata | BeamDecodeMetadata,
        *,
        logits_projection=None,
        device_logits_indices: torch.Tensor | None = None,
        user_kv_prefill=None,
        require_full_decode=False,
        profiling=False,
    ) -> torch.Tensor:
        from vllm.config import set_current_vllm_config

        if not self._weights_valid:
            raise RuntimeError("Model weights are invalid; a complete model load is required")
        input_ids = (
            token_ids.to(device=self.device, dtype=torch.long)
            if isinstance(token_ids, torch.Tensor)
            else self._upload_ints(token_ids, torch.long)
        )
        position_ids = (
            positions.to(device=self.device, dtype=torch.long)
            if isinstance(positions, torch.Tensor)
            else self._upload_ints(positions, torch.long)
        )
        all_rows = len(logits_indices) == len(input_ids) and all(
            row == i for i, row in enumerate(logits_indices)
        )
        indices = None if all_rows else device_logits_indices
        if not all_rows and indices is None:
            indices = torch.tensor(logits_indices, dtype=torch.long, device=self.device)
        with torch.inference_mode(), set_current_vllm_config(self.vllm_config):
            hidden = None
            if (
                not profiling
                and self.graph_manager is not None
                and self.beam_execution is not None
                and self.beam_execution.session is not None
            ):
                hidden = self.graph_manager.replay(
                    input_ids,
                    position_ids,
                    metadata,
                    user_kv_prefill=user_kv_prefill,
                    require_full_decode=require_full_decode,
                )
            if hidden is None:
                if user_kv_prefill is not None:
                    raise self._replay_error("user_kv requires a live exact TND Prefill graph")
                if require_full_decode:
                    raise self._replay_error("user_kv requires a live xllm Beam Decode FULL graph")
                hidden = self._forward_hidden(input_ids, position_ids, metadata)
            selected = hidden if indices is None else hidden.index_select(0, indices)
            logits = (
                self.get_model().compute_logits(selected)
                if logits_projection is None
                else logits_projection(selected)
            )
        if logits is None:
            raise RuntimeError("Single-rank Ascend model did not produce logits")
        return logits

    def execute_step(
        self,
        scheduler_output: SchedulerOutput,
        *,
        decode_token_ids: Mapping[str, int],
        logits_projection=None,
        output_request_ids: tuple[str, ...] | None = None,
        prepare_prefix_table=None,
        user_kv_prefill: AscendUserKVPrefill | None = None,
    ) -> EagerStepOutput:
        """Execute the full native logical frame and return one logits row/request.

        Prefix Cache accounting and all block reservations remain native
        scheduler responsibilities. No sampling or Beam decision occurs here.
        """

        from ..attention.metadata import AscendMetadataBuilder

        cache = self.kv_cache
        if cache is None:
            raise RuntimeError("Ascend KV cache has not been initialized")
        states, batch = self.prepare_inputs(scheduler_output, decode_token_ids=decode_token_ids)
        req_ids = batch.req_ids
        logits_indices = batch.logits_indices
        if output_request_ids is not None and output_request_ids != req_ids:
            if len(output_request_ids) != len(req_ids) or set(output_request_ids) != set(req_ids):
                raise ValueError(
                    "Output request IDs must be a permutation of scheduled request IDs"
                )
            # Pack last-token indices in logical Beam order. The page table
            # and model inputs must stay in the native scheduler's order.
            indices_by_request = dict(zip(req_ids, logits_indices, strict=True))
            logits_indices = tuple(indices_by_request[rid] for rid in output_request_ids)
            req_ids = output_request_ids
        if batch.req_ids and not self._weights_valid:
            raise RuntimeError("Model weights are invalid; a complete model load is required")
        if user_kv_prefill is not None:
            cached_tokens = user_kv_prefill.cached_tokens
            prompt_tokens = user_kv_prefill.prompt_tokens
            if (
                not 0 <= cached_tokens < prompt_tokens
                or cached_tokens % cache.block_size
                or batch.query_start_loc != (0, prompt_tokens - cached_tokens)
                or batch.seq_lens != (prompt_tokens,)
            ):
                raise self._replay_error("user_kv TND Prefill geometry changed before replay")
        cache.apply_scheduler_updates(scheduler_output)
        if not batch.req_ids:
            self.requests = states
            return EagerStepOutput((), None)
        original_rows = batch.block_tables
        private = ()
        pending_delta = None
        fill = None
        if user_kv_prefill is not None and user_kv_prefill.repeat_source is not None:
            cached = user_kv_prefill.cached_tokens
            full = user_kv_prefill.prompt_tokens
            repeat_source = user_kv_prefill.repeat_source
            source = repeat_source[1]
            if source != full:
                graphs = self.graph_manager
                if graphs is None:
                    raise self._replay_error("Missing repeat graph manager")
                group = graphs.repeat_routes.get((full, full - cached))
                origin = graphs.repeat_routes.get((source, source - cached))
                if group is None or origin is None:
                    raise self._replay_error("Unqualified repeat history shape")
                if origin.anchor != group.anchor:
                    if len(scheduler_output.scheduled_new_reqs) != 1:
                        raise self._replay_error("A correction requires one new request")
                    deltas = graphs.repeat_deltas
                    batch, private, pending_delta = deltas.prepare(
                        cache,
                        batch,
                        scheduler_output.scheduled_new_reqs[0],
                        repeat_source,
                        group.anchor,
                        cached,
                    )
                    # A single-request miss replaces the suffix with a full
                    # Prefill. Upload the last-token index of the new batch.
                    logits_indices = batch.logits_indices
                    # Both a hit and an unencodable history have no pending
                    # fill. Only a hit runs the suffix graph.
                    if batch.query_start_loc[-1] == full:
                        user_kv_prefill = AscendUserKVPrefill(0, full, repeat=False)
                    if (
                        pending_delta is not None
                        and cache.device.type == "npu"
                        and self.beam_execution is not None
                    ):
                        fill = deltas.stage(cache, pending_delta)
                        self.beam_execution.pending_fill = fill
        tokens, positions, indices, slots, block_table = self._upload_batch(batch, logits_indices)
        if prepare_prefix_table is not None:
            # The native Prefill table maps the same complete prompt pages
            # that the following Beam Decode consumes.
            if private:
                prepare_prefix_table(batch.req_ids, original_rows, block_table, private)
            else:
                prepare_prefix_table(batch.req_ids, original_rows, block_table)
        metadata = AscendMetadataBuilder.build_native(
            batch.query_start_loc, batch.seq_lens, block_table, slots, self._mask()
        )
        if getattr(self.graph_manager, "use_zero_page", False) and user_kv_prefill is None:
            metadata.fresh_disjoint = _fresh_disjoint(batch, scheduler_output)
        logits = self._forward(
            tokens,
            positions,
            logits_indices,
            metadata,
            device_logits_indices=indices,
            logits_projection=logits_projection,
            user_kv_prefill=user_kv_prefill,
        )
        if fill is not None:
            fill.start()
        elif pending_delta is not None:
            deltas.remember(cache, pending_delta)
        self.requests = states
        return EagerStepOutput(req_ids, logits)

    def profile_run(self) -> None:
        """Profile memory and warm all configured compiler shapes before serving."""
        from vllm.config import CompilationMode

        config = self.vllm_config
        max_len = config.model_config.max_model_len
        total = min(
            config.scheduler_config.max_num_batched_tokens,
            max_len * config.scheduler_config.max_num_seqs,
        )
        compilation = config.compilation_config
        sizes = (
            compilation.compile_sizes or []
            if compilation.mode == CompilationMode.VLLM_COMPILE
            else []
        )
        for size in sizes:
            if type(size) is not int or not 1 <= size <= total:
                raise ValueError(f"Unsupported Ascend compile size: {size}")
        self._profile_tokens(total)
        for size in sorted(set(sizes)):
            if size != total:
                self._profile_tokens(size)
        if self.beam_execution is not None:
            assert self.beam_provider is not None
            self.beam_provider.warmup(self)

    @torch.inference_mode()
    def profile_full_logits(self, rows: int) -> torch.Tensor:
        """Exercise the model's head cast, projection and vocabulary slicing."""
        from vllm.config import set_current_vllm_config

        model = self.vllm_config.model_config
        hidden = torch.zeros((rows, model.get_hidden_size()), device=self.device, dtype=model.dtype)
        with set_current_vllm_config(self.vllm_config):
            logits = self.get_model().compute_logits(hidden)
        if logits is None:
            raise RuntimeError("Single-rank Ascend model did not produce logits")
        return logits

    def profile_constraint_prefill(self, backend) -> None:
        assert self.beam_provider is not None
        self.beam_provider.profile_constraint_prefill(self, backend)

    def profile_constraint_decode(self, budget) -> None:
        assert self.beam_provider is not None
        self.beam_provider.profile_constraint_decode(self, budget)

    def _profile_decode_shape(self, batch, width, history, step, prefix, blocks) -> None:
        from ..attention.metadata import BeamDecodeMetadata

        cache = self.kv_cache
        assert cache is not None
        paged = next(iter(cache.caches.values()))
        heads, dim = paged.shape[-2:]
        # Each layer overwrites the same isolated scratch. Its contents are
        # irrelevant to profiling, and no active or graph-owned KV is mutated.
        # Reuse a reservation block when available instead of adding a bank.
        size = 2 * batch * width * heads * history * dim * paged.element_size()
        reserved = [torch.empty(n, dtype=torch.uint8, device=self.device) for n in blocks]
        storage = next((buf for buf in reserved if buf.nbytes >= size), None)
        if storage is None:
            storage = torch.empty(size, dtype=torch.uint8, device=self.device)
        scratch = storage[:size].view(paged.dtype).view(2, batch, width, heads, history, dim)
        scratch.zero_()
        # Page zero is read-only, as in FULL Decode graph capture.
        cols = (prefix + cache.block_size - 1) // cache.block_size
        metadata = BeamDecodeMetadata(
            torch.zeros((batch, cols), dtype=torch.int32, device=self.device),
            torch.full((batch,), prefix, dtype=torch.int32, device=self.device),
            dict.fromkeys(cache.caches, (scratch[0], scratch[1])),
            step,
        )
        rows = batch * width
        self._forward(
            torch.zeros(rows, dtype=torch.int32, device=self.device),
            torch.full((rows,), prefix + step, dtype=torch.long, device=self.device),
            tuple(range(rows)),
            metadata,
            logits_projection=lambda hidden: hidden,
            profiling=True,
        )

    def _profile_tokens(self, total: int, *, batch=None, logits_projection=None) -> None:
        from ..attention.metadata import AscendMetadataBuilder

        config = self.vllm_config
        num_reqs = min(config.scheduler_config.max_num_seqs, total) if batch is None else batch
        uniform, extra = divmod(total, num_reqs)
        lengths = [uniform + (i < extra) for i in range(num_reqs)]
        starts = [0]
        positions: list[int] = []
        for length in lengths:
            positions.extend(range(length))
            starts.append(starts[-1] + length)
        metadata = AscendMetadataBuilder.build_native(
            tuple(starts), tuple(lengths), None, None, self._mask()
        )
        # No page table or slot mapping: this cannot write live KV. Never replay
        # a leased session's graphs with synthetic inputs during a reload.
        self._forward(
            (0,) * starts[-1],
            tuple(positions),
            tuple(end - 1 for end in starts[1:]),
            metadata,
            logits_projection=logits_projection,
            profiling=True,
        )
        self.synchronize()

    def _release_layer_registrations(self) -> None:
        if not self._registered_layers:
            return
        context = self.vllm_config.compilation_config.static_forward_context
        for name, layer in self._registered_layers.items():
            if context.get(name) is layer:
                del context[name]
        self._registered_layers.clear()

    def shutdown(self) -> None:
        self._weights_valid = False
        with ExitStack() as cleanup:
            cleanup.callback(setattr, self, "model", None)
            cleanup.callback(setattr, self, "_causal_mask", None)
            cleanup.callback(self.requests.clear)
            cleanup.callback(self._release_layer_registrations)
            cleanup.callback(setattr, self, "candidate_workspace", None)
            cleanup.callback(setattr, self, "beam_workspace", None)
            if self.kv_cache is not None:
                cleanup.callback(setattr, self, "kv_cache", None)
                context = self.vllm_config.compilation_config.static_forward_context
                for name in self.kv_cache.caches:
                    if (layer := self._registered_layers.get(name, context.get(name))) is not None:
                        cleanup.callback(layer.bind_kv_cache, torch.empty(0))
            if self.graph_manager is not None:
                cleanup.callback(setattr, self, "graph_manager", None)
                cleanup.callback(self.graph_manager.close)
            if self.constraint_backend is not None:
                cleanup.callback(setattr, self, "constraint_backend", None)
                cleanup.callback(self.constraint_backend.close)
            if self.beam_provider is not None:
                cleanup.callback(self.beam_provider.close_attention, self)
            if self.beam_execution is not None:
                cleanup.callback(setattr, self, "beam_execution", None)
                cleanup.callback(self.beam_execution.close)
