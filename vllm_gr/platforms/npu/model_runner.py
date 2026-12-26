# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Owned eager NPU ModelRunner V2 using native vLLM model and scheduler contracts."""

from __future__ import annotations

import gc
from collections.abc import Iterable, Mapping
from contextlib import ExitStack
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any

import numpy as np
import torch

from .input_batch import (
    BULK_UPLOAD_MIN_ELEMENTS,
    HostVector,
    RequestState,
    prepare_input_batch,
)
from .kv_cache import PagedKVCache
from .user_kv import supports_repeat_source

if TYPE_CHECKING:
    from torch.nn import Module
    from vllm.config import ModelConfig, VllmConfig
    from vllm.v1.core.sched.output import SchedulerOutput
    from vllm.v1.kv_cache_interface import KVCacheConfig, KVCacheLayerConfig

    from vllm_gr.constraints.backend import ConstraintBackend
    from vllm_gr.constraints.versioned_table import VersionedConstraintTable

    from .acl_graph import AscendGraphManager
    from .attention import AscendAttentionMetadata, BeamDecodeMetadata
    from .beam_runner import AscendBeamExecution
    from .ops.beam_kernel import BeamAdvanceWorkspace
    from .ops.candidate_topk import CandidateWorkspace


_NUMPY_INT_DTYPES = {torch.int32: np.int32, torch.int64: np.int64}


@dataclass(frozen=True)
class EagerStepOutput:
    req_ids: tuple[str, ...]
    logits: torch.Tensor | None


def _weight_storage_signature(model):
    if not isinstance(model, torch.nn.Module):
        return None
    return tuple(
        (name, tensor.data_ptr(), tensor.shape, tensor.stride(), tensor.dtype, tensor.device)
        for name, tensor in (*model.named_parameters(), *model.named_buffers())
    )


class AscendModelRunner:
    """Native model execution; recommendation decisions remain caller-owned."""

    def __init__(self, vllm_config: VllmConfig, device: torch.device) -> None:
        self.vllm_config = vllm_config
        self.device = device
        self.model: Module | None = None
        self.model_memory_usage = 0
        self.kv_cache: PagedKVCache | None = None
        self.requests: dict[str, RequestState] = {}
        self._causal_mask: torch.Tensor | None = None
        self.beam_execution: AscendBeamExecution | None = None
        self.candidate_workspace: CandidateWorkspace | None = None
        self.beam_workspace: BeamAdvanceWorkspace | None = None
        self.constraint_backend: ConstraintBackend | VersionedConstraintTable | None = None
        self.graph_manager: AscendGraphManager | None = None
        self._startup_repeat_routes: tuple[tuple[int, int, int], ...] | None = None
        self._weights_valid = False
        self._registered_layers: dict[str, Any] = {}
        self._gr_ready = False
        self._gr_attention_layers: tuple[Any, ...] = ()
        self._gr_pending_stage_sample: bool | Exception = False

    @property
    def model_config(self) -> ModelConfig:
        return self.vllm_config.model_config

    def _validate_model(self) -> None:
        config = self.vllm_config.model_config
        if (
            config.hf_config.model_type not in ("qwen3", "qwen3_moe")
            or config.quantization is not None
        ):
            raise NotImplementedError(
                "Ascend V2 currently supports unquantized Qwen3 Dense and MoE models"
            )
        if config.dtype not in (torch.float16, torch.bfloat16):
            raise ValueError("Ascend V2 requires an FP16 or BF16 model")

    def load_model(self, *, load_dummy_weights: bool = False) -> None:
        from vllm.config import CompilationMode
        from vllm.model_executor.model_loader import get_model_loader
        from vllm.model_executor.model_loader.utils import process_weights_after_loading
        from vllm.utils.mem_utils import DeviceMemoryProfiler
        from vllm.utils.torch_utils import set_default_torch_dtype

        from .ops import register_model_ops
        from .platform import AscendPlatform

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
        register_model_ops(model_config.hf_config.model_type)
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
                        from .compilation import jit_model_construction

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
        if "vllm_gr" in (self.vllm_config.additional_config or {}):
            from vllm_gr.config import GRAttentionBackend, GRConfig

            gr = GRConfig.from_vllm_config(self.vllm_config)
            if gr.beam_max_width is not None:
                self._initialize_gr()
            elif gr.attention_backend is GRAttentionBackend.CUSTOM:
                from vllm_gr.v1.worker.runner import initialize_gr_attention

                initialize_gr_attention(self)
        self._weights_valid = True

    def _initialize_gr(self):
        from vllm_gr.config import GRConfig
        from vllm_gr.config.models import runtime_constraint_table
        from vllm_gr.constraints.loader import load_constraint_backend
        from vllm_gr.v1.worker.hot_update import versioned_constraint_table
        from vllm_gr.v1.worker.runner import initialize_gr_attention

        from .beam_runner import (
            AscendBeamExecution,
            beam_capacity,
            prepare_constraint_backend,
        )
        from .gr_platform import resolve_options

        gr = GRConfig.from_vllm_config(self.vllm_config)
        assert gr.beam_max_width is not None
        options = resolve_options(self.vllm_config, model=self.get_model())
        model = self.vllm_config.model_config
        batch, rows = beam_capacity(gr, self.vllm_config.scheduler_config)
        table = runtime_constraint_table(gr)
        versioned_table = None
        if table is not None and table.enabled:
            # The runner owns the raw backend for cleanup if preparation fails.
            self.constraint_backend = load_constraint_backend(
                table,
                device=self.device,
                vocab_size=model.get_vocab_size(),
                dtype=model.dtype,
                max_rows=rows,
            )
            versioned_table = versioned_constraint_table(
                self,
                self.constraint_backend,
                prepare_backend=lambda runner, backend: prepare_constraint_backend(
                    runner, backend, stage_lm_head=bool(options.get("stage_lm_head"))
                ),
            )
            self.constraint_backend = versioned_table
        tokenizer = None
        if gr.beam_sid_stage_vocab:
            from vllm.tokenizers import get_tokenizer

            tokenizer = get_tokenizer(
                model.tokenizer,
                tokenizer_mode=model.tokenizer_mode,
                trust_remote_code=model.trust_remote_code,
                revision=model.tokenizer_revision,
            )
        self.beam_execution = AscendBeamExecution(self, gr, options, versioned_table, tokenizer)
        candidate_vocab = None
        if versioned_table is None:
            sid_vocab = self.beam_execution.sid_vocab
            candidate_vocab = (
                model.get_vocab_size()
                if sid_vocab is None
                else max(ids.numel() for ids in sid_vocab.stage_token_ids)
            )
        self.initialize_postprocessing_workspace(gr, candidate_vocab, batch=batch, rows=rows)
        if not model.enforce_eager:
            from .acl_graph import AscendGraphManager

            self.graph_manager = AscendGraphManager(self, gr, options)
        initialize_gr_attention(self)

    def capture_startup_graphs(self):
        if self.graph_manager is None:
            return False
        return self.graph_manager.capture_startup()

    def initialize_postprocessing_workspace(
        self, gr, candidate_vocab_size: int | None, *, batch: int, rows: int
    ):
        """Allocate one admitted-capacity scratch before native memory profiling."""
        if self.device.type != "npu" or gr.beam_max_width is None:
            return
        from .admission import candidate_capacity
        from .ops.beam_kernel import BeamAdvanceWorkspace
        from .ops.candidate_topk import CandidateWorkspace

        width = gr.beam_max_width
        candidates = candidate_capacity(gr)
        self.beam_workspace = BeamAdvanceWorkspace(
            batch, width, candidates, gr.beam_max_decode_steps, self.device
        )
        if candidate_vocab_size is not None:
            # A single-step engine selects from one Prefill row per request.
            # Only a later Decode would feed the expanded beams back as inputs.
            candidate_rows = min(batch, rows) if gr.beam_max_decode_steps == 1 else rows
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
            self.beam_execution.assert_drained()
        self._weights_valid = False
        graphs = self.graph_manager
        signature = None
        # The scheduler reads the startup policy once. Snapshot it before the
        # first reload retires the captures, even if no routes qualified.
        qualified = getattr(graphs, "repeat_shapes", ())
        if self._startup_repeat_routes is None:
            groups = getattr(graphs, "repeat_groups", {})
            self._startup_repeat_routes = tuple(
                (full, query, groups.get((full, query), full)) for full, query in qualified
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
                self.capture_startup_graphs()
                # Keeping each member compatible with its startup anchor
                # preserves all pairs even when groups merge or re-anchor.
                if any(
                    self.graph_manager is None
                    or (full, query) not in self.graph_manager.repeat_shapes
                    or not supports_repeat_source(
                        self.graph_manager.repeat_groups, full, query, anchor
                    )
                    for full, query, anchor in self._startup_repeat_routes
                ):
                    raise RuntimeError("Reloaded weights failed repeat Prefill qualification")
        except BaseException:
            if graphs is not None and signature is not None:
                graphs.close()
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

    def execute_model(self, scheduler_output, intermediate_tensors=None):
        if not self._weights_valid:
            raise RuntimeError("Model weights are invalid; a complete model load is required")
        from vllm_gr.v1.beam.dispatch import GR_RETIRE_OUTPUT_ATTR, GR_STAGE_OUTPUT_ATTR

        if self.beam_execution is None:
            raise NotImplementedError("Ascend GR does not implement ordinary LLM sampling")
        from vllm_gr.v1.worker.runner import require_gr_runner

        require_gr_runner(self)
        if getattr(scheduler_output, GR_RETIRE_OUTPUT_ATTR, None) is not None:
            return self.retire_gr_stage(scheduler_output)
        if getattr(scheduler_output, GR_STAGE_OUTPUT_ATTR, None):
            # This runner owns native input state.
            if self._gr_pending_stage_sample is not False:
                raise RuntimeError("GR sampling must consume the preceding stage")
            try:
                result = self.execute_gr_stage(scheduler_output)
            except Exception as error:
                self._gr_pending_stage_sample = error
                raise
            if result is None:
                self._gr_pending_stage_sample = True
            return result
        if scheduler_output.total_num_scheduled_tokens:
            raise NotImplementedError("Ascend GR does not execute ordinary LLM requests")
        from vllm.v1.outputs import ModelRunnerOutput

        self.beam_execution.cancel_finished(scheduler_output.finished_req_ids)
        return ModelRunnerOutput(req_ids=[])

    def execute_gr_stage(self, scheduler_output, *_args, **_kwargs):
        assert self.beam_execution is not None
        return self.beam_execution.execute(scheduler_output)

    def retire_gr_stage(self, frame):
        from .beam_runner import _retire_bound

        return _retire_bound(self, frame)

    def sample_gr_stage(self, grammar_output=None):
        if grammar_output is not None:
            raise NotImplementedError("Ascend GR does not support structured outputs")
        assert self.beam_execution is not None
        return self.beam_execution.sample()

    def sample_tokens(self, grammar_output=None):
        pending = self._gr_pending_stage_sample
        if pending is False:
            raise RuntimeError("No pending GR sampling stage")
        self._gr_pending_stage_sample = False
        if isinstance(pending, Exception):
            raise pending
        return self.sample_gr_stage(grammar_output)

    def gr_graph_status(self):
        status = self.graph_status()
        shapes = status.get("decode_shapes", [])
        return {
            "full_dispatches": 0,
            "fallbacks": 0,
            **status,
            "captured": shapes,
            "captured_shapes": shapes,
            "fallback": {},
        }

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
        from .attention import create_causal_mask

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
        if len(values) < BULK_UPLOAD_MIN_ELEMENTS:
            return torch.tensor(values, dtype=dtype, device=self.device)
        # Stage large vectors in contiguous host memory before copying to NPU.
        host = np.fromiter(values, dtype=np_dtype, count=len(values))
        return torch.from_numpy(host).to(self.device)

    def _forward(
        self,
        token_ids: HostVector | torch.Tensor,
        positions: HostVector | torch.Tensor,
        logits_indices: tuple[int, ...],
        metadata: AscendAttentionMetadata | BeamDecodeMetadata,
        *,
        logits_projection=None,
        user_kv_prefill_tokens=None,
        require_full_decode=False,
    ) -> torch.Tensor:
        from vllm.config import set_current_vllm_config

        from vllm_gr.v1.worker.model_runner_contracts import UserKVGraphReplayRejected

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
        indices = (
            None if all_rows else torch.tensor(logits_indices, dtype=torch.long, device=self.device)
        )
        with torch.inference_mode(), set_current_vllm_config(self.vllm_config):
            hidden = None
            if (
                self.graph_manager is not None
                and self.beam_execution is not None
                and self.beam_execution.session is not None
            ):
                hidden = self.graph_manager.replay(
                    input_ids,
                    position_ids,
                    metadata,
                    user_kv_prefill_tokens=user_kv_prefill_tokens,
                    require_full_decode=require_full_decode,
                )
            if hidden is None:
                if user_kv_prefill_tokens is not None:
                    raise UserKVGraphReplayRejected(
                        "user_kv requires a live exact TND Prefill graph"
                    )
                if require_full_decode:
                    raise UserKVGraphReplayRejected(
                        "user_kv requires a live xllm Beam Decode FULL graph"
                    )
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
        user_kv_prefill: tuple[int, int] | None = None,
        user_kv_repeat: bool = False,
        user_kv_repeat_source: tuple[int, int, int] | None = None,
    ) -> EagerStepOutput:
        """Execute the full native logical frame and return one logits row/request.

        Prefix Cache accounting and all block reservations remain native
        scheduler responsibilities. No sampling or Beam decision occurs here.
        """
        from vllm_gr.v1.worker.model_runner_contracts import UserKVGraphReplayRejected

        from .attention import AscendMetadataBuilder

        cache = self.kv_cache
        if cache is None:
            raise RuntimeError("Ascend KV cache has not been initialized")
        states, batch = self.prepare_inputs(scheduler_output, decode_token_ids=decode_token_ids)
        if output_request_ids is not None and output_request_ids != batch.req_ids:
            if len(output_request_ids) != len(batch.req_ids) or set(output_request_ids) != set(
                batch.req_ids
            ):
                raise ValueError(
                    "Output request IDs must be a permutation of scheduled request IDs"
                )
        if batch.req_ids and not self._weights_valid:
            raise RuntimeError("Model weights are invalid; a complete model load is required")
        user_kv_prefill_tokens = None
        if user_kv_prefill is not None:
            cached_tokens, prompt_tokens = user_kv_prefill
            if (
                not 0 <= cached_tokens < prompt_tokens
                or cached_tokens % cache.block_size
                or batch.query_start_loc != (0, prompt_tokens - cached_tokens)
                or batch.seq_lens != (prompt_tokens,)
            ):
                raise UserKVGraphReplayRejected(
                    "user_kv TND Prefill geometry changed before replay"
                )
            user_kv_prefill_tokens = prompt_tokens
        cache.apply_scheduler_updates(scheduler_output)
        if not batch.req_ids:
            self.requests = states
            return EagerStepOutput((), None)
        original_rows = batch.block_tables
        private = ()
        pending_delta = None
        fill = None
        if user_kv_repeat and user_kv_repeat_source is not None and user_kv_prefill is not None:
            cached, full = user_kv_prefill
            source = user_kv_repeat_source[1]
            if source != full:
                graphs = self.graph_manager
                if graphs is None:
                    raise UserKVGraphReplayRejected("Missing repeat graph manager")
                group = graphs.repeat_groups.get((full, full - cached))
                origin = graphs.repeat_groups.get((source, source - cached))
                if group is None or origin is None:
                    raise UserKVGraphReplayRejected("Unqualified repeat history shape")
                if origin != group:
                    if len(scheduler_output.scheduled_new_reqs) != 1:
                        raise UserKVGraphReplayRejected("A correction requires one new request")
                    deltas = graphs.repeat_deltas
                    batch, private, pending_delta = deltas.prepare(
                        cache,
                        batch,
                        scheduler_output.scheduled_new_reqs[0],
                        user_kv_repeat_source,
                        group,
                        cached,
                    )
                    # Both a hit and an unencodable history have no pending
                    # fill. Only a hit runs the suffix graph.
                    user_kv_repeat = batch.query_start_loc[-1] != full
                    if (
                        pending_delta is not None
                        and cache.device.type == "npu"
                        and self.beam_execution is not None
                    ):
                        fill = deltas.stage(cache, pending_delta)
                        self.beam_execution.pending_fill = fill
        max_blocks = max(map(len, batch.block_tables))
        block_table = torch.tensor(
            [row + (0,) * (max_blocks - len(row)) for row in batch.block_tables],
            dtype=torch.int32,
            device=self.device,
        )
        if prepare_prefix_table is not None:
            # The native Prefill table is already uploaded and maps the same
            # complete prompt pages that the following Beam Decode consumes.
            if private:
                prepare_prefix_table(batch.req_ids, original_rows, block_table, private)
            else:
                prepare_prefix_table(batch.req_ids, original_rows, block_table)
        slots = self._upload_ints(batch.slot_mapping, torch.int32)
        metadata = AscendMetadataBuilder.build_native(
            batch.query_start_loc, batch.seq_lens, block_table, slots, self._mask()
        )
        req_ids = batch.req_ids
        if user_kv_repeat:
            if user_kv_prefill_tokens is None or not user_kv_prefill or not user_kv_prefill[0]:
                raise UserKVGraphReplayRejected("Missing repeated user history")
            metadata.user_kv_repeat = True
        logits_indices = batch.logits_indices
        if output_request_ids is not None and output_request_ids != req_ids:
            # Select last hidden rows directly in logical Beam request order,
            # instead of transferring/gathering a second index after forward.
            indices_by_request = dict(zip(req_ids, logits_indices, strict=True))
            logits_indices = tuple(indices_by_request[rid] for rid in output_request_ids)
            req_ids = output_request_ids
        logits = self._forward(
            batch.token_ids,
            batch.positions,
            logits_indices,
            metadata,
            logits_projection=logits_projection,
            user_kv_prefill_tokens=user_kv_prefill_tokens,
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
            from .ops.warmup import warmup_beam_ops

            warmup_beam_ops(self)

    def _profile_tokens(self, total: int) -> None:
        from .attention import AscendMetadataBuilder

        config = self.vllm_config
        num_reqs = min(config.scheduler_config.max_num_seqs, total)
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
        self._forward(
            (0,) * starts[-1], tuple(positions), tuple(end - 1 for end in starts[1:]), metadata
        )
        torch.npu.synchronize(self.device)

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
        self._gr_ready = False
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
            if self.beam_execution is not None:
                from vllm_gr.v1.worker.runner import close_gr_attention

                cleanup.callback(close_gr_attention, self)
                cleanup.callback(setattr, self, "beam_execution", None)
                cleanup.callback(self.beam_execution.close)
