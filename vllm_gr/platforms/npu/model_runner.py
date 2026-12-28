# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Owned eager NPU ModelRunner V2 using native vLLM model and scheduler contracts."""

from __future__ import annotations

import gc
import os
from collections.abc import Iterable, Mapping
from contextlib import ExitStack, nullcontext
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any

import numpy as np
import torch

from .beam.base import AscendBeamCapabilities, BeamStagePlan
from .beam.registry import resolve_beam_model
from .input_batch import (
    HostVector,
    RequestState,
    prepare_input_batch,
)
from .kv_cache import PagedKVCache

if TYPE_CHECKING:
    from torch.nn import Module
    from vllm.config import ModelConfig, VllmConfig
    from vllm.v1.core.sched.output import SchedulerOutput
    from vllm.v1.kv_cache_interface import KVCacheConfig, KVCacheLayerConfig

    from vllm_gr.constraints.backend import ConstraintBackend
    from vllm_gr.constraints.versioned_table import VersionedConstraintTable

    from .acl_graph import AscendGraphManager
    from .attention import AscendAttentionMetadata, BeamDecodeMetadata
    from .beam_runner import AscendBeamExecution, SuffixMemoryBudget
    from .input_batch import EagerInputBatch
    from .ops.beam_kernel import BeamAdvanceWorkspace
    from .ops.candidate_topk import CandidateWorkspace
    from .qwen3_5.user_cache import HybridUserCache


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


class AscendModelRunner:
    """Native model execution; recommendation decisions remain caller-owned."""

    def __init__(self, vllm_config: VllmConfig, device: torch.device) -> None:
        self.vllm_config = vllm_config
        self.device = device
        self.model_spec = resolve_beam_model(vllm_config)
        self.capabilities = (
            self.model_spec.capabilities if self.model_spec else AscendBeamCapabilities()
        )
        self.hybrid_user_cache: HybridUserCache | None = None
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
            config.hf_config.model_type not in ("qwen3", "qwen3_moe") and self.model_spec is None
        ) or config.quantization is not None:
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

        load_context = (
            self.model_spec.model_load_context(self.vllm_config)
            if self.model_spec
            else nullcontext()
        )
        with load_context:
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
        self.gr = gr
        if self.capabilities.supports_hybrid_user_kv:
            from .qwen3_5.user_cache import HybridUserCache

            self.hybrid_user_cache = HybridUserCache.from_env()
        options = resolve_options(self.vllm_config, model=self.get_model())
        model = self.vllm_config.model_config
        batch, rows = beam_capacity(gr, self.vllm_config.scheduler_config)
        table = runtime_constraint_table(gr)
        versioned_table = None
        if table is not None and table.enabled:
            from .ops.warmup import validate_constraint_activation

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
                validate_activation=validate_constraint_activation,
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
        if not model.enforce_eager and self.capabilities.supports_hybrid_cache:
            from .qwen3_5.acl_graph import HybridGraphManager

            self.graph_manager = HybridGraphManager(self, gr, options)
        elif not model.enforce_eager:
            from .acl_graph import AscendGraphManager

            self.graph_manager = AscendGraphManager(
                self, gr, options, constrained=versioned_table is not None
            )
        initialize_gr_attention(self)

    def _new_history(self):
        assert self.model_spec is not None
        state = self.model_spec.create_state(self.vllm_config)
        if self.hybrid_user_cache is not None:
            from .qwen3_5.state import HybridState

            if not isinstance(state, HybridState):
                raise TypeError("User history requires a Qwen3.5 hybrid state")
            state.user_cache = self.hybrid_user_cache
        return state

    @torch.inference_mode()
    def warmup_hybrid_graphs(self) -> None:
        from vllm.config import set_current_vllm_config

        from .beam.qwen3_5 import Qwen35DenseSpec
        from .qwen3_5.acl_graph import HybridGraphManager

        graph = self.graph_manager
        execution = self.beam_execution
        if (
            not isinstance(graph, HybridGraphManager)
            or execution is None
            or execution.history is not None
            or not isinstance(self.model_spec, Qwen35DenseSpec)
            or not self.capabilities.supports_hybrid_user_kv
            or not self.gr.beam_graph_active
            or not self.gr.deployment.prefill_graph_enabled
            or self.gr.beam_max_width is None
            or self.gr.beam_max_width > 128
            or self.gr.beam_max_decode_steps != 3
            or self.model_config.dtype != torch.bfloat16
            or self.model_config.quantization is not None
            or self.vllm_config.lora_config is not None
            or os.getenv("GR_QWEN3_5_XATTENTION") == "1"
        ):
            return

        from vllm_gr.config.models import DEFAULT_PREFILL_TOKEN_BUCKETS

        from .qwen3_5.bucket_prefill import startup_buckets

        configured = self.gr.deployment.prefill_token_buckets
        # The automatic paged KV budget does not profile hybrid stage graphs.
        # Require an explicit graph list or a fixed KV budget before preallocating.
        if (
            self.vllm_config.cache_config.kv_cache_memory_bytes is None
            and configured == DEFAULT_PREFILL_TOKEN_BUCKETS
        ):
            return
        limit = min(graph._stage_prefill_limit, self.model_config.max_model_len - graph.steps)
        buckets = startup_buckets(configured, limit)
        if buckets:
            with set_current_vllm_config(self.vllm_config):
                state = self._new_history()
                graph.warmup_hybrid(state, buckets)
                # The captured D1 pointers must stay paired with this state's scratch.
                execution.history = state

    def capture_startup_graphs(self):
        if self.capabilities.supports_hybrid_cache:
            from .ops.warmup import warmup_beam_ops

            warmup_beam_ops(self)
            self.warmup_hybrid_graphs()
            return self.graph_manager is not None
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
        self.beam_workspace.dynamic_widths = (
            self.capabilities.supports_hybrid_user_kv
            and os.getenv("GR_QWEN3_5_ONELA") == "1"
            and os.getenv("GR_QWEN3_5_XATTENTION") != "1"
            and not self.model_config.enforce_eager
            and self.model_config.dtype == torch.bfloat16
            and width == 128
            and gr.beam_max_decode_steps == 3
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
            cache = self.hybrid_user_cache
            if cache is not None and not cache.reset():
                raise RuntimeError("Weight reload requires a resolved user history")
            if self.model_spec is not None:
                self.beam_execution.history = None
        self._weights_valid = False
        graphs = self.graph_manager
        signature = None
        if graphs is not None:
            options = getattr(graphs, "options", {})
            if self.model_spec is None and not (
                options.get("enable_static_kernel") or options.get("enable_super_kernel")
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
        if self.hybrid_user_cache is not None:
            status = {
                **status,
                "hybrid_user_kv_enabled": True,
                "hybrid_user_kv": self.hybrid_user_cache.stats(),
            }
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

        if not self.capabilities.requires_beam_kv_allocation:
            # The hybrid decoder owns both its GQA tensors and its recurrent state.
            return {}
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

        if not self.capabilities.requires_beam_kv_allocation:
            return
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

        if isinstance(metadata, BeamStagePlan):
            metadata.state.bind(position_ids, metadata.parents)
            return metadata.state.forward_hidden(self.get_model(), input_ids, position_ids)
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
        logits_indices: tuple[int, ...] | None,
        metadata: AscendAttentionMetadata | BeamDecodeMetadata | BeamStagePlan,
        *,
        logits_projection=None,
        device_logits_indices: torch.Tensor | None = None,
        user_kv_prefill_tokens=None,
        require_full_decode=False,
        profiling=False,
    ) -> torch.Tensor:
        from vllm.config import set_current_vllm_config

        from vllm_gr.v1.worker.model_runner_contracts import UserKVGraphReplayRejected

        if not self._weights_valid:
            raise RuntimeError("Model weights are invalid; a complete model load is required")
        dtype = torch.int32 if isinstance(metadata, BeamStagePlan) else torch.long
        input_ids = (
            token_ids.to(device=self.device, dtype=dtype)
            if isinstance(token_ids, torch.Tensor)
            else self._upload_ints(token_ids, dtype)
        )
        position_ids = (
            positions.to(device=self.device, dtype=torch.long)
            if isinstance(positions, torch.Tensor)
            else self._upload_ints(positions, torch.long)
        )
        all_rows = logits_indices is None or (
            len(logits_indices) == len(input_ids)
            and all(row == i for i, row in enumerate(logits_indices))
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
        tokens, positions, indices, slots, block_table = self._upload_batch(batch, logits_indices)
        if prepare_prefix_table is not None:
            # The native Prefill table maps the same complete prompt pages
            # that the following Beam Decode consumes.
            prepare_prefix_table(batch.req_ids, batch.block_tables, block_table)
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
            user_kv_prefill_tokens=user_kv_prefill_tokens,
        )
        self.requests = states
        return EagerStepOutput(req_ids, logits)

    def profile_run(self) -> None:
        """Profile memory and warm all configured compiler shapes before serving."""
        from vllm.config import CompilationMode

        config = self.vllm_config
        # Hybrid KV is owned by the active stage, not by native paged layers.
        if self.capabilities.supports_hybrid_cache:
            from .ops.warmup import warmup_beam_ops

            warmup_beam_ops(self)
            return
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
        """Check eager Prefill with the incoming and retained weights resident."""
        from vllm_gr.config.models import CONSTRAINT_TABLE_MAX_DECODE_STEPS
        from vllm_gr.v1.beam.admission import beam_execution_batch_limit

        assert self.beam_execution is not None
        scheduler = self.vllm_config.scheduler_config
        # Admission reserves the full SID depth and schedules Prefill in one frame.
        prompt_limit = self.model_config.max_model_len - CONSTRAINT_TABLE_MAX_DECODE_STEPS
        budget = scheduler.max_num_batched_tokens
        scheduled = getattr(scheduler, "max_num_scheduled_tokens", None)
        if scheduled:
            budget = min(budget, scheduled)
        limit = min(beam_execution_batch_limit(scheduler), budget)
        sizes = self.beam_execution.gr_config.deployment.beam_batch_sizes
        batch = max((size for size in sizes if size <= limit), default=0)
        if not batch or prompt_limit <= 0:
            return
        total = min(budget, prompt_limit * batch)
        projection = backend.stage_projection
        self._profile_tokens(
            total,
            batch=batch,
            logits_projection=(
                None if projection is None else lambda hidden: projection.compute_logits(hidden, 0)
            ),
        )

    def profile_constraint_decode(self, budget: SuffixMemoryBudget) -> None:
        """Check eager Decode with the suffix bank and any reorder scratch live."""
        from vllm_gr.config.models import CONSTRAINT_TABLE_MAX_DECODE_STEPS

        history = budget.history
        prefix = self.model_config.max_model_len - CONSTRAINT_TABLE_MAX_DECODE_STEPS
        if prefix < 1:
            return
        graph = self.graph_manager
        for (stage, batch), profiles in budget.shapes.items():
            if not stage:
                continue
            for profile in profiles:
                width = profile.width
                if graph is not None and graph.decode_bank(batch, width, history) is not None:
                    continue
                self._profile_decode_shape(
                    batch, width, history, stage - 1, prefix, profile.selection
                )

    def _profile_decode_shape(self, batch, width, history, step, prefix, blocks) -> None:
        from .attention import BeamDecodeMetadata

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
        from .attention import AscendMetadataBuilder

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
        self._gr_ready = False
        with ExitStack() as cleanup:
            cleanup.callback(setattr, self, "model", None)
            cleanup.callback(setattr, self, "_causal_mask", None)
            cleanup.callback(self.requests.clear)
            cleanup.callback(self._release_layer_registrations)
            if self.hybrid_user_cache is not None:
                cleanup.callback(setattr, self, "hybrid_user_cache", None)
                cleanup.callback(self.hybrid_user_cache.finish, success=False)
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
