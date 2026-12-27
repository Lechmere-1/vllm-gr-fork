# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Ascend runner for models that own their recurrent and attention history."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import torch

from vllm_ascend_native.worker.model_runner import AscendModelRunner

from .base import AscendBeamCapabilities, BeamStagePlan
from .registry import resolve_beam_model

if TYPE_CHECKING:
    from ..qwen3_5.user_cache import HybridUserCache


class HybridModelRunner(AscendModelRunner):
    """Keep hybrid state on the GR worker, outside of native paged KV."""

    def __init__(self, vllm_config, device, **kwargs) -> None:
        super().__init__(vllm_config, device, **kwargs)
        self.model_spec = resolve_beam_model(vllm_config)
        self.capabilities = (
            self.model_spec.capabilities if self.model_spec else AscendBeamCapabilities()
        )
        self.hybrid_user_cache: HybridUserCache | None = None

    def _validate_model(self) -> None:
        if self.model_spec is None or self.model_config.quantization is not None:
            raise NotImplementedError("Expected an unquantized Ascend hybrid model")
        if self.model_config.dtype not in (torch.float16, torch.bfloat16):
            raise ValueError("Ascend V2 requires an FP16 or BF16 model")

    def load_model(self, *, load_dummy_weights: bool = False) -> None:
        assert self.model_spec is not None
        with self.model_spec.model_load_context(self.vllm_config):
            super().load_model(load_dummy_weights=load_dummy_weights)

    def initialize_beam(self, settings, options, *, output_handler, sid_token_ids):
        self.gr = settings

        if self.capabilities.supports_hybrid_user_kv:
            from ..qwen3_5.user_cache import HybridUserCache

            self.hybrid_user_cache = HybridUserCache.from_env()
        super().initialize_beam(
            settings, options, output_handler=output_handler, sid_token_ids=sid_token_ids
        )

    def _new_history(self):
        assert self.model_spec is not None
        state = self.model_spec.create_state(self.vllm_config)
        if self.hybrid_user_cache is not None:
            from ..qwen3_5.state import HybridState

            if not isinstance(state, HybridState):
                raise TypeError("User history requires a Qwen3.5 hybrid state")
            state.user_cache = self.hybrid_user_cache
        return state

    @torch.inference_mode()
    def warmup_hybrid_graphs(self) -> None:
        import os

        from vllm.config import set_current_vllm_config

        from ..qwen3_5.acl_graph import HybridGraphManager
        from .qwen3_5 import Qwen35DenseSpec

        graph = self.graph_manager
        execution: Any = self.beam_execution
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

        from ..qwen3_5.bucket_prefill import startup_buckets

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
        self.profile_run()
        self.warmup_hybrid_graphs()
        return self.graph_manager is not None

    def profile_run(self) -> None:
        # A native paged-KV dry run cannot model hybrid history.
        from .warmup import warmup_beam_ops

        warmup_beam_ops(self)

    def get_kv_cache_layer_configs(self):
        return {}

    def initialize_kv_cache(self, config) -> None:
        # GQA tensors and recurrent states are owned by the hybrid history.
        return

    @torch.inference_mode()
    def reload_weights(self, *args, **kwargs) -> None:
        execution: Any = self.beam_execution
        if self._weights_valid and execution is not None:
            execution.assert_drained()
            cache = self.hybrid_user_cache
            if cache is not None and not cache.reset():
                raise RuntimeError("Weight reload requires a resolved user history")
            execution.history = None
        super().reload_weights(*args, **kwargs)

    def graph_status(self):
        status = super().graph_status()
        if self.hybrid_user_cache is not None:
            status = {
                **status,
                "hybrid_user_kv_enabled": True,
                "hybrid_user_kv": self.hybrid_user_cache.stats(),
            }
        return status

    def shutdown(self) -> None:
        try:
            super().shutdown()
        finally:
            cache, self.hybrid_user_cache = self.hybrid_user_cache, None
            if cache is not None:
                cache.finish(success=False)

    def _forward(
        self,
        token_ids,
        positions,
        logits_indices,
        metadata,
        *,
        logits_projection=None,
        device_logits_indices=None,
        user_kv_prefill=None,
        require_full_decode=False,
        profiling=False,
    ) -> torch.Tensor:
        from vllm.config import set_current_vllm_config

        if not isinstance(metadata, BeamStagePlan):
            return super()._forward(
                token_ids,
                positions,
                logits_indices,
                metadata,
                logits_projection=logits_projection,
                device_logits_indices=device_logits_indices,
                user_kv_prefill=user_kv_prefill,
                require_full_decode=require_full_decode,
                profiling=profiling,
            )
        if not self._weights_valid:
            raise RuntimeError("Model weights are invalid; a complete model load is required")
        input_ids = (
            token_ids.to(device=self.device, dtype=torch.int32)
            if isinstance(token_ids, torch.Tensor)
            else self._upload_ints(token_ids, torch.int32)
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
                    user_kv_prefill=user_kv_prefill,
                    require_full_decode=require_full_decode,
                )
            if hidden is None:
                if user_kv_prefill is not None or require_full_decode:
                    raise self._replay_error("user_kv requires a live FULL graph")
                metadata.state.bind(position_ids, metadata.parents)
                hidden = metadata.state.forward_hidden(self.get_model(), input_ids, position_ids)
            selected = hidden if indices is None else hidden.index_select(0, indices)
            logits = (
                self.get_model().compute_logits(selected)
                if logits_projection is None
                else logits_projection(selected)
            )
        if logits is None:
            raise RuntimeError("Single-rank Ascend model did not produce logits")
        return logits
