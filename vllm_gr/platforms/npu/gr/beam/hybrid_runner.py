# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Ascend runner for models that own their recurrent and attention history."""

from __future__ import annotations

import os
from typing import TYPE_CHECKING, Any

import torch

from vllm_ascend_native.worker.model_runner import AscendModelRunner

from .base import AscendBeamCapabilities, BeamStagePlan
from .qwen3_5 import Qwen35DenseSpec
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
        if self.beam_workspace is not None:
            self.beam_workspace.dynamic_widths = (
                isinstance(self.model_spec, Qwen35DenseSpec)
                and self.capabilities.supports_hybrid_user_kv
                and os.getenv("GR_QWEN3_5_ONELA") == "1"
                and os.getenv("GR_QWEN3_5_XATTENTION") != "1"
                and not self.model_config.enforce_eager
                and self.model_config.dtype == torch.bfloat16
                and settings.beam_max_width == 128
                and settings.beam_max_decode_steps == 3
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
        from vllm.config import set_current_vllm_config

        from ..qwen3_5.acl_graph import HybridGraphManager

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

    def _input_id_dtype(self, metadata) -> torch.dtype:
        if isinstance(metadata, BeamStagePlan):
            return torch.int32
        return super()._input_id_dtype(metadata)

    def _check_eager_fallback(self, metadata, user_kv_prefill, require_full_decode) -> None:
        if not isinstance(metadata, BeamStagePlan):
            return super()._check_eager_fallback(metadata, user_kv_prefill, require_full_decode)
        if user_kv_prefill is not None or require_full_decode:
            raise self._replay_error("user_kv requires a live FULL graph")

    def _forward_hidden(
        self, input_ids, position_ids, metadata, *, piecewise=None, use_compiled=False
    ):
        if not isinstance(metadata, BeamStagePlan):
            return super()._forward_hidden(
                input_ids, position_ids, metadata, piecewise=piecewise, use_compiled=use_compiled
            )
        metadata.state.bind(position_ids, metadata.parents)
        return metadata.state.forward_hidden(self.get_model(), input_ids, position_ids)
