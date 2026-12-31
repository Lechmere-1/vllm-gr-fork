# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Ascend runner for models that own their recurrent and attention history."""

from __future__ import annotations

from typing import Any

import torch

from vllm_ascend_native.worker.model_runner import AscendModelRunner

from .base import AscendBeamCapabilities, BeamStagePlan
from .registry import resolve_beam_model


class HybridModelRunner(AscendModelRunner):
    """Keep hybrid state on the GR worker, outside of native paged KV."""

    def __init__(self, vllm_config, device, **kwargs) -> None:
        super().__init__(vllm_config, device, **kwargs)
        self.model_spec = resolve_beam_model(vllm_config)
        self.capabilities = (
            self.model_spec.capabilities if self.model_spec else AscendBeamCapabilities()
        )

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
        super().initialize_beam(
            settings, options, output_handler=output_handler, sid_token_ids=sid_token_ids
        )

    def _new_history(self):
        assert self.model_spec is not None
        return self.model_spec.create_state(self.vllm_config)

    def capture_startup_graphs(self):
        self.profile_run()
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
            execution.history = None
        super().reload_weights(*args, **kwargs)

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
