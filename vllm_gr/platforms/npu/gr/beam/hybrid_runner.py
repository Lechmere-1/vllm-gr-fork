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
