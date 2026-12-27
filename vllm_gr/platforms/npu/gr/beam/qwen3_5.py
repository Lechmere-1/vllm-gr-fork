# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Qwen3.5 dense text support. Keep vendor imports out of the scheduler."""

import os
from contextlib import nullcontext
from typing import Any

from vllm_gr.platforms.errors import GRDeviceRequestError

from .base import AscendBeamCapabilities, BeamStageState

GDN_CHUNK_SIZE = 64


class Qwen35DenseSpec:
    @property
    def capabilities(self) -> AscendBeamCapabilities:
        return AscendBeamCapabilities(
            supports_hybrid_text=True,
            supports_hybrid_cache=True,
            supports_hybrid_user_kv=os.getenv("GR_QWEN3_5_USER_KV") == "1",
            hybrid_history_alignment=GDN_CHUNK_SIZE,
            requires_beam_kv_allocation=False,
            supports_stage_projection=False,
        )

    def validate_stage_width(
        self, beam_width: int, output_width: int, candidate_top_k: int
    ) -> None:
        if candidate_top_k != output_width:
            raise GRDeviceRequestError("Qwen3.5 requires matching per-stage K and W")
        if output_width != beam_width and os.getenv("GR_QWEN3_5_XATTENTION") == "1":
            raise GRDeviceRequestError("Dynamic Qwen3.5 Beam requires XAttention to be disabled")

    def model_load_context(self, config):
        return nullcontext()

    def matches(self, config: Any) -> bool:
        model = getattr(config, "model_config", None)
        hf = getattr(model, "hf_config", None)
        if getattr(hf, "gr_qwen3_5_dense", False) is not True:
            return False
        text = getattr(hf, "text_config", None)
        pc = getattr(config, "parallel_config", None)
        device = getattr(config, "device_config", None)
        cache = getattr(config, "cache_config", None)
        return (
            getattr(hf, "model_type", None) == "qwen3_5"
            and getattr(text, "model_type", None) == "qwen3_5_text"
            and getattr(text, "hidden_size", None) == 1024
            and getattr(text, "num_hidden_layers", None) == 24
            and not getattr(model, "is_encoder_decoder", False)
            and getattr(pc, "enable_expert_parallel", None) is False
            and getattr(pc, "world_size", None) == 1
            and getattr(device, "device_type", None) == "npu"
            and getattr(cache, "enable_prefix_caching", None) is False
        )

    def create_state(self, config: Any) -> BeamStageState:
        from vllm_gr.platforms.npu.gr.qwen3_5.state import HybridState

        return HybridState(config)
