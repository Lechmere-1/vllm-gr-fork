# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Configurable head and row sharding for the Qwen3.5-35B-A3B text decoder."""

from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any

from .base import AscendBeamCapabilities, BeamStageState
from .parallel import MoEParallelPolicy


@dataclass(frozen=True)
class Qwen35MoESpec:
    parallel: MoEParallelPolicy

    @property
    def capabilities(self) -> AscendBeamCapabilities:
        return AscendBeamCapabilities(
            parallel_sizes=(("tensor_parallel_size", self.parallel.tp_size),),
            supports_hybrid_text=True,
            supports_hybrid_cache=True,
            requires_beam_kv_allocation=False,
            supports_stage_projection=False,
        )

    @classmethod
    def resolve(cls, config: Any) -> "Qwen35MoESpec | None":
        model = getattr(config, "model_config", None)
        hf = getattr(model, "hf_config", None)
        mode = getattr(hf, "gr_qwen35_parallel", None)
        if mode not in ("tp", "tp_sp"):
            return None
        text = getattr(hf, "text_config", None)
        pc = getattr(config, "parallel_config", None)
        try:
            parallel = MoEParallelPolicy(
                getattr(pc, "tensor_parallel_size", 0),
                mode == "tp_sp",
                replicated_experts=getattr(hf, "gr_replicate_experts", False),
            )
        except ValueError:
            return None
        device = getattr(config, "device_config", None)
        cache = getattr(config, "cache_config", None)
        expected = {
            "model_type": "qwen3_5_moe_text",
            "hidden_size": 2048,
            "num_hidden_layers": 40,
            "num_attention_heads": 16,
            "num_key_value_heads": 2,
            "head_dim": 256,
            "linear_num_key_heads": 16,
            "linear_num_value_heads": 32,
            "linear_key_head_dim": 128,
            "linear_value_head_dim": 128,
            "linear_conv_kernel_dim": 4,
            "num_experts": 256,
            "num_experts_per_tok": 8,
        }
        if (
            getattr(hf, "model_type", None) == "qwen3_5_moe"
            and all(getattr(text, key, None) == value for key, value in expected.items())
            and not getattr(model, "is_encoder_decoder", False)
            and parallel.matches(pc)
            and getattr(device, "device_type", None) == "npu"
            and getattr(cache, "enable_prefix_caching", None) is False
        ):
            return cls(parallel)
        return None

    @contextmanager
    def model_load_context(self, config):
        if not self.parallel.replicated_experts:
            yield
            return
        from vllm_gr.v1.worker.npu.v2.qwen3_5.loader import local_load_config

        original = config.load_config
        config.load_config = local_load_config(original)
        try:
            yield
        finally:
            config.load_config = original

    def create_state(self, config: Any) -> BeamStageState:
        from vllm_gr.v1.worker.npu.v2.parallel.collectives import TensorParallelContext
        from vllm_gr.v1.worker.npu.v2.qwen3_5.layout import MOE_35B
        from vllm_gr.v1.worker.npu.v2.qwen3_5.state import HybridState

        tp = TensorParallelContext(self.parallel) if self.parallel.tp_size > 1 else None
        return HybridState(config, MOE_35B, tp=tp)
