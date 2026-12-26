# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Admission for offline A2 Prefill kernels. Only the capture thread opts in."""

from __future__ import annotations

from contextvars import ContextVar
from typing import TYPE_CHECKING

import torch

from vllm_gr.engine.startup import building_offline_llm

from .soc import is_a2_soc

if TYPE_CHECKING:
    from vllm.config import VllmConfig

use_offline_prefill = ContextVar("gr_ascend_offline_prefill", default=False)


def supports_offline_prefill(config: VllmConfig) -> bool:
    if not building_offline_llm():
        return False

    from vllm import envs

    from vllm_gr.config import GRConfig

    if envs.VLLM_ENABLE_V1_MULTIPROCESSING:
        return False
    parallel = config.parallel_config
    model = config.model_config
    hf = model.hf_config
    gr = GRConfig.from_vllm_config(config)
    if (
        parallel.distributed_executor_backend != "uni"
        or parallel.tensor_parallel_size != 1
        or parallel.pipeline_parallel_size != 1
        or parallel.data_parallel_size != 1
        or config.lora_config is not None
        or config.speculative_config is not None
        or config.cache_config.enable_prefix_caching
        or config.cache_config.block_size != 128
        or config.scheduler_config.enable_chunked_prefill
        or gr.user_kv.enabled
        or not gr.beam_graph_active
        or not gr.deployment.prefill_graph_enabled
        or model.enforce_eager
        or model.quantization is not None
        or model.dtype != torch.bfloat16
        or getattr(hf, "model_type", None) != "qwen3"
        or getattr(hf, "hidden_size", None) != 2048
        or getattr(hf, "intermediate_size", None) != 6144
        or getattr(hf, "num_attention_heads", None) != 16
        or getattr(hf, "num_key_value_heads", None) != 8
        or getattr(hf, "head_dim", None) != 128
    ):
        return False

    import torch_npu

    return is_a2_soc(torch.npu.get_soc_version()) and callable(
        getattr(torch_npu, "npu_grouped_matmul", None)
    )
