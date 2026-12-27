# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Select eligible offline Beam batches for terminal Prefill trimming."""

import torch

from vllm_ascend_native.ops.final_query import supports_rows, supports_terminal_device


def supports_terminal_prefill(config, gr, manager):
    """Limit the change to validated, in-process offline Beam graphs on Ascend 910B4."""
    from vllm import envs

    from vllm_gr.engine.startup import building_offline_llm

    if (
        not building_offline_llm()
        or envs.VLLM_ENABLE_V1_MULTIPROCESSING
        or manager.bsnd_specs
        or not any(map(supports_rows, manager.buckets))
        or manager.options.get("enable_super_kernel")
        or manager.options.get("enable_static_kernel")
        or not gr.beam_graph_active
        or gr.user_kv.enabled
        or gr.deployment.prefix_policy != "off"
    ):
        return False
    parallel = config.parallel_config
    model = config.model_config
    hf = model.hf_config
    return (
        parallel.distributed_executor_backend == "uni"
        and parallel.world_size == parallel.data_parallel_size == 1
        and config.lora_config is None
        and config.speculative_config is None
        and getattr(config, "kv_transfer_config", None) is None
        and config.cache_config.enable_prefix_caching is False
        and config.cache_config.block_size == 128
        and config.cache_config.cache_dtype in ("auto", "bfloat16")
        and config.scheduler_config.enable_chunked_prefill is False
        and model.quantization is None
        and model.dtype == torch.bfloat16
        and getattr(hf, "model_type", None) == "qwen3"
        and getattr(hf, "hidden_size", None) == 2048
        and getattr(hf, "intermediate_size", None) == 6144
        and getattr(hf, "num_attention_heads", None) == 16
        and getattr(hf, "num_key_value_heads", None) == 8
        and getattr(hf, "head_dim", None) == 128
        and supports_terminal_device(manager.device)
    )
