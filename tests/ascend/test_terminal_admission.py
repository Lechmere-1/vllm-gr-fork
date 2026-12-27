# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Offline TND admission and fallback before model mutation."""

from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest
import torch

pytestmark = [pytest.mark.l1, pytest.mark.cpu_test]


def test_terminal_prefill_admission(monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("vllm")
    from vllm import envs

    from vllm_gr.engine.startup import offline_llm_construction
    from vllm_gr.platforms.npu.gr.beam.terminal import supports_terminal_prefill

    monkeypatch.setattr(envs, "VLLM_ENABLE_V1_MULTIPROCESSING", False)
    soc = Mock(return_value=224)
    name = Mock(return_value="Ascend910B4")
    monkeypatch.setattr(torch, "npu", NS(get_soc_version=soc, get_device_name=name), raising=False)
    manager = NS(
        device=NS(type="npu", index=2), bsnd_specs=(), buckets=(1024, 4096, 8192, 10240), options={}
    )
    gr = NS(beam_graph_active=True, user_kv=NS(enabled=False), deployment=NS(prefix_policy="off"))
    hf = NS(
        model_type="qwen3",
        hidden_size=2048,
        intermediate_size=6144,
        num_attention_heads=16,
        num_key_value_heads=8,
        head_dim=128,
    )
    model = NS(hf_config=hf, dtype=torch.bfloat16, quantization=None)
    config = NS(
        model_config=model,
        cache_config=NS(enable_prefix_caching=False, block_size=128, cache_dtype="auto"),
        scheduler_config=NS(enable_chunked_prefill=False),
        parallel_config=NS(world_size=1, data_parallel_size=1, distributed_executor_backend="uni"),
        lora_config=None,
        speculative_config=None,
        kv_transfer_config=None,
    )
    assert not supports_terminal_prefill(config, gr, manager)
    with offline_llm_construction():
        assert supports_terminal_prefill(config, gr, manager)
        name.assert_called_once_with(2)
        for obj, attr, other in (
            (manager.device, "type", "cuda"),
            (manager.device, "index", None),
            (manager, "bsnd_specs", ((4096, 4),)),
            (manager, "buckets", (128, 1024, 2048, 4096, 8192)),
            (manager, "options", {"enable_static_kernel": True}),
            (manager, "options", {"enable_super_kernel": True}),
            (gr, "beam_graph_active", False),
            (gr.user_kv, "enabled", True),
            (gr.deployment, "prefix_policy", "native"),
            (envs, "VLLM_ENABLE_V1_MULTIPROCESSING", True),
            (config.parallel_config, "distributed_executor_backend", "mp"),
            (config.parallel_config, "data_parallel_size", 2),
            (config.parallel_config, "world_size", 2),
            (config.cache_config, "enable_prefix_caching", True),
            (config.scheduler_config, "enable_chunked_prefill", True),
            (config, "kv_transfer_config", object()),
            (config, "speculative_config", object()),
            (config, "lora_config", object()),
            (model, "dtype", torch.float16),
            (model, "quantization", "awq"),
            (hf, "model_type", "qwen2"),
            (hf, "num_key_value_heads", 4),
        ):
            with monkeypatch.context() as mp:
                mp.setattr(obj, attr, other)
                assert not supports_terminal_prefill(config, gr, manager), attr
        for version, model_name in (
            (220, "Ascend910B1"),
            (221, "Ascend910B2"),
            (224, "Ascend910B2"),
            (224, "Ascend910B4-unknown"),
            (260, "Ascend910B4"),
        ):
            soc.return_value = version
            name.return_value = model_name
            assert not supports_terminal_prefill(config, gr, manager)
        soc.return_value = 224
        name.return_value = "Ascend910B4"
        name.side_effect = RuntimeError("device name unavailable")
        assert not supports_terminal_prefill(config, gr, manager)
        name.side_effect = None
    assert not supports_terminal_prefill(config, gr, manager)
