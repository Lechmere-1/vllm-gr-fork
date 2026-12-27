# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Check model-side wiring of the A2 BF16 projection."""

from types import SimpleNamespace
from typing import Any

import pytest
import torch
import torch.nn.functional as F

from tests.helpers.npu import require_npu


@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.cpu_test  # type: ignore[misc]
def test_offline_prefill_admission(monkeypatch: pytest.MonkeyPatch) -> None:
    import os
    import sys

    from vllm import envs

    from vllm_gr.config import GRConfig
    from vllm_gr.engine.startup import offline_llm_construction
    from vllm_gr.platforms.npu.gr.offline_prefill import supports_offline_prefill

    hf = SimpleNamespace(
        model_type="qwen3",
        hidden_size=2048,
        intermediate_size=6144,
        num_attention_heads=16,
        num_key_value_heads=8,
        head_dim=128,
    )
    cfg = SimpleNamespace(
        model_config=SimpleNamespace(
            hf_config=hf, quantization=None, dtype=torch.bfloat16, enforce_eager=False
        ),
        lora_config=None,
        speculative_config=None,
        cache_config=SimpleNamespace(block_size=128, enable_prefix_caching=False),
        scheduler_config=SimpleNamespace(enable_chunked_prefill=False),
        parallel_config=SimpleNamespace(
            distributed_executor_backend="uni",
            tensor_parallel_size=1,
            pipeline_parallel_size=1,
            data_parallel_size=1,
        ),
    )
    gr = SimpleNamespace(
        beam_graph_active=True,
        user_kv=SimpleNamespace(enabled=False),
        deployment=SimpleNamespace(prefill_graph_enabled=True),
    )
    monkeypatch.setattr(GRConfig, "from_vllm_config", lambda c: gr)
    monkeypatch.setattr(envs, "VLLM_ENABLE_V1_MULTIPROCESSING", False)
    monkeypatch.setattr(torch, "npu", SimpleNamespace(get_soc_version=lambda: 220), raising=False)
    extension = SimpleNamespace(npu_grouped_matmul=lambda: None)
    monkeypatch.setitem(sys.modules, "torch_npu", extension)
    # A uni executor alone does not imply offline inference.
    assert not supports_offline_prefill(cfg)
    with offline_llm_construction():
        assert supports_offline_prefill(cfg)
        for obj, name, value in (
            (envs, "VLLM_ENABLE_V1_MULTIPROCESSING", True),
            (os, "getpid", lambda: -1),  # inherited context in a forked worker
            (cfg.parallel_config, "distributed_executor_backend", "mp"),
            (cfg.parallel_config, "distributed_executor_backend", "ray"),
            (cfg.parallel_config, "tensor_parallel_size", 2),
            (cfg.parallel_config, "pipeline_parallel_size", 2),
            (cfg.parallel_config, "data_parallel_size", 2),
            (cfg, "lora_config", object()),
            (cfg, "speculative_config", object()),
            (cfg.cache_config, "block_size", 64),
            (cfg.cache_config, "enable_prefix_caching", True),
            (cfg.scheduler_config, "enable_chunked_prefill", True),
            (gr.user_kv, "enabled", True),
            (gr, "beam_graph_active", False),
            (gr.deployment, "prefill_graph_enabled", False),
            (cfg.model_config, "enforce_eager", True),
            (cfg.model_config, "dtype", torch.float16),
            (cfg.model_config, "quantization", "w8a8"),
            (hf, "model_type", "qwen2"),
            (hf, "hidden_size", 1024),
            (hf, "intermediate_size", 4096),
            (hf, "num_attention_heads", 8),
            (hf, "num_key_value_heads", 4),
            (hf, "head_dim", 64),
            (torch.npu, "get_soc_version", lambda: 260),
        ):
            with monkeypatch.context() as patch:
                patch.setattr(obj, name, value)
                assert not supports_offline_prefill(cfg), name
        # Packed QKV and paged scatter do not require grouped matmul.
        monkeypatch.setattr(extension, "npu_grouped_matmul", None)
        assert supports_offline_prefill(cfg)
        with pytest.raises(RuntimeError, match="synthetic"), offline_llm_construction():
            raise RuntimeError("synthetic construction failure")
        assert supports_offline_prefill(cfg)
    assert not supports_offline_prefill(cfg)


@pytest.mark.l2  # type: ignore[misc]
@pytest.mark.npu_test  # type: ignore[misc]
@pytest.mark.parametrize("operator", ["native", "missing", "none"])  # type: ignore[misc]
@torch.inference_mode()  # type: ignore[misc]
def test_loaded_layer_uses_grouped_only_for_supported_inputs(
    monkeypatch: pytest.MonkeyPatch, operator: str
) -> None:
    require_npu()
    import torch_npu
    from vllm.model_executor.layers.linear import UnquantizedLinearMethod
    from vllm.model_executor.layers.utils import default_unquantized_gemm

    from vllm_ascend_native.ops import use_offline_prefill
    from vllm_ascend_native.ops.long_gemm import configure_projection
    from vllm_ascend_native.runtime import soc

    if not soc.is_a2_soc(torch.npu.get_soc_version()):
        pytest.skip("A2 BF16 projection")
    model = torch.nn.Module()
    model.self_attn = torch.nn.Module()
    layer = torch.nn.Linear(2048, 2048, bias=False, device="npu", dtype=torch.bfloat16)
    model.self_attn.o_proj = layer
    method = UnquantizedLinearMethod()
    layer.quant_method = method
    assert method._gemm_impl is default_unquantized_gemm
    with monkeypatch.context() as patch:
        patch.setattr(layer, "bias", torch.nn.Parameter(torch.zeros(2048, device="npu")))
        configure_projection(model)
        assert method._gemm_impl is default_unquantized_gemm

    custom_backend = object()
    with monkeypatch.context() as patch:
        patch.setattr(method, "_gemm_impl", custom_backend)
        configure_projection(model)
        assert method._gemm_impl is custom_backend

    calls: list[tuple[tuple[int, ...], int]] = []
    if operator == "missing":
        monkeypatch.delattr(torch_npu, "npu_grouped_matmul", raising=False)
    elif operator == "none":
        monkeypatch.setattr(torch_npu, "npu_grouped_matmul", None, raising=False)
    original = getattr(torch_npu, "npu_grouped_matmul", None)

    def trace(*args: Any, **kwargs: Any) -> Any:
        calls.append((tuple(kwargs["x"][0].shape), kwargs["weight"][0].data_ptr()))
        assert original is not None
        return original(*args, **kwargs)

    if callable(original):
        monkeypatch.setattr(torch_npu, "npu_grouped_matmul", trace)
    supported = (
        callable(original)
        and torch.npu.get_soc_version() == 224
        and torch.npu.get_device_name(layer.weight.device.index) == "Ascend910B4"
    )
    assert configure_projection(model) == supported
    chosen = method._gemm_impl
    assert (chosen is not default_unquantized_gemm) == supported
    assert configure_projection(model) == supported
    assert method._gemm_impl is chosen
    x = torch.randn((4096, 2048), device="npu", dtype=torch.bfloat16)
    bias = torch.zeros(2048, device="npu", dtype=x.dtype)
    # Even on an admitted worker the same layer is also used outside TND capture.
    assert torch.equal(method.apply(layer, x), F.linear(x, layer.weight))
    assert not calls
    token = use_offline_prefill.set(True)
    try:
        for y, b in ((x[:1024], None), (x, bias), (x.view(4, 1024, 2048), None)):
            out = method.apply(layer, y, b)
            assert torch.equal(
                out.view(torch.int16), F.linear(y, layer.weight, b).view(torch.int16)
            )
            assert not calls
        out = method.apply(layer, x)
        expected_calls = [((4096, 2048), layer.weight.data_ptr())] if supported else []
        assert calls == expected_calls
        assert torch.equal(out.view(torch.int16), F.linear(x, layer.weight).view(torch.int16))
    finally:
        use_offline_prefill.reset(token)
