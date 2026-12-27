# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Check BF16 large-projection dispatch, graph data and parameter refresh."""

import sys
from types import SimpleNamespace
from typing import Any, cast

import pytest
import torch
import torch.nn.functional as F


@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.cpu_test  # type: ignore[misc]
def test_verified_projection_shapes() -> None:
    from vllm_ascend_native.ops.long_gemm import _eligible

    def fake(m: int, k: int = 2048, dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
        return torch.empty((m, k), device="meta", dtype=dtype)

    for n, k in ((2048, 2048), (4096, 2048), (2048, 6144), (12288, 2048)):
        w = fake(n, k)
        for m in (128, 512, 1024, 2048, 4095, 4097, 5120, 8193, 83968):
            assert not _eligible(fake(m, k), w)
        # Enumerate the old aligned range, including the divergent QKV and
        # output shapes at 12,288 through 22,528 rows.
        admitted = {m for m in range(4096, 81921, 2048) if _eligible(fake(m, k), w)}
        assert admitted == {4096, 6144, 8192, 10240, 40960, 81920}
        assert not _eligible(fake(4096, k, torch.float16), w)
        assert not _eligible(fake(4096, k + 1), w)
        assert not _eligible(fake(k, 4096).t(), w)
        assert not _eligible(fake(4096, k), fake(n + 1, k))
        assert not _eligible(fake(4096, k), fake(k, n).t())


@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.cpu_test  # type: ignore[misc]
def test_projection_checks_the_actual_device(monkeypatch: pytest.MonkeyPatch) -> None:
    from vllm_ascend_native.ops.long_gemm import _supports_gmm

    dev = cast(torch.device, SimpleNamespace(type="npu", index=3))
    extension = SimpleNamespace(npu_grouped_matmul=lambda: None)
    npu = SimpleNamespace(get_soc_version=lambda: 224)
    monkeypatch.setitem(sys.modules, "torch_npu", extension)
    monkeypatch.setattr(torch, "npu", npu, raising=False)
    assert not _supports_gmm(torch.device("cpu"))
    assert not _supports_gmm(dev)
    npu.get_device_name = lambda i: "Ascend910B4" if i == 3 else "Ascend910B2"
    assert _supports_gmm(dev)
    for name in ("Ascend910B1", "Ascend910B2", "Ascend910B4x", "unknown"):
        npu.get_device_name = lambda i, sku=name: sku
        assert not _supports_gmm(dev)
    npu.get_device_name = lambda i: "Ascend910B4"
    for soc in (220, 221, 222, 223, 225, 260):
        npu.get_soc_version = lambda version=soc: version
        assert not _supports_gmm(dev)
    npu.get_soc_version = lambda: 224
    extension.npu_grouped_matmul = None
    assert not _supports_gmm(dev)
    del extension.npu_grouped_matmul
    assert not _supports_gmm(dev)


@pytest.mark.l2  # type: ignore[misc]
@pytest.mark.npu_test  # type: ignore[misc]
@torch.inference_mode()  # type: ignore[misc]
def test_unverified_device_uses_linear(monkeypatch: pytest.MonkeyPatch) -> None:
    from tests.helpers.npu import require_npu

    require_npu()
    import torch_npu

    from vllm_ascend_native.ops import long_gemm  # noqa: F401
    from vllm_ascend_native.ops import (
        use_offline_prefill,
    )

    def unexpected(*args: Any, **kwargs: Any) -> None:
        pytest.fail("Unverified device dispatched grouped matmul")

    if callable(getattr(torch_npu, "npu_grouped_matmul", None)):
        monkeypatch.setattr(torch_npu, "npu_grouped_matmul", unexpected)
    # The 4,096-row gate/up projection changed Beam candidates on 910B2.
    x = torch.randn((4096, 2048), dtype=torch.bfloat16, device="npu")
    w = torch.randn((12288, 2048), dtype=torch.bfloat16, device="npu")
    expected = F.linear(x, w)
    token = use_offline_prefill.set(True)
    try:
        for sku, code in (("Ascend910B1", 220), ("Ascend910B2", 221), ("unknown", 224)):
            monkeypatch.setattr(torch.npu, "get_device_name", lambda i, name=sku: name)
            monkeypatch.setattr(torch.npu, "get_soc_version", lambda version=code: version)
            out = torch.ops.vllm.gr_ascend_long_projection(x, w)
            assert torch.equal(out.view(torch.int16), expected.view(torch.int16))
    finally:
        use_offline_prefill.reset(token)


@pytest.mark.l2  # type: ignore[misc]
@pytest.mark.npu_test  # type: ignore[misc]
@pytest.mark.parametrize("n,k", [(2048, 2048), (4096, 2048), (2048, 6144), (12288, 2048)])  # type: ignore[misc]
@torch.inference_mode()  # type: ignore[misc]
def test_long_replay_and_weight_refresh(n: int, k: int, monkeypatch: pytest.MonkeyPatch) -> None:
    from tests.helpers.npu import require_npu

    require_npu()

    from vllm_ascend_native.ops import long_gemm  # noqa: F401
    from vllm_ascend_native.ops import (
        use_offline_prefill,
    )
    from vllm_ascend_native.runtime import soc

    if not soc.is_a2_soc(torch.npu.get_soc_version()):
        pytest.skip("A2 BF16 probe")

    import torch_npu

    calls: list[int] = []
    grouped = getattr(torch_npu, "npu_grouped_matmul", None)

    def trace(*args: Any, **kwargs: Any) -> Any:
        calls.append(kwargs["x"][0].shape[0])
        assert grouped is not None
        return grouped(*args, **kwargs)

    if callable(grouped):
        monkeypatch.setattr(torch_npu, "npu_grouped_matmul", trace)

    def gemm(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        token = use_offline_prefill.set(True)
        try:
            return torch.ops.vllm.gr_ascend_long_projection(x, w)
        finally:
            use_offline_prefill.reset(token)

    weight = torch.empty((n, k), dtype=torch.bfloat16, device="npu")
    # Check both larger B4/B8 x 10K buckets against the full-size BF16
    # reference. Slicing the reference into small GEMMs could alter reduction order.
    verified = (
        callable(grouped)
        and torch.npu.get_soc_version() == 224
        and torch.npu.get_device_name(weight.device.index) == "Ascend910B4"
    )
    rows = (
        128,
        512,
        1024,
        4096,
        6144,
        8192,
        10240,
        12288,
        14336,
        16384,
        18432,
        20480,
        22528,
        40960,
        81920,
    )
    data = torch.empty((max(rows), k), dtype=torch.bfloat16, device="npu")
    stream = torch.npu.Stream()
    stream.wait_stream(torch.npu.current_stream())
    with torch.npu.stream(stream):
        for m in rows:
            x = data[:m]
            graph = torch.npu.NPUGraph()
            x.normal_()
            weight.normal_(std=0.012)
            for _ in range(3):
                gemm(x, weight)
            stream.synchronize()
            calls.clear()
            with torch.npu.graph(graph, stream=stream):
                out = gemm(x, weight)
            allowed = verified and m in (4096, 6144, 8192, 10240, 40960, 81920)
            assert calls == ([m] if allowed else [])
            for scale in (0.07, 1.31, 0.9):
                x.normal_(std=scale)
                weight.normal_(std=0.014)
                graph.replay()
                expected = F.linear(x, weight)
                assert torch.equal(out.view(torch.int16), expected.view(torch.int16)), m
                del expected
            stream.synchronize()
            del graph, out
