# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Check BF16 large-projection dispatch, graph data and parameter refresh."""

import pytest
import torch
import torch.nn.functional as F


@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.cpu_test  # type: ignore[misc]
def test_supported_projection_layouts_and_threshold() -> None:
    from vllm_gr.platforms.npu.ops.long_gemm import _eligible

    def fake(m: int, k: int = 2048, dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
        return torch.empty((m, k), device="meta", dtype=dtype)

    for n, k in ((2048, 2048), (4096, 2048), (2048, 6144), (12288, 2048)):
        w = fake(n, k)
        for m in (128, 512, 1024, 2048, 4095, 4097, 5120, 8193, 83968):
            assert not _eligible(fake(m, k), w)
        for m in (4096, 6144, 8192, 10240, 40960, 81920):
            assert _eligible(fake(m, k), w)
        assert not _eligible(fake(4096, k, torch.float16), w)
        assert not _eligible(fake(4096, k + 1), w)
        assert not _eligible(fake(k, 4096).t(), w)
        assert not _eligible(fake(4096, k), fake(n + 1, k))
        assert not _eligible(fake(4096, k), fake(k, n).t())


@pytest.mark.l2  # type: ignore[misc]
@pytest.mark.npu_test  # type: ignore[misc]
@pytest.mark.parametrize("n,k", [(2048, 2048), (4096, 2048), (2048, 6144), (12288, 2048)])  # type: ignore[misc]
@torch.inference_mode()  # type: ignore[misc]
def test_long_replay_and_weight_refresh(n: int, k: int) -> None:
    from tests.helpers.npu import require_npu

    require_npu()

    from vllm_gr.platforms.npu import soc
    from vllm_gr.platforms.npu.offline_prefill import use_offline_prefill
    from vllm_gr.platforms.npu.ops import long_gemm  # noqa: F401

    if not soc.is_a2_soc(torch.npu.get_soc_version()):
        pytest.skip("A2 BF16 probe")

    def gemm(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        token = use_offline_prefill.set(True)
        try:
            return torch.ops.vllm.gr_ascend_long_projection(x, w)
        finally:
            use_offline_prefill.reset(token)

    weight = torch.empty((n, k), dtype=torch.bfloat16, device="npu")
    data = torch.empty((10240, k), dtype=torch.bfloat16, device="npu")
    stream = torch.npu.Stream()
    stream.wait_stream(torch.npu.current_stream())
    with torch.npu.stream(stream):
        for m in (128, 512, 1024, 4096, 6144, 8192, 10240):
            x = data[:m]
            graph = torch.npu.NPUGraph()
            x.normal_()
            weight.normal_(std=0.012)
            for _ in range(3):
                gemm(x, weight)
            stream.synchronize()
            with torch.npu.graph(graph, stream=stream):
                out = gemm(x, weight)
            for scale in (0.07, 1.31, 0.9):
                x.normal_(std=scale)
                weight.normal_(std=0.014)
                graph.replay()
                expected = F.linear(x, weight)
                assert torch.equal(out.view(torch.int16), expected.view(torch.int16)), m
                del expected
            stream.synchronize()
            del graph, out
