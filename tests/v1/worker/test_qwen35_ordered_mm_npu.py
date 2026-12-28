# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Runtime M must mask every load and store, including a partial final tile."""

import pytest
import torch

pytestmark = [pytest.mark.npu_test, pytest.mark.l2]


def test_dynamic_suffix_kernel_preserves_partial_tile_results() -> None:
    pytest.importorskip("torch_npu")
    if not torch.npu.is_available():
        pytest.skip("Ascend NPU is unavailable")
    from vllm_gr.platforms.npu.ops.qwen35_suffix import ordered_mm

    rng = torch.Generator().manual_seed(919)
    # Exact small integer products isolate row masks and output addressing
    # from differences in native reduction order.
    x = torch.randint(-3, 4, (192, 1024), dtype=torch.int32, generator=rng)
    w = torch.randint(-3, 4, (256, 1024), dtype=torch.int32, generator=rng)
    ref = (x.float() @ w.float().T).bfloat16()
    orders = torch.tensor([[0, 1, 2, 3], [3, 2, 1, 0]], dtype=torch.int32, device="npu")
    a, b = x.bfloat16().to("npu"), w.bfloat16().to("npu")
    for m in (58, 64, 96, 128, 176, 192, 1, 31, 33, 58):
        y = ordered_mm(a[:m], b, orders, 128)
        assert y.shape == (m, 256)
        assert torch.equal(y.cpu(), ref[:m])
