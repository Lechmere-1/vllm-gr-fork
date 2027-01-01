# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Compare direct KV stores with the separate Ascend operators on graph replay."""

from __future__ import annotations

import pytest
import torch


@pytest.mark.l2  # type: ignore[misc]
@pytest.mark.npu_test  # type: ignore[misc]
@pytest.mark.parametrize("decode", [False, True], ids=["prefill", "decode"])  # type: ignore[misc]
@pytest.mark.parametrize("padding", [0, 128], ids=["dense", "padded"])  # type: ignore[misc]
def test_paired_kv_replay(decode: bool, padding: int) -> None:
    pytest.importorskip("torch_npu")
    from vllm_ascend_native.runtime.soc import is_a2_soc

    if not torch.npu.is_available() or not is_a2_soc(torch.npu.get_soc_version()):
        pytest.skip("Requires the Ascend A2 QKV fusion backend")

    from vllm_ascend_native.ops.triton.qkv_kernel import fused_qkv_rmsnorm_rope
    from vllm_ascend_native.ops.triton.zero_page import write_live_rows
    from vllm_ascend_native.ops.xllm.loader import require_ops
    from vllm_gr.platforms.npu.ops.paired_kv import project

    device = torch.device("npu", torch.npu.current_device())
    rng = torch.Generator().manual_seed(301)
    rows = 2 * 128 if decode else 2048
    packed = torch.randn((rows, 4096), generator=rng).to(device, torch.bfloat16)
    if padding:
        packed = torch.nn.functional.pad(packed, (0, padding), value=-5)[:, :4096]
        assert packed.stride() == (4096 + padding, 1)
    qw, kw = torch.randn((2, 128), generator=rng).to(device, torch.bfloat16)
    angles = torch.randn((4096, 64), generator=rng)
    table = torch.cat((angles.cos(), angles.sin()), dim=-1).to(device, torch.bfloat16)
    positions = torch.randint(0, 4094, (rows,), generator=rng).to(device)
    pages = rows // 128 + 1
    limit = pages * 128
    shape: tuple[int, ...]
    if decode:
        shape = (2, 2, 128, 8, 2, 128)
        mapping = torch.ones(1, dtype=torch.int32, device=device)
    else:
        shape = (2, pages + 1, 128, 8, 128)
        mapping = torch.full((rows,), -1, dtype=torch.int32, device=device)
    expected = torch.full(shape, -7.0, dtype=torch.bfloat16, device=device)
    if not decode:
        expected[:, -1].zero_()
    actual = expected.clone()

    def forward() -> torch.Tensor:
        phases = table.index_select(0, positions)
        return project(
            packed, qw, kw, phases, 1e-6, actual[0], actual[1], mapping, None if decode else limit
        )

    if decode:
        # Floor division alone would admit 130 rows into a single 128-row bank.
        phases = table.index_select(0, positions[:130])
        with pytest.raises(ValueError, match="full 128-row"):
            project(packed[:130], qw, kw, phases, 1e-6, actual[0, :1], actual[1, :1], mapping, None)

    with pytest.raises(ValueError, match="4096-element"):
        project(
            packed[:, :-1],
            qw,
            kw,
            table[:rows],
            1e-6,
            actual[0],
            actual[1],
            mapping,
            None if decode else limit,
        )
    with pytest.raises(ValueError, match="contiguous BF16"):
        project(
            packed,
            qw,
            kw,
            table[:rows],
            1e-6,
            actual[0].transpose(-1, -2),
            actual[1],
            mapping,
            None if decode else limit,
        )
    torch.npu.synchronize()
    assert torch.equal(actual.cpu(), expected.cpu())

    graph = torch.npu.NPUGraph()
    stream = torch.npu.Stream(device=device)
    stream.wait_stream(torch.npu.current_stream())
    with torch.npu.stream(stream):
        for _ in range(2):
            forward()
        stream.synchronize()
        with torch.npu.graph(graph, stream=stream):
            query = forward()
    torch.npu.current_stream().wait_stream(stream)
    actual.copy_(expected)

    for step in (1, 2):
        positions.add_(1)
        packed.neg_()
        if decode:
            mapping.fill_(step)
        else:
            # Cross a nonadjacent page, mask either half of a pair, and straddle
            # the boundary between the last writable slot and the zero page.
            slots = torch.arange(1, rows + 1, dtype=torch.int32)
            slots[127] = rows + 8
            slots[:8] = torch.tensor([limit - 1, limit, -1, 0, limit + 1, limit - 2, -1, -1])
            mapping.copy_(slots if step == 1 else slots.flip(0))
        graph.replay()

        q, k, v = fused_qkv_rmsnorm_rope(
            packed.contiguous(), qw, kw, table, positions, 2048, 1024, 1e-6
        )
        k, v = k.view(rows, 8, 128), v.view(rows, 8, 128)
        if decode:
            beams = torch.arange(2, dtype=torch.int32, device=device)
            ops = require_ops("cache_unshared_kv")
            ops.cache_unshared_kv(expected[0], expected[1], k, v, beams, mapping)
        else:
            write_live_rows(k, v, expected[0], expected[1], mapping, pages)
        torch.npu.synchronize()
        # Compare all pages and suffix slots, including unused and previously written rows.
        ref_query = q.view(rows, 16, 128).cpu().view(torch.int16)
        assert torch.equal(query.cpu().view(torch.int16), ref_query), step
        assert torch.equal(actual.cpu().view(torch.int16), expected.cpu().view(torch.int16)), step
        if not decode:
            assert not actual[:, -1].cpu().count_nonzero()
