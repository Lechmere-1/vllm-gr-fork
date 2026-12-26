# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Ascend TND paged scatter dispatch and exact device cache writes."""

from __future__ import annotations

import sys
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import pytest
import torch

from tests.helpers.npu import require_npu


@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.cpu_test  # type: ignore[misc]
def test_cpu_tnd_falls_back_to_native_scatter(monkeypatch: pytest.MonkeyPatch) -> None:
    from vllm_gr.platforms.npu.attention import AscendAttentionImpl, AscendAttentionMetadata

    native = Mock()
    # Keep the real extension visible to vLLM during lazy platform imports.
    graph: Any = SimpleNamespace(layout="TND", fia=Mock())
    query = torch.empty((128, 16, 128), dtype=torch.bfloat16)
    key, value = torch.empty((2, 128, 8, 128), dtype=query.dtype).unbind()
    cache = torch.empty((2, 3, 128, 8, 128), dtype=query.dtype)
    slots = torch.arange(128, 256, dtype=torch.int32)
    table = torch.tensor([[1]], dtype=torch.int32)
    metadata = AscendAttentionMetadata((0, 128), (128,), table, slots, graph_prefill=graph)
    output = torch.empty_like(query)
    impl = AscendAttentionImpl(16, 128, 128**-0.5, 8)
    if "torch_npu" in sys.modules:
        monkeypatch.setattr(sys.modules["torch_npu"], "npu_scatter_pa_kv_cache", native)
    else:
        monkeypatch.setitem(
            sys.modules, "torch_npu", SimpleNamespace(npu_scatter_pa_kv_cache=native)
        )
    assert impl.forward(None, query, key, value, cache, metadata, output) is output
    native.assert_called_once()
    kwargs = native.call_args.kwargs
    assert kwargs["cache_mode"] == "Norm" and kwargs["slot_mapping"] is slots
    assert kwargs["key"] is key and kwargs["value"] is value
    assert kwargs["key_cache"].data_ptr() == cache[0].data_ptr()
    assert kwargs["value_cache"].data_ptr() == cache[1].data_ptr()
    graph.fia.assert_called_once()
    args, out = graph.fia.call_args.args
    assert args["block_table"] is table and args["input_layout"] == "TND" and out is output


@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.cpu_test  # type: ignore[misc]
def test_unsupported_layouts_decline_before_device_access() -> None:
    from vllm_gr.platforms.npu.ops.paged_scatter import scatter_runs

    # Meta tensors cover the source-index bound without allocating GiB on the host.
    def inputs(
        n: int = 128, page: int = 128, dtype: torch.dtype = torch.bfloat16
    ) -> list[torch.Tensor]:
        key = torch.empty((n, 8, 128), device="meta", dtype=dtype)
        bank = torch.empty((4, page, 8, 128), device="meta", dtype=dtype)
        slots = torch.empty(n, device="meta", dtype=torch.int32)
        return [key, torch.empty_like(key), bank, torch.empty_like(bank), slots]

    for args in (
        inputs(120),
        inputs(129),
        inputs(2**20),
        inputs(page=64),
        inputs(page=256),
        inputs(dtype=torch.float16),
    ):
        assert not scatter_runs(*args)
    for index in range(5):
        args = inputs()
        shape = args[index].shape
        args[index] = args[index].new_empty((*shape, 2))[..., 0]
        assert not args[index].is_contiguous()
        assert not scatter_runs(*args)
    args = inputs()
    args[-1] = args[-1].long()
    assert not scatter_runs(*args)


@pytest.mark.l2  # type: ignore[misc]
@pytest.mark.npu_test  # type: ignore[misc]
def test_tnd_scatter_replays_live_mappings_bitwise() -> None:
    require_npu()
    import torch_npu

    from vllm_gr.platforms.npu.ops.paged_scatter import scatter_runs
    from vllm_gr.platforms.npu.soc import is_a2_soc

    if not is_a2_soc(torch.npu.get_soc_version()):
        pytest.skip("The vector scatter kernel is specific to Ascend A2")

    n = 512
    device = torch.device("npu:0")
    slots = torch.arange(n, dtype=torch.int32, device=device)
    source = torch.zeros((2, n, 8, 128), dtype=torch.bfloat16, device=device)
    key, value = source.unbind()
    # Include guard pages before and after the physical cache on both planes.
    bank = torch.empty((2, 12, 128, 8, 128), dtype=key.dtype, device=device)
    k_cache, v_cache = bank[:, 1:-1].unbind()
    stream = torch.npu.Stream(device=device)
    graph = torch.npu.NPUGraph()
    stream.wait_stream(torch.npu.current_stream(device))
    with torch.npu.stream(stream):
        assert scatter_runs(key, value, k_cache, v_cache, slots)
        stream.synchronize()
        with torch.npu.graph(graph, stream=stream):
            assert scatter_runs(key, value, k_cache, v_cache, slots)
    torch.npu.current_stream(device).wait_stream(stream)

    def page(index: int, start: int = 0, end: int = 128) -> torch.Tensor:
        return torch.arange(start, end, dtype=torch.int32) + 128 * index

    permuted = torch.cat([page(i) for i in (5, 1, 7, 3)])
    # A 259-row suffix starting at offset 125, a 201-row suffix starting at
    # offset 23 and 52 graph scratch rows. Some tiles span unrelated pages.
    mixed = torch.cat((page(7, 125), page(1), page(8), page(2, 23), page(4, 0, 96), page(5, 0, 52)))
    swapped = permuted.clone()
    swapped[1], swapped[2] = permuted[2], permuted[1]
    # [-1, 0, ..., 6] looks contiguous. Never address the leading guard page.
    negative = torch.arange(-1, n - 1, dtype=torch.int32)
    negative[15] = -1
    rng = torch.Generator().manual_seed(341)
    for mapping in (permuted, mixed, swapped, negative, permuted):
        host = torch.randn(source.shape, generator=rng).bfloat16()
        valid = mapping >= 0
        expected = torch.full(bank.shape, -37.5, dtype=torch.bfloat16)
        for plane in range(2):
            dst = expected[plane, 1:-1].flatten(0, 1).view(torch.int16)
            dst.index_copy_(0, mapping[valid].long(), host[plane].view(torch.int16)[valid])
        source.copy_(host)
        slots.copy_(mapping)
        bank.fill_(-37.5)
        graph.replay()
        assert torch.equal(bank.cpu().view(torch.int16), expected.view(torch.int16))
        if valid.all():
            # Confirm parity with the original Norm ABI on valid, unique slots.
            bank.fill_(-37.5)
            torch_npu.npu_scatter_pa_kv_cache(
                key=key,
                value=value,
                key_cache=k_cache,
                value_cache=v_cache,
                slot_mapping=slots,
                cache_mode="Norm",
            )
            assert torch.equal(bank.cpu().view(torch.int16), expected.view(torch.int16))
