# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Last-layer query compaction for paged TND Prefill graphs on Ascend."""

from __future__ import annotations

import sys
from contextlib import nullcontext
from itertools import accumulate
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import pytest
import torch

from tests.helpers.npu import require_npu

_CAPACITY = 10240
_PAGE = 128
_PAGES = 104
_MAX_BATCH = 8
_MAX_KV = 11264
_LAST = "model.layers.27.self_attn.attn"
# B1 lengths all pad to identical full FIA arguments. Exercise the boundary
# where removing query tiles also shortens the compact task's KV extent.
_LAYOUTS = (
    ((10240,), (0,)),
    ((10239,), (0,)),
    ((9217,), (0,)),
    ((9216,), (0,)),
    ((1280,) * 8, (0,) * 8),
    ((4096,), (0,)),
    ((3967,), (0,)),
    ((3711,), (0,)),
    ((3073,), (0,)),
    ((3072,), (0,)),
    ((3001,), (0,)),
    ((2816,), (0,)),
    ((1024, 1024, 1024, 1017), (0,) * 4),
    ((1024, 1024, 1024, 908), (0,) * 4),
    ((127, 641, 1024, 2137), (128, 256, 0, 128)),
    ((1, 128, 129, 255, 257, 510, 511, 2048), (256, 128, 0, 128, 0, 256, 128, 0)),
    ((512,) * 8, (0,) * 8),
    ((4096,), (0,)),
    ((4096,), (0,)),
)


@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.cpu_test  # type: ignore[misc]
def test_tail_plan_preserves_logit_rows_and_right_down_mask() -> None:
    from vllm_ascend_native.ops.final_query import KEEP, tail_plan

    for counts, prefix in (*_LAYOUTS, ((15, 1), (128, 256)), ((10240,) * 8, (128,) * 8)):
        lengths = [n + p for n, p in zip(counts, prefix, strict=True)]
        spans, ends, kv = tail_plan(counts, lengths, max(_CAPACITY, sum(counts)))
        rows = [row for first, stop in spans for row in range(first, stop)]
        live = sum(counts)
        assert len(rows) == ends[-1] == KEEP
        assert rows == sorted(set(rows))
        assert 0 <= rows[0] <= rows[-1] < max(live, _CAPACITY)
        assert kv[:-1] == lengths[:-1]
        original_start = compact_start = 0
        for n, p, end, k in zip(counts, prefix, ends, kv, strict=True):
            assert compact_start < end
            group = rows[compact_start:end]
            assert group == list(range(group[0], group[-1] + 1))
            assert original_start <= group[0] <= original_start + n - 1
            assert original_start + n - 1 in group
            assert group[-1] == original_start + k - p - 1
            for j, row in enumerate(group):
                # The compressed causal mask uses the bottom-right diagonal.
                assert k - len(group) + j == p + row - original_start
                assert (row - original_start) % _PAGE == j % _PAGE
                assert row % _PAGE == (compact_start + j) % _PAGE
            original_start += n
            compact_start = end

    for q, k, size in (
        ([], [], KEEP),
        ([0], [1], KEEP),
        ([2], [1], KEEP),
        ([1], [], KEEP),
        ([1] * 9, [1] * 9, KEEP),
        ([1], [1], KEEP + 1),
    ):
        with pytest.raises(ValueError, match="Invalid aligned"):
            tail_plan(q, k, size)


@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.cpu_test  # type: ignore[misc]
def test_only_terminal_task_updates_on_compaction(monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("vllm")
    from vllm_ascend_native.graph.prefill import PrefillGraph
    from vllm_ascend_native.ops.final_query import KEEP, FinalQuery

    serving = Mock()
    npu = SimpleNamespace(
        current_stream=lambda: serving,
        stream=lambda _: nullcontext(),
        graph_task_update_begin=Mock(),
        graph_task_update_end=Mock(),
    )
    monkeypatch.setattr(torch, "npu", npu, raising=False)
    op = Mock()
    backend = SimpleNamespace(npu_fused_infer_attention_score_v2=SimpleNamespace(out=op))
    monkeypatch.setitem(sys.modules, "torch_npu", backend)
    table = torch.zeros((1, 36), dtype=torch.int32)
    data = torch.empty(0)
    entry = PrefillGraph("TND", 4096, 8, data, data, data, data, table, _MAX_KV)
    tail = FinalQuery(_LAST, [512] * 8, data.device)
    entry.final_query = tail
    early = object()
    tail.handle = object()
    entry.tasks = [(early, {}), (tail.handle, {})]
    stream = Mock()
    ptr = tail.rows.data_ptr()
    for n, expected in (
        (4096, 2),
        (3967, 0),
        (3711, 0),
        (3073, 0),
        (3072, 1),
        (3001, 0),
        (2816, 1),
        (4096, 1),
    ):
        op.reset_mock()
        tail.stage((n,), (n,))
        entry.update(stream, [4096], [4096], table)
        assert op.call_count == expected
        if expected:
            selected = op.call_args.kwargs
            assert selected["actual_seq_qlen"] == [KEEP]
            assert selected["actual_seq_kvlen"] == [min(4096, (n - 1) // 128 * 128 + KEEP)]
            assert selected["block_table"] is table
        if expected == 2:
            full = op.call_args_list[0].kwargs
            assert full["actual_seq_qlen"] == full["actual_seq_kvlen"] == [4096]
        assert tail.rows.data_ptr() == ptr and n - 1 in tail.rows.tolist()
        table.add_(1)
        tail.stage((n,), (n,))
        entry.update(stream, [4096], [4096], table)
        assert op.call_count == expected
    # A new table binding forces both updates even with unchanged lengths.
    op.reset_mock()
    entry.update(stream, [4096], [4096], table.clone())
    assert op.call_count == 2
    op.side_effect = ValueError("injected")
    tail.stage((2931,), (2931,))
    with pytest.raises(ValueError, match="injected"):
        entry.update(stream, [4096], [4096], table)
    op.side_effect = None
    op.reset_mock()
    entry.update(stream, [4096], [4096], table)
    assert op.call_count == 2


def _capture(
    query: torch.Tensor,
    source: torch.Tensor,
    banks: torch.Tensor,
    outputs: torch.Tensor,
    compact: bool,
) -> Any:
    from vllm_ascend_native.attention.backend import AscendAttentionImpl
    from vllm_ascend_native.attention.metadata import create_causal_mask
    from vllm_ascend_native.graph.manager import AscendGraphManager

    device = query.device
    mask = create_causal_mask(device)
    impl = AscendAttentionImpl(16, 128, 128**-0.5, 8)

    def forward(
        ids: torch.Tensor, positions: torch.Tensor, metadata: Any, *, use_compiled: bool
    ) -> torch.Tensor:
        for i, name in enumerate(("model.layers.26.self_attn.attn", _LAST)):
            impl.forward(
                SimpleNamespace(layer_name=name),
                query,
                source[i, 0],
                source[i, 1],
                banks[i],
                metadata,
                outputs[i],
            )
        return outputs[-1]

    # Use the native capture, scatter, weak tensor aliases, task update and
    # replay code. Only the model is replaced by two independent FIA layers.
    mgr: Any = object.__new__(AscendGraphManager)
    mgr.runner = SimpleNamespace(
        kv_cache=SimpleNamespace(num_blocks=_PAGES, block_size=_PAGE),
        vllm_config=SimpleNamespace(compilation_config=SimpleNamespace()),
        _mask=lambda: mask,
        _forward_hidden=forward,
        synchronize=torch.npu.synchronize,
    )
    mgr.device = device
    mgr.capture_stream = torch.npu.Stream(device=device)
    mgr.update_stream = torch.npu.Stream(device=device)
    mgr.options = {}
    mgr.pool = None
    mgr._task_update_error = None
    mgr.buckets = (_CAPACITY,)
    mgr.use_zero_page = False  # Cached replay uses writable scratch pages.
    mgr.bsnd_specs = ()
    mgr.max_batch = _MAX_BATCH
    mgr.cols = _MAX_KV // _PAGE
    mgr.max_kvlen = _MAX_KV
    mgr.prefill = {}
    mgr.misses = 0
    mgr.replays = {"TND": 0}
    mgr.terminal_layer = _LAST if compact else None
    mgr._capture_prefill("TND", _CAPACITY, _MAX_BATCH)
    entry = mgr.prefill[("TND", _CAPACITY, 0)]
    assert len(entry.tasks) == 2
    if compact:
        assert entry.final_query.handle is entry.tasks[-1][0]
        assert entry.final_query.handle is not entry.tasks[0][0]
    else:
        assert entry.final_query is None
    return mgr


@pytest.mark.l2  # type: ignore[misc]
@pytest.mark.npu_test  # type: ignore[misc]
def test_tail_queries_match_full_tnd_across_live_replays() -> None:
    require_npu()
    from vllm_ascend_native.attention.metadata import AscendAttentionMetadata
    from vllm_ascend_native.ops.final_query import supports_terminal_device

    if torch.npu.get_device_name(0) != "Ascend910B4":
        pytest.skip("Terminal query compaction is enabled only on Ascend 910B4")

    device = torch.device("npu:0")
    assert supports_terminal_device(device)
    dtype = torch.bfloat16
    query = torch.zeros((_CAPACITY, 16, 128), device=device, dtype=dtype)
    source = torch.zeros((2, 2, _CAPACITY, 8, 128), device=device, dtype=dtype)
    pages = _PAGES + _CAPACITY // _PAGE + _MAX_BATCH
    history = torch.randn((2, 2, pages, _PAGE, 8, 128), device=device, dtype=dtype)
    banks = [history.clone(), history.clone()]
    outputs = [torch.empty((2, *query.shape), device=device, dtype=dtype) for _ in banks]
    ref = _capture(query, source, banks[0], outputs[0], compact=False)
    opt = _capture(query, source, banks[1], outputs[1], compact=True)
    entry = opt.prefill[("TND", _CAPACITY, 0)]
    rng = torch.Generator().manual_seed(234)
    for counts, prefix in _LAYOUTS:
        starts = tuple(accumulate(counts, initial=0))
        total = starts[-1]
        lengths = tuple(n + p for n, p in zip(counts, prefix, strict=True))
        width = (max(lengths) + _PAGE - 1) // _PAGE
        table = torch.zeros((len(counts), width), dtype=torch.int32)
        ids = torch.randperm(_PAGES, generator=rng)
        cursor = 0
        slots: list[torch.Tensor] = []
        for i, (p, k) in enumerate(zip(prefix, lengths, strict=True)):
            required = (k + _PAGE - 1) // _PAGE
            table[i, :required] = ids[cursor : cursor + required]
            cursor += required
            pos = torch.arange(p, k)
            slots.append(table[i, pos // _PAGE] * _PAGE + pos % _PAGE)
        mapping = torch.cat(slots).int()
        md = AscendAttentionMetadata(starts, lengths, table.to(device), mapping.to(device))
        x = torch.arange(total, device=device)
        query.normal_()
        source.normal_()
        for mgr, bank in zip((ref, opt), banks, strict=True):
            bank.copy_(history)
            assert mgr.replay(x, x, md) is not None
        torch.npu.synchronize()
        # Verify the full paged KV including the unused pages and scratch
        # storage, the earlier layer and every retained live row bit for bit.
        assert torch.equal(banks[0].cpu().view(torch.int16), banks[1].cpu().view(torch.int16))
        left, right = (y.cpu().view(torch.int16) for y in outputs)
        assert torch.equal(left[0], right[0])
        rows = entry.final_query.rows.cpu()
        live = rows[rows < total]
        assert set(end - 1 for end in starts[1:]) <= set(live.tolist())
        assert torch.equal(left[1, live], right[1, live])
        right[1].index_fill_(0, rows, 0)
        assert torch.count_nonzero(right[1]) == 0
    assert ref.misses == opt.misses == 0
    assert ref.replays["TND"] == opt.replays["TND"] == len(_LAYOUTS)
    for mgr in (ref, opt):
        mgr.prefill[("TND", _CAPACITY, 0)].graph.reset()
