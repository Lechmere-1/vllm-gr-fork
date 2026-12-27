# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Host contracts for the owned ACL Graph staging and dispatch paths."""

from __future__ import annotations

import sys
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, Mock

import pytest
import torch

pytestmark = [pytest.mark.l1, pytest.mark.cpu_test]


@pytest.fixture  # type: ignore[misc]
def graph_module() -> Any:
    pytest.importorskip("vllm")
    from vllm_ascend_native.graph import manager as acl_graph

    return acl_graph


def test_repeat_prefill_rejects_revisited_graph_without_plans(
    graph_module: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    from vllm_ascend_native.graph import repeat_prefill

    manager = graph_module.AscendGraphManager.__new__(graph_module.AscendGraphManager)
    manager.runner = SimpleNamespace(
        kv_cache=SimpleNamespace(block_size=128),
        vllm_config=SimpleNamespace(model_config=SimpleNamespace(dtype=torch.bfloat16)),
    )
    manager.buckets = (64, 192)
    manager.max_kvlen = 256
    manager.prefill = {("repeat", 64, 192): SimpleNamespace(repeat_planned=False)}
    qualify = Mock()
    monkeypatch.setattr(repeat_prefill, "qualify_repeat_graph", qualify)
    assert manager._capture_repeat(192, 64, [], None) is None
    qualify.assert_not_called()


def test_tnd_and_bsnd_planning(graph_module: Any) -> None:
    from vllm_ascend_native.graph import prefill as m

    assert m.padded_tnd_lengths((0, 2, 5), (130, 127), 8) == ([2, 8], [130, 130])
    assert m.parse_bsnd_specs("8,2;16,4;8,2", (8, 16)) == ((8, 2), (16, 4))
    with pytest.raises(ValueError):
        m.parse_bsnd_specs("8,3", (8,))
    with pytest.raises(ValueError):
        m.padded_tnd_lengths((0, 3), (3,), 2)


def test_decode_updates_stable_binding_and_miss(graph_module: Any) -> None:
    m = graph_module
    manager = m.AscendGraphManager.__new__(m.AscendGraphManager)
    manager.steps = 3
    manager.cols = 4
    manager.misses = 0
    manager.replays = {"decode": 0}
    bank = m.PackedSuffixKV(("layer",), 1, 2, 1, 3, 1, device="cpu", dtype=torch.float32)
    target = m.BeamDecodeMetadata(
        torch.zeros(1, 4, dtype=torch.int32),
        torch.zeros(1, dtype=torch.int32),
        bank.caches,
        0,
        step_tensor=torch.ones(1, dtype=torch.int32),
        beam_slots=torch.zeros(1, dtype=torch.int32),
    )
    from vllm_ascend_native.graph.decode import DecodeGraph

    entry = DecodeGraph(
        torch.zeros(2, dtype=torch.long), torch.zeros(2, dtype=torch.long), target, bank
    )

    def replay() -> None:
        index = target.step_tensor.item() - 1
        for tensor in target.suffix_caches["layer"]:
            tensor[..., index, :].copy_(entry.ids.reshape(1, 2, 1, 1))
        entry.output.copy_(entry.ids[:, None])

    # Reset a reused captured bank before the first Decode of a new session.
    bank.storage.fill_(float("nan"))
    bank.reset()
    bank.storage[..., :1, :].fill_(7)
    entry.graph = SimpleNamespace(replay=replay)
    entry.output = torch.zeros(2, 1, dtype=torch.long)
    manager.decode = {(1, 2): entry}
    assert manager.decode_bank(1, 2, 3) is bank
    assert manager.decode_bank(1, 2, 2) is None
    src = bank.caches["layer"]
    suffix_addresses = [t.data_ptr() for t in src]
    metadata = m.BeamDecodeMetadata(
        torch.tensor([[3, 5]], dtype=torch.int32),
        torch.tensor([250], dtype=torch.int32),
        bank.caches,
        1,
    )
    pointer = entry.ids.data_ptr()
    output = manager._replay_decode(torch.tensor([8, 9]), torch.tensor([250, 250]), metadata)
    assert output.tolist() == [[8], [9]]
    assert target.block_table.tolist() == [[3, 5, 0, 0]]
    assert target.prefix_lens.tolist() == [250]
    assert target.step_tensor.tolist() == [2]
    assert entry.ids.data_ptr() == pointer
    assert src[0].reshape(2, 3).tolist() == [[7, 8, 0], [7, 9, 0]]
    assert suffix_addresses == [t.data_ptr() for t in bank.caches["layer"]]
    assert manager.replays["decode"] == 1
    assert all(torch.count_nonzero(t[..., 2:, :]) == 0 for t in target.suffix_caches["layer"])
    assert manager._replay_decode(torch.tensor([1]), torch.tensor([1]), metadata) is None
    assert manager.misses == 1
    # Matching geometry but a different bank must execute eager, not replay
    # with stale captured pointers.
    metadata.suffix_caches = {"layer": tuple(t.clone() for t in src)}
    assert manager._replay_decode(torch.tensor([8, 9]), torch.tensor([250, 250]), metadata) is None
    assert manager.misses == 2


def _prefill_entry(m: Any, layout: str, capacity: int = 8) -> Any:
    entry = m.PrefillGraph(
        layout,
        capacity,
        2,
        torch.zeros(capacity, dtype=torch.long),
        torch.zeros(capacity, dtype=torch.long),
        torch.zeros(capacity, dtype=torch.int32),
        torch.arange(1000, 1000 + capacity, dtype=torch.int32),
        torch.zeros(2, 4, dtype=torch.int32),
        512,
    )
    entry.output = torch.zeros(capacity, 1, dtype=torch.long)
    entry.compact = torch.empty_like(entry.output)
    entry.graph = SimpleNamespace(replay=lambda: entry.output.copy_(entry.ids[:, None]))
    return entry


def test_fixed_regions_bsnd_without_prefix(graph_module: Any) -> None:
    m = graph_module
    manager = m.AscendGraphManager.__new__(m.AscendGraphManager)
    manager.replays = {"BSND": 0}
    manager.bsnd_specs = ((8, 2),)
    entry = _prefill_entry(m, "BSND")
    manager.prefill = {("BSND", 8, 2): entry}
    metadata = m.AscendAttentionMetadata(
        (0, 2, 5),
        (2, 3),
        torch.tensor([[1], [2]], dtype=torch.int32),
        torch.tensor([128, 129, 256, 257, 258], dtype=torch.int32),
    )
    out = manager._replay_prefill(torch.arange(1, 6), torch.arange(5), metadata)
    assert entry.ids.tolist() == [1, 2, 0, 0, 3, 4, 5, 0]
    assert entry.slots.tolist() == [128, 129, 1002, 1003, 256, 257, 258, 1007]
    assert entry.slots.unique().numel() == 8
    assert out[:, 0].tolist() == [1, 2, 3, 4, 5]
    assert manager.replays["BSND"] == 1


def test_prefix_hit_uses_tnd_and_updates_real_kv_lengths(
    graph_module: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    npu = Mock()
    npu.stream.side_effect = lambda stream: nullcontext()
    monkeypatch.setattr(torch, "npu", npu, raising=False)
    vendor = Mock()
    monkeypatch.setitem(sys.modules, "torch_npu", vendor)
    m = graph_module
    manager = m.AscendGraphManager.__new__(m.AscendGraphManager)
    manager.replays = {"TND": 0}
    manager.misses = 0
    manager.bsnd_specs = ((8, 2),)
    manager.buckets = (8,)
    manager.max_batch = 2
    manager.max_kvlen = 512
    manager.cols = 4
    manager.update_stream = Mock()
    manager.device = torch.device("cpu")
    manager.runner = SimpleNamespace(kv_cache=SimpleNamespace(num_blocks=10, block_size=128))
    entry = _prefill_entry(m, "TND")
    entry.scratch_slots = torch.arange(1280, 1288, dtype=torch.int32)
    entry.tasks = [(object(), {})]
    manager.prefill = {("TND", 8, 0): entry}
    metadata = m.AscendAttentionMetadata(
        (0, 2, 5),
        (130, 127),
        torch.tensor([[1, 2], [3, 0]], dtype=torch.int32),
        torch.tensor([256, 257, 508, 509, 510], dtype=torch.int32),
    )
    pointer = entry.block_table.data_ptr()
    output = manager._replay_prefill(torch.arange(1, 6), torch.arange(5), metadata)
    update = vendor.npu_fused_infer_attention_score_v2.out
    update.assert_called_once()
    args = update.call_args.kwargs
    assert args["actual_seq_qlen"] == [2, 8] and args["actual_seq_kvlen"] == [130, 130]
    assert args["block_table"].tolist() == [[1, 2, 0, 0], [3, 10, 0, 0]]
    # One pad precedes the page boundary. The next two start at page 10.
    assert entry.slots.tolist() == [256, 257, 508, 509, 510, 1282, 1280, 1281]
    assert entry.block_table.data_ptr() == pointer
    assert output[:, 0].tolist() == [1, 2, 3, 4, 5]
    assert manager.replays["TND"] == 1

    # A new request can keep the same FIA geometry but live on different pages.
    metadata.block_table[0, 1] = 4
    metadata.slot_mapping[:2] = torch.tensor([512, 513])
    output = manager._replay_prefill(torch.arange(6, 11), torch.arange(5), metadata)
    assert args["block_table"][0, 1].item() == 4
    assert entry.slots[:2].tolist() == [512, 513]
    assert output[:, 0].tolist() == [6, 7, 8, 9, 10]
    assert manager.replays["TND"] == 2
    npu.graph_task_update_begin.assert_called_once()
    update.assert_called_once()


def test_tnd_update_reuses_only_the_last_successful_binding(
    graph_module: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    npu = Mock()
    npu.stream.side_effect = lambda stream: nullcontext()
    monkeypatch.setattr(torch, "npu", npu, raising=False)
    vendor = Mock()
    monkeypatch.setitem(sys.modules, "torch_npu", vendor)
    entry = _prefill_entry(graph_module, "TND")
    entry.tasks = [(object(), {}), (object(), {})]
    stream = Mock()
    table = entry.block_table
    q, kv = [3, 8], [7, 9]
    entry.update(stream, q, kv, table)
    entry.update(stream, q, kv, table[:])
    assert npu.graph_task_update_begin.call_count == 2
    q[0] = 4
    entry.update(stream, q, kv, table)
    kv[0] = 8
    entry.update(stream, q, kv, table)
    table = table.clone()
    entry.update(stream, q, kv, table)
    npu.current_stream.return_value = Mock()
    entry.update(stream, q, kv, table)
    assert npu.graph_task_update_begin.call_count == 10

    # A partial update invalidates even the previously successful signature.
    op = vendor.npu_fused_infer_attention_score_v2.out
    op.side_effect = [None, ValueError("FIA failed")]
    with pytest.raises(ValueError, match="FIA failed"):
        entry.update(stream, q, [9, 9], table)
    op.side_effect = None
    entry.update(stream, q, kv, table)
    assert npu.graph_task_update_begin.call_count == 14


def test_managed_prefill_requires_exact_tnd_without_padding(graph_module: Any) -> None:
    from vllm_ascend_native.graph.user_kv import AscendUserKVPrefill

    m = graph_module
    manager = m.AscendGraphManager.__new__(m.AscendGraphManager)
    manager.replays = {"TND": 0, "BSND": 0}
    manager.misses = 0
    manager.bsnd_specs = ((8, 1),)
    manager.buckets = (8,)
    manager.max_batch = 2
    manager.max_kvlen = 512
    manager.cols = 4
    manager.update_stream = object()
    manager.device = torch.device("cpu")
    manager.runner = SimpleNamespace(kv_cache=SimpleNamespace(num_blocks=10, block_size=128))
    entry = _prefill_entry(m, "TND")
    updates = []
    entry.update = lambda stream, q, kv, table: updates.append((q, kv, table.clone()))
    manager.prefill = {("TND", 8, 0): entry, ("BSND", 8, 1): _prefill_entry(m, "BSND")}
    for query, prompt in ((5, 133), (8, 136)):
        metadata = m.AscendAttentionMetadata(
            (0, query),
            (prompt,),
            torch.tensor([[1, 2]], dtype=torch.int32),
            torch.arange(256, 256 + query, dtype=torch.int32),
        )
        result = manager._replay_prefill(
            torch.arange(query),
            torch.arange(prompt - query, prompt),
            metadata,
            user_kv_prefill=AscendUserKVPrefill(128, prompt, repeat=False),
        )
        if query == 5:
            assert result is None  # A larger padded capture is not a managed replay.
        else:
            assert result[:, 0].tolist() == list(range(query))
    assert updates[0][:2] == ([8], [136])
    assert updates[0][2].tolist() == [[1, 2, 0, 0]]
    assert manager.replays == {"TND": 1, "BSND": 0}

    # A repeated populate must never fall through to the normal reuse graph.
    manager.repeat_routes = {}
    repeated = AscendUserKVPrefill(128, 136, repeat=True)
    args = (torch.arange(8), torch.arange(128, 136), metadata)
    repeat = _prefill_entry(m, "TND")
    repeat.update = lambda *_: None
    manager.prefill["repeat", 8, 136] = repeat
    assert manager._replay_prefill(*args, user_kv_prefill=repeated) is None
    manager.repeat_routes[136, 8] = m.RepeatRoute(136, 8)
    assert manager._replay_prefill(*args, user_kv_prefill=repeated) is not None
    assert len(updates) == 1
    assert manager.replays == {"TND": 2, "BSND": 0, "repeat": 1}

    # A shorter qualified repeat reuses the same graph. Only real rows go
    # to live KV and the model returns no hidden rows for padding.
    manager.repeat_routes[133, 5] = m.RepeatRoute(136, 8)
    metadata = m.AscendAttentionMetadata(
        (0, 5),
        (133,),
        torch.tensor([[1, 2]], dtype=torch.int32),
        torch.arange(256, 261, dtype=torch.int32),
    )
    result = manager._replay_prefill(
        torch.arange(5),
        torch.arange(128, 133),
        metadata,
        user_kv_prefill=AscendUserKVPrefill(128, 133, repeat=True),
    )
    assert result[:, 0].tolist() == list(range(5))
    assert repeat.slots[:5].tolist() == list(range(256, 261))
    assert torch.equal(repeat.slots[5:], repeat.scratch_slots[:3])
    assert manager.replays["repeat"] == 2


@pytest.mark.parametrize("updating", [False, True])  # type: ignore[misc]
def test_failed_fia_ends_task_once(
    graph_module: Any, monkeypatch: pytest.MonkeyPatch, updating: bool
) -> None:
    npu = Mock()
    npu.stream.return_value = nullcontext()
    monkeypatch.setattr(torch, "npu", npu, raising=False)
    vendor = Mock()
    vendor.npu_fused_infer_attention_score_v2.out.side_effect = ValueError("FIA failed")
    monkeypatch.setitem(sys.modules, "torch_npu", vendor)
    entry = _prefill_entry(graph_module, "TND")
    entry.capturing = True
    if updating:
        entry.tasks = [(object(), {})]
        end = npu.graph_task_update_end
    else:
        end = npu.graph_task_group_end
    end.side_effect = RuntimeError("end failed")
    stream = npu.current_stream()
    with pytest.raises(ValueError, match="FIA failed") as failure:
        if updating:
            entry.update(stream, [8], [8], entry.block_table)
        else:
            args = dict(
                query=entry.ids,
                key=entry.ids,
                num_query_heads=1,
                num_key_value_heads=1,
                softmax_scale=1.0,
                actual_seq_qlen=[8],
            )
            entry.fia(args, entry.output)
    end.assert_called_once_with(stream)
    assert "end failed" in failure.value.__notes__[0]


def test_exact_bsnd_bucket_reuses_whole_graph_output(graph_module: Any) -> None:
    m = graph_module
    manager = m.AscendGraphManager.__new__(m.AscendGraphManager)
    manager.replays = {"BSND": 0}
    manager.bsnd_specs = m.parse_bsnd_specs("16,2;8,2", (8, 16))
    entry = _prefill_entry(m, "BSND")
    manager.prefill = {
        ("BSND", 8, 2): entry,
        ("BSND", 16, 2): _prefill_entry(m, "BSND", 16),
    }
    ids = torch.arange(1, 9)
    positions = torch.arange(4).repeat(2)
    slots = torch.tensor([128, 129, 130, 131, 256, 257, 258, 259], dtype=torch.int32)
    metadata = m.AscendAttentionMetadata(
        (0, 4, 8), (4, 4), torch.tensor([[1], [2]], dtype=torch.int32), slots
    )
    output = manager._replay_prefill(ids, positions, metadata)
    assert output is entry.output
    assert torch.equal(entry.ids, ids)
    assert torch.equal(entry.positions, positions)
    assert torch.equal(entry.slots, slots)
    assert torch.equal(output[:, 0], ids)
    assert manager.replays["BSND"] == 1


def test_smallest_exact_tnd_bucket_keeps_prefix_lengths(graph_module: Any) -> None:
    m = graph_module
    manager = m.AscendGraphManager.__new__(m.AscendGraphManager)
    manager.replays = {"TND": 0}
    manager.misses = 0
    manager.bsnd_specs = ()
    manager.buckets = (2, 8)
    manager.max_batch = 2
    manager.max_kvlen = 512
    manager.cols = 4
    manager.update_stream = object()
    manager.device = torch.device("cpu")
    manager.runner = SimpleNamespace(kv_cache=SimpleNamespace(num_blocks=10, block_size=128))
    entry = _prefill_entry(m, "TND", 2)
    entry.block_table.fill_(9)
    updates = []
    entry.update = lambda stream, q, kv, table: updates.append((q, kv, table.clone()))
    manager.prefill = {("TND", 2, 0): entry, ("TND", 8, 0): _prefill_entry(m, "TND")}
    metadata = m.AscendAttentionMetadata(
        (0, 1, 2),
        (129, 129),
        torch.tensor([[1, 2], [3, 4]], dtype=torch.int32),
        torch.tensor([256, 512], dtype=torch.int32),
    )
    output = manager._replay_prefill(torch.tensor([11, 22]), torch.tensor([128, 128]), metadata)
    assert output[:, 0].tolist() == [11, 22]
    assert output.data_ptr() == entry.output.data_ptr()
    assert entry.slots.tolist() == [256, 512]
    assert updates[0][:2] == ([1, 2], [129, 129])
    assert updates[0][2].tolist() == [[1, 2, 0, 0], [3, 4, 0, 0]]
    assert manager.replays["TND"] == 1


def _multi_batch_graph_manager(
    m: Any,
    max_seqs: int = 4,
    max_rows: int = 16,
    *,
    max_active: int | None = None,
    max_scheduled: int | None = None,
    prefill: bool = False,
    max_context: int = 512,
    prefix_caching: bool = True,
    dtype: torch.dtype = torch.bfloat16,
    **settings: Any,
) -> Any:
    from vllm_gr.config.parser import gr_config_from_mapping

    config = SimpleNamespace(
        additional_config={},
        model_config=SimpleNamespace(max_model_len=max_context, dtype=dtype),
        cache_config=SimpleNamespace(enable_prefix_caching=prefix_caching),
        scheduler_config=SimpleNamespace(
            max_num_seqs=max_seqs,
            max_num_active_seqs=max_active,
            max_num_batched_tokens=max_rows,
            max_num_scheduled_tokens=max_scheduled,
        ),
    )
    cache = SimpleNamespace(caches={"layer": torch.zeros(2, 1, 128, 1, 8, dtype=torch.float16)})
    runner = SimpleNamespace(
        device=torch.device("cpu"),
        vllm_config=config,
        kv_cache=cache,
        synchronize=lambda: None,
        _mask=lambda: None,
    )
    gr = gr_config_from_mapping(
        {
            "gr": {
                "beam_width": [4] * 3,
                "candidate_width": [4] * 3,
                "beam_batch_sizes": [1, 2, 4],
                "beam_graph_enabled": True,
                "decode_graph_widths": [2],
                "prefill_graph_enabled": prefill,
                "prefill_token_buckets": [8, 16],
                "npu_bsnd_capture_specs": "8,2;16,4",
                **settings,
            }
        }
    )
    gr.write_to_vllm_config(config)
    from vllm_gr.platforms.npu.gr.graph import build_graph_manager

    return build_graph_manager(runner, gr, {})


def test_cached_prefill_selects_only_bf16_prefix_hits_with_padding_overflow(
    graph_module: Any,
) -> None:
    def plan(**kwargs: Any) -> Any:
        return _multi_batch_graph_manager(
            graph_module,
            max_rows=512,
            prefill=True,
            npu_bsnd_capture_specs="",
            prefill_token_buckets=[256, 512],
            npu_cached_prefill_specs=[
                "2x384+105",  # 210 -> 256 would push the last KV length past 512.
                "1x384+105,1x384+105",  # Same shape.
                "2x128+105",  # Fits TND.
                "2x384+129",  # Real KV overflow.
                "3x384+105",  # Batch not admitted.
                "4x128+200",  # Beyond the last bucket.
            ],
            **kwargs,
        )

    assert plan().cached_specs == (((0, 105, 210), (489, 489)),)
    assert not plan(prefix_caching=False).cached_specs
    assert not plan(dtype=torch.float16).cached_specs


@pytest.mark.parametrize(  # type: ignore[misc]
    ("spec", "max_rows", "max_scheduled", "expected_blocks"),
    [
        ("1x896+105,3x896+128", 1024, None, 12),
        ("4x512+489", 2048, 1024, 20),
    ],
)
def test_cached_prefill_skips_unadmittable_batches(
    graph_module: Any, spec: str, max_rows: int, max_scheduled: int | None, expected_blocks: int
) -> None:
    manager = _multi_batch_graph_manager(
        graph_module,
        prefill=True,
        max_context=1024,
        max_rows=max_rows,
        max_scheduled=max_scheduled,
        prefill_token_buckets=[max_rows],
        npu_bsnd_capture_specs="",
        npu_cached_prefill_specs=[spec],
    )
    assert manager.cached_specs == ()
    assert manager.extra_blocks == expected_blocks


@pytest.mark.parametrize(  # type: ignore[misc]
    ("table_enabled", "query", "max_context", "eligible"),
    [
        (True, 125, 1024, True),  # Exactly three generation slots.
        (True, 126, 1024, False),
        (True, 127, 1024, False),
        (False, 127, 1024, True),  # One generation slot suffices.
        (True, 127, 2048, True),  # The Prefill KV bound excludes generation.
    ],
)
def test_cached_prefill_reserves_generation_before_allocating_pages(
    graph_module: Any,
    tmp_path: Path,
    table_enabled: bool,
    query: int,
    max_context: int,
    eligible: bool,
) -> None:
    from tests.helpers.gr_config import fixed_beam_mapping

    settings = fixed_beam_mapping(str(tmp_path / "table.safetensors"), enabled=table_enabled)
    manager = _multi_batch_graph_manager(
        graph_module,
        prefill=True,
        max_context=max_context,
        max_rows=1024,
        prefill_token_buckets=[512],
        prefill_kv_bound=1024,
        npu_bsnd_capture_specs="",
        npu_cached_prefill_specs=[f"4x896+{query}"],
        **settings["gr"],
    )
    shape = (tuple(i * query for i in range(5)), (896 + query,) * 4)
    assert manager.cached_specs == ((shape,) if eligible else ())
    assert manager.extra_blocks == (32 if eligible else 8)


def test_cached_prefill_allows_exact_kv_and_query_limits(graph_module: Any) -> None:
    manager = _multi_batch_graph_manager(
        graph_module,
        prefill=True,
        max_context=1024,
        max_rows=1024,
        max_scheduled=420,
        prefill_token_buckets=[512],
        prefill_kv_bound=1001,
        npu_bsnd_capture_specs="",
        npu_cached_prefill_specs=["4x896+105"],
    )
    assert manager.cached_specs == (((0, 105, 210, 315, 420), (1001,) * 4),)


def test_cached_prefill_status_distinguishes_equal_totals(graph_module: Any) -> None:
    manager = _multi_batch_graph_manager(
        graph_module,
        prefill=True,
        max_context=1024,
        max_rows=1024,
        prefill_token_buckets=[512],
        npu_bsnd_capture_specs="",
        npu_cached_prefill_specs=["4x896+105", "1x896+102,3x896+106"],
    )
    uniform = ((0, 105, 210, 315, 420), (1001,) * 4)
    mixed = ((0, 102, 208, 314, 420), (998, 1002, 1002, 1002))
    assert manager.cached_specs == (uniform, mixed)
    for signature in manager.cached_specs:
        manager.prefill[("BNSD", *signature)] = SimpleNamespace(
            ready=signature == uniform, capacity=420, batch=4
        )
    assert manager.status()["cached_prefill_shapes"] == [uniform]
    manager.prefill[("BNSD", *mixed)].ready = True
    status = manager.status()
    assert status["prefill_shapes"] == [("BNSD", 420, 4)] * 2
    assert status["cached_prefill_shapes"] == [mixed, uniform]


def test_cached_prefill_requires_exact_rows_and_refreshes_live_pages(graph_module: Any) -> None:
    from vllm_ascend_native.graph.user_kv import AscendUserKVPrefill

    m = graph_module
    manager = _multi_batch_graph_manager(
        m,
        max_rows=128,
        prefill=True,
        npu_bsnd_capture_specs="",
        prefill_token_buckets=[128],
        max_context=400,
        npu_cached_prefill_specs=["1x128+2,1x384+3"],
    )
    manager.runner.kv_cache = SimpleNamespace(num_blocks=10, block_size=128)
    mask = torch.ones(1)
    manager.runner._mask = lambda: mask

    def capture(entry: Any, meta: Any) -> None:
        assert meta.graph_prefill is None
        assert meta.query_start_loc == (0, 2, 5)
        assert meta.seq_lens == (130, 387)
        assert entry.block_table.tolist() == [[10, 11, 0, 0], [12, 13, 14, 15]]
        assert entry.slots.tolist() == [1408, 1409, 1920, 1921, 1922]
        entry.output = torch.zeros(5, 1)
        entry.graph = Mock()

    manager._capture = capture
    assert manager.extra_blocks >= 6
    (shape,) = manager.cached_specs
    manager._capture_cached_prefill(*shape)
    entry = manager.prefill[("BNSD", *shape)]
    assert manager.status()["gr_prefill_captures"] == []
    table = torch.tensor([[7, 2, 0, 0], [3, 1, 8, 6]], dtype=torch.int32)
    slots = torch.tensor([256, 257, 768, 769, 770], dtype=torch.int32)
    ids, pos = torch.arange(5), torch.tensor([128, 129, 384, 385, 386])

    def replay(starts: tuple[int, ...], lengths: tuple[int, ...], **kwargs: Any) -> Any:
        meta = m.AscendAttentionMetadata(starts, lengths, table, slots, mask)
        return manager._replay_prefill(ids, pos, meta, **kwargs)

    assert replay(*shape) is entry.output
    assert torch.equal(entry.block_table, table)
    assert torch.equal(entry.slots, slots)
    assert replay((0, 3, 5), (131, 386)) is None
    assert replay((0, 2, 5), (258, 387)) is None
    assert replay((0, 2, 5), (2, 3)) is None
    managed = AscendUserKVPrefill(384, 387, repeat=False)
    assert replay(*shape, user_kv_prefill=managed) is None
    table[1, -1] = 4
    slots[2:] -= 256
    ids.add_(12)
    assert replay(*shape) is entry.output
    assert torch.equal(entry.ids, ids) and torch.equal(entry.positions, pos)
    assert torch.equal(entry.slots, slots) and torch.equal(entry.block_table, table)
    assert entry.graph.replay.call_count == manager.replays["BNSD"] == 2
    assert manager.last_prefill_replay == ("BNSD", 5)
    assert manager.misses == 4


def test_cached_prefill_excludes_single_request_user_kv(graph_module: Any) -> None:
    from vllm_ascend_native.graph.user_kv import AscendUserKVPrefill

    manager = _multi_batch_graph_manager(
        graph_module,
        prefill=True,
        max_context=1024,
        max_rows=1024,
        prefill_token_buckets=[128, 512],
        prefill_kv_bound=1001,
        npu_bsnd_capture_specs="",
        npu_cached_prefill_specs=["1x896+105"],
    )
    manager.runner.kv_cache = SimpleNamespace(num_blocks=10, block_size=128)
    mask = torch.ones(1)
    manager.runner._mask = lambda: mask

    def capture(entry: Any, meta: Any) -> None:
        entry.output = torch.zeros(105, 1)
        entry.graph = Mock()

    manager._capture = capture
    (shape,) = manager.cached_specs
    manager._capture_cached_prefill(*shape)
    entry = manager.prefill[("BNSD", *shape)]
    ids, positions = torch.arange(105), torch.arange(896, 1001)
    table = torch.arange(8, dtype=torch.int32).reshape(1, 8)
    metadata = graph_module.AscendAttentionMetadata((0, 105), (1001,), table, positions.int(), mask)

    assert manager.replay(ids, positions, metadata) is entry.output
    managed = AscendUserKVPrefill(896, 1001, repeat=False)
    assert manager.replay(ids, positions, metadata, user_kv_prefill=managed) is None
    assert entry.graph.replay.call_count == manager.replays["BNSD"] == 1
    assert manager.misses == 1


def test_correction_pages_follow_cached_prefill_scratch(graph_module: Any) -> None:
    manager = _multi_batch_graph_manager(
        graph_module,
        prefill=True,
        max_rows=256,
        prefill_token_buckets=[8, 16, 136, 144, 256],
        npu_bsnd_capture_specs="",
        npu_cached_prefill_specs=["2x384+105"],
        user_kv=dict(
            enabled=True,
            namespace="test",
            max_users=1,
            max_blocks=8,
            repeat_prefill_shapes=[[136, 8], [144, 16]],
            repeat_delta_budget_mib=64,
        ),
    )
    # BNSD needs four pages per row, exceeding the six TND scratch pages.
    assert manager.repeat_deltas.page_offset == 8
    assert manager.repeat_deltas.pages == 1
    assert manager.extra_blocks == 9


@pytest.mark.parametrize(  # type: ignore[misc]
    "shapes,max_blocks,pages",
    [
        ([[8320, 128]], 68, 0),
        ([[1088, 64], [1152, 128], [8320, 128]], 68, 8),
        # A second length only counts if both its captures are available.
        ([[1088, 64], [1152, 128], [8320, 128], [8448, 256]], 68, 8),
        ([[1088, 64], [1152, 128], [8320, 128], [8256, 64]], 68, 64),
        # The user cache must be able to hold the entire resident prefix.
        ([[1088, 64], [1152, 128], [8256, 64], [8320, 128]], 8, 8),
        ([[8256, 64], [8320, 128]], 8, 0),
        ([[8256, 64], [8320, 128]], 63, 0),
        ([[8256, 64], [8320, 128]], 64, 64),
    ],
)
def test_correction_pages_require_paired_prefixes(
    graph_module: Any, shapes: list[list[int]], max_blocks: int, pages: int
) -> None:
    manager = _multi_batch_graph_manager(
        graph_module,
        prefill=True,
        max_context=8704,
        max_rows=8704,
        prefill_token_buckets=[64, 128, 1088, 1152, 8256, 8320, 8448],
        npu_bsnd_capture_specs="",
        user_kv=dict(
            enabled=True,
            namespace="test",
            max_users=1,
            max_blocks=max_blocks,
            repeat_prefill_shapes=shapes,
            repeat_delta_budget_mib=64,
        ),
    )
    assert manager.repeat_deltas.pages == pages
    assert manager.extra_blocks == manager.repeat_deltas.page_offset + pages
    assert manager.startup_plan_factors()["repeat_delta_budget"] == (64 << 20 if pages else 0)


def _repeat_boundary_manager(
    graph_module: Any, *, max_context: int, max_blocks: int, **settings: Any
) -> Any:
    return _multi_batch_graph_manager(
        graph_module,
        prefill=True,
        max_context=max_context,
        max_rows=max_context,
        prefill_token_buckets=[64, 128, 1088, 1152, 8256, 8320],
        npu_bsnd_capture_specs="",
        user_kv=dict(
            enabled=True,
            namespace="test",
            max_users=1,
            max_blocks=max_blocks,
            repeat_prefill_shapes=[[1088, 64], [1152, 128], [8256, 64], [8320, 128]],
            repeat_delta_budget_mib=64,
        ),
        **settings,
    )


@pytest.mark.parametrize(  # type: ignore[misc]
    "dtype,table_enabled,max_context,pages",
    [
        (torch.bfloat16, False, 8320, 8),
        (torch.bfloat16, False, 8321, 64),
        (torch.bfloat16, True, 8322, 8),
        (torch.bfloat16, True, 8323, 64),
        (torch.float16, False, 8704, 0),
    ],
)
def test_repeat_pages_and_capture_reserve_generation(
    graph_module: Any,
    tmp_path: Path,
    dtype: torch.dtype,
    table_enabled: bool,
    max_context: int,
    pages: int,
) -> None:
    from tests.helpers.gr_config import fixed_beam_mapping

    settings = fixed_beam_mapping(str(tmp_path / "table.safetensors"), enabled=table_enabled)
    manager = _repeat_boundary_manager(
        graph_module,
        max_context=max_context,
        max_blocks=64,
        dtype=dtype,
        prefill_kv_bound=8320,
        **settings["gr"],
    )
    assert manager.repeat_deltas.pages == pages
    assert manager.extra_blocks == manager.repeat_deltas.page_offset + pages
    # A lone usable length still has a repeat route but needs no correction.
    expected = [(1088, 64), (1152, 128), (8256, 64)] if pages else []
    if pages == 64:
        expected.append((8320, 128))
    assert manager.startup_plan_factors()["repeat_prefill_shapes"] == expected


def test_repeat_capture_charges_only_the_uncached_query(graph_module: Any) -> None:
    # The 192-token prompt can populate the prefix under either budget.
    # With a hit, the 384-token prompt needs just 256 scheduled tokens.
    for budget in (255, 256):
        manager = _multi_batch_graph_manager(
            graph_module,
            prefill=True,
            max_rows=512,
            max_scheduled=budget,
            prefill_token_buckets=[64, 192, 256, 384],
            npu_bsnd_capture_specs="",
            user_kv=dict(
                enabled=True,
                namespace="test",
                max_users=1,
                max_blocks=1,
                repeat_prefill_shapes=[[192, 64], [384, 256]],
                repeat_delta_budget_mib=64,
            ),
        )
        expected = [(192, 64), (384, 256)] if budget == 256 else [(192, 64)]
        assert manager.startup_plan_factors()["repeat_prefill_shapes"] == expected
        assert manager.repeat_deltas.pages == int(budget == 256)


@pytest.mark.parametrize("lost", [8320, 1152])  # type: ignore[misc]
def test_reload_checks_only_resident_prefixes(
    graph_module: Any, monkeypatch: pytest.MonkeyPatch, lost: int
) -> None:
    from vllm.model_executor.model_loader.reload import inplace

    from vllm_ascend_native.worker.model_runner import AscendModelRunner

    manager = _repeat_boundary_manager(graph_module, max_context=8704, max_blocks=8)
    manager.decode_shapes = ()
    runner = manager.runner
    runner.kv_cache.device = runner.device
    runner.graph_manager = manager
    runner.capture_startup_graphs = lambda: AscendModelRunner.capture_startup_graphs(runner)
    runner._startup_repeat_routes = None
    runner._weights_valid = True
    runner.requests = {}
    runner.beam_execution = None
    runner.model = object()
    monkeypatch.setattr(torch, "npu", Mock(), raising=False)
    reload = Mock()
    monkeypatch.setattr(inplace, "reload_weights", reload)
    manager._capture_prefill = Mock()
    probes: list[tuple[int, int]] = []

    def capture(full: int, query: int, workspaces: Any, anchor: int | None) -> Any:
        probes.append((full, query))
        if reload.called and full == lost:
            return None
        return graph_module.RepeatRoute(anchor or full, query)

    manager._capture_repeat = capture
    manager.capture_startup()
    expected = [(1088, 64), (1152, 128)]
    if lost == 1152:
        with pytest.raises(RuntimeError, match="repeat Prefill qualification"):
            AscendModelRunner.reload_weights(runner, weights_path="new")
        assert not runner._weights_valid
        assert not manager.captured and not manager.repeat_routes
    else:
        AscendModelRunner.reload_weights(runner, weights_path="new")
        assert runner._weights_valid
        assert list(manager.repeat_routes) == expected
    # Never probe the 64-page prefix, even during initial capture.
    assert probes == expected * 2
    manager.close()


@pytest.mark.parametrize("outcome", ["no-plan", "rejected", "shared"])  # type: ignore[misc]
def test_repeat_graph_cleanup_after_all_shapes(
    graph_module: Any, monkeypatch: pytest.MonkeyPatch, outcome: str
) -> None:
    from vllm_ascend_native.graph import repeat_prefill

    shapes = [[136, 8], [144, 16]] if outcome == "shared" else [[136, 8]]
    manager = _multi_batch_graph_manager(
        graph_module,
        prefill=True,
        max_rows=256,
        prefill_token_buckets=[8, 16, 64, 136, 144],
        npu_bsnd_capture_specs="",
        user_kv=dict(
            enabled=True, namespace="test", max_users=1, max_blocks=8, repeat_prefill_shapes=shapes
        ),
    )
    manager.decode_shapes = ()
    manager.runner.kv_cache = SimpleNamespace(num_blocks=8, block_size=128)
    manager.runner.vllm_config.model_config.dtype = torch.bfloat16
    monkeypatch.setattr(torch, "npu", Mock(), raising=False)
    mode = MagicMock()
    mode.plans = {} if outcome == "no-plan" else {"layout": (64, 0)}
    monkeypatch.setattr(repeat_prefill, "RepeatProjections", lambda *_: mode)
    qualify = Mock(side_effect=lambda _, full, query, entry, anchor: full if query == 16 else None)
    monkeypatch.setattr(repeat_prefill, "qualify_repeat_graph", qualify)
    graphs: dict[int, Mock] = {}
    scratch: dict[int, torch.Tensor] = {}
    sync = manager.runner.synchronize = Mock()

    def capture(entry: Any, metadata: Any) -> None:
        entry.graph = Mock()
        entry.output = entry.ids
        if ("repeat", entry.capacity, 128 + entry.capacity) in manager.prefill:
            assert entry.capacity not in graphs
            graphs[entry.capacity] = entry.graph
            scratch[entry.capacity] = torch.empty(1)
            entry.shared_workspaces.append(scratch[entry.capacity])
            entry.workspaces["fia"] = scratch[entry.capacity]

    manager._capture = capture
    manager.capture_startup()
    sync.assert_called_once()
    assert set(graphs) == {8, 64}
    graphs[8].reset.assert_called_once()
    assert ("repeat", 8, 136) not in manager.prefill
    cold = manager.prefill["TND", 136, 0]
    cold.graph.reset.assert_not_called()
    if outcome == "shared":
        assert {shape: route.rows for shape, route in manager.repeat_routes.items()} == {
            (144, 16): 64
        }
        assert manager.prefill["repeat", 64, 192].graph is graphs[64]
        graphs[64].reset.assert_not_called()
        assert len(cold.shared_workspaces) == 1 and cold.shared_workspaces[0] is scratch[64]
    else:
        assert not manager.repeat_routes
        assert ("repeat", 64, 192) not in manager.prefill
        graphs[64].reset.assert_called_once()
        assert not cold.shared_workspaces
        assert qualify.call_count == (0 if outcome == "no-plan" else 2)
    startup = tuple(
        (full, query, anchor) for (full, query), anchor in manager.repeat_groups.items()
    )
    manager.close()
    for graph in graphs.values():
        graph.reset.assert_called_once()

    graphs.clear()
    qualify.reset_mock()
    qualify.side_effect = lambda _, full, query, entry, anchor: full
    manager.capture_startup(startup_routes=startup)
    if outcome == "shared":
        assert manager.repeat_groups == {(144, 16): 144}
        assert set(graphs) == {64}
        assert manager.prefill["repeat", 64, 192].graph is graphs[64]
        graphs[64].reset.assert_not_called()
    else:
        assert not graphs and not manager.repeat_routes
        qualify.assert_not_called()
    manager.close()


@pytest.mark.parametrize(  # type: ignore[misc]
    "mismatch,reset_error", [(False, False), (True, False), (True, True)]
)
def test_reload_keeps_startup_anchor_when_shorter_shape_qualifies(
    graph_module: Any, monkeypatch: pytest.MonkeyPatch, mismatch: bool, reset_error: bool
) -> None:
    from vllm.model_executor.model_loader.reload import inplace

    from vllm_ascend_native.graph import repeat_prefill
    from vllm_ascend_native.graph.user_kv import supports_repeat_source
    from vllm_ascend_native.worker.model_runner import AscendModelRunner

    manager = _multi_batch_graph_manager(
        graph_module,
        prefill=True,
        max_rows=2048,
        max_context=2048,
        prefill_token_buckets=[64, 128, 256, 1088, 1152, 1280],
        npu_bsnd_capture_specs="",
        user_kv=dict(
            enabled=True,
            namespace="test",
            max_users=1,
            max_blocks=8,
            repeat_prefill_shapes=[[1088, 64], [1152, 128], [1280, 256]],
        ),
    )
    manager.decode_shapes = ()
    runner = manager.runner
    runner.graph_manager = manager
    runner.capture_startup_graphs = lambda: AscendModelRunner.capture_startup_graphs(runner)
    runner._startup_repeat_routes = None
    runner._weights_valid = True
    runner.requests = {}
    runner.beam_execution = None
    runner.model = object()
    runner.vllm_config.model_config.dtype = torch.bfloat16
    runner.vllm_config.model_config.get_vocab_size = lambda: 1024
    kv = torch.zeros(2, 10, 128, 1, dtype=torch.bfloat16)
    runner.kv_cache = SimpleNamespace(num_blocks=0, block_size=128, caches={"layer": kv})
    monkeypatch.setattr(torch, "npu", Mock(), raising=False)
    mode = MagicMock()
    mode.plans = {"layout": (64, 0)}
    monkeypatch.setattr(repeat_prefill, "RepeatProjections", lambda *_: mode)
    reload = Mock()
    monkeypatch.setattr(inplace, "reload_weights", reload)

    def capture(entry: Any, metadata: Any) -> None:
        # Only device launches are simulated. Run the real capture ordering,
        # two-probe KV comparison, graph retirement and reload route checks.
        def replay() -> None:
            if entry.capacity >= 1088:
                # The newly qualified 1088 history never matches 1152. Only
                # a real change to the 1280 history should invalidate reload.
                different = entry.capacity == 1088 or (
                    reload.called and mismatch and entry.capacity == 1280
                )
                kv.fill_(int(different))

        entry.update = Mock()
        entry.graph = Mock(replay=replay)
        if reload.called and reset_error and entry.capacity == 1280:
            entry.graph.reset.side_effect = RuntimeError("reset failed")
        entry.output = torch.zeros(entry.capacity)
        if entry.capacity == 64 and not reload.called:
            entry.output.fill_(1)  # Fail the initial 1088 suffix probe only.

    manager._capture = capture
    manager.capture_startup()
    assert manager.repeat_groups == {(1152, 128): 1152, (1280, 256): 1152}
    if mismatch:
        with pytest.raises(RuntimeError, match="repeat Prefill qualification") as exc:
            AscendModelRunner.reload_weights(runner, weights_path="new")
        assert not runner._weights_valid
        assert not manager.captured
        assert not manager.prefill and not manager.repeat_routes
        if reset_error:
            assert any("reset failed" in note for note in exc.value.__notes__)
    else:
        AscendModelRunner.reload_weights(runner, weights_path="new")
        assert runner._weights_valid
        groups = manager.repeat_groups
        assert groups == {(1152, 128): 1152, (1280, 256): 1152}
        assert ("repeat", 64, 1088) not in manager.prefill
        assert supports_repeat_source(groups, 1152, 128, 1280)
        assert supports_repeat_source(groups, 1280, 256, 1152)
        assert not supports_repeat_source(groups, 1152, 128, 1088)
    manager.close()


def test_capture_uses_largest_admitted_batch(graph_module: Any) -> None:
    manager = _multi_batch_graph_manager(graph_module, max_active=3, prefill=True)
    assert manager.bsnd_specs == ((8, 2),)
    assert manager.max_batch == 2
    assert manager.decode_shapes == ((2, 4), (2, 2), (1, 4), (1, 2))


def test_full_capture_runs_compiled_fragments_without_piecewise_replay(
    graph_module: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    from vllm.config import CompilationMode, CUDAGraphMode

    from vllm_ascend_native.worker.model_runner import AscendModelRunner

    manager = _multi_batch_graph_manager(graph_module)
    runner = manager.runner
    runner.vllm_config.compilation_config = SimpleNamespace(
        mode=CompilationMode.VLLM_COMPILE, cudagraph_mode=CUDAGraphMode.PIECEWISE
    )
    runner._forward_hidden = AscendModelRunner._forward_hidden.__get__(runner)
    runner.get_model = Mock()
    context = Mock(side_effect=lambda *_args, **_kwargs: nullcontext())
    monkeypatch.setattr("vllm.forward_context.set_forward_context", context)
    monkeypatch.setattr("vllm.config.set_current_vllm_config", lambda _: nullcontext())
    npu = Mock()
    npu.stream.return_value = nullcontext()
    npu.graph.return_value = nullcontext()
    monkeypatch.setattr(torch, "npu", npu, raising=False)
    manager.capture_stream = Mock()
    entry = SimpleNamespace(ids=torch.zeros(4), positions=torch.arange(4))
    metadata = SimpleNamespace(slot_mapping=None)

    manager._capture(entry, metadata)
    assert context.call_count == 3  # two warmups and one FULL capture
    for call in context.call_args_list:
        assert not call.kwargs["skip_compiled"]
        assert call.kwargs["cudagraph_runtime_mode"] == CUDAGraphMode.NONE
        assert call.kwargs["batch_descriptor"] is None

    # A graph miss at serving time must not trigger compilation.
    runner._forward_hidden(entry.ids, entry.positions, metadata)
    assert context.call_args.kwargs["skip_compiled"]


def test_piecewise_decode_positions_fit_short_context(
    graph_module: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    from vllm_ascend_native.graph import piecewise as piecewise_graph
    from vllm_gr.models import qwen3

    manager = _multi_batch_graph_manager(
        graph_module,
        max_context=128,
        max_rows=128,
        beam_width=[32] * 3,
        candidate_width=[32] * 3,
        beam_graph_enabled=False,
        decode_graph_batch_size=1,
    )
    runner = manager.runner
    runner.kv_cache.block_size = 128
    runner.get_model = Mock()
    runner._forward_hidden = Mock()
    config = runner.vllm_config
    config.compilation_config = SimpleNamespace(
        cudagraph_mode=SimpleNamespace(has_piecewise_cudagraphs=lambda: True),
        is_attention_compiled_piecewise=lambda: True,
        cudagraph_capture_sizes=[32],
    )
    monkeypatch.setattr(qwen3, "uses_native_qwen3_logits", lambda _: True)
    monkeypatch.setattr(piecewise_graph, "capture_piecewise", lambda *_: nullcontext())
    manager.piecewise_shape = manager._piecewise_shape(config)
    assert manager.piecewise_shape == (1, 32)
    manager._capture_piecewise_decode()
    assert runner._forward_hidden.call_count == 2
    for call in runner._forward_hidden.call_args_list:
        _, positions, metadata = call.args
        assert positions.tolist() == [126] * 32
        assert metadata.prefix_lens.tolist() == [126]

    config.model_config.max_model_len = manager.steps
    assert manager._piecewise_shape(config) is None


def test_prefill_capacity_is_batched_but_user_kv_is_single_request(graph_module: Any) -> None:
    from vllm_gr.platforms.npu.gr.user_kv import load_ascend_user_kv_graph_policy

    manager = _multi_batch_graph_manager(
        graph_module,
        max_context=2048,
        max_rows=4096,
        prefill=True,
        beam_batch_sizes=[1, 4],
        prefill_token_buckets=[512, 4096, 8192],
        npu_bsnd_capture_specs="2048,1;4096,2;4096,4",
    )
    assert manager.buckets == (512, 2048, 4096)
    assert manager.bsnd_specs == ((2048, 1), (4096, 4))
    manager.prefill = {
        ("TND", bucket, 0): _prefill_entry(graph_module, "TND", bucket)
        for bucket in manager.buckets
    }
    for entry in manager.prefill.values():
        entry.max_kvlen = manager.max_kvlen
    manager.decode[(1, 4)] = SimpleNamespace(ready=True)
    report = manager.status()
    assert report["gr_prefill_captures"] == [(512, 1), (512, 4), (2048, 1), (2048, 4), (4096, 4)]
    policy = load_ascend_user_kv_graph_policy(SimpleNamespace(collective_rpc=lambda _: [report]))
    policy.validate_prefill(512, 2048)
    with pytest.raises(ValueError, match="exact TND"):
        policy.validate_prefill(4096, 4096)


def _profile_setup(manager: Any, monkeypatch: pytest.MonkeyPatch) -> tuple[Any, Any]:
    from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager
    from vllm.v1.kv_cache_interface import AttentionSpec

    spec = AttentionSpec(block_size=128, num_kv_heads=1, head_size=128, dtype=torch.float16)
    manager.runner.vllm_config.cache_config = SimpleNamespace(kv_cache_layout="LBNHC")
    npu = Mock()
    npu.mem_get_info.side_effect = [(4096, 8192), (3584, 8192)]
    monkeypatch.setattr(torch, "npu", npu, raising=False)
    layer = SimpleNamespace(kv_cache=None)
    layer.bind_kv_cache = lambda value: setattr(layer, "kv_cache", value)
    manager.runner.kv_cache = None
    manager.runner.vllm_config.compilation_config = SimpleNamespace(
        static_forward_context={"layer": layer}
    )
    return FullAttentionManager.layer_config(spec), layer


@pytest.mark.parametrize(
    "decode,prefill", [("full", False), ("full", True), ("piecewise", True), (None, True)]
)  # type: ignore[misc]
def test_profile_counts_capture_once_and_restores_kv(
    graph_module: Any, monkeypatch: pytest.MonkeyPatch, decode: str | None, prefill: bool
) -> None:
    manager = _multi_batch_graph_manager(graph_module, prefill=prefill)
    config, layer = _profile_setup(manager, monkeypatch)
    if decode != "full":
        manager.decode_shapes = ()
    if decode == "piecewise":
        from vllm_ascend_native.graph import piecewise as piecewise_graph

        manager.piecewise_shape = (2, 4)
        manager.runner._forward_hidden = Mock()
        monkeypatch.setattr(piecewise_graph, "capture_piecewise", lambda *_: nullcontext())
    captured = []

    def capture(entry: Any, metadata: Any) -> None:
        assert layer.kv_cache is manager.runner.kv_cache.caches["layer"]
        assert layer.kv_cache.shape[1] == max(1, manager.extra_blocks)
        entry.graph = Mock()
        entry.output = entry.ids
        captured.append(entry)

    manager._capture = capture
    assert (
        manager.reserved_bytes({"layer": config})
        == manager.extra_blocks * config.spec.page_size_bytes + 512
    )
    assert len(captured) == len(manager.decode_shapes) + len(manager.bsnd_specs) + len(
        manager.buckets
    )
    if prefill:
        assert captured[-1].shared_workspaces is captured[-2].shared_workspaces is not None
    if decode == "piecewise":
        assert manager.runner._forward_hidden.call_count == 2
    for entry in captured:
        entry.graph.reset.assert_called_once()
    assert layer.kv_cache is None and manager.runner.kv_cache is None
    assert not manager._has_graph_resources() and not manager.captured
    with pytest.raises(RuntimeError, match="persistent KV"):
        manager.capture_startup()


def test_profile_binds_every_layer_and_restores_after_failure(
    graph_module: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    manager = _multi_batch_graph_manager(graph_module, prefill=True)
    config, first = _profile_setup(manager, monkeypatch)
    previous = object()
    second = SimpleNamespace(kv_cache=previous)
    second.bind_kv_cache = lambda value: setattr(second, "kv_cache", value)
    manager.runner.vllm_config.compilation_config.static_forward_context["second"] = second
    configs = {"layer": config, "second": config}

    def capture() -> None:
        cache = manager.runner.kv_cache
        assert cache.num_blocks == 0
        assert first.kv_cache is cache.caches["layer"]
        assert second.kv_cache is cache.caches["second"]
        assert first.kv_cache is not second.kv_cache
        assert first.kv_cache.nbytes == manager.extra_blocks * config.spec.page_size_bytes

    manager._capture_graphs = capture
    assert (
        manager.reserved_bytes(configs)
        == 2 * manager.extra_blocks * config.spec.page_size_bytes + 512
    )
    assert first.kv_cache is None and second.kv_cache is previous
    getattr(torch, "npu").mem_get_info.side_effect = [(4096, 8192)]
    manager._capture_graphs = Mock(side_effect=RuntimeError("capture failed"))
    with pytest.raises(RuntimeError, match="capture failed"):
        manager.reserved_bytes(configs)
    assert first.kv_cache is None and second.kv_cache is previous
    assert manager.runner.kv_cache is None and not manager._has_graph_resources()


def test_profile_rejects_incompatible_layers_before_binding(
    graph_module: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    from dataclasses import replace

    manager = _multi_batch_graph_manager(graph_module, prefill=True)
    config, layer = _profile_setup(manager, monkeypatch)
    with pytest.raises(ValueError, match="requires KV layers"):
        manager.reserved_bytes({})
    other = replace(config, spec=replace(config.spec, num_kv_heads=2))
    with pytest.raises(NotImplementedError, match="homogeneous"):
        manager.reserved_bytes({"layer": config, "other": other})
    manager.runner.vllm_config.cache_config.kv_cache_layout = "HND"
    with pytest.raises(NotImplementedError, match="LBNHC"):
        manager.reserved_bytes({"layer": config})
    assert layer.kv_cache is None and manager.runner.kv_cache is None
    assert not manager._has_graph_resources()


def test_native_startup_plan_reuses_only_a_completed_matching_budget(
    graph_module: Any, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from vllm import envs
    from vllm.v1.worker import startup_plan

    from vllm_ascend_native.worker import worker
    from vllm_gr.platforms.npu.gr.worker import AscendGRWorker

    monkeypatch.setattr(envs, "VLLM_ENABLE_STARTUP_PLAN", True)
    monkeypatch.setattr(envs, "VLLM_CACHE_ROOT", str(tmp_path))
    monkeypatch.setattr(
        startup_plan,
        "current_platform",
        Mock(get_device_name=lambda: "A2", get_device_total_memory=lambda: 1024),
    )
    monkeypatch.setattr(worker, "profile_non_kv_memory", Mock(return_value=100))
    monkeypatch.setattr(torch, "npu", Mock(), raising=False)

    def boot(free: int = 800) -> Any:
        w = object.__new__(AscendGRWorker)
        manager = _multi_batch_graph_manager(graph_module, prefill=True)
        w.vllm_config = config = manager.runner.vllm_config
        config.compile_factors = lambda: {"additional": config.additional_config}
        config.compilation_config = SimpleNamespace(compilation_time=0)
        w.parallel_config = SimpleNamespace(world_size=1)
        w.rank, w.device, w.requested_memory = 0, manager.device, 700
        w.init_snapshot = SimpleNamespace(free_memory=free)
        w.cache_config = SimpleNamespace(kv_cache_memory_bytes=None)
        w._kv_budget, w._save_kv_plan = None, False
        w.model_runner = Mock(graph_manager=manager, constraint_backend=None)
        w.model_runner.postprocessing_memory_bytes.return_value = 32
        w.model_runner.beam_execution.suffix_memory_bytes.return_value = 50
        w.model_runner.graph_reserved_bytes.return_value = 40
        return w

    first = boot()
    assert first.determine_available_memory() == 510
    assert first.determine_available_memory() == 510
    first.model_runner.graph_reserved_bytes.assert_called_once()
    first.model_runner.capture_startup_graphs.side_effect = RuntimeError("capture failed")
    with pytest.raises(RuntimeError, match="capture failed"):
        first.compile_or_warm_up_model()
    cold = boot()
    assert cold.determine_available_memory() == 510
    cold.model_runner.graph_reserved_bytes.assert_called_once()
    cold.compile_or_warm_up_model()
    warm = boot()
    assert warm.determine_available_memory() == 510
    warm.model_runner.profile_run.assert_called_once()
    warm.model_runner.graph_reserved_bytes.assert_not_called()
    changed = boot()
    changed.model_runner.graph_manager.buckets = (8,)
    for miss in (changed, boot(free=750)):
        assert miss.determine_available_memory() == 510
        miss.model_runner.graph_reserved_bytes.assert_called_once()


def test_failed_startup_resets_complete_and_partial_graphs(
    graph_module: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    manager = _multi_batch_graph_manager(graph_module)
    monkeypatch.setattr(torch, "npu", Mock(), raising=False)
    graphs = []

    def capture(entry: Any, metadata: Any) -> None:
        entry.graph = Mock()
        graphs.append(entry.graph)
        if len(graphs) == 2:
            assert manager.status()["decode_shapes"] == [(4, 4)]
            entry.graph.reset.side_effect = RuntimeError("reset failed")
            raise ValueError("capture failed")
        entry.output = entry.ids

    manager._capture = capture
    with pytest.raises(ValueError, match="capture failed") as failure:
        manager.capture_startup()
    assert "reset failed" in failure.value.__notes__[0]
    assert not manager._has_graph_resources() and not manager.captured
    manager.close()
    for graph in graphs:
        graph.reset.assert_called_once()


def test_failed_profile_sync_keeps_temporary_kv_until_safe(
    graph_module: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    manager = _multi_batch_graph_manager(graph_module)
    config, layer = _profile_setup(manager, monkeypatch)
    graph = Mock()

    def capture(entry: Any, metadata: Any) -> None:
        entry.graph = graph
        entry.output = entry.ids

    manager.decode_shapes = manager.decode_shapes[:1]
    manager._capture = capture
    manager.runner.synchronize = Mock(
        side_effect=[None, RuntimeError("sync failed"), RuntimeError("still busy")]
    )
    with pytest.raises(RuntimeError, match="sync failed"):
        manager.reserved_bytes({"layer": config})
    assert layer.kv_cache is manager.runner.kv_cache.caches["layer"]
    graph.reset.assert_not_called()
    manager.runner.synchronize.side_effect = None
    manager.close()
    graph.reset.assert_called_once()
    assert layer.kv_cache is None and manager.runner.kv_cache is None


def test_multi_batch_exact_banks_reserved_and_reused(graph_module: Any) -> None:
    m = graph_module
    manager = _multi_batch_graph_manager(m)
    assert manager.bsnd_specs == ()
    assert manager.decode_shapes == ((4, 4), (4, 2), (2, 4), (2, 2), (1, 4), (1, 2))
    expected = 2 * sum(b * w for b, w in manager.decode_shapes) * 2 * 1 * 8 * 2
    reset = []

    def capture(entry: Any, metadata: Any) -> None:
        entry.output = torch.zeros((entry.ids.numel(), 1), dtype=torch.long)
        entry.graph = SimpleNamespace(
            replay=lambda: entry.output.copy_(entry.ids[:, None]),
            reset=lambda: reset.append(entry),
        )

    manager._capture = capture
    for batch, width in manager.decode_shapes:
        manager._capture_decode(batch, width)
    banks = {key: entry.suffix_bank for key, entry in manager.decode.items()}
    assert len({bank.storage.data_ptr() for bank in banks.values()}) == len(banks)
    assert (
        sum(bank.storage.numel() * bank.storage.element_size() for bank in banks.values())
        == expected
    )
    for batch, width in ((1, 2), (4, 4), (2, 2), (1, 2)):
        bank = manager.decode_bank(batch, width, manager.steps)
        assert bank is banks[batch, width]
        entry = manager.decode[batch, width]
        ids = torch.arange(batch * width)
        metadata = m.BeamDecodeMetadata(
            torch.arange(batch, dtype=torch.int32)[:, None],
            torch.arange(1, batch + 1, dtype=torch.int32),
            bank.caches,
            0,
        )
        output = manager._replay_decode(ids, ids, metadata)
        assert output is entry.output and torch.equal(output[:, 0], ids)
    assert manager.replays["decode"] == 4
    assert manager.decode_bank(3, 2, manager.steps) is None
    uncaptured = m.PackedSuffixKV.from_cache(
        manager.runner.kv_cache.caches, 3, 2, manager.steps, manager.device
    )
    metadata = m.BeamDecodeMetadata(
        torch.zeros((3, 1), dtype=torch.int32),
        torch.ones(3, dtype=torch.int32),
        uncaptured.caches,
        0,
    )
    assert (
        manager.replay(torch.zeros(6, dtype=torch.long), torch.zeros(6, dtype=torch.long), metadata)
        is None
    )
    assert manager.misses == 1
    status = manager.status()
    assert status["full_dispatches"] == 4
    assert status["fallbacks"] == 1
    manager.close()
    assert len(reset) == len(banks) and not manager.decode


@pytest.mark.parametrize(  # type: ignore[misc]
    ("max_seqs", "max_rows", "expected"),
    [
        (2, 8, ((2, 4), (2, 2), (1, 4), (1, 2))),
        (4, 8, ((4, 2), (2, 4), (2, 2), (1, 4), (1, 2))),
    ],
)
def test_decode_capture_respects_native_seq_and_row_limits(
    graph_module: Any, max_seqs: int, max_rows: int, expected: tuple[tuple[int, int], ...]
) -> None:
    manager = _multi_batch_graph_manager(graph_module, max_seqs, max_rows)
    assert manager.decode_shapes == expected
