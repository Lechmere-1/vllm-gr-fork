# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""CPU contracts for lossless repeated-write corrections and private prefix pages."""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from vllm_gr.platforms.npu.input_batch import EagerInputBatch
from vllm_gr.platforms.npu.repeat_delta import (
    RepeatDeltas,
    _Delta,
    _Key,
    _packed_bytes,
    _Words,
)

pytestmark = [pytest.mark.l1, pytest.mark.cpu_test]


def test_delta_restores_bf16_words_across_overflow_and_signed_zero() -> None:
    # Include +/-0, both int8 boundaries, outliers and a NaN payload.
    src = torch.tensor([0, -32768, 128, 0, 129, 0, -32768, 32767], dtype=torch.int16)
    dst = torch.tensor([-32768, 0, 0, 127, 0, 128, 32767, -32768], dtype=torch.int16)
    base = src.clone().view(torch.bfloat16)
    delta = _Words.encode(base, dst.view(torch.bfloat16))
    assert torch.equal(delta.apply(base).view(torch.int16), dst)
    assert torch.equal(base.view(torch.int16), src)


def _cache() -> SimpleNamespace:
    # Five layers exercise both a full chunk and a partial final chunk.
    words = torch.arange(112, dtype=torch.int16).reshape(2, 7, 2, 1, 4)
    return SimpleNamespace(
        num_blocks=4,
        block_size=2,
        device=torch.device("cpu"),
        caches={i: (words + i).view(torch.bfloat16) for i in range(5)},
    )


_BATCH = EagerInputBatch(
    req_ids=("r",),
    token_ids=(9,),
    positions=(4,),
    query_start_loc=(0, 1),
    seq_lens=(5,),
    block_tables=((2, 1, 3),),
    slot_mapping=(6,),
    logits_indices=(0,),
)
_REQUEST = SimpleNamespace(req_id="r", prefill_token_ids=(1, 2, 3, 4, 9))


def test_cold_and_corrected_prefill_leave_original_pages_untouched() -> None:
    cache = _cache()
    store = RepeatDeltas(budget=512, page_offset=1, pages=2)
    before = [layer.view(torch.int16).clone() for layer in cache.caches.values()]
    cold, private, key = store.prepare(cache, _BATCH, _REQUEST, (1, 6, 0), 5, 4)
    assert key is not None and private == (5, 6)
    assert cold.block_tables == ((5, 6, 3),)
    assert cold.slot_mapping == (10, 11, 12, 13, 6)
    assert cold.token_ids == _REQUEST.prefill_token_ids
    assert cold.query_start_loc == (0, 5) and cold.logits_indices == (4,)
    for i, layer in cache.caches.items():
        layer[:, 5:7].view(torch.int16).copy_(before[i][:, [2, 1]] + 1)
    store.remember(cache, key)
    for layer in cache.caches.values():
        layer[:, 5:7].zero_()

    hot, private, pending = store.prepare(cache, _BATCH, _REQUEST, (1, 6, 0), 5, 4)
    assert pending is None and private == (5, 6)
    assert hot.block_tables == cold.block_tables
    assert hot.token_ids == _BATCH.token_ids and hot.slot_mapping == _BATCH.slot_mapping
    for i, layer in cache.caches.items():
        words = layer.view(torch.int16)
        assert torch.equal(words[:, :5], before[i][:, :5])
        assert torch.equal(words[:, 5:7], before[i][:, [2, 1]] + 1)

    # Reallocated physical pages can describe an entirely different history.
    _, _, another = store.prepare(cache, _BATCH, _REQUEST, (2, 6, 0), 5, 4)
    assert another is not None and another != key
    assert store.status()["hits"] == 1
    assert store.nbytes > 0
    _, _, reset = store.prepare(cache, _BATCH, _REQUEST, (3, 6, 1), 5, 4)
    assert reset is not None and not store.entries and store.nbytes == 0


@pytest.mark.parametrize("pages", [234, 235])  # type: ignore[misc]
def test_cold_prefill_at_correction_index_limit(pages: int) -> None:
    # Check the packed payload bound without allocating the multi-GiB KV pool.
    cached = pages * 128
    layer = torch.empty((2, 2 * pages + 2, 128, 8, 128), dtype=torch.bfloat16, device="meta")
    cache = SimpleNamespace(
        num_blocks=pages + 1, block_size=128, caches=dict.fromkeys(range(28), layer)
    )
    store = RepeatDeltas(budget=64 << 20, page_offset=1, pages=pages)
    batch = replace(
        _BATCH,
        positions=(cached,),
        seq_lens=(cached + 1,),
        block_tables=(tuple(range(pages + 1)),),
        slot_mapping=(cached,),
    )
    request = SimpleNamespace(req_id="r", prefill_token_ids=tuple(range(cached)) + (9,))
    source = (1, cached + 2, 0)
    full, private, key = store.prepare(cache, batch, request, source, 5, cached)
    first = cache.num_blocks + 1
    assert private == tuple(range(first, first + pages))
    assert full.block_tables == (private + (pages,),)
    assert full.slot_mapping == tuple(range(first * 128, first * 128 + cached)) + (cached,)
    assert full.token_ids == request.prefill_token_ids
    assert full.query_start_loc == (0, cached + 1) and full.logits_indices == (cached,)
    assert (key is None) == (pages == 235)
    assert store.bypasses == int(pages == 235) and not store.entries

    invalid = replace(batch, block_tables=((cache.num_blocks,) + batch.block_tables[0][1:],))
    with pytest.raises(ValueError, match="page layout"):
        store.prepare(cache, invalid, request, source, 5, cached)


def test_packed_bytes_charge_large_pool_tails_per_allocation() -> None:
    mib = 1 << 20
    assert _packed_bytes(260, 1056) == 2048
    # After A2 padding the exact small-pool limit still uses 512-byte bins.
    assert _packed_bytes(mib - 32, mib - 32) == 2 * mib
    # Both offsets and payload can cross the pool boundary independently.
    assert _packed_bytes(mib - 28, mib) == 4 * mib + 1024
    charge = _packed_bytes(4097 * 4, 11 * mib)
    assert charge == 12 * mib + 34 * 512
    store = RepeatDeltas(12 * mib, page_offset=1, pages=1)
    store.publish(_Key(0, 144, 256, (0,)), _Delta(0, (), charge))
    assert store.bypasses == 1 and not store.entries


def test_reserve_large_pool_tails_for_both_tile_tables() -> None:
    mib = 1 << 20
    store = RepeatDeltas(256 * mib, page_offset=1, pages=64)
    # At 1 GiB of history, the size array and the active tile table both
    # exceed the small pool once padded, independently of the payload.
    staging = store.reserved_bytes(524288, 32) - 2 * store.budget
    assert staging >= 4 * mib + 1024


def test_repeated_publication_and_replacement_charge_only_resident_bytes() -> None:
    store = RepeatDeltas(budget=200, page_offset=1, pages=2)
    first = _Key(1, 6, 5, (2, 1))
    second = replace(first, serial=2)
    small = _Delta(1, (), 80)
    large = _Delta(0, (), 160)
    store.publish(first, small)
    store.publish(first, small)
    assert store.fills == 1 and store.nbytes == 80
    assert store.nbytes == sum(entry.nbytes for entry in store.entries.values())
    store.publish(second, large)
    assert list(store.entries) == [second] and store.evictions == 1
    assert store.nbytes == sum(entry.nbytes for entry in store.entries.values()) == 160
    store.publish(second, small)
    store.publish(first, small)
    assert list(store.entries) == [second, first] and store.evictions == 1
    assert store.nbytes == sum(entry.nbytes for entry in store.entries.values()) == 160


def test_delta_byte_budget_lru_bypass_and_clear() -> None:
    cache = _cache()
    for layer in cache.caches.values():
        layer[:, 5:7].view(torch.int16).copy_(layer[:, [2, 1]].view(torch.int16) + 1)
    size = sum(layer[:, 5:7].numel() for layer in cache.caches.values())
    store = RepeatDeltas(budget=2 * size, page_offset=1, pages=2)
    for serial in (1, 2, 1, 3):
        _, _, key = store.prepare(cache, _BATCH, _REQUEST, (serial, 6, 0), 5, 4)
        if key is not None:
            store.remember(cache, key)
    assert [k.serial for k in store.entries] == [1, 3]
    assert store.nbytes == 2 * size and store.evictions == 1
    store.clear()
    assert not store.entries and store.nbytes == 0

    small = RepeatDeltas(budget=size - 1, page_offset=1, pages=2)
    _, _, key = small.prepare(cache, _BATCH, _REQUEST, (4, 6, 0), 5, 4)
    small.remember(cache, key)
    assert small.bypasses == 1 and not small.entries and small.nbytes == 0


def test_direct_prefix_requires_matching_words_in_every_layer() -> None:
    cache = _cache()
    store = RepeatDeltas(budget=512, page_offset=1, pages=2)
    assert store.reserved_bytes(32, 5) >= store.budget
    assert RepeatDeltas(0, 1, 0).reserved_bytes(32, 5) == 0
    for layer in cache.caches.values():
        layer[:, 5:7].copy_(layer[:, [2, 1]])
    last = cache.caches[4].view(torch.int16)
    last[1, 6, 0, 0, 0] += 1
    for serial, expected in ((1, (2, 6)), (2, (5, 6))):
        _, _, key = store.prepare(cache, _BATCH, _REQUEST, (serial, 6, 0), 5, 4)
        store.remember(cache, key)
        batch, pages, pending = store.prepare(cache, _BATCH, _REQUEST, (serial, 6, 0), 5, 4)
        assert pages == expected and batch.block_tables == (expected + (3,),)
        assert pending is None
        last[0, 5, 0, 0, 0] += 1


def test_parallel_compile_joins_before_capture_and_propagates_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from threading import Event

    started, model_done = Event(), Event()
    cache = _cache()
    cache.device = SimpleNamespace(type="npu")
    store = RepeatDeltas(budget=512, page_offset=1, pages=2)
    calls: list[tuple[int, int]] = []

    def compile_only(device: object, layers: int, span: int) -> None:
        calls.append((layers, span))
        started.set()
        assert model_done.wait(5)
        if len(calls) == 1:
            raise ValueError("injected failure")

    def model() -> None:
        assert started.wait(5)
        model_done.set()

    monkeypatch.setattr(store, "precompile", compile_only)
    with pytest.raises(ValueError, match="injected failure"):
        store.warm_with_model(cache, lambda cb: cb(), model)
    assert not store.compiled
    store.warm_with_model(cache, lambda cb: cb(), model)
    store.warm_with_model(cache, lambda cb: cb(), model)
    assert store.compiled and calls == [(5, 8), (5, 8)]


def test_disabled_corrections_do_not_compile_or_require_cache() -> None:
    calls: list[str] = []
    store = RepeatDeltas(0, 0, 0)
    store.warm_with_model(None, lambda cb: cb(), lambda: calls.append("model"))
    assert calls == ["model"] and not store.compiled
