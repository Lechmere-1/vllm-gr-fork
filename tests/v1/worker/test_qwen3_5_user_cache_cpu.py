# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Checkpoint ownership and graph input isolation for hybrid Beam."""

from collections.abc import Callable
from dataclasses import replace
from typing import TypeVar

import pytest
import torch

from vllm_gr.platforms.npu.qwen3_5.user_cache import (
    GraphHistory,
    History,
    HybridUserCache,
    checkpoint_length,
)
from vllm_gr.user_kv import UserKVRef, history_token_digest

_Test = TypeVar("_Test", bound=Callable[..., None])
_parametrize: Callable[..., Callable[[_Test], _Test]] = pytest.mark.parametrize

pytestmark = [pytest.mark.cpu_test, pytest.mark.l1]


def _ref(uid: str) -> UserKVRef:
    return UserKVRef(uid, "v1", 64, history_token_digest(range(64)), "populate")


def _save(cache: HybridUserCache, uid: str, prompt_length: int = 80) -> History:
    pair = (torch.ones(64), torch.ones(64))
    entry = cache.stage(_ref(uid), None, prompt_length, {"linear": pair}, {"full": pair})
    cache.finish(success=True)
    return entry


def test_hbm_limits_and_staging_reservation(monkeypatch: pytest.MonkeyPatch) -> None:
    users = "GR_QWEN3_5_USER_KV_MAX_USERS"
    budget = "GR_QWEN3_5_USER_KV_MAX_BYTES"
    monkeypatch.delenv(users, raising=False)
    monkeypatch.delenv(budget, raising=False)
    cache = HybridUserCache.from_env()
    assert (cache.max_users, cache.max_bytes) == (4, 128 << 20)
    assert cache.reservation_bytes == 256 << 20

    monkeypatch.setenv(users, "3")
    monkeypatch.setenv(budget, "4096")
    cache = HybridUserCache.from_env()
    stats = cache.stats()
    assert (stats["max_users"], stats["max_bytes"]) == (3, 4096)
    assert cache.reservation_bytes == 8192
    assert stats["resident_bytes"] == stats["pending_bytes"] == stats["peak_bytes"] == 0


@_parametrize("limit", ["MAX_USERS", "MAX_BYTES"])
@_parametrize("value", ["0", "-1", "1.5", "bad"])
def test_hbm_limits_require_positive_integers(
    monkeypatch: pytest.MonkeyPatch, limit: str, value: str
) -> None:
    monkeypatch.setenv("GR_QWEN3_5_USER_KV_MAX_USERS", "4")
    monkeypatch.setenv("GR_QWEN3_5_USER_KV_MAX_BYTES", "4096")
    monkeypatch.setenv(f"GR_QWEN3_5_USER_KV_{limit}", value)
    with pytest.raises(ValueError):
        HybridUserCache.from_env()


def test_publish_requires_worker_success_and_matching_owner() -> None:
    cache = HybridUserCache(max_users=1, max_bytes=1024)
    previous = _save(cache, "a")
    ref = replace(_ref("a"), history_version="v2")
    owner = ("session", 7)
    pair = (torch.ones(64), torch.zeros(64))
    staged = cache.stage(ref, None, 81, {"linear": pair}, {"full": pair}, owner=owner)
    assert not cache.resolve(owner, publish=True)
    assert not cache.reset()
    cache.finish(success=True)
    assert not cache.reset()
    for stale in (("session", 6), ("other", 7)):
        assert not cache.resolve(stale, publish=True)
        assert not cache.resolve(stale, publish=False)
    assert cache.lookup(replace(_ref("a"), operation="reuse"), None, 80) is previous
    assert cache.lookup(replace(ref, operation="reuse"), None, 81) is None
    stats = cache.stats()
    assert stats["resident_bytes"] == previous.nbytes
    assert stats["pending_bytes"] == staged.nbytes
    assert stats["peak_bytes"] == previous.nbytes + staged.nbytes
    assert stats["publishes"] == 1 and stats["replacements"] == 0

    assert cache.resolve(owner, publish=True)
    assert cache.lookup(replace(ref, operation="reuse"), None, 81) is staged
    assert cache.lookup(replace(_ref("a"), operation="reuse"), None, 80) is None
    stats = cache.stats()
    assert stats["resident_users"] == 1 and stats["resident_bytes"] == staged.nbytes
    assert stats["pending_bytes"] == 0 and stats["peak_bytes"] == cache.reservation_bytes
    assert stats["publishes"] == 2 and stats["replacements"] == 1
    assert stats["resets"] == stats["evictions"] == 0


@_parametrize("abort", ["worker_failure", "cancel_before_ready", "cancel_after_ready"])
def test_discarded_write_cannot_be_published_by_a_later_request(abort: str) -> None:
    cache = HybridUserCache(max_users=1)
    original = _save(cache, "a")
    owner = ("session", 1)
    pair = (torch.ones(64), torch.zeros(64))
    cache.stage(_ref("b"), None, 80, {"linear": pair}, {"full": pair}, owner=owner)
    if abort == "worker_failure":
        cache.finish(success=False)
    else:
        if abort == "cancel_after_ready":
            cache.finish(success=True)
        cache.resolve(owner, publish=False)
    assert cache.pending is None and cache.stats()["pending_bytes"] == 0
    cache.finish(success=True)
    assert not cache.resolve(owner, publish=True)
    assert cache.entries[None, "a"] is original
    assert cache.stats()["evictions"] == 0 and cache.stats()["publishes"] == 1

    next_owner = ("session", 2)
    cache.stage(_ref("c"), None, 80, {"linear": pair}, {"full": pair}, owner=next_owner)
    cache.finish(success=True)
    assert not cache.resolve(owner, publish=True)
    assert cache.resolve(next_owner, publish=True)
    assert list(cache.entries) == [(None, "c")]
    assert cache.stats()["evictions"] == 1 and cache.stats()["publishes"] == 2


def test_idle_reset_releases_snapshots_but_preserves_routes_and_counters() -> None:
    cache = HybridUserCache(max_users=2)
    cache.suffix_routes = {1084: 1088, 1124: 1152}
    cache.prefix_classes = {1152: 1088}
    _save(cache, "a")
    _save(cache, "b")
    reuse = replace(_ref("a"), operation="reuse")
    assert cache.lookup(reuse, None, 80) is not None
    assert cache.lookup(reuse, None, 81) is None
    _save(cache, "c")
    _save(cache, "a", 81)
    before = cache.stats()
    assert (before["hits"], before["misses"], before["saved_tokens"]) == (1, 1, 64)
    assert (before["evictions"], before["replacements"], before["publishes"]) == (1, 1, 4)
    assert before["resident_users"] == 2 and before["resets"] == 0
    assert cache.reset()
    assert not cache.entries and cache.resident_bytes == 0
    assert cache.stats() == dict(before, resident_users=0, resident_bytes=0, resets=1)
    assert cache.suffix_routes == {1084: 1088, 1124: 1152}
    assert cache.prefix_classes == {1152: 1088}
    assert cache.lookup(reuse, None, 81) is None


def test_isolated_storage_and_failed_replacement() -> None:
    cache = HybridUserCache()
    ref = _ref("a")
    source = torch.arange(260.0).reshape(65, 4)
    pair = (source[:64], source[1:])
    saved = cache.stage(ref, "one", 80, {"linear": pair}, {"full": pair})
    reuse = replace(ref, operation="reuse")
    assert cache.lookup(reuse, "one", 80) is None
    source.zero_()
    cache.finish(success=True)
    assert cache.lookup(reuse, "one", 80) is saved
    assert saved.gdn["linear"][0][0, 1].item() == 1
    assert saved.gqa["full"][1][0, 0].item() == 4
    assert cache.lookup(reuse, "two", 80) is None
    assert cache.lookup(replace(reuse, uid="b"), "one", 80) is None
    assert cache.lookup(replace(reuse, history_version="v2"), "one", 80) is None
    with pytest.raises(ValueError, match="changed"):
        cache.lookup(replace(reuse, history_digest=history_token_digest([4, 6])), "one", 80)
    cache.stage(replace(ref, history_version="v2"), "one", 80, {"linear": pair}, {"full": pair})
    cache.finish(success=False)
    assert cache.lookup(reuse, "one", 80) is saved
    assert cache.pending is None
    assert cache.resident_bytes == saved.nbytes


def test_graph_inputs_refresh_on_user_or_generation_change() -> None:
    def make(uid: str, value: float) -> History:
        pair = (torch.full((64,), value), torch.full((64,), -value))
        return History(_ref(uid), 80, {"linear": pair}, {"full": pair})

    original = make("a", 1)
    slot = GraphHistory.prepare(None, original)
    left, right = slot.gdn["linear"][0], slot.gqa["full"][1]
    assert left.data_ptr() != original.gdn["linear"][0].data_ptr()
    for entry, expected in [(make("b", 2), 2), (original, 1), (make("a", 3), 3)]:
        assert GraphHistory.prepare(slot, entry) is slot
        assert left is slot.gdn["linear"][0] and right is slot.gqa["full"][1]
        assert left.eq(expected).all() and right.eq(-expected).all()
        assert original.gdn["linear"][0].eq(1).all()
    assert GraphHistory.prepare(slot, replace(original, prompt_length=81)) is not slot
    assert GraphHistory.prepare(slot, replace(original, projections={})) is not slot


def test_failed_refresh_invalidates_graph_inputs() -> None:
    cache = HybridUserCache()
    _save(cache, "a")
    original = cache.entries[None, "a"]
    slot = GraphHistory.prepare(None, original)
    bad = replace(original, gdn={"linear": (torch.zeros(64), torch.zeros(64))}, gqa={})
    with pytest.raises(ValueError, match="layers changed"):
        GraphHistory.prepare(slot, bad)
    assert slot.generation is None
    assert GraphHistory.prepare(slot, original).gdn["linear"][0].eq(1).all()


def test_hit_promotes_both_parts_for_eviction() -> None:
    cache = HybridUserCache(max_users=2)
    _save(cache, "a")
    _save(cache, "b")
    assert cache.lookup(replace(_ref("a"), operation="reuse"), None, 80) is not None
    _save(cache, "c")
    assert list(cache.entries) == [(None, "a"), (None, "c")]
    assert cache.lookup(replace(_ref("b"), operation="reuse"), None, 80) is None
    assert cache.resident_bytes == 2048


def test_incomplete_or_oversized_snapshot_does_not_replace_live_entry() -> None:
    cache = HybridUserCache(max_bytes=1024)
    _save(cache, "a")
    pair = (torch.ones(64, 2), torch.ones(64, 2))
    with pytest.raises(ValueError, match="boundary"):
        cache.stage(_ref("b"), None, 80, {"linear": pair}, {})
    with pytest.raises(ValueError, match="budget"):
        cache.stage(_ref("b"), None, 80, {"linear": pair}, {"full": pair})
    assert cache.pending is None
    assert list(cache.entries) == [(None, "a")]
    _save(cache, "c")
    assert list(cache.entries) == [(None, "c")]
    assert cache.resident_bytes == 1024


def test_shape_miss_keeps_the_compatible_snapshot() -> None:
    cache = HybridUserCache()
    _save(cache, "a")
    reuse = replace(_ref("a"), operation="reuse")
    assert cache.lookup(reuse, None, 65) is None
    assert (cache.misses, cache.hits, cache.saved_tokens) == (1, 0, 0)
    assert cache.lookup(reuse, None, 80) is not None
    assert (cache.misses, cache.hits, cache.saved_tokens) == (1, 1, 64)


def test_only_successful_population_replaces_the_users_snapshot() -> None:
    cache = HybridUserCache(max_users=1)
    reuse = replace(_ref("a"), operation="reuse")
    short = _save(cache, "a", 80)
    pair = (torch.ones(64), torch.ones(64))
    cache.stage(_ref("a"), None, 81, {"linear": pair}, {"full": pair})
    assert cache.lookup(reuse, None, 81) is None
    assert cache.lookup(reuse, None, 80) is short
    cache.finish(success=False)
    assert cache.entries[None, "a"] is short
    assert cache.resident_bytes == short.nbytes

    long = _save(cache, "a", 81)
    assert cache.lookup(reuse, None, 80) is None
    assert cache.lookup(reuse, None, 81) is long
    assert cache.resident_bytes == long.nbytes
    replacement = _save(cache, "a", 80)
    assert replacement.generation is not short.generation
    assert cache.lookup(reuse, None, 80) is replacement
    assert cache.lookup(reuse, None, 81) is None
    assert len(cache.entries) == 1
    assert cache.resident_bytes == replacement.nbytes
    assert (cache.misses, cache.hits, cache.saved_tokens) == (3, 3, 192)


def test_history_validation_and_atomic_version_change_across_shapes() -> None:
    cache = HybridUserCache()
    _save(cache, "a", 80)
    long = _save(cache, "a", 81)
    ref = _ref("a")
    reuse = replace(ref, operation="reuse")
    changed = replace(ref, history_digest=history_token_digest(range(1, 65)))
    pair = (torch.ones(64), torch.ones(64))
    with pytest.raises(ValueError, match="changed"):
        cache.lookup(replace(changed, operation="reuse"), None, 82)
    with pytest.raises(ValueError, match="changed"):
        cache.stage(changed, None, 82, {"linear": pair}, {"full": pair})

    new = replace(changed, history_version="v2")
    new_reuse = replace(new, operation="reuse")
    for success in (False, True):
        saved = cache.stage(new, None, 82, {"linear": pair}, {"full": pair})
        assert cache.lookup(reuse, None, 80) is None
        assert cache.lookup(reuse, None, 81) is long
        assert cache.lookup(new_reuse, None, 82) is None
        cache.finish(success=success)
        if not success:
            assert cache.lookup(reuse, None, 81) is long
            assert cache.resident_bytes == long.nbytes
    assert cache.resident_bytes == saved.nbytes
    for length in (80, 81):
        assert cache.lookup(reuse, None, length) is None
        assert cache.lookup(new_reuse, None, length) is None
    assert cache.lookup(reuse, None, 82) is None
    assert cache.lookup(new_reuse, None, 82) is saved


def test_replacement_charges_only_new_bytes_and_evicts_least_recent_user() -> None:
    cache = HybridUserCache(max_users=3, max_bytes=3072)
    a, b = (replace(_ref(uid), operation="reuse") for uid in ("a", "b"))
    short = _save(cache, "a", 80)
    _save(cache, "b", 80)
    _save(cache, "c", 80)
    assert cache.lookup(a, None, 80) is short
    assert cache.lookup(b, None, 81) is None
    assert list(cache.entries) == [(None, "b"), (None, "c"), (None, "a")]

    pair = (torch.ones(64, 2), torch.ones(64, 2))
    large = cache.stage(_ref("c"), None, 81, {"linear": pair}, {"full": pair})
    cache.finish(success=True)
    assert list(cache.entries) == [(None, "a"), (None, "c")]
    assert cache.entries[None, "c"] is large
    assert cache.resident_bytes == short.nbytes + large.nbytes == 3072
    assert cache.lookup(b, None, 80) is None
    assert cache.lookup(a, None, 80) is short

    _save(cache, "c", 82)
    assert cache.resident_bytes == 2048
    _save(cache, "d")
    assert list(cache.entries) == [(None, "a"), (None, "c"), (None, "d")]
    _save(cache, "e")
    assert list(cache.entries) == [(None, "c"), (None, "d"), (None, "e")]
    assert cache.resident_bytes == 3072
    assert cache.lookup(a, None, 80) is None


def test_incomplete_chunk_is_replayed() -> None:
    ref = replace(_ref("a"), history_length=127, history_digest=history_token_digest(range(127)))
    assert checkpoint_length(ref) == 64
    assert checkpoint_length(replace(ref, history_length=63)) == 0
    cache = HybridUserCache()
    pair = (torch.ones(64), torch.ones(64))
    cache.stage(ref, None, 128, {"linear": pair}, {"full": pair})
    cache.finish(success=True)
    assert cache.lookup(replace(ref, operation="reuse"), None, 128) is not None
    assert cache.saved_tokens == 64


def test_project_rows_keeps_cold_geometry_and_discards_padding() -> None:
    from types import SimpleNamespace

    from vllm_gr.platforms.npu.qwen3_5.projections import project_rows

    original = torch.arange(32.0).view(8, 4)
    state = SimpleNamespace(initial=SimpleNamespace(length=6))

    def by_row(x: torch.Tensor) -> torch.Tensor:
        assert x.shape == original.shape
        return x + torch.arange(x.shape[0]).view(-1, 1)

    tail = project_rows(state, original[6:], by_row)
    torch.testing.assert_close(tail, by_row(original)[6:], rtol=0, atol=0)


def test_verified_suffix_never_projects_the_history() -> None:
    from types import SimpleNamespace

    from vllm_gr.platforms.npu.qwen3_5.projections import project_rows

    hidden = torch.randn(5, 4)
    weight = torch.randn(8, 4)
    state = SimpleNamespace(initial=SimpleNamespace(length=1024, projections={}))

    def project(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        assert x is hidden
        return x @ w.T

    torch.testing.assert_close(
        project_rows(state, hidden, project, weight), hidden @ weight.T, rtol=0, atol=0
    )
    assert project_rows(state, hidden, lambda x: x) is hidden
    state.initial.projections[(4, 8)] = project
    torch.testing.assert_close(
        project_rows(state, hidden, None, weight), hidden @ weight.T, rtol=0, atol=0
    )


@_parametrize("k", [1024, 2048, 3584])
def test_detect_block_order_and_reject_unknown_signature(k: int) -> None:
    from vllm_gr.platforms.npu.qwen3_5.suffix_projection import _decode, _markers

    blocks = k // 256
    markers = _markers(k)[:, ::256].float()
    for stride in (1, 2):
        for direction in (1, -1):
            for start in range(0, blocks, stride):
                order = [
                    (start + direction * (i // stride) * stride + i % stride) % blocks
                    for i in range(blocks)
                ]
                value = torch.zeros(16)
                for j in order:
                    value += markers[:, j]
                plan = _decode(value.repeat(4), k, 64)
                assert plan.block_n == 64
                assert plan.indices.tolist() == [order]
    assert _decode(torch.full((32,), -1.0), k, 32) is None


def test_nonuniform_rows_retain_padded_path(monkeypatch: pytest.MonkeyPatch) -> None:
    from vllm_gr.platforms.npu.qwen3_5 import suffix_projection

    def change_first_row(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        y = x.new_zeros((x.shape[0], w.shape[0]))
        if x.shape[0] == 66:
            y[-2, 0] = 1
        return y

    monkeypatch.setattr(suffix_projection, "linear", change_first_row)
    assert suffix_projection.plan_projections.__wrapped__(torch.device("cpu"), 66, 2) is None


def test_dense_check_can_veto_an_apparent_match(monkeypatch: pytest.MonkeyPatch) -> None:
    from vllm_gr.platforms.npu.qwen3_5 import suffix_projection

    calls = []

    def spurious_match(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        calls.append(x.shape[0])
        y = x.new_zeros((x.shape[0], w.shape[0]))
        if len(calls) == 4:
            y[-1, 0] = 1
        return y

    monkeypatch.setattr(suffix_projection, "linear", spurious_match)
    assert suffix_projection.plan_projections.__wrapped__(torch.device("cpu"), 66, 2) is None
    assert len(calls) == 4


def test_prefill_bucket_refreshes_inputs_and_masks_only_padding() -> None:
    from vllm_gr.platforms.npu.qwen3_5.bucket_prefill import BucketPrefill

    positions = torch.arange(8)
    ids = positions.int() + 10
    bucket = BucketPrefill(len(ids), ids, positions)
    names = ("ids", "positions", "padding", "window")
    addresses = {name: getattr(bucket, name).data_ptr() for name in names}
    for length in (8, 5, 7):
        bucket.update(ids[:length], positions[:length])
        assert all(getattr(bucket, name).data_ptr() == ptr for name, ptr in addresses.items())
        assert torch.equal(bucket.ids[:length], ids[:length])
        assert torch.equal(bucket.positions[:length], positions[:length])
        assert not bucket.ids[length:].any() and not bucket.positions[length:].any()
        assert torch.equal(bucket.window, positions[length - 3 : length])
        for shape in ((8, 2), (1, 8, 2)):
            value = torch.ones(shape)
            expected = value.clone()
            expected[..., length:, :] = 0
            assert torch.equal(bucket.mask(value), expected)
            assert value.eq(1).all()


def test_prefill_bucket_restore_trims_request_without_shortening_graph_history() -> None:
    from types import SimpleNamespace

    from vllm_gr.platforms.npu.qwen3_5.bucket_prefill import BucketPrefill

    class State:
        def restore(self, history: dict[str, tuple[torch.Tensor, torch.Tensor]]) -> None:
            self.prefix_kv = history

    rows = torch.arange(16).view(8, 2)
    entry = SimpleNamespace(history={"full": (rows, -rows)}, output=rows + 10)
    state = State()
    for length in (5, 8):
        hidden = BucketPrefill.restore(state, entry, length)
        assert torch.equal(hidden, entry.output[length - 1 : length])
        k, v = state.prefix_kv["full"]
        assert torch.equal(k, rows[:length]) and torch.equal(v, -rows[:length])
        assert entry.history["full"][0] is rows


def test_prefill_bucket_unbinds_on_capture_failure() -> None:
    from types import SimpleNamespace

    from vllm_gr.platforms.npu.qwen3_5.bucket_prefill import BucketPrefill

    positions = torch.arange(5)
    bucket = BucketPrefill(8, positions.int(), positions)
    state = SimpleNamespace(rows=5, total_rows=5, prefill_bucket=None)
    with pytest.raises(RuntimeError, match="capture failed"), bucket.bind(state):
        assert state.rows == state.total_rows == bucket.capacity
        assert state.prefill_bucket is bucket
        raise RuntimeError("capture failed")
    assert state.rows == state.total_rows == 5
    assert state.prefill_bucket is None


def test_startup_buckets_fit_context_and_graph_budget() -> None:
    from vllm_gr.config.models import DEFAULT_PREFILL_TOKEN_BUCKETS
    from vllm_gr.platforms.npu.qwen3_5.bucket_prefill import startup_buckets

    common = (1080, 1088, 1120, 1152, 1200, 1216)
    assert startup_buckets(DEFAULT_PREFILL_TOKEN_BUCKETS, 2048) == common
    assert startup_buckets(DEFAULT_PREFILL_TOKEN_BUCKETS, 1120) == common[:3]
    assert startup_buckets(None, 2048) == ()
    assert startup_buckets((1, 2, 512, 768, 1024), 800) == (512, 768)
    assert startup_buckets((*common, 1280), 2048) == common


def test_startup_routes_respect_chunk_and_probe(monkeypatch: pytest.MonkeyPatch) -> None:
    from vllm_gr.platforms.npu.qwen3_5 import bucket_prefill

    def compatible(device: torch.device, actual: int, capacity: int) -> bool:
        assert (actual - 1) // 64 == (capacity - 1) // 64
        return actual != 1030 and (actual, capacity) != (1031, 1088)

    monkeypatch.setattr(bucket_prefill, "compatible_rows", compatible)
    routes = bucket_prefill.startup_routes(torch.device("cpu"), (1080, 1088, 1152))
    assert 1030 not in routes
    assert routes[1031] == 1080
    assert routes[1025] == routes[1088] == 1088
    assert routes[1089] == routes[1152] == 1152
    assert 1024 not in routes and 1153 not in routes


@_parametrize("expected", [1080, None])
def test_select_releases_probes_but_reuses_decisions(
    monkeypatch: pytest.MonkeyPatch, expected: int | None
) -> None:
    from vllm_gr.platforms.npu.qwen3_5 import bucket_prefill as policy

    device = torch.device("cpu")
    probed: list[int] = []

    def reductions(device: torch.device, left: int, right: int, rows: int) -> bool:
        policy._weights(512, 16, device)
        probed.append(right)
        return right == expected

    monkeypatch.setattr(policy, "_same_reductions", reductions)
    policy.compatible_rows.cache_clear()
    policy._weights.cache_clear()
    try:
        for _ in range(2):
            assert policy.BucketPrefill.select(device, 1079, 1088) == expected
            assert policy._weights.cache_info().currsize == 0
            assert probed == [1088, 1080]
    finally:
        policy.compatible_rows.cache_clear()
        policy._weights.cache_clear()


def test_select_clears_probes_on_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    from vllm_gr.platforms.npu.qwen3_5 import bucket_prefill as policy

    def fail(device: torch.device, left: int, right: int, rows: int) -> bool:
        policy._weights(512, 16, device)
        raise RuntimeError("probe failed")

    monkeypatch.setattr(policy, "_same_reductions", fail)
    policy.compatible_rows.cache_clear()
    policy._weights.cache_clear()
    try:
        with pytest.raises(RuntimeError, match="probe failed"):
            policy.BucketPrefill.select(torch.device("cpu"), 1087, 1088)
        assert policy._weights.cache_info().currsize == 0
        assert policy.compatible_rows.cache_info().currsize == 0
    finally:
        policy.compatible_rows.cache_clear()
        policy._weights.cache_clear()


def test_unverified_padding_near_2048_keeps_exact_length() -> None:
    from vllm_gr.platforms.npu.qwen3_5.bucket_prefill import (
        compatible_rows,
        startup_routes,
    )

    device = torch.device("cpu")
    assert not compatible_rows(device, 2047, 2048)
    assert compatible_rows(device, 2048, 2048)
    assert startup_routes(device, (2048,)) == {2048: 2048}


def test_suffix_bucket_reuse_requires_verified_shape_and_same_user_history() -> None:
    cache = HybridUserCache()
    cache.suffix_routes = {1025: 1080, 1040: 1080, 1080: 1080, 1088: 1088}
    ref = UserKVRef("a", "v1", 1024, history_token_digest(range(1024)), "populate")
    reuse = replace(ref, operation="reuse")
    pair = (torch.zeros(1024), torch.ones(1024))
    saved = cache.stage(ref, "one", 1040, {"linear": pair}, {"full": pair})
    cache.finish(success=True)

    assert cache.lookup(reuse, "one", 1040) is saved
    assert cache.lookup(reuse, "one", 1025) is None
    assert cache.lookup(reuse, "one", 1025, allow_bucket=True) is saved
    assert cache.lookup(reuse, "one", 1088, allow_bucket=True) is None
    assert cache.lookup(reuse, "one", 1081, allow_bucket=True) is None
    assert cache.lookup(reuse, "two", 1025, allow_bucket=True) is None
    assert cache.lookup(replace(reuse, uid="b"), "one", 1025, allow_bucket=True) is None
    v2 = replace(reuse, history_version="v2")
    assert cache.lookup(v2, "one", 1025, allow_bucket=True) is None
    assert (cache.hits, cache.misses, cache.saved_tokens) == (2, 6, 2048)
    changed = replace(reuse, history_digest=history_token_digest(range(1, 1025)))
    with pytest.raises(ValueError, match="changed"):
        cache.lookup(changed, "one", 1025, allow_bucket=True)

    replacement = cache.stage(ref, "one", 1080, {"linear": pair}, {"full": pair})
    cache.finish(success=True)
    assert replacement.generation is not saved.generation
    assert cache.resident_bytes == replacement.nbytes
    assert cache.lookup(reuse, "one", 1040, allow_bucket=True) is replacement
    assert cache.lookup(reuse, "one", 1040) is None


def test_suffix_layout_calibrates_the_prefix_without_merging_physical_graphs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from vllm_gr.platforms.npu.qwen3_5 import bucket_prefill as policy

    def reductions(device: torch.device, left: int, right: int, rows: int) -> bool:
        assert left <= right
        if rows != 1024:
            assert (left, right, rows) == (1081, 1082, 1081)
            return False
        return (left, right) in {(1088, 1152), (1080, 1082)}

    monkeypatch.setattr(policy, "_same_reductions", reductions)
    source = {1088: 1088, 1110: 1152, 1206: 1216}
    policy.compatible_rows.cache_clear()
    try:
        caps, routes, groups = policy.suffix_layout(
            torch.device("cpu"), policy.COMMON_PREFILL_BUCKETS, source
        )
    finally:
        policy.compatible_rows.cache_clear()
    assert 1082 in caps
    assert routes == {**source, 1082: 1082}
    assert groups == {1082: 1080, 1152: 1088}
    assert 1216 not in groups
    assert routes[1110] == 1152


def test_compatible_prefix_uses_one_snapshot_across_buckets_per_namespace() -> None:
    cache = HybridUserCache()
    cache.suffix_routes = {1040: 1080, 1084: 1088, 1124: 1152, 1157: 1216}
    cache.prefix_classes = {1152: 1088, 1216: 1088}
    ref = UserKVRef("a", "v1", 1024, history_token_digest(range(1024)), "populate")
    reuse = replace(ref, operation="reuse")
    pair = (torch.zeros(1024), torch.ones(1024))
    saved = cache.stage(ref, "one", 1084, {"linear": pair}, {"full": pair})
    cache.finish(success=True)
    other = cache.stage(ref, "two", 1040, {"linear": pair}, {"full": pair})
    cache.finish(success=True)

    assert cache.lookup(reuse, "one", 1124) is None
    assert cache.lookup(reuse, "one", 1124, allow_bucket=True) is saved
    assert cache.lookup(reuse, "one", 1157, allow_bucket=True) is saved
    assert cache.lookup(reuse, "one", 1040, allow_bucket=True) is None
    assert cache.lookup(reuse, "two", 1124, allow_bucket=True) is None
    assert cache.resident_bytes == saved.nbytes + other.nbytes

    replacement = cache.stage(ref, "one", 1124, {"linear": pair}, {"full": pair})
    cache.finish(success=True)
    assert cache.lookup(reuse, "one", 1084) is None
    assert cache.lookup(reuse, "one", 1084, allow_bucket=True) is replacement
    assert cache.lookup(reuse, "one", 1157, allow_bucket=True) is replacement
    assert cache.lookup(reuse, "two", 1040) is other
    assert cache.resident_bytes == replacement.nbytes + other.nbytes
    assert len(cache.entries) == 2


def test_cross_length_reuse_requires_both_routes_even_for_representative() -> None:
    cache = HybridUserCache()
    cache.prefix_classes = {1152: 1088}
    ref = UserKVRef("a", "v1", 1024, history_token_digest(range(1024)), "populate")
    reuse = replace(ref, operation="reuse")
    pair = (torch.zeros(1024), torch.ones(1024))
    saved = cache.stage(ref, None, 1088, {"linear": pair}, {"full": pair})
    cache.finish(success=True)
    for routes in ({}, {1088: 1088}, {1152: 1152}):
        cache.suffix_routes = routes
        assert cache.lookup(reuse, None, 1088, allow_bucket=True) is saved
        assert cache.lookup(reuse, None, 1152, allow_bucket=True) is None
        assert cache.lookup(reuse, None, 1081, allow_bucket=True) is None


def test_suffix_window_and_restored_kv_use_different_offsets() -> None:
    from types import SimpleNamespace

    from vllm_gr.platforms.npu.qwen3_5.bucket_prefill import SuffixBucket

    class State:
        initial = SimpleNamespace(length=1024)

        def restore(self, history: dict[str, tuple[torch.Tensor, torch.Tensor]]) -> None:
            self.prefix_kv = history

    positions = torch.arange(1024, 1080)
    ids = positions.int()
    rows = torch.arange(1080)
    entry = SimpleNamespace(history={"full": (rows, -rows)}, output=ids)
    state = State()
    bucket = SuffixBucket(56, ids, positions)
    for n in (56, 1, 2, 5):
        bucket.update(ids[:n], positions[:n])
        assert torch.equal(bucket.positions[:n], positions[:n])
        assert bucket.window.tolist() == [n, n + 1, n + 2]
        assert bucket.padding.sum() == 56 - n
        assert bucket.restore(state, entry, n).item() == 1024 + n - 1
        assert state.prefix_kv["full"][0].numel() == 1024 + n


def test_suffix_bucket_does_not_extend_to_other_history_lengths() -> None:
    cache = HybridUserCache()
    cache.suffix_routes = {1025: 1080, 1040: 1080}
    saved = _save(cache, "a", 1040)
    reuse = replace(_ref("a"), operation="reuse")
    assert cache.lookup(reuse, None, 1025, allow_bucket=True) is None
    assert cache.lookup(reuse, None, 1040, allow_bucket=True) is saved


def test_graph_history_refresh_keeps_addresses_and_skips_unchanged_generation() -> None:
    pair = (torch.ones(64), torch.zeros(64))
    first = History(_ref("a"), 80, {"linear": pair}, {"full": pair})
    slot = GraphHistory.prepare(None, first)
    linear, full = slot.gdn["linear"][0], slot.gqa["full"][1]
    # A sentinel in the staging buffer detects a redundant copy on a repeat hit.
    linear.fill_(-1)
    slot.refresh(first)
    assert linear.eq(-1).all()
    next_pair = (torch.full((64,), 2.0), torch.full((64,), 3.0))
    second = History(_ref("b"), 81, {"linear": next_pair}, {"full": next_pair})
    slot.refresh(second)
    assert slot.generation is second.generation
    assert slot.gdn["linear"][0] is linear and slot.gqa["full"][1] is full
    assert linear.eq(2).all() and full.eq(3).all()


def test_extended_history_skips_unaffordable_warmup(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GR_QWEN3_5_USER_KV_ALL_SUFFIXES", raising=False)
    assert not HybridUserCache.from_env().all_suffixes
    monkeypatch.setenv("GR_QWEN3_5_USER_KV_ALL_SUFFIXES", "1")
    monkeypatch.setenv("GR_QWEN3_5_USER_KV_MAX_BYTES", str(56 << 20))
    assert not HybridUserCache.from_env().all_suffixes
    monkeypatch.setenv("GR_QWEN3_5_USER_KV_MAX_BYTES", str(64 << 20))
    assert HybridUserCache.from_env().all_suffixes
    monkeypatch.setenv("GR_QWEN3_5_USER_KV_MAX_BYTES", str(128 << 20))
    assert HybridUserCache.from_env().all_suffixes


@_parametrize("dtype", [torch.float32, torch.bfloat16])
def test_history_difference_preserves_bits_across_signed_byte_overflow(dtype: torch.dtype) -> None:
    from vllm_gr.platforms.npu.qwen3_5.history_delta import Difference

    def values(high: list[int], low: list[int]) -> torch.Tensor:
        words = torch.tensor(high, dtype=torch.int16)
        if dtype == torch.float32:
            words = torch.stack((torch.tensor(low, dtype=torch.int16), words), dim=1)
        return words.view(dtype).flatten()

    base = values([0, 0, 0, 0, 0, 512], [0, 0, 0, 0, 0, -1])
    target = values([-32768, -129, -128, 127, 128, 512], [0, -1, 2, -32768, 32767, 0])
    out = torch.empty_like(base)
    unchanged = Difference.encode(base, base)
    assert unchanged.nbytes == base.numel() * (base.element_size() - 2) + (base.numel() + 1) // 2
    changed = Difference.encode(base, target)
    assert changed.nbytes > unchanged.nbytes
    for delta, expected in ((changed, target), (unchanged, base)):
        delta.apply(base, out)
        assert torch.equal(out.view(torch.int16), expected.view(torch.int16))


def test_graph_history_switches_corrections_without_rebinding_or_mutating_source() -> None:
    from vllm_gr.platforms.npu.qwen3_5.history_delta import HistoryDelta
    from vllm_gr.platforms.npu.qwen3_5.user_cache import LayerPairs

    def layers(value: int, rows: int) -> tuple[LayerPairs, LayerPairs]:
        conv = torch.full((1, 3, 4), value, dtype=torch.bfloat16)
        matrix = torch.full((1, 2, 2, 2), value + 0.001, dtype=torch.float32)
        kv = torch.arange(rows * 2).reshape(rows, 1, 2).to(torch.bfloat16) + value
        return {"linear": (conv, matrix)}, {"full": (kv, -kv)}

    def tensors(state: History | GraphHistory) -> tuple[torch.Tensor, ...]:
        return (*state.gdn["linear"], *state.gqa["full"])

    ref = UserKVRef("a", "v1", 1024, history_token_digest(range(1024)), "populate")
    source = History(ref, 1088, *layers(1, 1024))
    original = [t.clone() for t in tensors(source)]
    slot = GraphHistory.prepare(None, source)
    addresses = [t.data_ptr() for t in tensors(slot)]
    first = HistoryDelta.encode(source, *layers(-2, 1080))
    second = HistoryDelta.encode(source, *layers(3, 1120))
    for correction, value in ((first, -2), (second, 3), (first, -2), (None, 1), (second, 3)):
        slot.refresh(source, correction=correction)
        expected = History(ref, 1088, *layers(value, 1024))
        assert [t.data_ptr() for t in tensors(slot)] == addresses
        for actual, wanted in zip(tensors(slot), tensors(expected), strict=True):
            assert torch.equal(actual.view(torch.int16), wanted.view(torch.int16))
    for current, saved in zip(tensors(source), original, strict=True):
        assert torch.equal(current.view(torch.int16), saved.view(torch.int16))


@_parametrize("dtype", [torch.float32, torch.bfloat16])
def test_odd_history_packs_nibble_and_byte_boundaries_losslessly(dtype: torch.dtype) -> None:
    from vllm_gr.platforms.npu.qwen3_5.history_delta import Difference

    high = torch.tensor(
        [-7, 7, -8, 8, -127, 127, -128, 128, -32768, 32767] + [1] * 117, dtype=torch.int16
    )
    orig = torch.zeros_like(high)
    orig[8:10] = high[8:10].flip(0)
    if dtype == torch.float32:
        low = torch.arange(high.numel(), dtype=torch.int16)
        orig = torch.stack((low, orig), dim=1)
        high = torch.stack((~low, high), dim=1)
    base, target = orig.view(dtype).flatten(), high.view(dtype).flatten()
    delta = Difference.encode(base, target)
    assert delta.overflow.numel() == 6 and delta.repair.numel() == 2
    assert delta.nbytes < base.numel() * (base.element_size() - 1)
    out = torch.empty_like(base)
    delta.apply(base, out)
    assert torch.equal(out.view(torch.int16), target.view(torch.int16))


def test_duplicate_extended_write_keeps_owner_barrier_and_rejects_stale_version() -> None:
    from types import SimpleNamespace

    cache = HybridUserCache()
    cache.all_suffixes = True
    cache.suffix_routes = {1080: 1080, 1088: 1088, 1120: 1120}
    ref = UserKVRef("a", "v1", 1024, history_token_digest(range(1024)), "populate")
    kv = torch.ones(1024, dtype=torch.bfloat16)
    gqa = {"full": (kv, kv)}
    gdn = {"linear": (kv[:3], torch.ones(4))}
    graph = SimpleNamespace(
        user_input=SimpleNamespace(update_history=lambda *_: None),
        graph=SimpleNamespace(replay=lambda: None),
        history=({}, gqa, {}, set(), gdn),
    )
    graphs = {1080: graph, 1120: graph}
    ids = torch.arange(1088)
    cache.stage(ref, None, 1088, gdn, gqa)
    cache.extend_pending(graphs, ids, ids)
    cache.finish(success=True)
    old = cache.entries[None, "a"]
    assert cache.extra_prefills == 2 and len(old.corrections) == 2

    owner = ("s", 1)
    assert cache.stage(ref, None, 1088, gdn, gqa, owner=owner) is old
    cache.extend_pending(graphs, ids, ids)
    assert cache.extra_prefills == 2 and cache.peak_bytes == old.nbytes
    assert not cache.resolve(owner, publish=True)
    cache.finish(success=True)
    assert not cache.resolve(("s", 0), publish=False)
    assert cache.resolve(owner, publish=False)
    assert cache.entries[None, "a"] is old and cache.publishes == 1

    assert cache.stage(ref, None, 1120, gdn, gqa) is old
    cache.extend_pending(graphs, ids, ids)
    assert cache.stats()["pending_bytes"] == 0 and cache.extra_prefills == 2
    cache.finish(success=True)
    assert cache.entries[None, "a"] is old and old.prompt_length == 1088
    assert cache.stage(ref, None, 1300, gdn, gqa) is not old
    cache.finish(success=False)

    fresh = replace(ref, history_version="v2")
    assert cache.stage(fresh, None, 1088, gdn, gqa) is not old
    cache.extend_pending(graphs, ids, ids)
    cache.finish(success=True)
    assert cache.extra_prefills == 4 and cache.entries[None, "a"].ref == fresh


@_parametrize("count", [0, 1, 13, 16])
def test_low_word_prefix_falls_back_without_aliasing(count: int) -> None:
    from vllm_gr.platforms.npu.qwen3_5.history_delta import Difference

    words = torch.arange(47 * 2, dtype=torch.int16).view(-1, 2)
    base = words.view(torch.float32).flatten()
    newer = words.clone()
    newer[:count, 0] = -32768
    newer[16:, 0] = 32767
    newer[7, 1] = -32768
    target = newer.view(torch.float32).flatten()
    expected = newer.clone()
    raw = Difference.encode(base, target)
    packed = Difference.encode(base, target, sparse_prefix=16)
    assert packed.nbytes <= raw.nbytes
    assert (packed.changed is not None) == (count < 15)
    newer.zero_()
    out = torch.empty_like(base)
    packed.apply(base, out)
    assert torch.equal(out.view(torch.int16), expected.flatten())


def _lazy_base(cache: HybridUserCache, uid: str = "a") -> History:
    from unittest.mock import Mock

    cache.all_suffixes = cache.lazy_corrections = True
    cache.suffix_routes = {n: n for n in (1082, 1088, 1120, 1152, 1200)}
    cache.prefix_classes = {1152: 1088, 1200: 1120}
    ref = UserKVRef(uid, "v1", 1024, history_token_digest(range(1024)), "populate")
    kv = torch.ones(1024, dtype=torch.bfloat16)
    gqa = {"full": (kv, kv)}
    gdn = {"linear": (kv[:3], torch.ones(4))}
    graph = Mock(history=({}, gqa, {}, set(), gdn))
    ids = torch.arange(1088)
    base = cache.stage(ref, "s", 1088, gdn, gqa)
    cache.extend_pending({1082: graph, 1120: graph}, ids, ids)
    cache.finish(success=True)
    graph.graph.replay.assert_not_called()
    assert not base.corrections and cache.extra_prefills == 0
    return base


def test_lazy_corrections_require_extended_reuse(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GR_QWEN3_5_USER_KV_MAX_BYTES", str(128 << 20))
    monkeypatch.setenv("GR_QWEN3_5_USER_KV_LAZY_CORRECTIONS", "1")
    monkeypatch.delenv("GR_QWEN3_5_USER_KV_ALL_SUFFIXES", raising=False)
    assert not HybridUserCache.from_env().lazy_corrections
    monkeypatch.setenv("GR_QWEN3_5_USER_KV_ALL_SUFFIXES", "1")
    assert HybridUserCache.from_env().lazy_corrections
    monkeypatch.setenv("GR_QWEN3_5_USER_KV_LAZY_CORRECTIONS", "invalid")
    assert not HybridUserCache.from_env().lazy_corrections
    monkeypatch.delenv("GR_QWEN3_5_USER_KV_LAZY_CORRECTIONS")
    assert not HybridUserCache.from_env().lazy_corrections


def test_lazy_reuse_fills_only_the_missing_family_after_success() -> None:
    cache = HybridUserCache()
    base = _lazy_base(cache)
    ref = replace(base.ref, operation="reuse")
    assert not cache.wants_correction(base.ref, "s", 1120)
    assert not cache.wants_correction(ref, "other", 1120)
    assert not cache.wants_correction(replace(ref, history_version="v2"), "s", 1120)
    assert not cache.wants_correction(ref, "s", 1300)
    assert not cache.wants_correction(ref, "s", 1152)
    assert cache.lookup(ref, "s", 1200, allow_bucket=True) is None
    assert cache.wants_correction(ref, "s", 1200)
    kv = torch.full((1024,), 2, dtype=torch.bfloat16)
    gqa = {"full": (kv, kv)}
    cache.stage_correction(ref, "s", 1200, base.gdn, gqa)
    assert not cache.reset()
    assert cache.entries["s", "a"] is base and not base.corrections
    cache.finish(success=False)
    assert cache.stats()["pending_bytes"] == 0 and cache.wants_correction(ref, "s", 1200)

    cache.stage_correction(ref, "s", 1200, base.gdn, gqa)
    pending_bytes = cache.stats()["pending_bytes"]
    kv.zero_()
    cache.finish(success=True)
    entry = cache.lookup(ref, "s", 1120, allow_bucket=True)
    assert entry is not None and set(entry.corrections) == {1120}
    assert pending_bytes == entry.corrections[1120].nbytes
    assert cache.resident_bytes == base.nbytes + pending_bytes
    assert not cache.wants_correction(ref, "s", 1200)
    assert cache.wants_correction(ref, "s", 1082)
    slot = GraphHistory.prepare(None, entry)
    slot.refresh(entry, entry.corrections[1120])
    assert slot.gqa["full"][0].eq(2).all() and entry.gqa["full"][0].eq(1).all()
    assert (cache.hits, cache.misses, cache.saved_tokens) == (1, 1, 1024)
    assert (cache.publishes, cache.replacements, cache.extra_prefills) == (1, 0, 0)


def test_lazy_populate_preserves_base_and_requires_owner_confirmation() -> None:
    cache = HybridUserCache()
    base = _lazy_base(cache)
    owner = ("session", 7)
    for publish in (False, True):
        cache.stage(base.ref, "s", 1120, base.gdn, base.gqa, owner=owner)
        assert not cache.resolve(owner, publish=True)
        cache.finish(success=True)
        assert cache.entries["s", "a"] is base and not base.corrections
        assert cache.resolve(owner, publish=publish)
    entry = cache.entries["s", "a"]
    assert entry.prompt_length == 1088 and set(entry.corrections) == {1120}
    assert entry.gdn["linear"][1] is base.gdn["linear"][1]


def test_lazy_correction_does_not_evict_another_user() -> None:
    cache = HybridUserCache()
    other = _lazy_base(cache, "other")
    base = _lazy_base(cache)
    cache.max_bytes = cache.resident_bytes
    ref = replace(base.ref, operation="reuse")
    cache.stage_correction(ref, "s", 1120, base.gdn, base.gqa)
    cache.finish(success=True)
    assert cache.entries["s", "other"] is other
    assert not cache.entries["s", "a"].corrections
    assert cache.evictions == 0 and cache.resident_bytes == cache.max_bytes


def test_lazy_budget_precheck_and_explicit_replacement(monkeypatch: pytest.MonkeyPatch) -> None:
    from unittest.mock import Mock

    from vllm_gr.platforms.npu.qwen3_5.history_delta import HistoryDelta

    cache = HybridUserCache()
    base = _lazy_base(cache)
    cache.max_bytes = cache.resident_bytes + base.minimum_correction_bytes() - 1
    encode = Mock(side_effect=AssertionError("insufficient headroom"))
    monkeypatch.setattr(HistoryDelta, "encode", encode)
    ref = replace(base.ref, operation="reuse")
    cache.stage_correction(ref, "s", 1120, base.gdn, base.gqa)
    assert cache.pending is None and cache.entries["s", "a"] is base
    cache.stage(base.ref, "s", 1120, base.gdn, base.gqa)
    cache.finish(success=True)
    assert cache.entries["s", "a"].prompt_length == 1120
    assert cache.lookup(ref, "s", 1120) is not None
    assert cache.budget_skips == 2
    encode.assert_not_called()


def test_lazy_fill_seeds_suffix_slot_and_invalidates_cancelled_generation() -> None:
    cache = HybridUserCache()
    base = _lazy_base(cache)
    ref = replace(base.ref, operation="reuse")
    slot = GraphHistory.prepare(None, base)
    for success in (False, True):
        words = torch.full((1024,), 3, dtype=torch.bfloat16)
        cache.stage_correction(ref, "s", 1120, base.gdn, {"full": (words, words)}, staging=slot)
        words.zero_()
        assert slot.gqa["full"][0].eq(3).all()
        cache.finish(success=success)
        if not success:
            slot.refresh(base)
            assert slot.gqa["full"][0].eq(1).all()
            assert not base.corrections
    entry = cache.entries["s", "a"]
    assert slot.generation is entry.corrections[1120].generation
    assert entry.gqa["full"][0].eq(1).all()


def test_joint_history_requires_explicit_enable(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GR_QWEN3_5_USER_KV_MAX_BYTES", str(128 << 20))
    monkeypatch.delenv("GR_QWEN3_5_USER_KV_LAZY_CORRECTIONS", raising=False)
    monkeypatch.setenv("GR_QWEN3_5_USER_KV_JOINT", "1")
    monkeypatch.delenv("GR_QWEN3_5_USER_KV_ALL_SUFFIXES", raising=False)
    assert not HybridUserCache.from_env().use_joint
    monkeypatch.setenv("GR_QWEN3_5_USER_KV_ALL_SUFFIXES", "1")
    assert HybridUserCache.from_env().use_joint
    monkeypatch.setenv("GR_QWEN3_5_USER_KV_LAZY_CORRECTIONS", "1")
    assert not HybridUserCache.from_env().use_joint
    monkeypatch.delenv("GR_QWEN3_5_USER_KV_LAZY_CORRECTIONS")
    monkeypatch.delenv("GR_QWEN3_5_USER_KV_JOINT")
    assert not HybridUserCache.from_env().use_joint


def test_joint_history_publish_cancel_and_repeat() -> None:
    from unittest.mock import Mock

    from vllm_gr.platforms.npu.qwen3_5.joint_history import HistoryFork
    from vllm_gr.platforms.npu.qwen3_5.user_cache import LayerPairs

    cache = HybridUserCache()
    cache.all_suffixes = cache.use_joint = True
    cache.suffix_routes = {n: n for n in (1082, 1088, 1120, 1152, 1200, 1216)}
    cache.prefix_classes = {1152: 1088, 1216: 1088, 1200: 1120}

    def layers(n: int) -> tuple[LayerPairs, LayerPairs]:
        kv = torch.full((1024,), n, dtype=torch.bfloat16)
        kv[:128] = 3
        if n:
            kv[128:256] = 4
        return {
            "first": (kv[:3], torch.ones(4)),
            "linear": (kv[-3:], torch.full((4,), float(n))),
        }, {"full": (kv, kv)}

    fork = Mock(
        spec=HistoryFork,
        replays=0,
        shared=128,
        pair_shared=256,
        main_family=1088,
        families=(1082, 1120),
    )
    fork.replay.side_effect = lambda *_: {k: layers(i) for i, k in enumerate((1082, 1088, 1120))}
    cache.fork = fork
    ref = UserKVRef("u", "1", 1024, history_token_digest(range(1024)), "populate")
    ids = torch.arange(1088)
    owner = ("write", 1)
    for publish in (False, True):
        base = cache.stage_joint(ref, None, ids, ids, owner=owner)
        assert base.prompt_length == 1088 and set(base.corrections) == {1082, 1120}
        cache.extend_pending({}, ids, ids)
        assert not cache.resolve(owner, publish=True)
        cache.finish(success=True)
        assert not cache.entries
        assert cache.resolve(owner, publish=publish)
    saved = cache.entries[None, "u"]
    assert cache.resident_bytes == saved.nbytes
    slot = GraphHistory.prepare(None, saved)
    for family, rows, index in [(1120, 256, 2), (1082, 128, 0), (1120, 256, 2)]:
        delta = saved.corrections[family]
        assert delta.shared_rows == rows
        assert delta.short.high.numel() == (2 * (1024 - rows) + 3 + 1) // 2
        slot.gdn["first"][0].zero_()
        slot.gdn["first"][1].zero_()
        slot.gqa["full"][0].zero_()
        slot.refresh(saved, delta)
        gdn, gqa = layers(index)
        for actual, expected in ((slot.gdn, gdn), (slot.gqa, gqa)):
            for name in expected:
                for result, ref_tensor in zip(actual[name], expected[name]):
                    assert torch.equal(result, ref_tensor)
    for n in cache.suffix_routes:
        assert cache.lookup(replace(ref, operation="reuse"), None, n, allow_bucket=True) is saved
    longer = torch.arange(1200)
    assert cache.stage_joint(ref, None, longer, longer, owner=owner) is saved
    assert fork.replay.call_count == 2 and cache.extra_prefills == 0
    assert cache.stats()["pending_bytes"] == 0
    cache.finish(success=False)
    assert cache.entries[None, "u"] is saved


def test_joint_history_rejects_divergent_shared_bits() -> None:
    from vllm_gr.platforms.npu.qwen3_5.history_delta import HistoryDelta

    ref = UserKVRef("u", "1", 1024, history_token_digest(range(1024)), "populate")
    kv = torch.zeros(1024, dtype=torch.bfloat16)
    gdn = {name: (kv[:3], torch.ones(4)) for name in ("first", "second")}
    base = History(ref, 1088, gdn, {"full": (kv, kv)})
    target = kv.clone()
    target[127] = -0.0
    with pytest.raises(RuntimeError, match="round-trip"):
        HistoryDelta.encode(base, gdn, {"full": (target, kv)}, shared_rows=128)


def test_joint_history_rejects_unknown_routes_before_calibration() -> None:
    from vllm_gr.platforms.npu.qwen3_5.bucket_prefill import EXTENDED_BUCKETS
    from vllm_gr.platforms.npu.qwen3_5.joint_history import HistoryFork

    assert HistoryFork.calibrate("cpu", (EXTENDED_BUCKETS, {}, {})) is None
    classes = {1152: 1088, 1216: 1088, 1200: 1120}
    assert HistoryFork.calibrate("cpu", (EXTENDED_BUCKETS, {1088: 1088}, classes)) is None
