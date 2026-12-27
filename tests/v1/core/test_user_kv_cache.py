# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
# mypy: disable-error-code="misc"
"""User KV history validation and page references in the native block pool."""

from __future__ import annotations

from types import SimpleNamespace
from typing import TYPE_CHECKING, cast
from unittest.mock import Mock

import msgspec
import pytest
from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.kv_cache_manager import KVCacheBlocks, KVCacheManager

from tests.helpers.beam_requests import make_batch_request
from vllm_gr.config.models import UserKVConfig
from vllm_gr.platforms.npu.gr.user_kv import AscendUserKVGraphPolicy
from vllm_gr.user_kv import UserKVRef, history_token_digest
from vllm_gr.v1.core.user_kv_cache import UserKVCache, UserKVGraphPolicy

if TYPE_CHECKING:
    from vllm.v1.core.kv_cache_utils import KVCacheBlock
    from vllm.v1.engine import EngineCoreRequest

    from vllm_gr.v1.core.user_kv_cache import UserKVSessionState

pytestmark = [pytest.mark.cpu_test, pytest.mark.l1]


def _directory(
    block_size: int, graph_policy: UserKVGraphPolicy
) -> tuple[UserKVCache, SimpleNamespace]:
    empty = KVCacheBlocks(([],))
    manager = SimpleNamespace(
        block_pool=BlockPool(num_gpu_blocks=8, enable_caching=True, hash_block_size=block_size),
        empty_kv_cache_blocks=empty,
        create_kv_cache_blocks=KVCacheBlocks,
        live_blocks=empty,
    )
    manager.get_blocks = lambda _: manager.live_blocks
    cache = UserKVCache(
        cast(KVCacheManager, manager),
        UserKVConfig(True, "test", 1, 1),
        block_size,
        graph_policy,
    )
    return cache, manager


@pytest.fixture
def directory() -> tuple[UserKVCache, SimpleNamespace]:
    return _directory(
        2, Mock(spec=["validate_decode_width", "validate_prefill", "supports_repeat_prefill"])
    )


def _stage_history(
    cache: UserKVCache,
    manager: SimpleNamespace,
    request: EngineCoreRequest,
    ref: UserKVRef,
    blocks: list[KVCacheBlock],
) -> UserKVSessionState:
    manager.live_blocks = KVCacheBlocks((blocks,))
    state = cache.admit(request, ref.to_wire(), 4)
    assert request.prompt_token_ids is not None
    cache.plan_prefill(state, len(request.prompt_token_ids))
    cache.stage(state, request.request_id, tuple(block.block_id for block in blocks))
    return state


def test_legacy_policy_runs_two_full_populates(
    directory: tuple[UserKVCache, SimpleNamespace],
) -> None:
    _, manager = directory
    policy = Mock(spec=UserKVGraphPolicy)
    cache = UserKVCache(cast(KVCacheManager, manager), UserKVConfig(True, "test", 1, 1), 2, policy)
    request = make_batch_request().items[0].request
    ref = UserKVRef("a", "v1", 2, history_token_digest([1, 2]), "populate")
    pool = manager.block_pool
    for _ in range(2):
        blocks = pool.get_new_blocks(1)
        state = _stage_history(cache, manager, request, ref, blocks)
        assert state.computed_tokens == 0 and state.source is None
        assert cache.publish(state)
        pool.free_blocks(blocks)
        cache.release(state)
    assert policy.validate_prefill.call_count == 2


@pytest.mark.parametrize(("warm_bound", "cached_tokens"), [(319, 0), (320, 128)])
def test_user_kv_prefill_respects_warm_graph_kv_bound(warm_bound: int, cached_tokens: int) -> None:
    policy = AscendUserKVGraphPolicy({192: warm_bound, 320: 320}, frozenset({4}))
    cache, manager = _directory(128, policy)
    pool = manager.block_pool
    prompt = list(range(320))
    request = make_batch_request(prompt_token_ids=prompt).items[0].request
    blocks = pool.get_new_blocks(3)
    history = blocks[0]
    digest = history_token_digest(prompt[:128])
    populate = UserKVRef("a", "v1", 128, digest, "populate")
    published = _stage_history(cache, manager, request, populate, blocks)
    pool.free_blocks(blocks)
    assert cache.publish(published)

    reuse = UserKVRef("a", "v1", 128, digest, "reuse")
    state = cache.admit(request, reuse.to_wire(), 4)
    cache.plan_prefill(state, len(prompt))
    computed, tokens, boundary = cache.computed_blocks(state)
    assert (tokens, boundary) == (cached_tokens, 0)
    assert computed.blocks == (([history] if cached_tokens else []),)
    assert state.protected_history is not None
    assert state.protected_history.blocks == (history,)
    assert history.ref_cnt == 1


def test_user_kv_validates_full_history_and_pins_complete_pages(
    directory: tuple[UserKVCache, SimpleNamespace],
) -> None:
    cache, manager = directory
    pool = manager.block_pool
    history, tail = pool.get_new_blocks(2)
    request = make_batch_request().items[0].request
    digest = history_token_digest([1, 2, 3])
    bad = UserKVRef("a", "v1", 3, "0" * 64, "populate")
    with pytest.raises(ValueError, match="history_digest"):
        cache.admit(request, bad.to_wire(), 4)

    populate = UserKVRef("a", "v1", 3, digest, "populate")
    state = _stage_history(cache, manager, request, populate, [history, tail])
    cache.release(state)
    assert state.pending is None
    assert (history.ref_cnt, tail.ref_cnt) == (1, 1)
    reuse = UserKVRef("a", "v1", 3, digest, "reuse")
    query = cache.admit(request, reuse.to_wire(), 4)
    cache.plan_prefill(query, 3)
    assert cache.computed_blocks(query) == (manager.empty_kv_cache_blocks, 0, 0)

    cache.stage(state, request.request_id, (history.block_id, tail.block_id))
    pool.free_blocks((history, tail))
    assert (history.ref_cnt, tail.ref_cnt) == (1, 0)
    assert cache.publish(state)
    cache.release(state)
    cache.plan_prefill(query, 3)
    blocks, computed, boundary = cache.computed_blocks(query)
    assert (blocks.blocks, computed, boundary) == (([history],), 2, 0)
    assert (
        query.plan is not None and query.plan.repeat_source is None
    )  # Explicit reuse is not a repeated write.

    different_tail = msgspec.structs.replace(request, prompt_token_ids=[1, 2, 4])
    changed = UserKVRef("a", "v1", 3, history_token_digest([1, 2, 4]), "reuse")
    with pytest.raises(ValueError, match="without a new history_version"):
        cache.admit(different_tail, changed.to_wire(), 4)


@pytest.mark.parametrize("success", [True, False])
def test_user_kv_repeat_populate_refreshes_lru_only_on_success(
    directory: tuple[UserKVCache, SimpleNamespace], success: bool
) -> None:
    cache, manager = directory
    cache.max_users = cache.max_blocks = 2
    policy = cast(Mock, cache.graph_policy)
    policy.supports_repeat_prefill.return_value = True
    pool = manager.block_pool
    a, b = pool.get_new_blocks(2)
    request = make_batch_request().items[0].request
    digest = history_token_digest([1, 2])
    populate = UserKVRef("a", "v1", 2, digest, "populate")
    other = UserKVRef("b", "v1", 2, digest, "populate")
    for ref, block in ((populate, a), (other, b)):
        state = _stage_history(cache, manager, request, ref, [block])
        pool.free_blocks((block,))
        assert cache.publish(state)
        cache.release(state)

    changed_suffix = msgspec.structs.replace(request, prompt_token_ids=[1, 2, 4])
    duplicate = cache.admit(changed_suffix, populate.to_wire(), 4)
    cache.plan_prefill(duplicate, 3)
    policy.supports_repeat_prefill.assert_called_once_with(3, 1, 3)
    blocks, computed, _ = cache.computed_blocks(duplicate)
    assert blocks.blocks == ([a],) and computed == 2
    assert duplicate.pending is None and a.ref_cnt == 1
    cache.record_hit(duplicate)
    if success:
        assert cache.publish(duplicate)
    cache.release(duplicate)
    assert (a.ref_cnt, b.ref_cnt) == (1, 1)
    assert cache.evict_idle()
    assert (a.ref_cnt, b.ref_cnt) == ((1, 0) if success else (0, 1))


@pytest.mark.parametrize("qualify_longest", [True, False])
def test_repeat_populate_keeps_original_pages_across_suffix_lengths(
    directory: tuple[UserKVCache, SimpleNamespace], qualify_longest: bool
) -> None:
    cache, manager = directory
    pool = manager.block_pool
    (history,) = pool.get_new_blocks(1)
    request = make_batch_request().items[0].request
    ref = UserKVRef("a", "v1", 2, history_token_digest([1, 2]), "populate")
    cold = _stage_history(cache, manager, request, ref, [history])
    original = cold.pending
    assert original is not None and original.prompt_length == 3
    assert original.serial > 0 and cold.plan is not None and cold.plan.repeat_source is None
    pool.free_blocks((history,))
    assert cache.publish(cold)
    cache.release(cold)
    free = pool.get_num_free_blocks()

    supports = cast(Mock, cache.graph_policy).supports_repeat_prefill
    supports.side_effect = lambda p, q, source: source == 3 and (p != 5 or qualify_longest)
    for length in (4, 5, 3):
        prompt = msgspec.structs.replace(request, prompt_token_ids=list(range(1, length + 1)))
        state = cache.admit(prompt, ref.to_wire(), 4)
        cache.plan_prefill(state, length)
        supports.assert_called_with(length, length - 2, 3)
        if length == 5 and not qualify_longest:
            assert state.source is None and state.computed_tokens == 0
            assert state.plan is not None and state.plan.repeat_source is None
            (duplicate,) = pool.get_new_blocks(1)
            manager.live_blocks = KVCacheBlocks(([duplicate],))
            cache.stage(state, prompt.request_id, (duplicate.block_id,))
            pool.free_blocks((duplicate,))
        else:
            assert state.source is original and state.pending is None
            assert state.plan is not None and state.plan.repeat_source == (original.serial, 3, 0)
            blocks, computed, _ = cache.computed_blocks(state)
            assert blocks.blocks == ([history],) and computed == 2
        assert cache.publish(state)
        assert state.pending is None
        cache.release(state)
        assert cache._resident_blocks == 1 and history.ref_cnt == 1
        assert pool.get_num_free_blocks() == free


def test_user_kv_repeat_populate_requires_matching_shape_identity_and_epoch(
    directory: tuple[UserKVCache, SimpleNamespace],
) -> None:
    cache, manager = directory
    cast(Mock, cache.graph_policy).supports_repeat_prefill.side_effect = (
        lambda p, q, source: p == source
    )
    pool = manager.block_pool
    (history,) = pool.get_new_blocks(1)
    request = make_batch_request().items[0].request
    digest = history_token_digest([1, 2])
    populate = UserKVRef("a", "v1", 2, digest, "populate")
    state = _stage_history(cache, manager, request, populate, [history])
    pool.free_blocks((history,))
    assert cache.publish(state)
    cache.release(state)

    longer = msgspec.structs.replace(request, prompt_token_ids=[1, 2, 3, 4])
    new_version = UserKVRef("a", "v2", 2, digest, "populate")
    other_salt = msgspec.structs.replace(request, cache_salt="other")
    for prompt, ref in ((longer, populate), (request, new_version), (other_salt, populate)):
        miss = cache.admit(prompt, ref.to_wire(), 4)
        assert prompt.prompt_token_ids is not None
        cache.plan_prefill(miss, len(prompt.prompt_token_ids))
        assert cache.computed_blocks(miss) == (manager.empty_kv_cache_blocks, 0, 0)
        cache.release(miss)

    stale = cache.admit(request, populate.to_wire(), 4)
    cache.plan_prefill(stale, 3)
    assert stale.source is not None and not cache.evict_idle(stale.source)
    old_serial = stale.source.serial
    assert cache.reset(pool.reset_prefix_cache)
    assert not cache.publish(stale)
    cache.release(stale)
    assert history.ref_cnt == 0 and stale.source is None and stale.plan is None

    # Reusing the UID/version after a reset must not revive worker-side state.
    # Even an unpublished or aborted stage consumes its serial.
    for _ in range(2):
        (new_block,) = pool.get_new_blocks(1)
        fresh = _stage_history(cache, manager, request, populate, [new_block])
        assert fresh.pending is not None and fresh.pending.serial > old_serial
        old_serial = fresh.pending.serial
        cache.release(fresh)
        pool.free_blocks((new_block,))


def test_user_kv_duplicate_publish_releases_its_pin_and_capacity_evicts_idle_history(
    directory: tuple[UserKVCache, SimpleNamespace],
) -> None:
    cache, manager = directory
    pool = manager.block_pool
    history, duplicate, other = pool.get_new_blocks(3)
    request = make_batch_request().items[0].request
    digest = history_token_digest([1, 2, 3])
    populate = UserKVRef("a", "v1", 3, digest, "populate")
    state = _stage_history(cache, manager, request, populate, [history])
    pool.free_blocks((history,))
    assert cache.publish(state)

    # Without a compatible suffix graph, a repeated write can still use full Prefill.
    policy = cast(Mock, cache.graph_policy)
    policy.supports_repeat_prefill.return_value = False
    duplicate_state = _stage_history(cache, manager, request, populate, [duplicate])
    policy.validate_prefill.assert_called_with(3, 3)
    policy.supports_repeat_prefill.assert_called_once_with(3, 1, 3)
    assert duplicate_state.computed_tokens == 0
    pool.free_blocks((duplicate,))
    assert (history.ref_cnt, duplicate.ref_cnt) == (1, 1)
    assert cache.publish(duplicate_state)
    assert duplicate_state.pending is None
    assert (history.ref_cnt, duplicate.ref_cnt) == (1, 0)
    cache.release(duplicate_state)
    assert (history.ref_cnt, duplicate.ref_cnt) == (1, 0)

    reuse = UserKVRef("a", "v1", 3, digest, "reuse")
    query = cache.admit(request, reuse.to_wire(), 4)
    cache.plan_prefill(query, 3)
    assert query.source is not None
    assert not cache.evict_idle(query.source)

    other_ref = UserKVRef("b", "v1", 3, digest, "populate")
    other_state = _stage_history(cache, manager, request, other_ref, [other])
    pool.free_blocks((other,))
    assert cache.publish(other_state)
    assert (history.ref_cnt, other.ref_cnt) == (0, 1)
    cache.plan_prefill(query, 3)
    assert cache.computed_blocks(query) == (manager.empty_kv_cache_blocks, 0, 0)


def test_user_kv_reset_restores_pins_on_native_failure(
    directory: tuple[UserKVCache, SimpleNamespace],
) -> None:
    cache, manager = directory
    pool = manager.block_pool
    (history,) = pool.get_new_blocks(1)
    request = make_batch_request().items[0].request
    digest = history_token_digest([1, 2])
    populate = UserKVRef("a", "v1", 2, digest, "populate")
    state = _stage_history(cache, manager, request, populate, [history])
    pool.free_blocks((history,))
    assert cache.publish(state)

    native_calls = []
    outcomes = Mock(side_effect=[False, RuntimeError("native reset failed"), True])

    def native_reset() -> bool:
        native_calls.append(history.ref_cnt)
        if outcomes():
            return bool(pool.reset_prefix_cache())
        return False

    ordinary = pool.get_new_blocks(1)
    assert not cache.reset(native_reset)
    pool.free_blocks(ordinary)
    pool.touch((history,))
    assert not cache.reset(native_reset)
    pool.free_blocks((history,))
    assert native_calls == []

    assert not cache.reset(native_reset)
    assert cache.epoch == 0 and history.ref_cnt == 1
    with pytest.raises(RuntimeError, match="native reset failed"):
        cache.reset(native_reset)
    assert cache.epoch == 0 and history.ref_cnt == 1
    reuse = UserKVRef("a", "v1", 2, digest, "reuse")
    query = cache.admit(request, reuse.to_wire(), 4)
    cache.plan_prefill(query, 3)
    blocks, computed, boundary = cache.computed_blocks(query)
    assert (blocks.blocks, computed, boundary) == (([history],), 2, 0)

    assert cache.reset(native_reset)
    assert native_calls == [0, 0, 0]
    assert cache.epoch == 1 and history.ref_cnt == 0
    cache.plan_prefill(query, 3)
    assert cache.computed_blocks(query) == (manager.empty_kv_cache_blocks, 0, 0)
