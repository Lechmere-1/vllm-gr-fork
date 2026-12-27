# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Checkpoint ownership, identity and retirement for eager hybrid Beam."""

from dataclasses import replace

import pytest
import torch

from vllm_gr.platforms.npu.gr.qwen3_5.user_cache import (
    HybridUserCache,
    checkpoint_length,
)
from vllm_gr.user_kv import UserKVRef, history_token_digest

pytestmark = [pytest.mark.cpu_test, pytest.mark.l1]


def _ref(uid: str) -> UserKVRef:
    return UserKVRef(uid, "v1", 64, history_token_digest(range(64)), "populate")


def _save(cache: HybridUserCache, uid: str) -> None:
    pair = (torch.ones(64), torch.ones(64))
    cache.stage(_ref(uid), None, 80, {"linear": pair}, {"full": pair})
    cache.finish(success=True)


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


def test_oversized_populate_runs_uncached_and_preserves_previous_history() -> None:
    from types import SimpleNamespace

    from vllm_gr.platforms.npu.gr.qwen3_5.state import HybridState

    config = SimpleNamespace(model_config=SimpleNamespace(enforce_eager=True, dtype=torch.bfloat16))
    state = HybridState(config)
    state.user_kv_enabled = True
    cache = state.user_cache
    _save(cache, "a")
    previous = cache.entries[(None, "a")]
    ref = UserKVRef("a", "v2", 9600, history_token_digest(range(9600)), "populate")
    view = SimpleNamespace(
        kind="prefill", stage_index=0, beam_width=128, num_prompt_tokens_by_request=(9728,)
    )
    metadata = SimpleNamespace(hybrid_user_kv=ref, hybrid_cache_salt=None)
    step = SimpleNamespace(metadata=metadata, view=view)
    initial, capture = state._user_prefill(step, 9728)
    assert initial is capture is None
    state.expected_layers = (0, 0, 0)
    with state.forward(view, False, initial=initial, capture=capture):
        assert state.capture_length == 0 and state.total_rows == 9728
    assert cache.pending is None
    state.finish_user_history(success=True)
    assert cache.lookup(replace(_ref("a"), operation="reuse"), None, 80) is previous
    assert cache.resident_bytes == previous.nbytes

    # 18 FP32 GDN matrices, 18 BF16 windows, and 6 pairs of BF16 K/V prefixes.
    size = 18 * (16 * 128 * 128 * 4 + 3 * 6144 * 2) + 6 * 2 * 9600 * 2 * 256 * 2
    cache.max_bytes = size - 1
    assert state._user_prefill(step, 9728) == (None, None)
    cache.max_bytes = size
    # The partial chunk is recomputed with the suffix and takes no checkpoint space.
    ref = replace(ref, history_length=9601, history_digest=history_token_digest(range(9601)))
    metadata.hybrid_user_kv = ref
    assert state._user_prefill(step, 9728) == (None, (ref, None))


def test_shape_miss_keeps_the_compatible_snapshot() -> None:
    cache = HybridUserCache()
    _save(cache, "a")
    reuse = replace(_ref("a"), operation="reuse")
    assert cache.lookup(reuse, None, 65) is None
    assert (cache.misses, cache.hits, cache.saved_tokens) == (1, 0, 0)
    assert cache.lookup(reuse, None, 80) is not None
    assert (cache.misses, cache.hits, cache.saved_tokens) == (1, 1, 64)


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

    from vllm_gr.platforms.npu.gr.qwen3_5.projections import project_rows

    original = torch.arange(32.0).view(8, 4)
    state = SimpleNamespace(initial=SimpleNamespace(length=6))

    def by_row(x: torch.Tensor) -> torch.Tensor:
        assert x.shape == original.shape
        return x + torch.arange(x.shape[0]).view(-1, 1)

    tail = project_rows(state, original[6:], by_row)
    torch.testing.assert_close(tail, by_row(original)[6:], rtol=0, atol=0)
