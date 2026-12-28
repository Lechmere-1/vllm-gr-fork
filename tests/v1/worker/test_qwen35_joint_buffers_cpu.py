# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Host checks for the joint-history graph's reusable Decode inputs."""

import pytest
import torch

from vllm_gr.platforms.npu.qwen3_5.state import BucketOutputs, HybridState

pytestmark = [pytest.mark.cpu_test, pytest.mark.l1]


def test_bucket_outputs_bind_fixed_addresses_with_distinct_lengths() -> None:
    bank = BucketOutputs(12)
    addresses = set()
    views = []
    for rows in (10, 12, 9):
        conv = torch.full((1, 3, 8), rows, dtype=torch.bfloat16)
        state = torch.full((1, 2, 4, 4), rows + 1, dtype=torch.float32)
        key = torch.full((rows, 1, 4), rows + 2, dtype=torch.bfloat16)
        value = torch.full_like(key, rows + 3)
        gdn = {"linear": (conv, state)}
        prefix = {"full": (key, value)}
        bank.store(gdn, prefix)
        outputs = (*gdn["linear"], *prefix["full"])
        addresses.add(tuple(t.data_ptr() for t in outputs))
        views.append(prefix["full"][0])
        for dst, src in zip(outputs, (conv, state, key, value), strict=True):
            assert dst.data_ptr() != src.data_ptr()
            torch.testing.assert_close(dst, src, rtol=0, atol=0)
    assert len(addresses) == 1
    assert [view.shape[0] for view in views] == [10, 12, 9]
    with pytest.raises(ValueError, match="output length"):
        bank.store({}, {"full": (torch.empty(13, 1, 4), torch.empty(13, 1, 4))})


def test_dense_prefill_reuses_read_only_causal_mask() -> None:
    state = HybridState(None)
    state.prefill = True
    first = state.bind(torch.arange(8), None)[0]
    second = state.bind(torch.arange(12), None)[0]
    assert first is second
    assert first[0, 1] and not first[1, 0] and not first[1, 1]


def test_split_decode_binds_bank_and_still_refreshes_eager_inputs() -> None:
    from types import SimpleNamespace

    from vllm_gr.platforms.npu.qwen3_5.split_decode import SplitDecode

    bank = BucketOutputs(6)
    layers = {"linear": (torch.zeros(1, 3, 4), torch.zeros(1, 2, 4, 4))}
    bank.store(layers, {})
    state = SimpleNamespace(step=1, bucket_outputs=bank, gdn=layers)
    decode = SplitDecode()
    decode.prepare(state)
    assert decode.initial["linear"][1] is bank.gdn["linear"][1]
    state.bucket_outputs = None
    state.gdn = {"linear": (torch.ones(1, 3, 4), torch.ones(1, 2, 4, 4))}
    decode.prepare(state)
    for x in bank.gdn["linear"]:
        assert x.eq(1).all()


def test_joint_gdn_order_and_signed_masks() -> None:
    from vllm_gr.platforms.npu.qwen3_5.recurrence import (
        _chunk_system,
        joint_gdn_masks,
        joint_gdn_order,
    )

    for second in (128, 256):
        order = joint_gdn_order("cpu", 1024, 128, second).tolist()
        assert sorted(order) == list(range((3072 - 128 - second) // 64))
        # At row 128 the first branch begins. The last branch starts
        # either there as well or two chunks later.
        assert order[:5] == ([0, 1, 2, 16, 30] if second == 128 else [0, 1, 2, 16, 3])
        if second == 256:
            assert order[5:9] == [17, 4, 18, 30]

    masks = joint_gdn_masks("cpu")
    snapshot = tuple(t.clone() for t in masks)
    rng = torch.Generator().manual_seed(2705)
    key = torch.randn(2, 1, 64, 8, generator=rng) * 0.1
    log_decay = -torch.rand(2, 1, 64, 1, generator=rng).cumsum(2)
    rate = torch.rand(2, 1, 64, 1, generator=rng)
    key[0, :, ::2] = -0.0
    for keys in (key, key.roll(1, dims=2)):
        expected = _chunk_system(keys, log_decay, rate, None)
        actual = _chunk_system(keys, log_decay, rate, masks)
        for left, right in zip(actual, expected, strict=True):
            assert torch.equal(left.view(torch.int32), right.view(torch.int32))
    for current, original in zip(masks, snapshot, strict=True):
        assert torch.equal(current.view(torch.uint8), original.view(torch.uint8))


def test_joint_gdn_rejects_invalid_tile_order() -> None:
    from vllm_gr.platforms.npu.qwen3_5.recurrence import chunk_prefill

    x = torch.empty(1, 384, 1, 8)
    rate = torch.empty(1, 384, 1)
    state = torch.zeros(1, 1, 8, 8)
    args = (x, x, x, rate, rate, state)
    order = torch.arange(6, dtype=torch.int32)
    with pytest.raises(ValueError, match="require a fork"):
        chunk_prefill(*args, tile_rows=order)
    for bad in (order[:-1], order.unsqueeze(0), order.float()):
        with pytest.raises(ValueError, match="tile order"):
            chunk_prefill(
                *args,
                checkpoint=(192, state.clone()),
                fork=(64, state.clone(), state.clone()),
                pair_shared=128,
                tile_rows=bad,
            )
