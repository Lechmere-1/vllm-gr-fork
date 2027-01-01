# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Native fixed-width xLLM decision and in-place suffix reorder contracts."""

from __future__ import annotations

from functools import partial
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
import torch.nn.functional as F

from vllm_ascend_native.beam.state import (
    BeamState,
    PackedSuffixKV,
    advance_beams,
)
from vllm_ascend_native.ops.xllm import loader as xllm
from vllm_ascend_native.ops.xllm.beam import (
    reorder_xllm_suffix,
    select_xllm_beams,
    supports_xllm_beam,
)
from vllm_gr.config import GRConfig
from vllm_gr.ops.onerec_decode import (
    _beam_search_group_torch,
    _beam_search_rec_final_select_torch,
    _select_unshared_kv_torch,
)


@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.cpu_test  # type: ignore[misc]
def test_xllm_fixed_width_admission() -> None:
    group = partial(
        supports_xllm_beam,
        GRConfig().npu_xllm_beam_decision,
        4,
        is_last=False,
        suffix_shape=(8, 2, 128),
    )
    assert group(128, 128, (128,) * 3, (128,) * 3, 128)
    assert not group(128, 64, None, None, 128)
    assert not group(128, 128, (128, 64, 128), None, 128)
    assert not group(128, 128, None, (128, 64, 128), 128)
    assert not group(128, 128, None, None, 64)
    assert not group(8, 8, None, None, 16)


@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.cpu_test  # type: ignore[misc]
@pytest.mark.parametrize(
    "enabled, width, heads, group, final",
    [
        (False, 128, 8, False, False),
        (True, 128, 76, True, True),
        (True, 128, 77, False, True),
        (True, 256, 8, False, True),
        (True, 16, 8, True, False),
        (True, 15, 8, False, False),
        (True, 8, 8, True, False),
        (True, 7, 8, False, False),
        (True, 0, 8, False, False),
    ],
)  # type: ignore[misc]
def test_xllm_decode_stage_limits(
    enabled: bool, width: int, heads: int, group: bool, final: bool
) -> None:
    gr = GRConfig(npu_xllm_beam_decision=enabled)
    use_xllm = partial(
        supports_xllm_beam,
        gr.npu_xllm_beam_decision,
        1,
        width,
        width,
        None,
        None,
        width,
        suffix_shape=(heads, 5, 128),
    )
    assert use_xllm(is_last=False) is group
    assert use_xllm(is_last=True) is final


def _candidates(
    previous: BeamState, step: int, invalid: bool
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    batch, width = previous.batch_size, previous.width
    rows = batch * width
    parent = torch.arange(width).repeat(batch).view(rows, 1)
    candidate = torch.arange(width).view(1, width)
    # Distinct, exactly representable cumulative scores with several winning
    # children from the same parents. Avoid relying on vendor tie ordering.
    rank = (17 * candidate + 3 * parent) * 1024 + parent * width + candidate
    desired = -rank.float() / 1024 - step * 1024
    previous_scores = previous.scores.masked_fill(~previous.valid_mask, 0.0)
    logprobs = desired - previous_scores.reshape(rows, 1)
    token_ids = torch.arange(rows * width, dtype=torch.int32).reshape(rows, width) + step * 4096
    valid = torch.ones_like(token_ids, dtype=torch.bool)
    if invalid:
        # One request has fewer legal candidates than its retained width.
        valid[width:].fill_(False)
        valid[width, :2] = True
        if step == 2:
            # A later candidate cannot revive an invalid parent.
            valid[-1, 0] = True
    return token_ids, logprobs, valid


def _expected_step(
    previous: BeamState,
    token_ids: torch.Tensor,
    logprobs: torch.Tensor,
    valid: torch.Tensor,
    *,
    is_last: bool,
) -> tuple[BeamState, torch.Tensor, torch.Tensor | None]:
    batch, width = previous.batch_size, previous.width
    previous_scores = previous.scores.masked_fill(~previous.valid_mask, -float("inf"))
    args = (
        previous_scores.reshape(-1, 1),
        token_ids,
        logprobs.masked_fill(~valid, -float("inf")),
        F.pad(previous.sequences, (0, 1)),
        previous.steps,
        width,
    )
    offsets = torch.arange(batch, dtype=torch.int32)[:, None] * width
    prefix = None
    if is_last:
        _, parents, scores, sequences = _beam_search_rec_final_select_torch(*args)
    else:
        _, parents, scores, global_prefix, sequences = _beam_search_group_torch(*args)
        prefix = global_prefix - offsets
    parents = parents.reshape(batch, width) - offsets
    scores = scores.reshape(batch, width)
    valid = torch.isfinite(scores)
    safe_parents = parents.long().masked_fill(~valid, 0)
    assert previous.parent_history is not None
    histories = previous.parent_history.gather(
        1, safe_parents.unsqueeze(-1).expand(-1, -1, previous.steps)
    )
    histories = torch.cat((histories, safe_parents.unsqueeze(-1)), dim=-1)
    state = BeamState(
        sequences.masked_fill(~valid.unsqueeze(-1), 0),
        scores,
        histories.masked_fill(~valid.unsqueeze(-1), 0),
        valid,
    )
    return state, parents, prefix


def _exercise_fixed_width(device: torch.device, *, invalid: bool, track_parents: bool) -> None:
    batch, width = 2, 32
    tokens = torch.arange(batch * width, dtype=torch.int32).reshape(batch, width, 1)
    scores = -torch.arange(batch * width, dtype=torch.float32).reshape(batch, width) / 32
    valid = torch.ones((batch, width), dtype=torch.bool)
    host_state = BeamState(tokens, scores, torch.zeros_like(tokens, dtype=torch.int64), valid)
    assert host_state.parent_history is not None
    state = BeamState(*(t.to(device) for t in (tokens, scores, host_state.parent_history, valid)))
    suffix = PackedSuffixKV(
        ("first", "second"), batch, width, 2, 2, 128, device=device, dtype=torch.float16
    )
    original = torch.arange(suffix.storage.numel()).remainder(1021).reshape(suffix.storage.shape)
    original = original.to(torch.float16)
    original[..., 1:, :].zero_()  # Future history slots have not been written yet.
    suffix.storage.copy_(original.to(device))
    for step in (1, 2):
        is_last = step == 2
        inputs = _candidates(host_state, step, invalid)
        if not track_parents:
            # Match the native unconstrained/SID scores contract.
            ids, scores, valid = inputs
            inputs = ids, scores.masked_fill(~valid, -float("inf")), valid
        host_state, expected_parents, expected_prefix = _expected_step(
            host_state, *inputs, is_last=is_last
        )
        state, parents, prefix = select_xllm_beams(
            state,
            *(t.to(device) for t in inputs),
            is_last=is_last,
            track_parents=track_parents,
            mask_candidates=track_parents,
        )
        fields = ["sequences", "scores", "valid_mask"]
        if track_parents:
            fields.append("parent_history")
        else:
            assert state.parent_history is None
            assert state.results(width).parent_history is None
        for field in fields:
            torch.testing.assert_close(
                getattr(state, field).cpu(), getattr(host_state, field), atol=0, rtol=0
            )
        assert parents.dtype == torch.int32
        torch.testing.assert_close(parents.cpu(), expected_parents)
        if is_last:
            assert prefix is None
        else:
            assert prefix is not None and expected_prefix is not None
            assert prefix.dtype == torch.int32
            torch.testing.assert_close(prefix.cpu(), expected_prefix)
            assert prefix[:, -1].cpu().tolist() == [width] * batch
            pointer = suffix.storage.data_ptr()
            reorder_xllm_suffix(suffix, parents, prefix, decode_step=0)
            assert suffix.storage.data_ptr() == pointer
            indices = expected_parents.long()[None, None, :, :, None, None, None]
            expected_kv = original.gather(3, indices.expand_as(original))
            torch.testing.assert_close(suffix.storage.cpu(), expected_kv, atol=0, rtol=0)


@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.cpu_test  # type: ignore[misc]
@pytest.mark.parametrize("track_parents", [True, False])  # type: ignore[misc]
def test_xllm_group_reorder_and_terminal_with_invalid_candidates(
    monkeypatch: pytest.MonkeyPatch,
    track_parents: bool,
) -> None:
    binding = SimpleNamespace(
        beam_search_group=Mock(side_effect=_beam_search_group_torch),
        select_unshared_kv=Mock(side_effect=_select_unshared_kv_torch),
        beam_search_rec_final_select=Mock(side_effect=_beam_search_rec_final_select_torch),
    )
    monkeypatch.setattr(xllm, "custom_ops", lambda: binding)
    monkeypatch.setattr(xllm, "has_op", lambda name: callable(getattr(binding, name, None)))
    _exercise_fixed_width(torch.device("cpu"), invalid=True, track_parents=track_parents)
    binding.beam_search_group.assert_called_once()
    binding.select_unshared_kv.assert_called_once()
    binding.beam_search_rec_final_select.assert_called_once()


@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.cpu_test  # type: ignore[misc]
def test_group_preserves_history_for_unaligned_final(monkeypatch: pytest.MonkeyPatch) -> None:
    binding = SimpleNamespace(beam_search_group=_beam_search_group_torch)
    monkeypatch.setattr(xllm, "custom_ops", lambda: binding)
    monkeypatch.setattr(xllm, "has_op", lambda name: callable(getattr(binding, name, None)))
    tokens = torch.arange(16, dtype=torch.int32).view(1, 16, 1)
    state = BeamState(
        tokens,
        torch.zeros(1, 16),
        torch.zeros_like(tokens, dtype=torch.long),
        torch.ones(1, 16, dtype=torch.bool),
    )
    decision = select_xllm_beams(
        state, *_candidates(state, 1, False), is_last=False, track_parents=False
    )
    final, parents = advance_beams(
        decision.state, *_candidates(decision.state, 2, False), batch_size=1, output_width=16
    )
    assert final.parent_history is not None
    assert torch.equal(final.parent_history[..., 1], decision.parent_indices.gather(1, parents))


@pytest.mark.l2  # type: ignore[misc]
@pytest.mark.npu_test  # type: ignore[misc]
@pytest.mark.parametrize("track_parents", [True, False])  # type: ignore[misc]
def test_real_xllm_group_reorder_and_terminal(track_parents: bool) -> None:
    pytest.importorskip("torch_npu")
    if not torch.npu.is_available():
        pytest.skip("No usable Ascend NPU")
    # The native runtime must provide all three operators. Do not skip if a
    # required binding is absent or replace real NPU calls with the CPU oracle.
    _exercise_fixed_width(torch.device("npu:0"), invalid=False, track_parents=track_parents)
