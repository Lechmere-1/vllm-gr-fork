# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Check fixed-depth catalog paths across native Ascend Beam parent changes."""

from __future__ import annotations

import math

import pytest
import torch

from tests.ascend.sid_reference import SIDReference
from vllm_gr.platforms.npu.beam_state import BeamState, advance_beams


@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.cpu_test  # type: ignore[misc]
def test_fourth_token_scores_include_unselected_legal_siblings() -> None:
    catalog = SIDReference([[(1, 2, 3, token) for token in (6, 0, 4, 6)]], depth=4, vocab_size=8)
    logits = torch.zeros(2, 8)
    logits[0, 1] = 4.0  # Illegal for this prefix, but still in the window.
    logits[0, [0, 4, 6]] = torch.tensor([0.0, 0.0, 2.0])
    out = catalog.select(logits, torch.tensor([2.0]), (0, 0), [(1, 2, 3), (1, 2, 7)], 2)
    assert out.token_ids[0].tolist() == [6, 0]
    assert out.valid_mask.tolist() == [[True, True], [False, False]]
    expected = torch.tensor([1.0, 0.0]) - math.log(math.exp(2) + math.e + 6)
    torch.testing.assert_close(out.logprobs[0], expected)
    assert torch.isneginf(out.logprobs[1]).all()


@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.cpu_test  # type: ignore[misc]
def test_sid_reference_rejects_mixed_depth_and_invalid_transitions() -> None:
    with pytest.raises(ValueError, match="depth"):
        SIDReference([[(1, 2, 3, 4), (1, 2, 3)]], depth=4, vocab_size=8)
    with pytest.raises(ValueError, match="vocabulary"):
        SIDReference([[(1, 2, 3, 8)]], depth=4, vocab_size=8)
    path = (1, 2, 3, 4)
    catalog = SIDReference([[path]], depth=4, vocab_size=8)
    with pytest.raises(ValueError, match="root"):
        catalog.select(torch.zeros(1, 8), torch.ones(1), (-1,), [()], 1)
    with pytest.raises(ValueError, match="complete"):
        catalog.select(torch.zeros(1, 8), torch.ones(1), (0,), [path], 1)


@pytest.mark.parametrize("batch", [1, 4])  # type: ignore[misc]
@pytest.mark.parametrize("depth", [4, 6])  # type: ignore[misc]
@pytest.mark.parametrize(  # type: ignore[misc]
    "target",
    [
        pytest.param("cpu", marks=[pytest.mark.l1, pytest.mark.cpu_test]),
        pytest.param("npu:0", marks=[pytest.mark.l2, pytest.mark.npu_test]),
    ],
)
def test_fixed_depth_beam_survivors(batch: int, depth: int, target: str) -> None:
    # Two roots share every prefix up to the last choice at level four.
    # Changing only the first token also changes the allowed fourth token.
    def paths(root: int) -> list[tuple[int, ...]]:
        base: list[tuple[int, ...]] = [
            (1, 3, 4, 5 + root),
            (1, 3, 4, 7 + root),
            (1, 3, 6, 8 + root),
            (2, 3, 4, 9 + root),
        ]
        # The sixth token depends on the fourth, even with an identical fifth token.
        if depth == 6:
            return [(*path, 11, path[3]) for path in base]
        return base

    roots = tuple(i % 2 for i in range(batch))
    catalog = SIDReference([paths(0), paths(1)], depth=depth, vocab_size=12)
    width = 4
    prefill_k, decode_k = 5, 2
    workspace = None
    if target != "cpu":
        pytest.importorskip("torch_npu")
        if not torch.npu.is_available():
            pytest.skip("No usable Ascend NPU")
        from vllm_gr.platforms.npu.ops.beam_kernel import BeamAdvanceWorkspace

        workspace = BeamAdvanceWorkspace(batch, width, prefill_k, depth, torch.device(target))
    state: BeamState | None = None
    for step in range(depth):
        # Only Beam advance runs on the target. Generate candidates from the
        # surviving paths on the host to keep this independent of the selector.
        input_width = 1 if state is None else width
        rows = batch * input_width
        prefixes: list[tuple[int, ...]] = (
            [()] * batch
            if state is None
            else [tuple(row) for row in state.sequences.reshape(rows, step).tolist()]
        )
        # Give each live parent unit probability mass on its legal children
        # to keep the ancestry test's prescribed branch probabilities.
        row_roots = [root for root in roots for _ in range(input_width)]
        logits = torch.full((rows, 12), -torch.inf)
        for row, key in enumerate(zip(row_roots, prefixes, strict=True)):
            logits[row, list(catalog.children.get(key, ()))] = 0
        candidates = catalog.select(
            logits,
            torch.ones(1),
            row_roots,
            prefixes,
            prefill_k if step == 0 else decode_k,
        )
        state, parents = advance_beams(
            state,
            candidates.token_ids.to(target),
            candidates.logprobs.to(target),
            candidates.valid_mask.to(target),
            batch_size=batch,
            output_width=width,
            workspace=workspace,
        )
        if step == 2:
            assert parents.tolist() == [[1, 0, 0, 0]] * batch
            assert state.valid_mask.tolist() == [[True, True, True, False]] * batch
        if step == 3:
            assert parents.tolist() == [[0, 2, 1, 1]] * batch

    # With equal logits the four paths have mass 1/2, 1/4, 1/8 and 1/8.
    assert state is not None and state.parent_history is not None
    history = [[0, 1, 1, 0], [0, 0, 0, 2], [0, 0, 0, 1], [0, 0, 0, 1]]
    if depth == 6:
        history = [row + [rank, rank] for rank, row in enumerate(history)]
    assert state.parent_history.tolist() == [history] * batch
    assert state.valid_mask.all()
    for row, root in enumerate(roots):
        expected = paths(root)
        assert state.sequences[row].tolist() == [list(expected[i]) for i in (3, 2, 0, 1)]
    scores = torch.tensor([0.5, 0.25, 0.125, 0.125]).log()
    torch.testing.assert_close(state.scores.cpu(), scores.expand(batch, width))
