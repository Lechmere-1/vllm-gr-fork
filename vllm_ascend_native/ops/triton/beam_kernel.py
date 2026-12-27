# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Device kernels for the cumulative beam ranking and history update."""

from math import prod
from typing import TYPE_CHECKING

import torch
import triton
import triton.language as tl

if TYPE_CHECKING:
    from vllm_ascend_native.beam.state import BeamState


class BeamAdvanceWorkspace:
    """Bounded score scratch and two device-state banks for one runner.

    State views are borrowed through the next advance. The current bank is
    never overwritten while it is the source for history gathering.
    """

    def __init__(
        self,
        max_batch_size: int,
        max_beam_width: int,
        max_candidate_width: int,
        max_steps: int,
        device: torch.device,
        token_dtype: torch.dtype = torch.int32,
    ):
        self.dynamic_widths = False
        self.max_batch_size = max_batch_size
        self.max_beam_width = max_beam_width
        self.max_candidate_width = max_candidate_width
        self.max_steps = max_steps
        self.token_dtype = token_dtype
        scores = max_batch_size * max_beam_width * max_candidate_width
        beams = max_batch_size * max_beam_width
        self.cumulative = torch.empty(scores, dtype=torch.float32, device=device)
        self.sorted_scores = torch.empty_like(self.cumulative)
        self.sorted_indices = torch.empty(scores, dtype=torch.int64, device=device)
        self.sequence_banks = tuple(
            torch.empty(beams * max_steps, dtype=token_dtype, device=device) for _ in range(2)
        )
        self.score_banks = tuple(
            torch.empty(beams, dtype=torch.float32, device=device) for _ in range(2)
        )
        self.history_banks = tuple(
            torch.empty(beams * max_steps, dtype=torch.int64, device=device) for _ in range(2)
        )
        self.valid_banks = tuple(
            torch.empty(beams, dtype=torch.bool, device=device) for _ in range(2)
        )
        self.parent_banks = tuple(
            torch.empty(beams, dtype=torch.int64, device=device) for _ in range(2)
        )

    @property
    def memory_bytes(self) -> int:
        tensors = (
            self.cumulative,
            self.sorted_scores,
            self.sorted_indices,
            *self.sequence_banks,
            *self.score_banks,
            *self.history_banks,
            *self.valid_banks,
            *self.parent_banks,
        )
        return sum(t.numel() * t.element_size() for t in tensors)

    @staticmethod
    def view(buffer: torch.Tensor, *shape: int) -> torch.Tensor:
        return buffer[: prod(shape)].view(shape)

    def scores_view(self, batch_size: int, input_width: int, candidate_width: int):
        if (
            batch_size > self.max_batch_size
            or input_width > self.max_beam_width
            or candidate_width > self.max_candidate_width
        ):
            raise ValueError("beam workspace score capacity exceeded")
        shape = (batch_size, input_width * candidate_width)
        return tuple(
            self.view(t, *shape) for t in (self.cumulative, self.sorted_scores, self.sorted_indices)
        )

    def output_view(
        self, previous, batch_size: int, output_width: int, steps: int, token_dtype: torch.dtype
    ):
        if (
            batch_size > self.max_batch_size
            or output_width > self.max_beam_width
            or steps > self.max_steps
            or token_dtype != self.token_dtype
        ):
            raise ValueError("beam workspace state capacity exceeded")
        bank = int(
            previous is not None
            and previous.sequences.data_ptr() == self.sequence_banks[0].data_ptr()
        )
        shape = (batch_size, output_width)
        return (
            self.view(self.sequence_banks[bank], *shape, steps),
            self.view(self.score_banks[bank], *shape),
            self.view(self.history_banks[bank], *shape, steps),
            self.view(self.valid_banks[bank], *shape),
            self.view(self.parent_banks[bank], *shape),
        )


@triton.jit(
    do_not_specialize=["count", "width"],
    do_not_specialize_on_alignment=["count", "width"],
)
def _prepare_scores(
    Logprobs,
    Mask,
    PreviousScores,
    PreviousMask,
    Cumulative,
    N: tl.constexpr,
    K: tl.constexpr,
    HAS_PREVIOUS: tl.constexpr,
    BLOCK: tl.constexpr,
    count,
    width,
):
    row = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    active = row < (N if N else count)
    score = tl.load(Logprobs + row, mask=active, other=0).to(tl.float32)
    valid = tl.load(Mask + row, mask=active, other=0) != 0
    if HAS_PREVIOUS:
        parent = row // (K if K else width)
        score += tl.load(PreviousScores + parent, mask=active, other=0).to(tl.float32)
        valid = valid & (tl.load(PreviousMask + parent, mask=active, other=0) != 0)
    valid = valid & (score > -float("inf")) & (score < float("inf"))
    tl.store(Cumulative + row, tl.where(valid, score, -float("inf")), mask=active)


@triton.jit(
    do_not_specialize=["count", "width"],
    do_not_specialize_on_alignment=["count", "width"],
)
def _finalize_beams(
    SortedScores,
    SortedIndices,
    TokenIds,
    PreviousSequences,
    PreviousParents,
    Sequences,
    Scores,
    History,
    Valid,
    Parents,
    N: tl.constexpr,
    CANDIDATES: tl.constexpr,
    INPUT_WIDTH: tl.constexpr,
    K: tl.constexpr,
    OUTPUT_WIDTH: tl.constexpr,
    STEPS: tl.constexpr,
    BLOCK: tl.constexpr,
    count,
    width,
):
    beam = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    active = beam < (N if N else count)
    if OUTPUT_WIDTH:
        request = beam // OUTPUT_WIDTH
        rank = beam % OUTPUT_WIDTH
    else:
        # One request: all offsets are local, including the last partial tile.
        request = 0
        rank = beam
    sorted_offset = request * CANDIDATES + rank
    score = tl.load(SortedScores + sorted_offset, mask=active, other=-float("inf"))
    winner = tl.load(SortedIndices + sorted_offset, mask=active, other=0).to(tl.int32)
    valid = active & (score > -float("inf")) & (score < float("inf"))
    parent = tl.where(valid, winner // (K if K else width), 0)
    for step in tl.static_range(STEPS - 1):
        previous = (request * INPUT_WIDTH + parent) * (STEPS - 1) + step
        token = tl.load(PreviousSequences + previous, mask=valid, other=0)
        history = tl.load(PreviousParents + previous, mask=valid, other=0)
        tl.store(Sequences + beam * STEPS + step, token, mask=active)
        tl.store(History + beam * STEPS + step, history, mask=active)
    token = tl.load(TokenIds + request * CANDIDATES + winner, mask=valid, other=0)
    tl.store(Sequences + beam * STEPS + STEPS - 1, token, mask=active)
    tl.store(History + beam * STEPS + STEPS - 1, parent, mask=active)
    tl.store(Scores + beam, score, mask=active)
    tl.store(Valid + beam, valid, mask=active)
    tl.store(Parents + beam, parent, mask=active)


def advance_beams_npu(
    previous: "BeamState | None",
    token_ids: torch.Tensor,
    logprobs: torch.Tensor,
    valid_mask: torch.Tensor,
    *,
    batch_size: int,
    output_width: int,
    workspace: BeamAdvanceWorkspace,
):
    input_width, candidate_width = (1 if previous is None else previous.width), token_ids.shape[1]
    candidates = input_width * candidate_width
    cumulative, sorted_scores, sorted_indices = workspace.scores_view(
        batch_size, input_width, candidate_width
    )
    # No previous beam state in Prefill. Unused pointers are eliminated by
    # the constexpr branch, rather than allocating dummy device tensors.
    previous_scores = logprobs if previous is None else previous.scores.contiguous()
    previous_mask = valid_mask if previous is None else previous.valid_mask.contiguous()
    # OneLA uses a single request. Do not specialize the two ranking kernels
    # on the logical row counts: a new width should not compile a new program.
    dynamic = workspace.dynamic_widths and batch_size == 1
    block = 256
    _prepare_scores[(triton.cdiv(cumulative.numel(), block),)](
        logprobs.contiguous(),
        valid_mask.contiguous(),
        previous_scores,
        previous_mask,
        cumulative,
        0 if dynamic else cumulative.numel(),
        0 if dynamic else candidate_width,
        previous is not None,
        block,
        cumulative.numel() if dynamic else 0,
        candidate_width if dynamic else 0,
    )

    # Native stable sort preserves exact parent-major tie order.
    torch.sort(
        cumulative,
        dim=1,
        descending=True,
        stable=True,
        out=(sorted_scores, sorted_indices),
    )
    steps = 1 if previous is None else previous.steps + 1
    sequence_dtype = (
        token_ids.dtype
        if previous is None
        else torch.promote_types(previous.sequences.dtype, token_ids.dtype)
    )
    sequences, scores, history, valid, parents = workspace.output_view(
        previous, batch_size, output_width, steps, sequence_dtype
    )
    previous_sequences = token_ids if previous is None else previous.sequences.contiguous()
    if previous is None:
        previous_parents = parents
    else:
        assert previous.parent_history is not None
        previous_parents = previous.parent_history.contiguous()
    # One lane owns a beam and reuses the rank/parent for its whole history.
    finalize_block = 32
    _finalize_beams[(triton.cdiv(scores.numel(), finalize_block),)](
        sorted_scores,
        sorted_indices,
        token_ids.contiguous(),
        previous_sequences,
        previous_parents,
        sequences,
        scores,
        history,
        valid,
        parents,
        0 if dynamic else scores.numel(),
        0 if dynamic else candidates,
        0 if dynamic else input_width,
        0 if dynamic else candidate_width,
        0 if dynamic else output_width,
        steps,
        finalize_block,
        scores.numel() if dynamic else 0,
        candidate_width if dynamic else 0,
    )
    return sequences, scores, history, valid, parents
