# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Device-resident fixed-membership Beam state and suffix KV reordering."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F

if TYPE_CHECKING:
    from vllm_gr.ops.npu.beam_kernel import BeamAdvanceWorkspace


@dataclass(frozen=True)
class BeamState:
    """Active paths in request-major order, with ranked results at termination.

    Middle-step xLLM decisions group paths by parent. Read score-ranked paths
    from the terminal state.
    """

    sequences: torch.Tensor  # [B, W, steps], token ids
    scores: torch.Tensor  # [B, W], cumulative FP32 log probabilities
    parent_history: torch.Tensor  # [B, W, steps], request-local parent indices
    valid_mask: torch.Tensor  # [B, W]

    @property
    def batch_size(self) -> int:
        return self.sequences.shape[0]

    @property
    def width(self) -> int:
        return self.sequences.shape[1]

    @property
    def steps(self) -> int:
        return self.sequences.shape[2]

    @property
    def latest_token_ids(self) -> torch.Tensor:
        return self.sequences[..., -1]

    def results(self, result_width: int) -> "BeamState":
        """Return the requested number of ranked paths, without changing width."""
        if not 1 <= result_width <= self.width:
            raise ValueError("result_width must fit the final retained width")
        return BeamState(
            self.sequences[:, :result_width],
            self.scores[:, :result_width],
            self.parent_history[:, :result_width],
            self.valid_mask[:, :result_width],
        )


def advance_beams(
    previous: BeamState | None,
    token_ids: torch.Tensor,
    logprobs: torch.Tensor,
    valid_mask: torch.Tensor,
    *,
    batch_size: int,
    output_width: int,
    workspace: BeamAdvanceWorkspace | None = None,
) -> tuple[BeamState, torch.Tensor]:
    """Select one stage of survivors and return their request-local parents.

    Candidate tensors are [B * input_width, K], where input_width is one
    during Prefill. Retained width and per-parent K are independent. Rows
    with too few legal candidates retain masked, neutral padding; an invalid
    parent can never become a valid path again. Exact score ties preserve
    the lower parent-major candidate index.
    """
    input_width = 1 if previous is None else previous.width
    if batch_size <= 0 or (previous is not None and previous.batch_size != batch_size):
        raise ValueError("Beam batch size changed across stages")
    if (
        token_ids.ndim != 2
        or token_ids.shape[0] != batch_size * input_width
        or logprobs.shape != token_ids.shape
        or valid_mask.shape != token_ids.shape
        or valid_mask.dtype != torch.bool
    ):
        raise ValueError("Expected matching [B * input_width, K] candidate tensors")
    candidate_width = token_ids.shape[1]
    if not 1 <= output_width <= input_width * candidate_width:
        raise ValueError("Not enough parent candidates for the retained width")

    if token_ids.device.type == "npu":
        if workspace is None:
            raise ValueError("NPU Beam advance requires a runner-owned workspace")
        from vllm_gr.ops.npu.beam_kernel import advance_beams_npu

        sequences, scores, history, valid, parents = advance_beams_npu(
            previous,
            token_ids,
            logprobs,
            valid_mask,
            batch_size=batch_size,
            output_width=output_width,
            workspace=workspace,
        )
        return BeamState(sequences, scores, history, valid), parents

    # Host reference implementation.
    cumulative = logprobs.reshape(batch_size, input_width, candidate_width).float()
    valid = valid_mask.reshape(batch_size, input_width, candidate_width)
    if previous is not None:
        cumulative = cumulative + previous.scores.unsqueeze(-1)
        valid = valid & previous.valid_mask.unsqueeze(-1)
    valid = valid & torch.isfinite(cumulative)
    flat_scores = cumulative.masked_fill(~valid, float("-inf")).reshape(batch_size, -1)

    # Stable descending order ranks equal scores by parent, then candidate.
    winners = torch.argsort(flat_scores, dim=1, descending=True, stable=True)[:, :output_width]
    scores = flat_scores.gather(1, winners)
    valid = torch.isfinite(scores)
    parents = torch.div(winners, candidate_width, rounding_mode="floor").masked_fill(~valid, 0)
    tokens = token_ids.reshape(batch_size, -1).gather(1, winners).masked_fill(~valid, 0)

    if previous is None:
        sequences = tokens.unsqueeze(-1)
        parent_history = parents.unsqueeze(-1)
    else:
        history_indices = parents.unsqueeze(-1).expand(-1, -1, previous.steps)
        sequences = torch.cat(
            (previous.sequences.gather(1, history_indices), tokens.unsqueeze(-1)), dim=-1
        )
        parent_history = torch.cat(
            (previous.parent_history.gather(1, history_indices), parents.unsqueeze(-1)), dim=-1
        )
        sequences = sequences.masked_fill(~valid.unsqueeze(-1), 0)
        parent_history = parent_history.masked_fill(~valid.unsqueeze(-1), 0)

    return BeamState(sequences, scores, parent_history, valid), parents


def advance_beams_xllm(
    previous: BeamState,
    token_ids: torch.Tensor,
    logprobs: torch.Tensor,
    valid_mask: torch.Tensor,
    *,
    result_width: int,
    workspace: BeamAdvanceWorkspace,
    kv_slots: torch.Tensor,
    suffix: PackedSuffixKV | None,
) -> BeamState:
    """Run the fixed-width xLLM decision and consume its grouping before Decode."""
    from vllm_gr.ops.npu import beam_ops

    batch, width, steps = previous.sequences.shape
    parent_scores = previous.scores.masked_fill(~previous.valid_mask, -float("inf")).reshape(-1, 1)
    candidate_valid = valid_mask & torch.isfinite(parent_scores + logprobs)
    candidate_scores = logprobs.masked_fill(~candidate_valid, -float("inf"))
    # xLLM uses the physical history stride to locate the next token slot.
    history_input = F.pad(previous.sequences, (0, 1))
    inputs = (parent_scores, token_ids.contiguous(), candidate_scores, history_input)
    # xLLM encodes parents and prefix sums by request row in its inputs.
    request_offsets = (
        torch.arange(batch, dtype=torch.int32, device=token_ids.device)[:, None] * width
    )
    if suffix is None:
        _, indices, selected_scores, sequences = beam_ops.beam_search_rec_final_select(
            *inputs, steps, result_width
        )
    else:
        _, indices, selected_scores, prefix, sequences = beam_ops.beam_search_group(
            *inputs, steps, result_width
        )
        # KV consumes the vendor grouping, including the slots for invalid scores.
        suffix.reorder_xllm(
            (indices.reshape(batch, width) - request_offsets).flatten(),
            (prefix.reshape(batch, width) - request_offsets).flatten(),
            kv_slots,
            steps,
        )

    sequences_out, scores, history, valid, parents = workspace.output_view(
        previous, batch, result_width, steps + 1, token_ids.dtype
    )
    scores.copy_(selected_scores.reshape(batch, result_width))
    valid.copy_(torch.isfinite(scores))
    scores.masked_fill_(~valid, -float("inf"))
    parents.copy_(indices.reshape(batch, result_width) - request_offsets)
    parents.masked_fill_(~valid, 0)
    sequences_out.copy_(sequences.reshape_as(sequences_out)).masked_fill_(~valid.unsqueeze(-1), 0)
    history_indices = parents.unsqueeze(-1).expand(-1, -1, steps)
    history[..., :steps].copy_(previous.parent_history.gather(1, history_indices))
    history[..., steps].copy_(parents)
    history.masked_fill_(~valid.unsqueeze(-1), 0)
    return BeamState(sequences_out, scores, history, valid)


class PackedSuffixKV:
    """One exact batch/width suffix bank, shared with captured model graphs.

    Only the current Decode slot is written by XAttention. At admission a
    bank's entire storage is zeroed; gathering the full time axis propagates
    zero into every future slot across arbitrary parent/width changes.
    """

    def __init__(
        self,
        layers,
        batch_size: int,
        beam_width: int,
        kv_heads: int,
        steps: int,
        head_size: int,
        *,
        device,
        dtype,
    ):
        layers = tuple(layers)
        self.storage = torch.zeros(
            (2, len(layers), batch_size, beam_width, kv_heads, steps, head_size),
            dtype=dtype,
            device=device,
        )
        self.caches = {
            layer: (self.storage[0, index], self.storage[1, index])
            for index, layer in enumerate(layers)
        }
        self.batch_size = batch_size
        self.beam_width = beam_width
        self.steps = steps
        self._offsets = (
            torch.arange(batch_size, dtype=torch.long, device=device)[:, None] * beam_width
        )

    @classmethod
    def from_cache(cls, caches, batch_size: int, beam_width: int, steps: int, device):
        # The supported Qwen3 family has uniform KV geometry across layers.
        tensor = next(iter(caches.values()))[0]
        return cls(
            caches,
            batch_size,
            beam_width,
            tensor.shape[-2],
            steps,
            tensor.shape[-1],
            device=device,
            dtype=tensor.dtype,
        )

    @torch.inference_mode()
    def reset(self) -> None:
        self.storage.zero_()

    def new_scratch(self) -> torch.Tensor:
        """Allocate one compact stage-owned bank before same-width selection."""
        return torch.empty_like(self.storage)

    def reorder_xllm(
        self,
        parents: torch.Tensor,
        prefix: torch.Tensor,
        slots: torch.Tensor,
        step: int,
    ) -> None:
        """Reorder the fixed-width packed bank in place using xLLM's parent groups."""
        from vllm_gr.ops.npu import beam_ops

        pools_k, pools_v = zip(*self.caches.values(), strict=True)
        beam_ops.select_unshared_kv(
            parents, pools_k, pools_v, slots, prefix, step, self.beam_width, len(pools_k)
        )

    @torch.inference_mode()
    def reorder_to(
        self, target: PackedSuffixKV, parents: torch.Tensor, scratch: torch.Tensor | None = None
    ) -> None:
        """Gather request-local parent KV for all layers and both K/V at once."""
        if target.batch_size != self.batch_size or parents.shape != (
            self.batch_size,
            target.beam_width,
        ):
            raise ValueError("Suffix KV parent geometry differs from the active banks")
        global_parents = (parents.to(torch.long) + self._offsets).reshape(-1)
        source = self.storage.flatten(2, 3)
        if target is self:
            if scratch is None:
                raise ValueError("Same-width suffix reorder requires separate scratch")
            torch.index_select(source, 2, global_parents, out=scratch.flatten(2, 3))
            self.storage.copy_(scratch)
        else:
            torch.index_select(source, 2, global_parents, out=target.storage.flatten(2, 3))
