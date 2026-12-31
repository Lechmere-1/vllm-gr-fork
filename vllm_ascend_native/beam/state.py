# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Device-resident fixed-membership Beam state and suffix KV reordering."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from ..ops.triton.beam_kernel import BeamAdvanceWorkspace


@dataclass(frozen=True)
class BeamState:
    """Active paths in request-major execution order, ranked at terminal selection."""

    sequences: torch.Tensor  # [B, W, steps], token ids
    scores: torch.Tensor  # [B, W], cumulative FP32 log probabilities; invalid = -inf
    parent_history: torch.Tensor | None  # [B, W, steps], only needed when tracked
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
            self.parent_history[:, :result_width] if self.parent_history is not None else None,
            self.valid_mask[:, :result_width],
        )

    def pack(self, *, include_parents: bool, include_scores: bool) -> torch.Tensor:
        """Pack terminal IDs and FP32 score bits into one exact integer payload."""
        fields = [self.sequences.to(torch.int32)]
        if include_parents:
            assert self.parent_history is not None
            fields.append(self.parent_history.to(torch.int32))
        if include_scores:
            fields.append(self.scores.view(torch.int32).unsqueeze(-1))
        fields.append(self.valid_mask.to(torch.int32).unsqueeze(-1))
        return torch.cat(fields, dim=-1)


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
        from ..ops.triton.beam_kernel import advance_beams_npu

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
        assert previous.parent_history is not None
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
        self.first_slot_layout = False
        self.first_slot_ready = False
        self._offsets = (
            torch.arange(batch_size, dtype=torch.long, device=device)[:, None] * beam_width
        )

    @classmethod
    def from_cache(cls, caches, batch_size: int, beam_width: int, steps: int, device):
        # Supported models have uniform KV geometry across layers.
        tensor = next(iter(caches.values()))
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

    def configure_first_slot_reorder(self) -> None:
        """Specialize only the identity request layout owned by FULL graphs."""
        from vllm import envs

        from ..runtime.soc import is_a2_soc

        self.first_slot_layout = (
            not envs.VLLM_ENABLE_V1_MULTIPROCESSING
            and self.storage.device.type == "npu"
            and self.storage.dtype == torch.bfloat16
            and 1 <= self.batch_size <= 8
            and self.storage.shape == (2, len(self.caches), self.batch_size, 128, 8, 2, 128)
            and self.storage.is_contiguous()
            # The kernel addresses pairs of BF16 elements with int32 offsets.
            and self.storage.numel() // 2 <= 2**31
            and is_a2_soc(torch.npu.get_soc_version())
        )

    @torch.inference_mode()
    def reset(self) -> None:
        self.storage.zero_()

    def new_scratch(self) -> torch.Tensor:
        """Allocate one compact stage-owned bank before same-width selection."""
        return torch.empty_like(self.storage)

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
