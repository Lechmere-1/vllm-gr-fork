# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""PyTorch implementation of the composite constrained Top-K operator.

The operator consumes raw logits and the compact three-level constraint-table
representation used by OneRec.  It returns the top-k valid token ids and their
log probabilities for every input row. The direct Ascend operator normalizes
over the legal candidates for the current prefix. The Ascend Beam backend
rescores the selected IDs over the shared logits window. Other devices use
the full logits window directly.
"""

from __future__ import annotations

import torch

from vllm_gr.constraints.scoring import INVALID_LOGIT as _INVALID_LOGIT
from vllm_gr.constraints.scoring import (
    score_selected_tokens,
    validate_temperature_shape,
)
from vllm_gr.constraints.validity import constraint_prefix_ranges


def _range_candidates(
    values: torch.Tensor,
    begins: torch.Tensor,
    degrees: torch.Tensor,
    width: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    if values.numel() == 0:
        shape = (begins.numel(), width)
        return values.new_zeros(shape), values.new_zeros(shape, dtype=torch.bool)
    offsets = torch.arange(width, device=begins.device, dtype=torch.long)
    positions = begins.to(torch.long).unsqueeze(1) + offsets.unsqueeze(0)
    valid = offsets.unsqueeze(0).lt(degrees.to(torch.long).unsqueeze(1))
    max_position = values.numel() - 1
    safe_positions = torch.where(valid, positions, torch.zeros_like(positions)).clamp(
        0, max_position
    )
    candidates = values.index_select(0, safe_positions.reshape(-1)).view_as(safe_positions)
    return candidates, valid


def _finish_topk(
    logits: torch.Tensor,
    candidate_tokens: torch.Tensor,
    valid_candidates: torch.Tensor,
    temperatures: torch.Tensor,
    top_k: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    candidate_logits = logits.gather(1, candidate_tokens.to(torch.long)).float()
    candidate_logits = candidate_logits.masked_fill(~valid_candidates, float("-inf"))
    npu = logits.device.type == "npu"
    if npu:
        top_indices = candidate_logits.topk(top_k, dim=1).indices
    else:
        # The CUDA oracle breaks ties by table offset and sorts NaNs last.
        safe_logits = torch.nan_to_num(candidate_logits, nan=float("-inf"))
        top_indices = torch.argsort(safe_logits, dim=1, descending=True, stable=True)[:, :top_k]
    top_valid = valid_candidates.gather(1, top_indices)
    top_tokens = candidate_tokens.gather(1, top_indices).to(torch.int64)
    # Match xLLM by scoring all legal continuations, including those outside Top-K.
    top_logprobs = score_selected_tokens(
        candidate_logits if npu else logits,
        top_indices if npu else top_tokens,
        top_valid,
        temperatures,
        invalid_logprob=_INVALID_LOGIT,
    )
    return top_tokens, top_logprobs


def _bucketed_topk(
    logits: torch.Tensor,
    values: torch.Tensor,
    begins: torch.Tensor,
    degrees: torch.Tensor,
    temperatures: torch.Tensor,
    top_k: int,
    candidate_width: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Process wide degree ranges in geometric buckets."""
    rows = logits.size(0)
    # A short vector can match each bucket's size and silently score the wrong rows.
    validate_temperature_shape(temperatures, rows)
    tokens = torch.empty((rows, top_k), dtype=torch.int64, device=logits.device)
    probs = torch.empty((rows, top_k), dtype=torch.float32, device=logits.device)
    remaining = torch.ones(rows, dtype=torch.bool, device=logits.device)
    widths: list[int] = []
    width = top_k
    while width < candidate_width:
        widths.append(width)
        if width > candidate_width // 2:
            break
        width *= 2

    for width in (*widths, candidate_width):
        mask = remaining & degrees.le(width)
        row_indices = torch.nonzero(mask, as_tuple=False).flatten()
        if row_indices.numel() > 0:
            row_candidates, row_valid = _range_candidates(
                values,
                begins.index_select(0, row_indices),
                degrees.index_select(0, row_indices),
                width,
            )
            row_temps = (
                temperatures.index_select(0, row_indices)
                if temperatures.numel() > 1
                else temperatures
            )
            row_tokens, row_probs = _finish_topk(
                logits.index_select(0, row_indices),
                row_candidates,
                row_valid,
                row_temps,
                top_k,
            )
            tokens.index_copy_(0, row_indices, row_tokens)
            probs.index_copy_(0, row_indices, row_probs)
        remaining = remaining & ~mask
    return tokens, probs


def rec_constrained_topk_torch(
    logits: torch.Tensor,
    sequence_group: torch.Tensor,
    first_token_ids: torch.Tensor,
    prefix1_offsets: torch.Tensor,
    prefix1_values: torch.Tensor,
    prefix1_pair_keys: torch.Tensor,
    prefix2_value_offsets: torch.Tensor,
    prefix2_values: torch.Tensor,
    temperatures: torch.Tensor,
    current_step: int,
    top_k: int,
    max_prefix1_degree: int = 0,
    max_prefix2_degree: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute constrained per-row top-k candidates using PyTorch operators."""
    if logits.dim() != 2:
        raise ValueError(f"logits must be 2-D, got {tuple(logits.shape)}")
    if top_k <= 0:
        raise ValueError("top_k must be positive")
    rows = logits.size(0)
    if logits.device.type == "npu":
        temperatures = temperatures.reshape(-1)
    if current_step == 0:
        allowed = first_token_ids.reshape(-1)
        width = max(top_k, allowed.numel())
        begins = torch.zeros(rows, dtype=torch.long, device=allowed.device)
        degrees = torch.full_like(begins, allowed.numel())
        candidates, valid = _range_candidates(allowed, begins, degrees, width)
        return _finish_topk(logits, candidates, valid, temperatures, top_k)

    if sequence_group is None or sequence_group.size(-1) < current_step:
        raise ValueError("sequence_group does not contain the requested prefix")

    flat = sequence_group.reshape(-1, sequence_group.size(-1))
    if flat.size(0) != rows:
        raise ValueError("sequence_group row count must match logits")

    if current_step == 1:
        values, offsets, bound = prefix1_values, prefix1_offsets, max_prefix1_degree
    elif current_step == 2:
        values, offsets, bound = prefix2_values, prefix2_value_offsets, max_prefix2_degree
    else:
        raise ValueError(f"unsupported current_step={current_step}; expected 0, 1, or 2")

    begins, degrees = constraint_prefix_ranges(
        flat,
        prefix1_offsets,
        prefix1_pair_keys,
        prefix2_value_offsets,
        current_step=current_step,
        vocab_size=prefix1_offsets.numel() - 1,
    )
    # Explicit bounds must cover the whole level so no row falls outside every
    # bucket. Zero infers the width from just the selected rows.
    if bound:
        actual = int((offsets[1:] - offsets[:-1]).max().item()) if offsets.numel() > 1 else 0
        if bound < actual:
            raise ValueError(
                f"max_prefix{current_step}_degree must be 0 (auto) or at least {actual}, got {bound}"
            )
    else:
        bound = int(degrees.max().item()) if degrees.numel() else 0
    width = max(top_k, bound)
    if width <= 2 * top_k:
        candidates, valid = _range_candidates(values, begins, degrees, width)
        return _finish_topk(logits, candidates, valid, temperatures, top_k)
    return _bucketed_topk(logits, values, begins, degrees, temperatures, top_k, width)


def rec_constrained_topk(
    logits: torch.Tensor,
    sequence_group: torch.Tensor,
    first_token_ids: torch.Tensor,
    prefix1_offsets: torch.Tensor,
    prefix1_values: torch.Tensor,
    prefix1_pair_keys: torch.Tensor,
    prefix2_value_offsets: torch.Tensor,
    prefix2_values: torch.Tensor,
    temperatures: torch.Tensor,
    current_step: int,
    top_k: int,
    max_prefix1_degree: int = 0,
    max_prefix2_degree: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Dispatch constrained top-k to a device implementation or Torch fallback."""
    if logits.device.type == "cuda":
        from vllm_gr.ops.cuda.rec_constrained_topk import rec_constrained_topk_cuda

        tokens, logprobs, _, _ = rec_constrained_topk_cuda(
            logits,
            sequence_group,
            first_token_ids,
            prefix1_offsets,
            prefix1_values,
            prefix1_pair_keys,
            prefix2_value_offsets,
            prefix2_values,
            temperatures,
            current_step,
            top_k,
            max_prefix1_degree,
            max_prefix2_degree,
        )
        return tokens, logprobs
    tokens, logprobs = rec_constrained_topk_torch(
        logits,
        sequence_group,
        first_token_ids,
        prefix1_offsets,
        prefix1_values,
        prefix1_pair_keys,
        prefix2_value_offsets,
        prefix2_values,
        temperatures,
        current_step,
        top_k,
        max_prefix1_degree,
        max_prefix2_degree,
    )
    if logits.device.type == "npu":
        tokens = tokens.to(torch.int32)
    return tokens, logprobs


__all__ = ["rec_constrained_topk", "rec_constrained_topk_torch"]
