# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Shared scoring for candidates selected by a Constraint Table.

Constraint Tables restrict which tokens may survive Top-K, but Beam Search
compares candidates from different parent rows.  Their local scores must
therefore use the same vocabulary domain.  Normalizing separately over each
prefix's legal set makes those scores incomparable (a row with one legal token
would always return logprob zero, regardless of model confidence).
"""

from __future__ import annotations

import torch

INVALID_LOGIT = -1.0e20


def validate_temperature_shape(temperatures: torch.Tensor, rows: int) -> None:
    if temperatures.dim() > 1 or temperatures.numel() not in (0, 1, rows):
        raise ValueError("temperatures must be empty or contain one value or one value per row")


def _restore_finite_scores(
    scores: torch.Tensor,
    values: torch.Tensor,
    maxima: torch.Tensor,
    temperatures: torch.Tensor,
) -> None:
    """Correct a rounded-up gap only for selected scores that overflowed."""
    # A finite gap can round up to T * 2**128 before division. Work at
    # half scale and subtract the larger term first to recover the lost
    # remainder. Halfway between FLT_MAX and 2**128 still rounds to infinity.
    limit = temperatures.reshape(-1, 1) * (2.0**127)
    a, b = maxima * 0.5, values * -0.5
    remainder = (limit - torch.maximum(a, b)) - torch.minimum(a, b)
    recover = (scores == -torch.inf) & (remainder > limit * (2.0**-25))
    scores.masked_fill_(recover, torch.finfo(torch.float32).min)


def center_and_scale(
    values: torch.Tensor,
    maxima: torch.Tensor,
    divisors: torch.Tensor,
    *,
    top_k: int | None = None,
) -> torch.Tensor:
    """Center FP32 rows before dividing, without mutating the caller's logits."""
    shift = torch.where(torch.isfinite(maxima), maxima, 0.0)
    # Dividing logits separately can round equal gaps differently across parents.
    # For T > 1, halve both operands and T by the same power of two so even
    # opposite FP32 extremes have a representable difference. Reuse one buffer.
    factor = torch.where(divisors > 1, torch.full_like(divisors, 0.5), torch.ones_like(divisors))
    scaled = (values * factor).sub_(shift * factor).div_(divisors * factor)
    if top_k is not None:
        _restore_finite_scores(scaled[:, :top_k], values[:, :top_k], maxima, divisors)
    return scaled


def window_log_softmax(
    logits: torch.Tensor, temperatures: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return FP32 log probabilities and the original maxima for empty-row handling."""
    values = logits.float()
    maxima = values.amax(dim=1, keepdim=True)
    divisors = torch.where(temperatures == 0, 1.0, temperatures).reshape(-1, 1)
    scaled = center_and_scale(values, maxima, divisors)
    if logits.device.type == "cpu":
        # The CPU FP32 log_softmax reduction can lose many small terms next
        # to a unit peak. Centering already bounds the exponentials by one.
        normalizer = scaled.exp().sum(dim=1, keepdim=True, dtype=torch.float64).log_()
        # Preserve log_softmax's row-wide error signal for a positive infinity.
        normalizer.masked_fill_(maxima == torch.inf, torch.nan)
        return scaled.sub_(normalizer), maxima
    return scaled.log_softmax(dim=1), maxima


def score_selected_tokens(
    logits: torch.Tensor,
    token_ids: torch.Tensor,
    valid_mask: torch.Tensor,
    temperatures: torch.Tensor,
    *,
    vocab_offset: int = 0,
    invalid_logprob: float = INVALID_LOGIT,
) -> torch.Tensor:
    """Return selected-token logprobs over the complete logits window.

    ``token_ids`` remain global table IDs.  ``vocab_offset`` maps them into a
    sliced LM-head projection when one is active.  The available logits window
    is identical for every row, so the returned FP32 values are comparable
    across parent beams while the explicit structural mask remains authoritative.
    """

    if logits.dim() != 2:
        raise ValueError(f"logits must be 2-D, got shape {tuple(logits.shape)}")
    if token_ids.dim() != 2 or valid_mask.shape != token_ids.shape:
        raise ValueError("token_ids and valid_mask must be equal-shape 2-D tensors")
    if token_ids.shape[0] != logits.shape[0]:
        raise ValueError("token_ids row count must match logits")
    if valid_mask.dtype != torch.bool:
        raise TypeError(f"valid_mask must use bool, got {valid_mask.dtype}")
    validate_temperature_shape(temperatures, logits.shape[0])
    if isinstance(vocab_offset, bool) or not isinstance(vocab_offset, int):
        raise TypeError("vocab_offset must be an int")
    if vocab_offset < 0:
        raise ValueError("vocab_offset must be non-negative")

    row_temperatures = temperatures.to(device=logits.device, dtype=torch.float32).reshape(-1)
    if row_temperatures.numel() == 0:
        row_temperatures = torch.ones(logits.shape[0], dtype=torch.float32, device=logits.device)

    local_ids = token_ids.to(torch.long) - vocab_offset
    safe_local_ids = local_ids.clamp(0, logits.shape[1] - 1)
    logprobs, maxima = window_log_softmax(logits, row_temperatures)
    selected_logprobs = logprobs.gather(1, safe_local_ids)
    del logprobs
    _restore_finite_scores(
        selected_logprobs, logits.gather(1, safe_local_ids).float(), maxima, row_temperatures
    )
    # Only an all-negative-infinity row means no viable token. Preserve NaNs
    # from a NaN or +inf anywhere in the window as the beam error signal.
    selected_logprobs.masked_fill_(maxima == -torch.inf, -torch.inf)

    in_window = local_ids.ge(0) & local_ids.lt(logits.shape[1])
    selected_logprobs.masked_fill_(~(valid_mask & in_window), invalid_logprob)
    return selected_logprobs


__all__ = [
    "INVALID_LOGIT",
    "center_and_scale",
    "score_selected_tokens",
    "validate_temperature_shape",
    "window_log_softmax",
]
