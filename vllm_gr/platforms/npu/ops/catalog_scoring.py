# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Catalog ID translation and shared-window candidate scoring on Ascend."""

import torch
import triton
import triton.language as tl

from vllm_gr.constraints.scoring import INVALID_LOGIT, window_log_softmax
from vllm_gr.platforms.npu.soc import get_vector_core_count

from .candidate_topk import _normalizer_sum, _restore_finite_scores, _scale

# Keep both the FP32 row and the stage ID map in local memory for tl.gather.
MAX_WINDOW = 8192


@triton.jit(do_not_specialize=["size", "cores"])
def _ranking_logits(Logits, Ranks, size, cores, BLOCK: tl.constexpr):
    for tile in tl.range(tl.program_id(0), (size - 1) // BLOCK + 1, cores):
        offset = tile.to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
        value = tl.load(Logits + offset, offset < size, other=0.0).to(tl.float32)
        # Exact for widened FP16/BF16 and for the entire FP32 negative tail.
        rank = tl.maximum(-2.0e38, tl.minimum(2.0e38, value * 0.5))
        tl.store(Ranks + offset, rank, offset < size)


def ranking_logits(logits: torch.Tensor) -> torch.Tensor:
    """Widen and bound xLLM's ordering keys in one pass over contiguous logits."""
    ranks = torch.empty_like(logits, dtype=torch.float32)
    block = 8192
    size = logits.numel()
    cores = min(get_vector_core_count(logits.get_device()), triton.cdiv(size, block))
    _ranking_logits[(cores,)](logits, ranks, size, cores, block)
    return ranks


@triton.jit(do_not_specialize=["rows"])
def _local_prefixes(
    Prefixes,
    First,
    Second,
    Output,
    rows,
    VOCAB: tl.constexpr,
    PAD: tl.constexpr,
    STEP: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    live = row < rows
    for i in tl.static_range(3):
        if i < STEP:
            token = tl.load(Prefixes + row * 3 + i, live, other=0)
            safe = tl.minimum(tl.maximum(token, 0), VOCAB - 1)
            mapped = tl.load((First if i == 0 else Second) + safe)
            value = tl.where((token >= 0) & (token < VOCAB), mapped, PAD)
        else:
            value = tl.full((BLOCK,), 0, tl.int32)
        tl.store(Output + row * 3 + i, value, live)


def local_prefixes(
    prefixes: torch.Tensor,
    maps: tuple[torch.Tensor, torch.Tensor],
    padding: int,
    step: int,
) -> torch.Tensor:
    """Translate the live prefix and zero the unused xLLM columns."""
    rows = len(prefixes)
    result = torch.empty_like(prefixes)
    block = 64
    _local_prefixes[(triton.cdiv(rows, block),)](
        prefixes, *maps, result, rows, maps[0].numel(), padding, step, block
    )
    return result


@triton.jit(do_not_specialize=["width", "k"])
def _gather_candidates(
    Logits,
    Temperatures,
    Logprobs,
    Maxima,
    Ids,
    Mask,
    StageIds,
    Scores,
    Tokens,
    width,
    k,
    ROW_STRIDE: tl.constexpr,
    TEMP_STRIDE: tl.constexpr,
    INVALID: tl.constexpr,
    BLOCK: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    row = tl.program_id(0)
    col = tl.arange(0, BLOCK)
    slot = tl.arange(0, BLOCK_K)
    offset = row * k + slot
    token = tl.load(Ids + offset, slot < k, other=0)
    valid = tl.load(Mask + offset, slot < k, other=0) != 0
    safe = tl.minimum(tl.maximum(token, 0), width - 1)
    # Read contiguous rows, then gather locally. Indirect global reads for
    # every selected token are expensive even at moderate Beam widths.
    mapping = tl.load(StageIds + col, col < width, other=0).to(tl.int32)
    mapped = tl.gather(mapping, safe, axis=0)
    values = tl.load(Logprobs + row * width + col, col < width, other=0.0)
    score = tl.gather(values, safe, axis=0)
    peak = tl.load(Maxima + row)
    # Avoid an indirect read of the original logits on ordinary rows.
    if tl.max((score == -float("inf")).to(tl.int32), axis=0) != 0:
        raw = tl.load(Logits + row.to(tl.int64) * ROW_STRIDE + safe).to(tl.float32)
        temp = tl.load(Temperatures + row * TEMP_STRIDE)
        score = _restore_finite_scores(score, raw, peak, temp)
    score = tl.where(peak == -float("inf"), -float("inf"), score)
    in_window = (token >= 0) & (token < width)
    tl.store(Scores + offset, tl.where(valid & in_window, score, INVALID), slot < k)
    tl.store(Tokens + offset, tl.where(valid, mapped, 0), slot < k)


def score_compact_candidates(
    window: torch.Tensor,
    token_ids: torch.Tensor,
    mask: torch.Tensor,
    temperatures: torch.Tensor,
    stage_ids: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Score validated xLLM outputs over the same unpadded window as the reference."""
    rows, k = token_ids.shape
    width = window.shape[1]
    logprobs, maxima = window_log_softmax(window, temperatures)
    scores = torch.empty_like(token_ids, dtype=torch.float32)
    tokens = torch.empty_like(token_ids)
    block_k = max(128, triton.next_power_of_2(k))
    _gather_candidates[(rows,)](
        window,
        temperatures,
        logprobs,
        maxima,
        token_ids,
        mask,
        stage_ids,
        scores,
        tokens,
        width,
        k,
        window.stride(0),
        0 if temperatures.numel() == 1 else temperatures.stride(0),
        INVALID_LOGIT,
        max(triton.next_power_of_2(width), block_k),
        block_k,
    )
    return tokens, scores


@triton.jit(do_not_specialize=["k"])
def _score_wide_rows(
    Logits,
    Maxima,
    Temperatures,
    Sums,
    Ids,
    Mask,
    Scores,
    WIDTH: tl.constexpr,
    ROW_STRIDE: tl.constexpr,
    TEMP_STRIDE: tl.constexpr,
    k,
    TILES: tl.constexpr,
    SUM_BLOCK: tl.constexpr,
    BLOCK_K: tl.constexpr,
    INVALID: tl.constexpr,
):
    row = tl.program_id(0)
    tile = tl.arange(0, SUM_BLOCK)
    parts = tl.load(Sums + row * TILES + tile, tile < TILES, other=0.0)
    denominator = tl.log(tl.sum(parts, axis=0))
    peak = tl.load(Maxima + row)
    temp = tl.load(Temperatures + row * TEMP_STRIDE)
    col = tl.arange(0, BLOCK_K)
    offset = row * k + col
    token = tl.load(Ids + offset, col < k, other=0)
    valid = tl.load(Mask + offset, col < k, other=0) != 0
    safe = tl.minimum(tl.maximum(token, 0), WIDTH - 1)
    base = row.to(tl.int64) * ROW_STRIDE
    value = tl.load(Logits + base + safe).to(tl.float32)
    score = _restore_finite_scores(_scale(value, peak, temp), value, peak, temp) - denominator
    score = tl.where(peak == float("inf"), float("nan"), score)
    score = tl.where(peak == -float("inf"), -float("inf"), score)
    legal = valid & (token >= 0) & (token < WIDTH)
    tl.store(Scores + offset, tl.where(legal, score, INVALID), col < k)


def score_wide_candidates(
    window: torch.Tensor,
    token_ids: torch.Tensor,
    mask: torch.Tensor,
    temperatures: torch.Tensor,
) -> torch.Tensor:
    """Reduce the complete window in tiles, keeping only one FP32 sum per tile."""
    rows, width = window.shape
    k = token_ids.shape[1]
    tile = 4096
    tiles = triton.cdiv(width, tile)
    device = window.device
    cores = min(
        get_vector_core_count(
            device.index if device.index is not None else torch.npu.current_device()
        ),
        rows * tiles,
    )
    temp_stride = 0 if temperatures.numel() == 1 else temperatures.stride(0)
    maxima = window.amax(dim=1).float()
    sums = torch.empty((rows, tiles), dtype=torch.float32, device=device)
    # Unlike unconstrained Top-K, the largest legal logit need not be the
    # row maximum. Use the same full-window maximum in both passes.
    _normalizer_sum[(cores,)](
        window,
        temperatures,
        maxima,
        sums,
        rows,
        width,
        *window.stride(),
        temp_stride,
        1,
        tiles,
        tile,
        cores,
        IGNORE_NONFINITE=False,
    )
    scores = torch.empty_like(token_ids, dtype=torch.float32)
    _score_wide_rows[(rows,)](
        window,
        maxima,
        temperatures,
        sums,
        token_ids,
        mask,
        scores,
        width,
        window.stride(0),
        temp_stride,
        k,
        tiles,
        triton.next_power_of_2(tiles),
        # A single-lane indirect load fails to lower on Ascend. Use the
        # same masked vector width as the compact gather, even for K=1.
        max(128, triton.next_power_of_2(k)),
        INVALID_LOGIT,
    )
    return scores
