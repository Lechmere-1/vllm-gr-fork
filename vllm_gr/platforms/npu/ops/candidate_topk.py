# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Tiled NPU Beam selection with full-vocabulary FP32 normalization."""

from math import prod

import torch
import triton
import triton.language as tl

from vllm_gr.platforms.npu.soc import get_vector_core_count


@triton.jit
def _mask_raw(
    logits,
    scores,
    ROWS: tl.constexpr,
    VOCAB: tl.constexpr,
    STRIDE_R: tl.constexpr,
    STRIDE_V: tl.constexpr,
    TILES: tl.constexpr,
    BLOCK: tl.constexpr,
    CORES: tl.constexpr,
):
    pid = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    for task in tl.range(pid, ROWS * TILES, CORES):
        row = task // TILES
        tile = task % TILES
        col = tile * BLOCK + cols
        val = tl.load(
            logits + row * STRIDE_R + col * STRIDE_V, mask=col < VOCAB, other=-float("inf")
        ).to(tl.float32)
        val = tl.where((val == val) & (tl.abs(val) < float("inf")), val, -float("inf"))
        tl.store(scores + task * BLOCK + cols, val)


@triton.jit
def _scale(raw, max_raw, temp):
    temp = tl.where(temp == 0, 1.0, temp)
    max_raw = tl.where((max_raw == max_raw) & (tl.abs(max_raw) < float("inf")), max_raw, 0.0)
    # Match center_and_scale for both the tiled denominator and selected logits.
    factor = tl.where(temp > 1.0, 0.5, 1.0)
    centered = raw * factor - max_raw * factor
    return tl.where(centered == 0, 0.0, centered / (temp * factor))


@triton.jit
def _restore_finite_scores(score, raw, peak, temp):
    # Match the FP32 overflow midpoint in constraints.scoring. Only selected
    # values need correction since exp(-FLT_MAX) and exp(-inf) are both zero.
    limit = temp * (2.0**127)
    a, b = peak * 0.5, raw * -0.5
    remainder = (limit - tl.maximum(a, b)) - tl.minimum(a, b)
    recover = (score == -float("inf")) & (remainder > limit * (2.0**-25))
    return tl.where(recover, -3.4028234663852886e38, score)


# Trie groups change the row count and, for small groups, the launch grid.
@triton.jit(do_not_specialize=["ROWS", "CORES"])
def _normalizer_sum(
    logits,
    temperatures,
    selected_values,
    sums,
    ROWS,
    VOCAB: tl.constexpr,
    STRIDE_R: tl.constexpr,
    STRIDE_V: tl.constexpr,
    TEMP_STRIDE: tl.constexpr,
    CANDIDATES: tl.constexpr,
    TILES: tl.constexpr,
    BLOCK: tl.constexpr,
    CORES,
    IGNORE_NONFINITE: tl.constexpr = True,
):
    pid = tl.program_id(0)
    local = tl.arange(0, BLOCK)
    for task in tl.range(pid, ROWS * TILES, CORES):
        row = task // TILES
        tile = task % TILES
        col = tile * BLOCK + local
        base = row.to(tl.int64) * STRIDE_R
        raw = tl.load(logits + base + col * STRIDE_V, mask=col < VOCAB, other=-float("inf")).to(
            tl.float32
        )
        # Unconstrained selection drops non-finite values. A poisoned
        # constraint window must instead propagate the beam error signal.
        if IGNORE_NONFINITE:
            raw = tl.where((raw == raw) & (tl.abs(raw) < float("inf")), raw, -float("inf"))
        temp = tl.load(temperatures + row * TEMP_STRIDE).to(tl.float32)
        max_raw = tl.load(selected_values + row * CANDIDATES)
        scaled = _scale(raw, max_raw, temp)
        total = tl.sum(tl.exp(scaled), axis=0)
        tl.store(sums + task, total)


@triton.jit
def _finalize(
    values,
    order,
    local_indices,
    temperatures,
    sums,
    out_ids,
    out_probs,
    out_valid,
    ROWS: tl.constexpr,
    CANDIDATES: tl.constexpr,
    TEMP_STRIDE: tl.constexpr,
    TILES: tl.constexpr,
    SUM_BLOCK: tl.constexpr,
    COUNT: tl.constexpr,
    TOP_K: tl.constexpr,
    OUT_BLOCK: tl.constexpr,
    KEEP: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    t = tl.arange(0, SUM_BLOCK)
    vals = tl.load(sums + row * TILES + t, mask=t < TILES, other=0.0)
    normalizer = tl.log(tl.sum(vals, axis=0))
    normalizer = tl.where(
        (normalizer == normalizer) & (tl.abs(normalizer) < float("inf")), normalizer, 0.0
    )
    max_raw = tl.load(values + row * CANDIDATES)
    temp = tl.load(temperatures + row * TEMP_STRIDE).to(tl.float32)
    k = tl.arange(0, OUT_BLOCK)
    raw = tl.load(values + row * CANDIDATES + k, mask=k < COUNT, other=-float("inf"))
    pos = tl.load(order + row * CANDIDATES + k, mask=k < COUNT, other=0).to(tl.int32)
    tile = pos // KEEP
    local_rank = pos % KEEP
    # Avoid a separate compact-ID copy/offset tensor. The merge index points
    # directly into the retained prefix of the corresponding local tile.
    ids = tl.load(
        local_indices + (row * TILES + tile) * BLOCK + local_rank, mask=k < COUNT, other=0
    ).to(tl.int32)
    ids = ids + tile * BLOCK
    scored = _restore_finite_scores(_scale(raw, max_raw, temp), raw, max_raw, temp)
    valid = (k < COUNT) & (scored == scored) & (tl.abs(scored) < float("inf"))
    prob = tl.where(valid, scored - normalizer, -float("inf"))
    ids = tl.where(valid, ids, 0)
    tl.store(out_ids + row * TOP_K + k, ids, mask=k < TOP_K)
    tl.store(out_probs + row * TOP_K + k, prob, mask=k < TOP_K)
    tl.store(out_valid + row * TOP_K + k, valid, mask=k < TOP_K)


class CandidateWorkspace:
    """One bounded, runner-owned full-vocabulary candidate scratch allocation.

    Its result views are borrowed until the next selection. Beam advance
    consumes them on the serving stream before scratch is reused.
    """

    tile = 4096

    def __init__(self, max_rows: int, max_vocab_size: int, max_top_k: int, device: torch.device):
        self.max_rows = max_rows
        self.max_vocab_size = max_vocab_size
        self.max_top_k = max_top_k
        self.tile = min(self.tile, max(1024, triton.next_power_of_2(max_vocab_size)))
        tiles = triton.cdiv(max_vocab_size, self.tile)
        keep = triton.next_power_of_2(min(max_top_k, self.tile))
        local = max_rows * tiles * self.tile
        compact = max_rows * tiles * keep
        outputs = max_rows * max_top_k
        self.padded = torch.empty(local, dtype=torch.float32, device=device)
        self.local_values = torch.empty_like(self.padded)
        self.local_indices = torch.empty(local, dtype=torch.int64, device=device)
        self.compact_values = torch.empty(compact, dtype=torch.float32, device=device)
        self.merge_values = torch.empty_like(self.compact_values)
        self.merge_indices = torch.empty(compact, dtype=torch.int64, device=device)
        self.sums = torch.empty(max_rows * tiles, dtype=torch.float32, device=device)
        self.ids = torch.empty(outputs, dtype=torch.int32, device=device)
        self.probs = torch.empty(outputs, dtype=torch.float32, device=device)
        self.valid = torch.empty(outputs, dtype=torch.bool, device=device)

    @property
    def memory_bytes(self) -> int:
        return sum(
            t.numel() * t.element_size()
            for t in (
                self.padded,
                self.local_values,
                self.local_indices,
                self.compact_values,
                self.merge_values,
                self.merge_indices,
                self.sums,
                self.ids,
                self.probs,
                self.valid,
            )
        )

    @staticmethod
    def view(buffer: torch.Tensor, *shape: int) -> torch.Tensor:
        # Flat backing storage permits a compact view even when B/W/K varies.
        return buffer[: prod(shape)].view(shape)


def select_npu_candidates(
    logits: torch.Tensor,
    temperatures: torch.Tensor,
    top_k: int,
    *,
    workspace: CandidateWorkspace | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Retain exact local top-k candidates, merge globally by score/ID."""
    rows, vocab = logits.shape
    if workspace is None:
        # Standalone selector callers own independent output tensors.
        workspace = CandidateWorkspace(rows, vocab, top_k, logits.device)
    if rows > workspace.max_rows or vocab > workspace.max_vocab_size or top_k > workspace.max_top_k:
        raise ValueError("candidate workspace capacity exceeded")
    tile = workspace.tile
    count = min(top_k, vocab)
    tiles = triton.cdiv(vocab, tile)
    keep = triton.next_power_of_2(min(count, tile))
    device = logits.device
    cores = min(
        get_vector_core_count(
            device.index if device.index is not None else torch.npu.current_device()
        ),
        rows * tiles,
    )
    si, sv = logits.stride()
    padded = workspace.view(workspace.padded, rows, tiles, tile)
    local_values = workspace.view(workspace.local_values, rows, tiles, tile)
    local_indices = workspace.view(workspace.local_indices, rows, tiles, tile)
    _mask_raw[(cores,)](logits, padded, rows, vocab, si, sv, tiles, tile, cores)
    torch.sort(padded, dim=-1, descending=True, stable=True, out=(local_values, local_indices))
    # Stable local order followed by tile-ID order gives the exact global
    # lower-token-ID tie break. Compact only scores for the global merge.
    compact = workspace.view(workspace.compact_values, rows, tiles, keep)
    compact.copy_(local_values[:, :, :keep])
    cand = tiles * keep
    values = workspace.view(workspace.merge_values, rows, cand)
    order = workspace.view(workspace.merge_indices, rows, cand)
    torch.sort(compact.view(rows, cand), dim=-1, descending=True, stable=True, out=(values, order))
    sums = workspace.view(workspace.sums, rows, tiles)
    temp_stride = 0 if temperatures.numel() == 1 else temperatures.stride(0)
    _normalizer_sum[(cores,)](
        logits,
        temperatures,
        values,
        sums,
        rows,
        vocab,
        si,
        sv,
        temp_stride,
        cand,
        tiles,
        tile,
        cores,
    )
    ids = workspace.view(workspace.ids, rows, top_k)
    probs = workspace.view(workspace.probs, rows, top_k)
    valid = workspace.view(workspace.valid, rows, top_k)
    _finalize[(rows,)](
        values,
        order,
        local_indices,
        temperatures,
        sums,
        ids,
        probs,
        valid,
        rows,
        cand,
        temp_stride,
        tiles,
        triton.next_power_of_2(tiles),
        count,
        top_k,
        triton.next_power_of_2(top_k),
        keep,
        tile,
    )
    return ids, probs, valid
