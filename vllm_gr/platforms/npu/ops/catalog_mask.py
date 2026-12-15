# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Build the structural CSR3 mask for one root in one NPU launch."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
import triton
import triton.language as tl

if TYPE_CHECKING:
    from vllm_gr.constraints.table import ConstraintTableMetadata


@triton.jit(do_not_specialize=["ROWS", "FIRST_COUNT"])
def _catalog_mask_kernel(
    PREFIXES,
    FIRST_OFFSETS,
    SECOND_IDS,
    PAIR_OFFSETS,
    OUT,
    ROWS,
    ROW_STRIDE: tl.constexpr,
    TOKEN_STRIDE: tl.constexpr,
    VOCAB: tl.constexpr,
    FIRST_COUNT,
    STEP: tl.constexpr,
    K: tl.constexpr,
    BLOCK_ROWS: tl.constexpr,
    BLOCK_K: tl.constexpr,
    SEARCH_STEPS: tl.constexpr,
):
    row = tl.program_id(0) * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS)
    col = tl.arange(0, BLOCK_K)
    live = row < ROWS
    if STEP == 0:
        count = tl.zeros((BLOCK_ROWS,), tl.int32) + FIRST_COUNT
    else:
        a = tl.load(PREFIXES + row * ROW_STRIDE, mask=live, other=-1)
        valid_a = live & (a >= 0) & (a < VOCAB)
        # Keep every gather address inside its allocation even for invalid IDs.
        # Some Ascend codegen paths evaluate the address before the lane predicate.
        safe_a = tl.minimum(tl.maximum(a, 0), VOCAB - 1)
        lo = tl.load(FIRST_OFFSETS + safe_a)
        hi = tl.load(FIRST_OFFSETS + safe_a + 1)
        hi = tl.where(valid_a, hi, lo)
        if STEP == 1:
            count = hi - lo
        else:
            b = tl.load(PREFIXES + row * ROW_STRIDE + TOKEN_STRIDE, mask=valid_a, other=-1)
            # Search only this first token's sorted slice. Its indices also address
            # the next level of offsets, so we need no global int64 pair keys.
            stop = hi
            last = tl.maximum(stop - 1, 0)
            for _ in tl.range(0, SEARCH_STEPS, loop_unroll_factor=1):
                mid = lo + (hi - lo) // 2
                search = lo < hi
                safe_mid = tl.minimum(mid, last)
                value = tl.load(SECOND_IDS + safe_mid)
                lo = tl.where(search & (value < b), mid + 1, lo)
                hi = tl.where(search & (value >= b), mid, hi)
            safe_lo = tl.minimum(lo, last)
            value = tl.load(SECOND_IDS + safe_lo)
            found = (lo < stop) & (b >= 0) & (b < VOCAB) & (value == b)
            x = tl.load(PAIR_OFFSETS + safe_lo)
            y = tl.load(PAIR_OFFSETS + safe_lo + 1)
            count = tl.where(found, y - x, 0)
    tl.store(
        OUT + row[:, None] * K + col[None, :],
        col[None, :] < count[:, None],
        mask=live[:, None] & (col[None, :] < K),
    )


def canonical_valid_mask(
    prefixes: torch.Tensor,
    tables: tuple[torch.Tensor, ...],
    metadata: ConstraintTableMetadata,
    step: int,
    top_k: int,
) -> torch.Tensor:
    """Build the legal prefix mask from the original, global-ID tables.

    A valid candidate can have ID zero or a non-finite score. Only the
    catalog determines which slots are padding.
    """
    if step not in (0, 1, 2):
        raise ValueError("step must be 0, 1 or 2")
    if prefixes.ndim != 2 or prefixes.shape[1] < step:
        raise ValueError("prefixes must be a matrix with at least step columns")
    if top_k < 1:
        raise ValueError("top_k must be positive")

    first_ids, first_offsets, second_ids, _, pair_offsets, _ = tables
    rows = prefixes.shape[0]
    if rows == 0 or (step == 2 and second_ids.numel() == 0):
        return torch.zeros((rows, top_k), dtype=torch.bool, device=prefixes.device)

    # Every Prefill row uses the same root. A full first level needs no
    # prefix lookup or comparison, even when a legal token has ID zero.
    if step == 0 and first_ids.numel() >= top_k:
        return torch.ones((rows, top_k), dtype=torch.bool, device=prefixes.device)

    out = torch.empty((rows, top_k), dtype=torch.bool, device=prefixes.device)
    block_rows = 16
    # A lower bound on a slice of size 2**n can take n + 1 comparisons.
    search_steps = metadata.max_prefix1_degree.bit_length()
    _catalog_mask_kernel[(triton.cdiv(rows, block_rows),)](
        prefixes,
        first_offsets,
        second_ids,
        pair_offsets,
        out,
        rows,
        *prefixes.stride(),
        metadata.vocab_size,
        first_ids.numel(),
        step,
        top_k,
        block_rows,
        triton.next_power_of_2(top_k),
        search_steps,
    )
    return out
