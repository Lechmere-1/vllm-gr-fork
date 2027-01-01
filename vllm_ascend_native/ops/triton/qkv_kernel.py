# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
# SPDX-FileCopyrightText: Copyright (c) 2025 Huawei Technologies Co., Ltd.
"""Ascend SIMD QKV split, Q/K RMSNorm and full NeoX RoPE.

Adapted from vLLM-Ascend v0.30.0rc2, Apache-2.0:
vllm_ascend/ops/triton/linearnorm/split_qkv_rmsnorm_rope.py.
Only the Qwen3 no-norm-bias, full-head-128 path is used. The norm intermediate
and outputs retain the input scalar type (BF16 or FP16).
"""

from dataclasses import dataclass
from functools import lru_cache

import torch
import triton
import triton.language as tl
from triton.language.extra.cann.extension import (
    extract_slice,
    get_element,
    insert_slice,
)

from vllm_ascend_native.ops import use_offline_prefill
from vllm_ascend_native.runtime.soc import (
    ASCEND_950_SOC,
    get_vector_core_count,
    is_a2_soc,
    needs_qkv_rsqrt_refinement,
)


@triton.jit
def _rotate_store(
    out_ptr,
    x,
    start,
    rows,
    valid,
    cos,
    sin,
    TILE: tl.constexpr,
    HEADS: tl.constexpr,
    DIM: tl.constexpr,
    STORE_HALVES: tl.constexpr,
    PACKED_INPUT: tl.constexpr,
):
    HALF: tl.constexpr = DIM // 2
    WIDTH: tl.constexpr = HEADS * DIM
    left = extract_slice(x, offsets=(0, 0, 0), sizes=(TILE, HEADS, HALF), strides=(1, 1, 1))
    right = extract_slice(x, offsets=(0, 0, HALF), sizes=(TILE, HEADS, HALF), strides=(1, 1, 1))
    lo = (left * cos - right * sin).to(x.dtype)
    hi = (right * cos + left * sin).to(x.dtype)
    if STORE_HALVES:
        # Avoid a full-width temporary for the wider query projection.
        heads = tl.arange(0, HEADS)
        cols = tl.arange(0, HALF)
        offsets = rows[:, None, None] * WIDTH + heads[None, :, None] * DIM + cols[None, None, :]
        mask = valid[:, None, None]
        tl.store(out_ptr + offsets, lo, mask=mask)
        tl.store(out_ptr + offsets + HALF, hi, mask=mask)
    else:
        rotated = tl.zeros((TILE, HEADS, DIM), dtype=x.dtype)
        rotated = insert_slice(
            rotated, lo, offsets=(0, 0, 0), sizes=(TILE, HEADS, HALF), strides=(1, 1, 1)
        )
        rotated = insert_slice(
            rotated, hi, offsets=(0, 0, HALF), sizes=(TILE, HEADS, HALF), strides=(1, 1, 1)
        )
        if PACKED_INPUT:
            tl.store(
                out_ptr + start * WIDTH + tl.arange(0, TILE * WIDTH),
                rotated.reshape(TILE * WIDTH),
            )
        else:
            out_cols = tl.arange(0, WIDTH)
            tl.store(
                out_ptr + rows[:, None] * WIDTH + out_cols[None, :],
                rotated.reshape(TILE, WIDTH),
                mask=valid[:, None] & (out_cols[None, :] < WIDTH),
            )


# Specializing a single token can unroll the wide projection past the UB limit.
@triton.jit(do_not_specialize=["num_tokens"])
def _split_qkv_norm_rope(
    input_ptr,
    q_ptr,
    k_ptr,
    v_ptr,
    q_weight_ptr,
    k_weight_ptr,
    positions_ptr,
    cache_ptr,
    num_tokens,
    Q_SIZE: tl.constexpr,
    KV_SIZE: tl.constexpr,
    TOTAL_SIZE: tl.constexpr,
    Q_HEADS: tl.constexpr,
    KV_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    HALF: tl.constexpr,
    EPS: tl.constexpr,
    CORES: tl.constexpr,
    ROW_TILE: tl.constexpr,
    V_ROW_TILE: tl.constexpr,
    REFINE_RSQRT: tl.constexpr,
    ONE_TILE: tl.constexpr,
    DIRECT_POSITION: tl.constexpr,
    PACKED_INPUT: tl.constexpr,
):
    pid = tl.program_id(0)
    scalar_dtype: tl.constexpr = input_ptr.dtype.element_ty
    if PACKED_INPUT:
        # Partition complete tiles, keeping each worker's rows contiguous.
        tiles = num_tokens // ROW_TILE
        first_row = (pid * tiles // CORES) * ROW_TILE
        last_row = ((pid + 1) * tiles // CORES) * ROW_TILE
        rows_per_core = last_row - first_row
    else:
        rows_per_core = ROW_TILE if ONE_TILE else tl.cdiv(num_tokens, CORES)
        first_row = pid * rows_per_core
        last_row = num_tokens if ONE_TILE else min(first_row + rows_per_core, num_tokens)
    row_offsets = first_row + tl.arange(0, ROW_TILE)
    qk_cols = tl.arange(0, Q_SIZE + KV_SIZE)
    kv_cols = tl.arange(0, KV_SIZE)
    rotary_cols = tl.arange(0, HEAD_DIM)
    q_weight = tl.load(q_weight_ptr + rotary_cols)
    k_weight = tl.load(k_weight_ptr + rotary_cols)

    iterations = 1 if ONE_TILE else tl.cdiv(rows_per_core, ROW_TILE)
    for iteration in tl.range(iterations):
        rows = row_offsets + iteration * ROW_TILE
        valid = rows < last_row
        start = first_row + iteration * ROW_TILE
        if PACKED_INPUT:
            # A full QKV row is contiguous. Read it once and retire the untouched
            # V columns before materializing the larger FP32 head intermediates.
            packed = tl.load(
                input_ptr + start * TOTAL_SIZE + tl.arange(0, ROW_TILE * TOTAL_SIZE)
            ).reshape(ROW_TILE, TOTAL_SIZE)
            values = extract_slice(
                packed, offsets=(0, Q_SIZE + KV_SIZE), sizes=(ROW_TILE, KV_SIZE), strides=(1, 1)
            )
            tl.store(
                v_ptr + start * KV_SIZE + tl.arange(0, ROW_TILE * KV_SIZE),
                values.reshape(ROW_TILE * KV_SIZE),
            )
            qk = extract_slice(
                packed, offsets=(0, 0), sizes=(ROW_TILE, Q_SIZE + KV_SIZE), strides=(1, 1)
            )
        else:
            qk = tl.load(
                input_ptr + rows[:, None] * TOTAL_SIZE + qk_cols[None, :],
                mask=valid[:, None] & (qk_cols[None, :] < Q_SIZE + KV_SIZE),
                other=0,
            )
        if ONE_TILE:
            qk = qk.reshape(ROW_TILE, Q_HEADS + KV_HEADS, HEAD_DIM)
            # Beam siblings often share one position. Load it once and replace
            # only rows whose position differs, including mixed prefill tiles.
            first_pos = tl.load(positions_ptr + first_row)
            first = tl.load(cache_ptr + first_pos * HEAD_DIM + rotary_cols)
            cache = tl.broadcast_to(first[None, :], (ROW_TILE, HEAD_DIM))
            for i in tl.static_range(1, ROW_TILE):
                pos = tl.load(positions_ptr + tl.minimum(first_row + i, num_tokens - 1))
                if pos != first_pos:
                    row = tl.load(cache_ptr + pos * HEAD_DIM + rotary_cols)
                    cache = insert_slice(
                        cache,
                        row.reshape(1, HEAD_DIM),
                        offsets=(i, 0),
                        sizes=(1, HEAD_DIM),
                        strides=(1, 1),
                    )
        elif DIRECT_POSITION:
            # A wide projection fits one row per iteration. Clamp inactive
            # cores to the last valid position, just as for partial tiles.
            qk = qk.reshape(Q_HEADS + KV_HEADS, HEAD_DIM)
            pos = tl.load(positions_ptr + tl.minimum(first_row + iteration, num_tokens - 1))
            cache = tl.load(cache_ptr + pos * HEAD_DIM + rotary_cols)
        else:
            qk = qk.reshape(ROW_TILE * (Q_HEADS + KV_HEADS), HEAD_DIM)
            if PACKED_INPUT:
                positions = tl.load(positions_ptr + rows)
            else:
                positions = tl.load(positions_ptr + rows, mask=valid, other=0)
            cache = tl.zeros((ROW_TILE, HEAD_DIM), dtype=scalar_dtype)
            for i in tl.range(ROW_TILE):
                position = get_element(positions, (i,))
                row = tl.load(cache_ptr + position * HEAD_DIM + rotary_cols)
                cache = insert_slice(
                    cache,
                    row.reshape(1, HEAD_DIM),
                    offsets=(i, 0),
                    sizes=(1, HEAD_DIM),
                    strides=(1, 1),
                )
        cache = cache.reshape(ROW_TILE, 1, HEAD_DIM)
        # Native FP16 mRoPE multiplies and adds in FP32 after the RMSNorm
        # result has been rounded to FP16. Promote the shared coefficients
        # so neither product rounds before the rotation is complete.
        if scalar_dtype == tl.float16:
            cache = cache.to(tl.float32)
        cos = extract_slice(cache, offsets=(0, 0, 0), sizes=(ROW_TILE, 1, HALF), strides=(1, 1, 1))
        sin = extract_slice(
            cache, offsets=(0, 0, HALF), sizes=(ROW_TILE, 1, HALF), strides=(1, 1, 1)
        )

        # Reduce each head in FP32 and round the weighted norm before RoPE.
        qk_fp32 = qk.to(tl.float32)
        mean_eps = tl.sum(qk_fp32 * qk_fp32, axis=-1) / HEAD_DIM + EPS
        if REFINE_RSQRT:
            # Match native Ascend 950 RMSNorm before rounding to the model dtype.
            # Include the product's rounding error in the Newton correction.
            estimate = tl.rsqrt(mean_eps)
            product = mean_eps * estimate
            product_error = tl.fma(-mean_eps, estimate, product)
            one = tl.full(mean_eps.shape, 1.0, tl.float32)
            residual = tl.fma(-product, estimate, one)
            residual = tl.fma(product_error, estimate, residual)
            inv_rms = tl.fma(0.5 * estimate, residual, estimate)
        else:
            inv_rms = 1.0 / tl.sqrt(mean_eps)
        normalized = (qk_fp32 * tl.expand_dims(inv_rms, -1)).reshape(
            ROW_TILE, Q_HEADS + KV_HEADS, HEAD_DIM
        )
        q = extract_slice(
            normalized, offsets=(0, 0, 0), sizes=(ROW_TILE, Q_HEADS, HEAD_DIM), strides=(1, 1, 1)
        )
        q = (q * q_weight).to(scalar_dtype)
        _rotate_store(
            q_ptr,
            q,
            start,
            rows,
            valid,
            cos,
            sin,
            ROW_TILE,
            Q_HEADS,
            HEAD_DIM,
            ONE_TILE,
            PACKED_INPUT,
        )

        k = extract_slice(
            normalized,
            offsets=(0, Q_HEADS, 0),
            sizes=(ROW_TILE, KV_HEADS, HEAD_DIM),
            strides=(1, 1, 1),
        )
        k = (k * k_weight).to(scalar_dtype)
        _rotate_store(
            k_ptr,
            k,
            start,
            rows,
            valid,
            cos,
            sin,
            ROW_TILE,
            KV_HEADS,
            HEAD_DIM,
            False,
            PACKED_INPUT,
        )

    if not PACKED_INPUT:
        # On Ascend 950, each tiled program copies V for exactly its own Q/K rows.
        v_rows = first_row + tl.arange(0, V_ROW_TILE)
        v_iterations = 1 if ONE_TILE else tl.cdiv(rows_per_core, V_ROW_TILE)
        for _ in tl.range(v_iterations):
            valid = v_rows < last_row
            mask = valid[:, None] & (kv_cols[None, :] < KV_SIZE)
            values = tl.load(
                input_ptr + v_rows[:, None] * TOTAL_SIZE + Q_SIZE + KV_SIZE + kv_cols[None, :],
                mask=mask,
                other=0,
            )
            tl.store(v_ptr + v_rows[:, None] * KV_SIZE + kv_cols[None, :], values, mask=mask)
            v_rows += V_ROW_TILE


@lru_cache(maxsize=None)
def _kernel_config(device_index: int) -> tuple[int, int]:
    return get_vector_core_count(device_index), torch.npu.get_soc_version()


@dataclass(frozen=True, slots=True)
class _Ascend950Tiling:
    """Select the number of token rows per Ascend 950 QKV program."""

    # Budgets for individual input and FP32 norm tiles, not total UB capacity.
    qkv_tile_bytes: int = 48 * 1024
    norm_tile_bytes: int = 72 * 1024
    max_tile_rows: int = 8

    # Narrow projections can trade parallelism for fewer short programs.
    short_rows_per_core: int = 2
    short_min_capacity: int = 6
    short_core_fraction: tuple[int, int] = (2, 3)

    # Each extra row unrolls a position lookup. Limit tile height for shorter waves.
    medium_tile_rows: int = 4
    long_rows_per_core: int = 24

    def tile_rows(self, tokens: int, cores: int, q_size: int, kv_size: int, fallback: int) -> int:
        # BF16 and FP16 inputs have the same element size.
        input_rows = self.qkv_tile_bytes // (torch.bfloat16.itemsize * (q_size + 2 * kv_size))
        norm_rows = self.norm_tile_bytes // (torch.float32.itemsize * (q_size + kv_size))
        capacity = min(input_rows, norm_rows, self.max_tile_rows)
        if not capacity:
            return 0

        rows_per_core = triton.cdiv(tokens, cores)
        if rows_per_core <= capacity:
            if rows_per_core <= self.short_rows_per_core and capacity >= self.short_min_capacity:
                numerator, denominator = self.short_core_fraction
                return triton.cdiv(tokens * denominator, cores * numerator)
            return rows_per_core

        # Balance the last wave without increasing the number of waves.
        limit = capacity
        # Keep the full budget for narrow projections when the original loop fits more rows.
        if rows_per_core < self.long_rows_per_core and fallback <= capacity:
            limit = min(limit, self.medium_tile_rows)
        waves = triton.cdiv(rows_per_core, limit)
        return triton.cdiv(rows_per_core, waves)


_ASCEND_950_TILING = _Ascend950Tiling()


def _tile_rows(soc: int, tokens: int, cores: int, q_size: int, kv_size: int, fallback: int) -> int:
    """Return rows per program, or zero to keep the original per-core loop."""
    if soc != ASCEND_950_SOC or tokens == 0:
        return 0
    return _ASCEND_950_TILING.tile_rows(tokens, cores, q_size, kv_size, fallback)


def fused_qkv_rmsnorm_rope(
    qkv: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    positions: torch.Tensor,
    q_size: int,
    kv_size: int,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    head_dim = 128
    tokens = qkv.shape[0]
    total_size = q_size + 2 * kv_size
    # Layout preconditions are also required by the FX replacement.
    assert qkv.ndim == 2 and qkv.shape[1] == total_size and qkv.is_contiguous()
    assert q_size % head_dim == 0 and kv_size % head_dim == 0 and q_size > 0 and kv_size > 0
    assert qkv.dtype in (torch.bfloat16, torch.float16)
    assert q_weight.shape == k_weight.shape == (head_dim,)
    assert q_weight.dtype == k_weight.dtype == cos_sin_cache.dtype == qkv.dtype
    assert cos_sin_cache.ndim == 2 and cos_sin_cache.shape[1] == head_dim
    assert positions.shape == (tokens,) and positions.dtype == torch.int64
    assert q_weight.is_contiguous() and k_weight.is_contiguous()
    assert cos_sin_cache.is_contiguous() and positions.is_contiguous()

    q = qkv.new_empty((tokens, q_size))
    k = qkv.new_empty((tokens, kv_size))
    v = qkv.new_empty((tokens, kv_size))
    if tokens == 0:
        return q, k, v
    cores, soc = _kernel_config(
        qkv.device.index if qkv.device.index is not None else torch.npu.current_device()
    )
    q_heads, kv_heads = q_size // head_dim, kv_size // head_dim
    # Preserve the original conservative A2 SIMD tile budget.
    ub_size = 87040
    factor = 5 * q_size + 3 * kv_size + head_dim * 2 + q_heads * head_dim // 2
    row_tile = max(1, ub_size // qkv.element_size() // factor)
    v_row_tile = max(1, ub_size // qkv.element_size() // (kv_size + 1))
    tile = _tile_rows(soc, tokens, cores, q_size, kv_size, row_tile)
    grid = triton.cdiv(tokens, tile) if tile else cores
    _split_qkv_norm_rope[(grid, 1, 1)](
        qkv,
        q,
        k,
        v,
        q_weight,
        k_weight,
        positions,
        cos_sin_cache,
        tokens,
        q_size,
        kv_size,
        total_size,
        q_heads,
        kv_heads,
        head_dim,
        head_dim // 2,
        eps,
        cores,
        tile or row_tile,
        tile or v_row_tile,
        needs_qkv_rsqrt_refinement(soc),
        bool(tile),
        soc == ASCEND_950_SOC and not tile and row_tile == 1,
        PACKED_INPUT=(
            use_offline_prefill.get()
            and is_a2_soc(soc)
            and tokens >= 2048
            and tokens % row_tile == 0
            and qkv.dtype == torch.bfloat16
            and (q_size, kv_size, row_tile) == (2048, 1024, 2)
        ),
    )
    return q, k, v
