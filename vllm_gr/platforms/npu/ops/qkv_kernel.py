# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
# SPDX-FileCopyrightText: Copyright (c) 2025 Huawei Technologies Co., Ltd.
"""Ascend SIMD QKV split, Q/K RMSNorm and full NeoX RoPE.

Adapted from vLLM-Ascend v0.30.0rc2, Apache-2.0:
vllm_ascend/ops/triton/linearnorm/split_qkv_rmsnorm_rope.py.
Only the Qwen3 no-norm-bias, full-head-128 path is used. The norm intermediate
and outputs retain the input scalar type (BF16 or FP16).
"""

from functools import lru_cache

import torch
import triton
import triton.language as tl
from triton.language.extra.cann.extension import (
    extract_slice,
    get_element,
    insert_slice,
)

from vllm_gr.platforms.npu.offline_prefill import use_offline_prefill
from vllm_gr.platforms.npu.soc import get_vector_core_count, needs_qkv_rsqrt_refinement


@triton.jit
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
    PACKED_INPUT: tl.constexpr = False,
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
        rows_per_core = tl.cdiv(num_tokens, CORES)
        first_row = pid * rows_per_core
        last_row = min(first_row + rows_per_core, num_tokens)
    row_offsets = first_row + tl.arange(0, ROW_TILE)
    qk_cols = tl.arange(0, Q_SIZE + KV_SIZE)
    q_cols = tl.arange(0, Q_SIZE)
    kv_cols = tl.arange(0, KV_SIZE)
    rotary_cols = tl.arange(0, HEAD_DIM)
    q_weight = tl.load(q_weight_ptr + rotary_cols)
    k_weight = tl.load(k_weight_ptr + rotary_cols)

    for iteration in tl.range(tl.cdiv(rows_per_core, ROW_TILE)):
        rows = row_offsets + iteration * ROW_TILE
        valid = rows < last_row
        if PACKED_INPUT:
            # A full QKV row is contiguous. Read it once and retire the untouched
            # V columns before materializing the larger FP32 head intermediates.
            start = first_row + iteration * ROW_TILE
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
                cache, row.reshape(1, HEAD_DIM), offsets=(i, 0), sizes=(1, HEAD_DIM), strides=(1, 1)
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

        # Reduce each head in FP32 using the original two-dimensional layout,
        # then round the weighted norm to model dtype before applying RoPE.
        qk_fp32 = qk.to(tl.float32)
        mean_eps = tl.sum(qk_fp32 * qk_fp32, axis=1) / HEAD_DIM + EPS
        if REFINE_RSQRT:
            # Match native Ascend 950 RMSNorm before rounding to the model dtype.
            # Include the product's rounding error in the Newton correction.
            estimate = tl.rsqrt(mean_eps)
            product = mean_eps * estimate
            product_error = tl.fma(-mean_eps, estimate, product)
            one = tl.full((ROW_TILE * (Q_HEADS + KV_HEADS),), 1.0, tl.float32)
            residual = tl.fma(-product, estimate, one)
            residual = tl.fma(product_error, estimate, residual)
            inv_rms = tl.fma(0.5 * estimate, residual, estimate)
        else:
            inv_rms = 1.0 / tl.sqrt(mean_eps)
        normalized = (qk_fp32 * inv_rms[:, None]).reshape(ROW_TILE, Q_HEADS + KV_HEADS, HEAD_DIM)
        q = extract_slice(
            normalized, offsets=(0, 0, 0), sizes=(ROW_TILE, Q_HEADS, HEAD_DIM), strides=(1, 1, 1)
        )
        q = (q * q_weight).to(scalar_dtype)
        q_left = extract_slice(
            q, offsets=(0, 0, 0), sizes=(ROW_TILE, Q_HEADS, HALF), strides=(1, 1, 1)
        )
        q_right = extract_slice(
            q, offsets=(0, 0, HALF), sizes=(ROW_TILE, Q_HEADS, HALF), strides=(1, 1, 1)
        )
        q_rotated = tl.zeros((ROW_TILE, Q_HEADS, HEAD_DIM), dtype=scalar_dtype)
        q_rotated = insert_slice(
            q_rotated,
            (q_left * cos - q_right * sin).to(scalar_dtype),
            offsets=(0, 0, 0),
            sizes=(ROW_TILE, Q_HEADS, HALF),
            strides=(1, 1, 1),
        )
        q_rotated = insert_slice(
            q_rotated,
            (q_right * cos + q_left * sin).to(scalar_dtype),
            offsets=(0, 0, HALF),
            sizes=(ROW_TILE, Q_HEADS, HALF),
            strides=(1, 1, 1),
        )
        if PACKED_INPUT:
            tl.store(
                q_ptr + start * Q_SIZE + tl.arange(0, ROW_TILE * Q_SIZE),
                q_rotated.reshape(ROW_TILE * Q_SIZE),
            )
        else:
            tl.store(
                q_ptr + rows[:, None] * Q_SIZE + q_cols[None, :],
                q_rotated.reshape(ROW_TILE, Q_SIZE),
                mask=valid[:, None] & (q_cols[None, :] < Q_SIZE),
            )

        k = extract_slice(
            normalized,
            offsets=(0, Q_HEADS, 0),
            sizes=(ROW_TILE, KV_HEADS, HEAD_DIM),
            strides=(1, 1, 1),
        )
        k = (k * k_weight).to(scalar_dtype)
        k_left = extract_slice(
            k, offsets=(0, 0, 0), sizes=(ROW_TILE, KV_HEADS, HALF), strides=(1, 1, 1)
        )
        k_right = extract_slice(
            k, offsets=(0, 0, HALF), sizes=(ROW_TILE, KV_HEADS, HALF), strides=(1, 1, 1)
        )
        k_rotated = tl.zeros((ROW_TILE, KV_HEADS, HEAD_DIM), dtype=scalar_dtype)
        k_rotated = insert_slice(
            k_rotated,
            (k_left * cos - k_right * sin).to(scalar_dtype),
            offsets=(0, 0, 0),
            sizes=(ROW_TILE, KV_HEADS, HALF),
            strides=(1, 1, 1),
        )
        k_rotated = insert_slice(
            k_rotated,
            (k_right * cos + k_left * sin).to(scalar_dtype),
            offsets=(0, 0, HALF),
            sizes=(ROW_TILE, KV_HEADS, HALF),
            strides=(1, 1, 1),
        )
        if PACKED_INPUT:
            tl.store(
                k_ptr + start * KV_SIZE + tl.arange(0, ROW_TILE * KV_SIZE),
                k_rotated.reshape(ROW_TILE * KV_SIZE),
            )
        else:
            tl.store(
                k_ptr + rows[:, None] * KV_SIZE + kv_cols[None, :],
                k_rotated.reshape(ROW_TILE, KV_SIZE),
                mask=valid[:, None] & (kv_cols[None, :] < KV_SIZE),
            )

    if not PACKED_INPUT:
        # V is unchanged by normalization and rotary embedding.
        v_rows = first_row + tl.arange(0, V_ROW_TILE)
        for _ in tl.range(tl.cdiv(rows_per_core, V_ROW_TILE)):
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
def _kernel_config(device_index: int) -> tuple[int, bool]:
    return get_vector_core_count(device_index), needs_qkv_rsqrt_refinement(
        torch.npu.get_soc_version()
    )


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
    cores, refine_rsqrt = _kernel_config(
        qkv.device.index if qkv.device.index is not None else torch.npu.current_device()
    )
    q_heads, kv_heads = q_size // head_dim, kv_size // head_dim
    # Preserve the original conservative A2 SIMD tile budget.
    ub_size = 87040
    factor = 5 * q_size + 3 * kv_size + head_dim * 2 + q_heads * head_dim // 2
    row_tile = max(1, ub_size // qkv.element_size() // factor)
    v_row_tile = max(1, ub_size // qkv.element_size() // (kv_size + 1))
    _split_qkv_norm_rope[(cores, 1, 1)](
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
        row_tile,
        v_row_tile,
        refine_rsqrt,
        PACKED_INPUT=(
            use_offline_prefill.get()
            and tokens >= 2048
            and tokens % row_tile == 0
            and qkv.dtype == torch.bfloat16
            and (q_size, kv_size, row_tile) == (2048, 1024, 2)
        ),
    )
    return q, k, v
