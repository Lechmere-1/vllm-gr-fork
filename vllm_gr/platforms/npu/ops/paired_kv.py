# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
# SPDX-FileCopyrightText: Copyright (c) 2025 Huawei Technologies Co., Ltd.
"""Two-row Qwen3 Q/K norm and RoPE with guarded writes to paged or Beam KV.

Retain the RMSNorm and RoPE math of ops/triton/qkv_kernel.py, adapted from
vLLM-Ascend v0.30.0rc2 under Apache-2.0.
"""

import torch
import triton
import triton.language as tl
from triton.language.extra.cann.extension import extract_slice, insert_slice

from vllm_ascend_native.runtime.soc import get_vector_core_count


@triton.jit
def _write_single(cache, slot, rows, which: tl.constexpr):
    row = extract_slice(rows, offsets=(which, 0), sizes=(1, 1024), strides=(1, 1))
    tl.store(cache + slot.to(tl.int64) * 1024 + tl.arange(0, 1024), row.reshape(1024))


@triton.jit
def _joint_qk(
    packed,
    q_out,
    k_out,
    v_out,
    q_weight,
    k_weight,
    table,
    tokens,
    EPS: tl.constexpr,
    CORES: tl.constexpr,
    slots,
    limit,
    MODE: tl.constexpr,
):
    # Specialization for two rows, 16 query heads and eight key/value heads.
    # The 48 independent FP32 reductions have the original [48, 128] shape.
    vector = tl.arange(0, 128)
    q_scale = tl.load(q_weight + vector).to(tl.float32)
    k_scale = tl.load(k_weight + vector).to(tl.float32)
    heads = tl.arange(0, 24)
    scales = tl.where(heads[:, None] < 16, q_scale[None, :], k_scale[None, :])
    pid = tl.program_id(0)
    if MODE == 1:
        # Decode graphs own a fixed request-major bank. Replay checks the
        # bounds before updating the one-based step for both this op and attention.
        slot = tl.load(slots) - 1
    tiles = tokens // 2
    first = pid * tiles // CORES
    end = (pid + 1) * tiles // CORES
    for tile in tl.range(first, end):
        pair = tl.load(packed + tile * 8192 + tl.arange(0, 8192)).reshape(2, 4096)
        values = extract_slice(pair, offsets=(0, 3072), sizes=(2, 1024), strides=(1, 1))
        qk = extract_slice(pair, offsets=(0, 0), sizes=(2, 3072), strides=(1, 1))
        fp = qk.reshape(48, 128).to(tl.float32)
        mean_eps = tl.sum(fp * fp, axis=1) / 128 + EPS
        inv_rms = 1.0 / tl.sqrt(mean_eps)
        norm = (fp * inv_rms[:, None]).reshape(2, 24, 128)
        weighted = (norm * scales[None, :, :]).to(tl.bfloat16)

        phase = tl.load(table + tile * 256 + tl.arange(0, 256)).reshape(2, 1, 128)
        cos = extract_slice(phase, offsets=(0, 0, 0), sizes=(2, 1, 64), strides=(1, 1, 1))
        sin = extract_slice(phase, offsets=(0, 0, 64), sizes=(2, 1, 64), strides=(1, 1, 1))
        left = extract_slice(weighted, offsets=(0, 0, 0), sizes=(2, 24, 64), strides=(1, 1, 1))
        right = extract_slice(weighted, offsets=(0, 0, 64), sizes=(2, 24, 64), strides=(1, 1, 1))
        rotated = insert_slice(
            weighted,
            (left * cos - right * sin).to(tl.bfloat16),
            offsets=(0, 0, 0),
            sizes=(2, 24, 64),
            strides=(1, 1, 1),
        )
        rotated = insert_slice(
            rotated,
            (right * cos + left * sin).to(tl.bfloat16),
            offsets=(0, 0, 64),
            sizes=(2, 24, 64),
            strides=(1, 1, 1),
        )
        output = rotated.reshape(2, 3072)
        query = extract_slice(output, offsets=(0, 0), sizes=(2, 2048), strides=(1, 1))
        key = extract_slice(output, offsets=(0, 2048), sizes=(2, 1024), strides=(1, 1))
        tl.store(q_out + tile * 4096 + tl.arange(0, 4096), query.reshape(4096))
        if MODE == 1:
            heads_in_tile = tile * 16 + tl.arange(0, 16)
            offsets = (heads_in_tile[:, None] * 2 + slot) * 128 + vector[None, :]
            tl.store(k_out + offsets, key.reshape(16, 128))
            tl.store(v_out + offsets, values.reshape(16, 128))
        else:
            first_slot = tl.load(slots + tile * 2).to(tl.int64)
            second_slot = tl.load(slots + tile * 2 + 1).to(tl.int64)
            # A tile can span two requests, two physical pages or padding.
            if (first_slot >= 0) & (first_slot < limit - 1) & (second_slot == first_slot + 1):
                dest = first_slot * 1024 + tl.arange(0, 2048)
                tl.store(k_out + dest, key.reshape(2048))
                tl.store(v_out + dest, values.reshape(2048))
            else:
                if (first_slot >= 0) & (first_slot < limit):
                    _write_single(k_out, first_slot, key, 0)
                    _write_single(v_out, first_slot, values, 0)
                if (second_slot >= 0) & (second_slot < limit):
                    _write_single(k_out, second_slot, key, 1)
                    _write_single(v_out, second_slot, values, 1)


def project(packed, q_weight, k_weight, phases, epsilon, k, v, mapping, limit):
    """Return Q and store live KV. A missing limit selects a 1-based Decode step."""
    if packed.ndim != 2 or packed.shape[1] != 4096 or not packed.shape[0] or packed.shape[0] % 2:
        raise ValueError("Paired QKV requires an even number of 4096-element rows")
    n = packed.shape[0]
    if q_weight.shape != (128,) or k_weight.shape != (128,) or phases.shape != (n, 128):
        raise ValueError("Invalid paired QKV weights or rotary phases")
    # A projection can return a narrow view into padded rows. The captured
    # copy must read the live projection on each replay. Dense inputs stay zero-copy.
    packed = packed.contiguous()
    for t in (packed, q_weight, k_weight, phases, k, v):
        if t.device != packed.device or t.dtype != torch.bfloat16 or not t.is_contiguous():
            raise ValueError("Paired QKV requires contiguous BF16 buffers on a single device")
    if (
        mapping.dtype != torch.int32
        or not mapping.is_contiguous()
        or mapping.device != packed.device
    ):
        raise ValueError("Paired QKV requires a contiguous int32 mapping on the same device")
    if limit is None:
        if (
            n % 128
            or mapping.shape != (1,)
            or k.shape != v.shape
            or k.shape != (n // 128, 128, 8, 2, 128)
        ):
            raise ValueError("Decode requires a full 128-row KV bank per request")
    else:
        if (
            limit < 0
            or limit % 128
            or mapping.shape != (n,)
            or k.shape != v.shape
            or k.shape != (1 + limit // 128, 128, 8, 128)
        ):
            raise ValueError("Prefill requires full KV pages and a trailing zero page")
    cores = get_vector_core_count(packed.device.index)
    q = packed.new_empty((n, 16, 128))
    _joint_qk[(cores, 1, 1)](
        packed,
        q,
        k,
        v,
        q_weight,
        k_weight,
        phases,
        n,
        epsilon,
        cores,
        mapping,
        limit or 0,
        1 if limit is None else 2,
    )
    return q
