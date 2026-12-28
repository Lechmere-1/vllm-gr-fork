# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Read the causal taps from the parent history and write head-ready Q/K/V."""

import torch
from vllm.triton_utils import tl, triton

from ..soc import get_vector_core_count


@triton.jit
def _fork_fir(
    X,
    W,
    Out,
    STRIDE: tl.constexpr,
    CORES: tl.constexpr,
    B: tl.constexpr,
    P: tl.constexpr,
    S: tl.constexpr,
    D: tl.constexpr,
):
    # The packed rows are [0:B], [P:B], [S:B]. Each tail reads its three
    # preceding inputs directly from the trunk. No extra boundary rows or
    # FP32 padded input copies are needed. A program owns one full Q/K/V row.
    middle: tl.constexpr = 2 * B - P
    rows: tl.constexpr = middle + B - S
    for tile in tl.range(tl.program_id(0), rows * 3, CORES):
        row = tile // 3
        part = tile % 3
        lane = tl.arange(0, D)
        col = part * D + lane
        for tap in tl.static_range(4):
            pos = row + tap - 3
            src = tl.maximum(pos, 0)
            if tap != 3:
                src -= ((row >= B) & (pos < B)).to(tl.int32) * (B - P)
                src -= ((row >= middle) & (pos < middle)).to(tl.int32) * (middle - S)
            x = tl.load(X + src * STRIDE + col).to(tl.float32)
            if tap != 3:
                x = tl.where(pos < 0, 0.0, x)
            w = tl.load(W + tap * (3 * D) + col).to(tl.float32)
            if tap == 0:
                acc = x * w
            else:
                acc = acc + x * w
        # Unpack one row's 16 heads directly into the next GDN time step.
        # A chunk has one active history, then two, then three. This is the
        # inverse of joint_gdn_order; no other Q/K/V permutation is needed.
        branch1 = (row >= B).to(tl.int32)
        branch2 = (row >= middle).to(tl.int32)
        logical = row - branch1 * (B - P) - branch2 * (B - S)
        step = logical // 64
        block = step + tl.maximum(step - P // 64, 0) + tl.maximum(step - S // 64, 0)
        block = block + branch1 + branch2
        base = part * rows * D + block * (64 * D) + (row % 64) * 128
        heads = tl.arange(0, 16)
        channels = tl.arange(0, 128)
        tl.store(Out + base + heads[:, None] * 8192 + channels[None, :], tl.reshape(acc, (16, 128)))


def fork_convolution(x, weight, boundary: int, shared: int, pair_shared: int):
    """Only for the full, initially empty Dense 0.8B history graph."""
    if (
        (boundary, shared, pair_shared) != (1024, 128, 256)
        or x.shape != (2688, 6144)
        or x.stride(1) != 1
        or x.stride(0) not in (6144, 8192)
        or x.device.type != "npu"
        or weight.device != x.device
        or x.dtype != torch.bfloat16
        or weight.dtype != x.dtype
        or weight.shape != (4, 6144)
        or not weight.is_contiguous()
    ):
        raise ValueError("Unsupported Qwen3.5 joint convolution layout")
    cores = get_vector_core_count(x.get_device())
    y = x.new_empty((3, len(x) // 64, 16, 64, 128), dtype=torch.float32)
    _fork_fir[(cores,)](x, weight, y, x.stride(0), cores, boundary, shared, pair_shared, 2048)
    # Do not substitute a Triton exp/sigmoid approximation: even a single
    # changed BF16 bit can change all later recurrent checkpoints.
    torch.nn.functional.silu(y, inplace=True)
    return y.to(x.dtype)
