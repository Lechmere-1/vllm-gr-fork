# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Branch-local reduction schedules for verified Ascend Dense BF16 projections."""

from dataclasses import dataclass

import torch
from vllm.triton_utils import tl, triton


@triton.jit
def _fork_mm(
    X,
    W,
    Y,
    Order,
    N: tl.constexpr,
    K: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    # The offline probes establish one accumulation order per output tile.
    # M and N are exact multiples of the selected tile. No discarded tails.
    pid = tl.program_id(0)
    rows = pid // (N // BN) * BM + tl.arange(0, BM)
    cols = pid % (N // BN) * BN + tl.arange(0, BN)
    acc = tl.full((BM, BN), 0.0, tl.float32)
    for i in range(K // BK):
        block = tl.load(Order + pid * (K // BK) + i)
        channels = block * BK + tl.arange(0, BK)
        a = tl.load(X + rows[:, None] * K + channels[None, :])
        b = tl.load(W + cols[:, None] * K + channels[None, :])
        acc = tl.dot(a, tl.trans(b), acc)
    tl.store(Y + rows[:, None] * N + cols[None, :], acc.to(tl.bfloat16))


@dataclass(frozen=True)
class Plan:
    indices: torch.Tensor
    bk: int


def fork_mm(x, weight, schedule):
    m, k = x.shape
    n = weight.shape[0]
    bk = schedule.bk
    if (
        x.device.type != "npu"
        or x.device != weight.device
        or x.device != schedule.indices.device
        or not schedule.indices.is_contiguous()
        or schedule.indices.dtype not in (torch.int32, torch.int64)
        or bk not in (256, 512)
        or m % 128
        or n % 128
        or k % bk
        or weight.shape[1] != k
        or not x.is_contiguous()
        or not weight.is_contiguous()
        or x.dtype != torch.bfloat16
        or weight.dtype != x.dtype
        or schedule.indices.shape != (m // 128, n // 128, k // bk)
    ):
        raise ValueError("Incompatible branch GEMM layout")
    y = x.new_empty((m, n))
    _fork_mm[(m // 128 * (n // 128),)](x, weight, y, schedule.indices, n, k, 128, 128, bk)
    return y


def infer_schedule(ref, k, n, decode):
    """Infer one K permutation per 128x128 output tile from synthetic markers."""
    if ref.shape[0] % 128 or n % 128:
        return None
    # Only one marker row per M tile crosses to the host. The caller
    # checks ALL rows of both the marker and independent dense probe.
    samples = ref[::128].contiguous().cpu()
    orders = []
    seen = {}
    for row in samples:
        # Repeated tiles in different branches share the same full signature.
        key = row.view(torch.int16).numpy().tobytes()
        if key not in seen:
            reduction = decode(row, k, n)
            if reduction is None or reduction.block_n != 128:
                return None
            seen[key] = reduction.indices
        orders.append(seen[key])
    table = torch.stack(orders)
    bk = 256
    # Use a single 512-channel dot only for pair-preserving 3584-wide MLPs.
    if (
        k == 3584
        and not (table[..., ::2] % 2).any()
        and torch.equal(table[..., 1::2], table[..., ::2] + 1)
    ):
        bk = 512
        table = table[..., ::2] // 2
    return Plan(table.contiguous().to(ref.device), bk)
