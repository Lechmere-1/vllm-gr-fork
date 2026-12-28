# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Suffix-only BF16 GEMM with the full Prefill reduction order."""

from vllm.triton_utils import tl, triton


# The tile and accumulation order do not depend on the live row count.
# Keep the exact input/output masks while sharing one kernel across buckets.
@triton.jit(do_not_specialize=["M"])
def _ordered_mm(
    X,
    W,
    Y,
    Order,
    M,
    N: tl.constexpr,
    K: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
):
    pid = tl.program_id(0)
    col = pid % (N // BN)
    rows = pid // (N // BN) * BM + tl.arange(0, BM)
    cols = col * BN + tl.arange(0, BN)
    acc = tl.full((BM, BN), 0.0, tl.float32)
    for i in range(K // 256):
        block = tl.load(Order + col * (K // 256) + i)
        channels = block * 256 + tl.arange(0, 256)
        a = tl.load(X + rows[:, None] * K + channels[None, :], mask=rows[:, None] < M, other=0.0)
        b = tl.load(W + cols[:, None] * K + channels[None, :])
        acc = tl.dot(a, tl.trans(b), acc)
    tl.store(Y + rows[:, None] * N + cols[None, :], acc.to(tl.bfloat16), mask=rows[:, None] < M)


def ordered_mm(x, weight, order, block_n):
    if not x.is_contiguous() or not weight.is_contiguous() or x.shape[1] != weight.shape[1]:
        raise ValueError("Suffix GEMM requires contiguous activations and weights with the same K")
    m, k = x.shape
    n = weight.shape[0]
    out = x.new_empty((m, n))
    grid = (triton.cdiv(m, 32) * (n // block_n),)
    _ordered_mm[grid](x, weight, out, order, m, n, k, 32, block_n)
    return out
