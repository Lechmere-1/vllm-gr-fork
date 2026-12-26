# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Two-step OneLA for dense Qwen3.5 Beam Decode on Ascend.

The caller owns one read-only prompt matrix. A graph-local record holds
the first transition. The last step reconstructs each parent on chip.
"""

from typing import NamedTuple

import torch
import triton
import triton.language as tl


class Transition(NamedTuple):
    prompt: torch.Tensor
    key: torch.Tensor
    update: torch.Tensor
    log_decay: torch.Tensor


@triton.jit
def _onela(
    Q,
    K,
    V,
    LogDecay,
    Beta,
    Prompt,
    Parents,
    PrevK,
    Update,
    PrevDecay,
    Output,
    SCALE: tl.constexpr,
    LAST: tl.constexpr,
    BF16_STATE: tl.constexpr,
    HEADS: tl.constexpr,
    DIM: tl.constexpr,
    ROWS: tl.constexpr,
):
    # One Q/K head per value head. Only tile the value axis so the K
    # reduction has the same width as the native recurrent operator.
    block = tl.program_id(0)
    row = block // (DIM // ROWS)
    head = row % HEADS
    cols = tl.arange(0, DIM)
    rows = block % (DIM // ROWS) * ROWS + tl.arange(0, ROWS)
    q = tl.load(Q + row * DIM + cols).to(tl.float32) * SCALE
    k = tl.load(K + row * DIM + cols).to(tl.float32)
    v = tl.load(V + row * DIM + rows).to(tl.float32)
    beta = tl.load(Beta + row).to(tl.float32)
    decay = tl.exp(tl.load(LogDecay + row))
    state = tl.load(Prompt + (head * DIM + rows[:, None]) * DIM + cols[None, :]).to(tl.float32)
    if LAST:
        # The convolution gather validates the same parent vector. Guard
        # the pointer independently of asynchronous index error reporting.
        parent = tl.load(Parents + row // HEADS).to(tl.int32)
        parent = tl.where((parent >= 0) & (parent < 128), parent, 0)
        src = parent * HEADS + head
        pk = tl.load(PrevK + src * DIM + cols).to(tl.float32)
        du = tl.load(Update + src * DIM + rows)
        factor = tl.exp(tl.load(PrevDecay + src))
        state = tl.fma(du[:, None], pk[None, :], state * factor)
        if BF16_STATE:
            state = state.to(tl.bfloat16).to(tl.float32)
    prior = state * decay
    delta = (v - tl.sum(prior * k[None, :], 1)) * beta
    if not LAST:
        tl.store(Update + row * DIM + rows, delta)
    updated = tl.fma(delta[:, None], k[None, :], prior)
    y = tl.sum(updated * q[None, :], 1)
    tl.store(Output + row * DIM + rows, y.to(tl.bfloat16))


def delta_decode(q, k, v, g, beta, prior, parents, *, step):
    """Consume one shared prompt on D1 and the selected parent transition on D2."""
    if step == 1 and isinstance(prior, torch.Tensor):
        record = Transition(prior, k, torch.empty_like(v, dtype=torch.float32), g)
    elif step == 2 and isinstance(prior, Transition):
        record = prior
    else:
        raise ValueError("OneLA requires a prompt on D1 and a transition on D2")

    width, heads, dim = 128, 16, 128
    if (
        any(t.shape != (width, heads, dim) for t in (q, k, v, record.key, record.update))
        or any(t.shape != (width, heads) for t in (g, beta, record.log_decay))
        or record.prompt.shape != (1, heads, dim, dim)
        or record.prompt.dtype not in (torch.float32, torch.bfloat16)
        or parents.shape != (width,)
        or parents.dtype != torch.long
        or any(t.dtype != torch.bfloat16 for t in (q, k, v, beta, record.key))
        or any(t.dtype != torch.float32 for t in (g, record.update, record.log_decay))
        or any(
            t.device != v.device or not t.is_contiguous()
            for t in (q, k, v, g, beta, parents, *record)
        )
    ):
        raise ValueError("Unsupported dense OneLA state or input layout")
    out = torch.empty_like(v)
    rows = 128
    _onela[(width * heads * (dim // rows),)](
        q,
        k,
        v,
        g,
        beta,
        record.prompt,
        parents,
        record.key,
        record.update,
        record.log_decay,
        out,
        dim**-0.5,
        step == 2,
        record.prompt.dtype == torch.bfloat16,
        heads,
        dim,
        rows,
    )
    return out, record
