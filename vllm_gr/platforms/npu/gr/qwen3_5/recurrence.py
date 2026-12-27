# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Single-request Gated DeltaNet operations for Ascend Beam execution."""

import torch
from torch.nn.functional import pad, silu

from ..beam.qwen3_5 import GDN_CHUNK_SIZE


def l2norm_fwd(x):
    f = x.float()
    return (f * (f.square().sum(-1, keepdim=True) + 1e-6).rsqrt()).to(x.dtype)


def convolve(x, window, weight, *, prefill):
    """Each Beam receives its own three most recent unfiltered inputs."""
    rows = x.unsqueeze(0 if prefill else 1)
    history = torch.cat((window, rows), 1)
    n = rows.size(1)
    taps = weight.float()
    y = history[:, :n].float() * taps[0]
    for tap in range(1, 4):
        y = torch.addcmul(y, history[:, tap : tap + n].float(), taps[tap])
    window.copy_(history[:, -3:])
    return silu(y).reshape_as(x).to(x.dtype)


def chunk_prefill(q, k, v, g, beta, initial_state):
    """Solve a 64-row delta recurrence and keep its boundary in FP32.

    A2's native chunk operator requires a low-precision initial matrix. Rounding
    a checkpoint at that boundary would change the result of a resumed prompt.
    Zero gates make the last chunk's padding an identity state transition.
    """
    length, heads, dim = v.shape[1:]
    chunk = GDN_CHUNK_SIZE
    tail = (-length) % chunk

    def tiles(x):
        t = x.float().reshape(length, heads, -1)
        return pad(t, (0, 0, 0, 0, 0, tail)).view(-1, chunk, heads, t.shape[-1]).transpose(1, 2)

    query = tiles(l2norm_fwd(q)) * dim**-0.5
    key = tiles(l2norm_fwd(k))
    value, rate = tiles(v), tiles(beta)
    log_decay = tiles(g).cumsum(2)
    decay = log_decay.exp()
    causal = (log_decay - log_decay.transpose(-1, -2)).clamp_max(0).exp().tril()
    kt = key.transpose(-1, -2)
    # Within a chunk, updates u solve (I + L) u = beta * (v - decay * k @ S).
    lower = -((key @ kt) * causal * rate).tril(-1)
    # Invert two adjacent diagonal blocks at a time. For [[A, 0], [C, D]],
    # the new lower block is -inv(D) @ C @ inv(A). Avoid powers of the
    # strictly lower triangle: nearly collinear keys can make them overflow.
    rows = torch.arange(chunk, device=q.device, dtype=torch.int32)
    pairs = torch.bitwise_xor(rows[:, None], rows[None, :])
    inverse = torch.eye(chunk, device=q.device, dtype=torch.float32) + lower * (pairs == 1)
    width = 2
    while width < chunk:
        cross = lower * ((pairs >= width) & (pairs < 2 * width))
        inverse = inverse + (inverse @ cross) @ inverse
        width *= 2
    rhs = inverse * rate.transpose(-1, -2)
    corrected_values = rhs @ value
    corrected_keys = rhs @ (key * decay)
    weights = (query @ kt) * causal
    end_keys = (key * causal[:, :, -1, :, None]).transpose(-1, -2)
    output = []
    state = initial_state[0]
    for i in range(value.size(0)):
        update = corrected_values[i] - corrected_keys[i] @ state
        output.append((query[i] * decay[i]) @ state + weights[i] @ update)
        state = state * decay[i, :, -1:] + end_keys[i] @ update
    result = torch.cat(output, dim=1).transpose(0, 1)[:length]
    return result.to(v.dtype).unsqueeze(0), state.unsqueeze(0)
