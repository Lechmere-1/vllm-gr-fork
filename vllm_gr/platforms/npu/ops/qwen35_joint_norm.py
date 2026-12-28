# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""History-only normalization for fixed, calibrated BF16 branch shapes."""

import torch
from vllm.triton_utils import tl, triton

from ..soc import get_vector_core_count


@triton.jit
def _residual_norm(X, R, W, Y, S, CORES: tl.constexpr, EPS: tl.constexpr):
    # All four rows are live. Preserve the unrounded residual for the norm
    # and write a separately rounded copy for the next residual connection.
    for group in tl.range(tl.program_id(0), 2688 // 4, CORES):
        idx = group * 4096 + tl.arange(0, 4096)
        x = tl.load(X + idx).to(tl.float32)
        r = tl.load(R + idx).to(tl.float32)
        w = tl.load(W + tl.arange(0, 1024)).to(tl.float32) + 1.0
        added = x + r
        tl.store(S + idx, added.to(tl.bfloat16))
        rows = tl.reshape(added, (4, 1024))
        inv = tl.rsqrt(tl.sum(rows * rows, axis=1) * (1.0 / 1024) + EPS)
        values = (rows * inv[:, None]) * w[None, :]
        tl.store(Y + idx, tl.reshape(values, (4096,)).to(tl.bfloat16))


@triton.jit
def _gated_norm(X, W, Gate, Y, CORES: tl.constexpr, EPS: tl.constexpr):
    for group in tl.range(tl.program_id(0), 2688 * 16 // 32, CORES):
        i = group * 4096 + tl.arange(0, 4096)
        values = tl.load(X + i).to(tl.float32)
        weights = tl.load(W + tl.arange(0, 128)).to(tl.float32)
        rows = tl.reshape(values, (32, 128))
        scale = tl.rsqrt(tl.sum(rows * rows, axis=1) * (1.0 / 128) + EPS)
        normalized = (rows * scale[:, None]) * weights[None, :]
        gated = tl.reshape(normalized, (4096,)) * tl.load(Gate + i).to(tl.float32)
        tl.store(Y + i, gated.to(tl.bfloat16))


def _validate(x, r, w, width: int):
    if (
        x.shape != (2688 * (1 if width == 1024 else 16), width)
        or r.shape != x.shape
        or w.shape != (width,)
        or x.device.type != "npu"
        or not x.device == r.device == w.device
        or x.dtype != torch.bfloat16
        or r.dtype != x.dtype
        or w.dtype not in (torch.bfloat16, torch.float32)
        or not (x.is_contiguous() and r.is_contiguous() and w.is_contiguous())
    ):
        raise ValueError("Invalid joint normalization layout")


def residual_norm(x, residual, weight, eps):
    _validate(x, residual, weight, 1024)
    nc = get_vector_core_count(x.get_device())
    y = torch.empty_like(x)
    skip = torch.empty_like(residual)
    _residual_norm[(nc,)](x, residual, weight, y, skip, nc, eps)
    return y, skip


def gated(x, z, weight, eps):
    _validate(x, z, weight, 128)
    nc = get_vector_core_count(x.get_device())
    gate = torch.nn.functional.silu(z.float(), inplace=True)
    y = torch.empty_like(x)
    _gated_norm[(nc,)](x, weight, gate, y, nc, eps)
    return y


@triton.jit
def _unit_vectors(X, Y, NC: tl.constexpr, QUERY: tl.constexpr):
    # One 64-row group per head and chunk. The model rounds normalized
    # vectors to BF16 *before* multiplying each query by 1/sqrt(128).
    for block in tl.range(tl.program_id(0), 42 * 16, NC):
        i = block * 8192 + tl.arange(0, 8192)
        a = tl.reshape(tl.load(X + i).to(tl.float32), (64, 128))
        scale = tl.rsqrt(tl.sum(a * a, axis=1) + 1.0e-6)
        out = (a * scale[:, None]).to(tl.bfloat16).to(tl.float32)
        if QUERY:
            out = out * 0.08838834764831845
        tl.store(Y + i, tl.reshape(out, (8192,)))


def unit_vectors(x, *, query: bool):
    if (
        x.device.type != "npu"
        or x.dtype != torch.bfloat16
        or not x.is_contiguous()
        or x.shape != (42, 16, 64, 128)
    ):
        raise ValueError("Invalid tiled query/key layout")
    nc = get_vector_core_count(x.get_device())
    y = torch.empty_like(x, dtype=torch.float32)
    _unit_vectors[(nc,)](x, y, nc, query)
    return y


def calibrated(device, eps: float) -> bool:
    """Check every fused normalization on synthetic BF16 data before graph capture."""
    # A local generator must not affect model sampling or caller RNG state.
    gen = torch.Generator().manual_seed(19227)

    def sample(*shape):
        return torch.randn(*shape, generator=gen).bfloat16().to(device)

    x, r = sample(2688, 1024), sample(2688, 1024)
    x[::3].mul_(2**-12)
    r[1::3].mul_(256)
    w = sample(1024)
    y, skip = residual_norm(x, r, w, eps)
    a = x.float() + r.float()
    norm = a * torch.rsqrt(a.pow(2).mean(-1, keepdim=True) + eps)
    expected = (norm * (w.float() + 1.0)).bfloat16()
    tile = sample(42, 16, 64, 128)
    tile[1::3].mul_(2**-12)
    fp = tile.float()
    ref = (fp * torch.rsqrt(fp.square().sum(-1, keepdim=True) + 1.0e-6)).bfloat16().float()
    for query in (False, True):
        value = unit_vectors(tile, query=query)
        reference = ref * 128**-0.5 if query else ref
        if not torch.equal(value.view(torch.int32), reference.view(torch.int32)):
            return False
    value = tile.view(-1, 128)
    gate = sample(*value.shape)
    gain = sample(128)
    normed = value.float() * torch.rsqrt(value.float().square().mean(-1, keepdim=True) + eps)
    reference_gate = ((normed * gain.float()) * torch.nn.functional.silu(gate.float())).bfloat16()
    if not torch.equal(
        gated(value, gate, gain, eps).view(torch.int16), reference_gate.view(torch.int16)
    ):
        return False
    return torch.equal(y.view(torch.int16), expected.view(torch.int16)) and torch.equal(
        skip.view(torch.int16), a.bfloat16().view(torch.int16)
    )
