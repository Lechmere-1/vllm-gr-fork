# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Resolve Ascend BF16 reduction order once per Qwen3.5 Dense Prefill shape.

A smaller M can change the order in which the Cube accumulates K blocks.
Probe the installed runtime rather than choosing a kernel by prompt length.
The probes use no user inputs or weights and never run on a cache read.
"""

from dataclasses import dataclass
from functools import lru_cache

import torch
from torch.nn.functional import linear

# (in_features, out_features) for Dense 0.8B, TP=1.
SHAPES = ((1024, 8192), (1024, 32), (1024, 5120), (2048, 1024), (1024, 7168), (3584, 1024))


@dataclass(frozen=True)
class Reduction:
    indices: torch.Tensor
    block_n: int

    def __call__(self, x, weight):
        from vllm_ascend_native.ops.triton.qwen35_suffix import ordered_mm

        return ordered_mm(x, weight, self.indices, self.block_n)


@lru_cache(maxsize=3)
def _orders(blocks: int):
    """Decode the observed forward/reverse rotations of 256 or 512 channels."""
    signatures: dict[tuple[int, ...], tuple[int, ...]] = {}
    for stride in (1, 2):
        for direction in (1, -1):
            for origin in range(0, blocks, stride):
                order = tuple(
                    (origin + direction * (i // stride) * stride + i % stride) % blocks
                    for i in range(blocks)
                )
                signature = tuple(
                    blocks - 1 - max(order.index(j), order.index((j + 1) % blocks))
                    for j in range(blocks)
                )
                if signatures.setdefault(signature, order) != order:
                    raise ValueError("Ambiguous reduction order")
    return signatures


def _decode(row, k, n):
    blocks = k // 256
    signatures = _orders(blocks)
    keys = row.view(-1, 16)[:, :blocks].tolist()
    orders = [signatures.get(tuple(key)) for key in keys]
    if None in orders:
        return None
    # Use the widest column tile with an identical order for every output.
    for width in (128, 64, 32, 16):
        group = width // 16
        if n % width == 0 and all(o == orders[i // group * group] for i, o in enumerate(orders)):
            indices = torch.tensor(orders[::group], dtype=torch.int32, device=row.device)
            return Reduction(indices, width)
    return None


def _markers(k):
    # In channel group j, +2**40 and -2**40 erase preceding unit additions
    # in FP32. The result counts the unit additions after the second marker.
    blocks = k // 256
    w = torch.zeros(16, k, dtype=torch.bfloat16, device="cpu")
    w[:, ::256] = 1
    i = torch.arange(blocks, device="cpu")
    w[i, i * 256] = 2.0**40
    w[i, ((i + 1) % blocks) * 256] = -(2.0**40)
    return w


def _dense_probe(k, n, device):
    """Independently check within-block order without consuming model RNG."""
    gen = torch.Generator(device="cpu").manual_seed(4242)
    rows = min(n, 128)
    w = torch.randint(-16, 17, (rows, k), generator=gen, device="cpu", dtype=torch.int32).float()
    # A cancelling pair at different positions per channel makes even a
    # sub-block permutation observable in the remaining dense additions.
    a = torch.randint(k, (rows,), generator=gen, device="cpu")
    b = (a + torch.randint(1, k, (rows,), generator=gen, device="cpu")) % k
    i = torch.arange(rows, device="cpu")
    w[i, a], w[i, b] = 2.0**40, -(2.0**40)
    return w.to(device=device, dtype=torch.bfloat16).repeat(n // rows, 1)


@lru_cache(maxsize=32)
def plan_projections(device, full_rows: int, suffix_rows: int):
    """An empty mapping means native projections. None retains full-row padding."""
    if not 0 < suffix_rows < full_rows:
        return None
    overrides = {}
    for k, n in SHAPES:
        x = torch.ones((full_rows, k), dtype=torch.bfloat16, device=device)
        w = _markers(k).to(device).repeat(n // 16, 1)
        ref = linear(x, w)[-suffix_rows:]
        suffix = x[-suffix_rows:]
        if not torch.equal(linear(suffix, w), ref):
            # Reject unrecognized schedules, including orders varying by query row.
            if not torch.equal(ref, ref[-1:].expand_as(ref)):
                return None
            kernel = _decode(ref[-1], k, n)
            if kernel is None or not torch.equal(kernel(suffix, w), ref):
                return None
            overrides[k, n] = kernel
        dense = _dense_probe(k, n, device)
        candidate = overrides.get((k, n), linear)
        if not torch.equal(candidate(suffix, dense), linear(x, dense)[-suffix_rows:]):
            return None
    return overrides
