# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Scatter BF16 rows using the current replay's slot mapping."""

import torch
from vllm.triton_utils import tl, triton

from ..soc import get_vector_core_count


@triton.jit
def _scatter_runs(K, V, KC, VC, SLOTS, limit, TILES: tl.constexpr, CORES: tl.constexpr):
    # Every 8-row group may cross a request boundary, an unrelated page
    # or the seam between real and masked rows. Read all slots on device.
    rows = tl.arange(0, 8)
    cols = tl.arange(0, 1024)
    lanes = tl.arange(0, 8192)
    for t in tl.range(tl.program_id(0), TILES, CORES):
        row = t * 8
        first = tl.load(SLOTS + row)
        mapping = tl.load(SLOTS + row + rows)
        broken = tl.sum((mapping != first + rows).to(tl.int32), axis=0)
        if (first >= 0) & (first.to(tl.int64) <= limit - 8) & (broken == 0):
            source = row * 1024 + lanes
            target = first.to(tl.int64) * 1024 + lanes
            key = tl.load(K + source)
            value = tl.load(V + source)
            tl.store(KC + target, key)
            tl.store(VC + target, value)
        else:
            for i in tl.range(8):
                slot = tl.load(SLOTS + row + i)
                if (slot >= 0) & (slot < limit):
                    src = (row + i) * 1024 + cols
                    dst = slot.to(tl.int64) * 1024 + cols
                    tl.store(KC + dst, tl.load(K + src))
                    tl.store(VC + dst, tl.load(V + src))


def scatter_bf16_rows(
    key: torch.Tensor,
    value: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    slots: torch.Tensor,
    *,
    writable_slots: int,
) -> None:
    """Scatter validated BF16 tiles below an exclusive, caller-owned write limit."""
    if not 0 <= writable_slots <= key_cache.shape[0] * 128:
        raise ValueError("Writable slot limit exceeds the physical KV cache")
    tiles = key.shape[0] // 8
    cores = min(tiles, get_vector_core_count(key.get_device()))
    _scatter_runs[(cores, 1, 1)](
        key, value, key_cache, value_cache, slots, writable_slots, tiles, cores
    )
