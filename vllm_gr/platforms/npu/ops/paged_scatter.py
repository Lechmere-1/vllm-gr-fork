# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Write runs of contiguous BF16 K/V rows to paged TND Prefill storage."""

import torch
from vllm.triton_utils import tl, triton

from ..soc import get_vector_core_count


@triton.jit
def _scatter_runs(
    KEY,
    VALUE,
    KEY_CACHE,
    VALUE_CACHE,
    SLOTS,
    N_TILES: tl.constexpr,
    N_CORES: tl.constexpr,
    TILE: tl.constexpr,
    WIDTH: tl.constexpr,
):
    rows = tl.arange(0, TILE)
    cols = tl.arange(0, WIDTH)
    elements = tl.arange(0, TILE * WIDTH)
    for tile in tl.range(tl.program_id(0), N_TILES, N_CORES):
        base = tile * TILE
        first = tl.load(SLOTS + base)
        mapping = tl.load(SLOTS + base + rows)
        # Inspect every live slot on device. A replay can change the KV
        # page order, the request boundaries and the scratch padding.
        mismatch = tl.sum((mapping != first + rows).to(tl.int32), axis=0)
        if (first >= 0) & (mismatch == 0):
            src = base * WIDTH + elements
            dst = first.to(tl.int64) * WIDTH + elements
            k = tl.load(KEY + src)
            v = tl.load(VALUE + src)
            tl.store(KEY_CACHE + dst, k)
            tl.store(VALUE_CACHE + dst, v)
        else:
            for i in tl.range(TILE):
                slot = tl.load(SLOTS + base + i)
                if slot >= 0:
                    src_row = (base + i) * WIDTH + cols
                    dst_row = slot.to(tl.int64) * WIDTH + cols
                    tl.store(KEY_CACHE + dst_row, tl.load(KEY + src_row))
                    tl.store(VALUE_CACHE + dst_row, tl.load(VALUE + src_row))


def scatter_runs(
    key: torch.Tensor,
    value: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    slots: torch.Tensor,
) -> bool:
    n = key.shape[0]
    tile = 8
    if (
        n < 128
        or n % tile
        or n >= 2**20
        or key.shape != (n, 8, 128)
        or value.shape != key.shape
        or key_cache.ndim != 4
        or key_cache.shape[1:] != (128, 8, 128)
        or value_cache.shape != key_cache.shape
        or slots.shape != (n,)
        or slots.dtype != torch.int32
        or slots.device != key.device
        or not slots.is_contiguous()
        or any(
            t.dtype != torch.bfloat16 or t.device != key.device or not t.is_contiguous()
            for t in (key, value, key_cache, value_cache)
        )
        or key.device.type != "npu"
    ):
        return False
    tiles = n // tile
    cores = min(tiles, get_vector_core_count(key.get_device()))
    _scatter_runs[(cores, 1, 1)](
        key, value, key_cache, value_cache, slots, tiles, cores, tile, 1024
    )
    return True
