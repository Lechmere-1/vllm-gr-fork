# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Physical pool and tile requirements of SelectUnsharedKV."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Protocol

if TYPE_CHECKING:
    import torch


_SELECT_UNSHARED_KV_BUFFER_BYTES = 95 * 1024


def fits_select_unshared_kv_tile(heads: int, capacity: int, head_dim: int) -> bool:
    """Check the largest physical suffix tile copied into the native buffer."""
    if min(heads, capacity, head_dim) < 1:
        return False
    # The kernel tiles by head dimension but copies the full physical suffix
    # for every head in that tile. Both supported KV dtypes use two bytes.
    head_bytes = 2 * head_dim
    tile_heads = _SELECT_UNSHARED_KV_BUFFER_BYTES // head_bytes
    copy_bytes = min(heads, tile_heads) * capacity * head_bytes
    return tile_heads > 0 and copy_bytes <= _SELECT_UNSHARED_KV_BUFFER_BYTES


class _KVPool(Protocol):
    unshared_key: torch.Tensor
    unshared_value: torch.Tensor


def prepare_select_unshared_kv_pools(
    pools: Sequence[_KVPool],
    *,
    batch: int,
    width: int,
    capacity: int,
    device: torch.device,
) -> tuple[list[torch.Tensor], list[torch.Tensor]] | None:
    """Validate all layers once and keep their tensors in native argument order."""
    import torch

    if not pools:
        return None
    reference = pools[0].unshared_key
    if not isinstance(reference, torch.Tensor) or reference.ndim != 5:
        return None
    b, w, heads, t, head_dim = reference.shape
    if (
        (b, w, t) != (batch, width, capacity)
        or reference.dtype not in (torch.float16, torch.bfloat16)
        or not fits_select_unshared_kv_tile(heads, t, head_dim)
    ):
        return None

    keys, values = [], []
    for pool in pools:
        key, value = pool.unshared_key, pool.unshared_value
        # Native tiling uses one geometry and physical stride for every layer.
        for tensor in (key, value):
            if (
                not isinstance(tensor, torch.Tensor)
                or tensor.shape != reference.shape
                or tensor.dtype != reference.dtype
                or tensor.device != device
                or not tensor.is_contiguous()
            ):
                return None
        keys.append(key)
        values.append(value)
    return keys, values
