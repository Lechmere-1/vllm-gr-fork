# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Write runs of contiguous BF16 K/V rows to paged TND Prefill storage."""

import torch

from .scatter_runs import scatter_bf16_rows

_TILE = 8


def _supports_layout(
    key: torch.Tensor,
    value: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    slots: torch.Tensor,
) -> bool:
    """Check the row offsets and dense layout independently of NPU dispatch."""
    if key.ndim != 3:
        return False
    n = key.shape[0]
    return (
        128 <= n < 2**20
        and n % _TILE == 0
        and key.shape == (n, 8, 128)
        and value.shape == key.shape
        and key_cache.ndim == 4
        and key_cache.shape[1:] == (128, 8, 128)
        and value_cache.shape == key_cache.shape
        and slots.shape == (n,)
        and slots.dtype == torch.int32
        and slots.device == key.device
        and slots.is_contiguous()
        and all(
            t.dtype == torch.bfloat16 and t.device == key.device and t.is_contiguous()
            for t in (key, value, key_cache, value_cache)
        )
    )


def scatter_runs(
    key: torch.Tensor,
    value: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    slots: torch.Tensor,
) -> bool:
    if key.device.type != "npu" or not _supports_layout(key, value, key_cache, value_cache, slots):
        return False
    # Only scratch-backed graphs reach here. They may write padding into
    # any physical page, unlike the protected zero page.
    scatter_bf16_rows(
        key, value, key_cache, value_cache, slots, writable_slots=key_cache.shape[0] * 128
    )
    return True
