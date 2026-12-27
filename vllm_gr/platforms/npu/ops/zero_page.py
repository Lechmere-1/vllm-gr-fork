# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Scatter BF16 rows using the current replay's slot mapping."""

import torch

from .scatter_runs import scatter_bf16_rows


def write_live_rows(key, value, kc, vc, slots, reserved):
    """Never store dummy or padding rows. The last physical page stays zero."""

    rows = key.shape[0]
    if (
        rows < 8
        or rows > 81920
        or rows % 8
        or key.shape != (rows, 8, 128)
        or value.shape != key.shape
        or reserved < 0
        or kc.shape != (reserved + 1, 128, 8, 128)
        or vc.shape != kc.shape
        or slots.shape != (rows,)
        or slots.dtype != torch.int32
        or slots.device != key.device
        or not slots.is_contiguous()
        or any(
            t.dtype != torch.bfloat16 or not t.is_contiguous() or t.device != key.device
            for t in (key, value, kc, vc)
        )
    ):
        raise ValueError("Incorrect page layout for protected TND zero page")
    scatter_bf16_rows(key, value, kc, vc, slots, writable_slots=reserved * 128)
