# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Hardware-free tensor binding snapshots shared by graph replay layers."""

from __future__ import annotations

from typing import Any

import torch


def graph_tensor_binding(tensor: torch.Tensor | None) -> tuple[Any, ...] | None:
    """Snapshot an FIA tensor binding without reading or synchronizing its data."""
    if tensor is None:
        return None
    return (
        tensor.data_ptr(),
        tuple(tensor.shape),
        tensor.stride(),
        tensor.dtype,
        tensor.device,
        tensor.storage_offset(),
    )
