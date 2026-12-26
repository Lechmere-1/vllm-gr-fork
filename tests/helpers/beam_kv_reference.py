# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Independent reference for one layer of Beam suffix KV."""

import torch


def reorder_kv_reference(
    key: torch.Tensor,
    value: torch.Tensor,
    parents: torch.Tensor,
    *,
    slot: int,
    decode_step: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Gather each child's history through decode_step from the original pools."""
    indices = parents.long()
    steps = decode_step + 1

    def gather(pool: torch.Tensor) -> torch.Tensor:
        expected = pool.clone()
        history = pool[slot, :, :, :steps]
        expected[slot, : indices.numel(), :, :steps] = history.index_select(0, indices)
        return expected

    return gather(key), gather(value)
