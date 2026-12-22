# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
# Copyright contributors to the vLLM project
"""Rank-local Beam rows and collective operations in GR execution order."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from vllm.distributed.parallel_state import GroupCoordinator

    from vllm_gr.constraints.backend import ConstraintOutput


@dataclass(frozen=True)
class BeamPartition:
    """A contiguous shard of one request's fixed-width Beam rows."""

    width: int
    group: GroupCoordinator

    def __post_init__(self) -> None:
        if self.group.world_size < 2 or self.width < 1 or self.width % self.group.world_size:
            raise ValueError("Beam width must be divisible by the parallel group size")

        if not 0 <= self.group.rank_in_group < self.group.world_size:
            raise ValueError("Invalid rank in Beam group")

    @property
    def rows(self) -> int:
        return self.width // self.group.world_size

    @property
    def start(self) -> int:
        return self.rows * self.group.rank_in_group

    @property
    def row_slice(self) -> slice:
        """Use the same GR row range for Beam prefixes and constraint trie IDs."""
        return slice(self.start, self.start + self.rows)

    def narrow(self, tensor: torch.Tensor) -> torch.Tensor:
        if tensor.shape[0] != self.width:
            raise ValueError(f"Expected {self.width} full Beam rows, got {tensor.shape[0]}")
        return tensor[self.row_slice]

    def gather(self, tensor: torch.Tensor) -> torch.Tensor:
        if tensor.shape[0] != self.rows:
            raise ValueError(f"Expected {self.rows} local Beam rows, got {tensor.shape[0]}")
        return self.group.all_gather(tensor.contiguous(), dim=0)

    def gather_candidates(self, candidates: ConstraintOutput) -> ConstraintOutput:
        # Send scores without an arithmetic conversion into the integer payload.
        packed = torch.stack(
            (
                candidates.token_ids.to(torch.int32),
                candidates.logprobs.float().contiguous().view(torch.int32),
                candidates.valid_mask.to(torch.int32),
            ),
            dim=-1,
        )
        gathered = self.gather(packed)
        return type(candidates)(
            token_ids=gathered[..., 0].to(candidates.token_ids.dtype).contiguous(),
            logprobs=gathered[..., 1]
            .contiguous()
            .view(torch.float32)
            .to(candidates.logprobs.dtype),
            valid_mask=gathered[..., 2].bool().contiguous(),
        )
