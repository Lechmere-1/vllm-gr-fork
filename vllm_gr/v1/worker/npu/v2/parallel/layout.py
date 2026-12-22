# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Head and row ownership, independent of the NPU runtime."""

from dataclasses import dataclass


@dataclass(frozen=True)
class ParallelLayout:
    size: int
    rank: int
    sequence_parallel: bool

    def __post_init__(self):
        if (
            type(self.size) is not int
            or type(self.rank) is not int
            or type(self.sequence_parallel) is not bool
            or self.size not in (1, 2, 4, 8)
            or not 0 <= self.rank < self.size
        ):
            raise ValueError("Expected a valid rank on 1, 2, 4 or 8 devices")

    @property
    def split_rows(self):
        return self.sequence_parallel and self.size > 1

    def rows(self, total):
        count, rem = divmod(total, self.size if self.split_rows else 1)
        if rem or count < 1:
            raise ValueError("SP requires equal nonempty row shards")
        return count

    def head_slice(self, heads):
        """Replicate each KV head over consecutive ranks when TP exceeds KV heads."""
        if heads < 1 or max(heads, self.size) % min(heads, self.size):
            raise ValueError("Head count and TP degree must divide one another")
        start = self.rank * heads // self.size
        return start, max(1, heads // self.size)

    def shard(self, tensor, heads, axis=0):
        start, count = self.head_slice(heads)
        width, rem = divmod(tensor.size(axis), heads)
        if rem or not width:
            raise ValueError("Projection dimension does not match its head count")
        return tensor.narrow(axis, start * width, count * width).contiguous()
