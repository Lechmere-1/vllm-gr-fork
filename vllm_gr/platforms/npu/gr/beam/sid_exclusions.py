# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Session-local index of canonical (SA, SB, SC) exclusions."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import torch

# Two nonnegative int32 IDs fit into one signed int64. Never pack a whole
# triple: doing so would impose a 21-bit limit on the model vocabulary.
_RADIX = 1 << 31

# In-band terminal status alongside 0 (padding) and 1 (valid).
EMPTIED_BY_EXCLUSIONS = -1


@dataclass(frozen=True)
class SidExclusions:
    pairs: torch.Tensor
    children: torch.Tensor
    prefix_counts: tuple[int, ...]

    @classmethod
    def from_items(cls, items: Sequence[object], device: torch.device) -> SidExclusions | None:
        lists = tuple(getattr(item, "excluded_sids", None) for item in items)
        size = max((len(s) for s in lists if s is not None), default=0)
        if not size:
            return None
        # Admission supplies sorted, distinct triples. Index each child by its
        # prefix ordinal, so neither index depends on vocab size.
        data = np.full((2, len(lists), size), np.iinfo(np.int64).max, dtype=np.int64)
        counts = []
        for i, sids in enumerate(lists):
            # Disjoint ordinal ranges keep the flat child index sorted,
            # including padding. One refill can then serve several prompts.
            base = i * (size + 1)
            data[1, i].fill((base + size) * _RADIX)
            if sids is None or not len(sids):
                counts.append(0)
                continue
            a, b, c = np.asarray(sids, dtype=np.int64).T
            keys = a * _RADIX + b
            starts = np.r_[True, keys[1:] != keys[:-1]]
            pairs = keys[starts]
            counts.append(len(pairs))
            data[0, i, : len(pairs)] = pairs
            data[1, i, : len(keys)] = (base + starts.cumsum() - 1) * _RADIX + c
        pairs_t, children = torch.from_numpy(data).to(device, non_blocking=True).unbind()
        return cls(pairs_t, children.flatten(), tuple(counts))

    def lookup(self, prefixes: torch.Tensor) -> torch.Tensor:
        """Return the exclusion group for each physical row, or -1 on a miss."""
        batch = len(self.prefix_counts)
        if not batch or prefixes.shape[0] % batch:
            raise ValueError("Expected equal numbers of Beam rows per prompt")
        a, b = prefixes[:, :2].long().unbind(1)
        keys = (a * _RADIX + b).view(batch, -1)
        idx = torch.searchsorted(self.pairs, keys).clamp_max(self.pairs.shape[1] - 1)
        bases = torch.arange(batch, device=idx.device)[:, None] * (self.pairs.shape[1] + 1)
        return torch.where(self.pairs.gather(1, idx) == keys, idx + bases, -1)

    def matches(self, groups: torch.Tensor, tokens: torch.Tensor) -> torch.Tensor:
        """Match global SC IDs without expanding lists over Beam rows."""
        keys = groups.reshape(-1, 1) * _RADIX + tokens.long()
        pos = torch.searchsorted(self.children, keys).clamp_max(self.children.numel() - 1)
        return self.children[pos] == keys
