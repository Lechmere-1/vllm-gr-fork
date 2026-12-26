# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Small fixed-depth catalogs for checking Ascend constrained selection on the host."""

from __future__ import annotations

from collections.abc import Sequence

import torch

from vllm_gr.constraints.backend import ConstraintOutput


class SIDReference:
    """Logical SID table for testing with global token IDs on CPU.

    Each request starts at (root, ()). For a selected parent with state
    (root, prefix), token t leads to (root, prefix + (t,)). A missing prefix
    has no successors. A path of length depth is complete. Boundary tokens
    are excluded. This representation is independent of the on-disk layout.
    """

    def __init__(
        self, catalogs: Sequence[Sequence[tuple[int, ...]]], *, depth: int, vocab_size: int
    ) -> None:
        if depth < 1 or not catalogs or not all(catalogs):
            raise ValueError("expected nonempty catalogs of positive depth")
        self.depth = depth
        self.vocab_size = vocab_size
        self.roots = len(catalogs)
        self.children: dict[tuple[int, tuple[int, ...]], set[int]] = {}
        for root, paths in enumerate(catalogs):
            for path in paths:
                if len(path) != depth:
                    raise ValueError("all paths must have the configured SID depth")
                for step, token in enumerate(path):
                    if type(token) is not int or not 0 <= token < vocab_size:
                        raise ValueError("SID token outside the vocabulary")
                    self.children.setdefault((root, path[:step]), set()).add(token)

    def select(
        self,
        logits: torch.Tensor,
        temperatures: torch.Tensor,
        roots: Sequence[int],
        prefixes: Sequence[tuple[int, ...]],
        top_k: int,
    ) -> ConstraintOutput:
        """Rank legal extensions, using ascending token ID to break ties in this reference."""
        rows = len(roots)
        if logits.shape != (rows, self.vocab_size) or temperatures.shape not in ((1,), (rows,)):
            raise ValueError("expected full logits and a broadcast or per-row temperature")
        if top_k < 1:
            raise ValueError("top_k must be positive")
        ids = torch.zeros((rows, top_k), dtype=torch.int32)
        scores = torch.full((rows, top_k), -torch.inf, dtype=torch.float32)
        valid = torch.zeros_like(ids, dtype=torch.bool)
        temps = temperatures.reshape(-1).expand(rows).tolist()
        for row, (root, prefix) in enumerate(zip(roots, prefixes, strict=True)):
            if not 0 <= root < self.roots:
                raise ValueError("unknown catalog root")
            if len(prefix) >= self.depth:
                raise ValueError("cannot extend a complete SID")
            legal = sorted(self.children.get((root, prefix), ()))
            if not legal:
                continue
            temp = temps[row] or 1.0
            # Projection may mask unavailable columns with -inf. Score the
            # whole window before selecting legal children of this prefix.
            # Divide in FP64 so the oracle does not repeat FP32 rounding
            # when a small temperature magnifies a common row offset.
            logprobs = (logits[row].double() / temp).log_softmax(dim=0)[legal]
            order = torch.argsort(logprobs, descending=True, stable=True)[:top_k]
            count = order.numel()
            ids[row, :count] = torch.tensor(legal, dtype=torch.int32)[order]
            scores[row, :count] = logprobs[order]
            valid[row, :count] = True
        return ConstraintOutput(ids, scores, valid)
