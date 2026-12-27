# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Compact the terminal TND query while preserving each query's 128-row lane."""

from itertools import accumulate

import torch

TILE = 128
KEEP = 1024
# Changing the row count can change BF16 accumulation order. Only admit
# buckets checked bit for bit against dense projections of that same size.
VERIFIED_BUCKETS = (10240, 12288, 16384, 40960, 81920)


def supports_rows(capacity: int) -> bool:
    # Smaller buckets do not consistently amortize the gather and restore.
    # This is the captured batch token count, not a per-request length.
    return capacity in VERIFIED_BUCKETS


def supports_terminal_device(device: torch.device) -> bool:
    # Even within A2, a smaller BF16 projection can change the reduction order.
    if device.type != "npu" or device.index is None:
        return False
    try:
        return (
            torch.npu.get_soc_version() == 224
            and torch.npu.get_device_name(device.index) == "Ascend910B4"
        )
    except (AttributeError, RuntimeError, ValueError):
        return False


def tail_plan(counts, lengths, capacity):
    """Trim whole query tiles from the left, then discard unused bucket padding.

    FIA uses a bottom-right causal mask. Dropping a prefix of queries while
    keeping its keys preserves the original causal position of every kept
    query. Any removed suffix consists solely of padding and must shrink
    both the query and KV lengths by the same amount.
    """
    batch = len(counts)
    if (
        not 1 <= batch <= KEEP // TILE
        or len(lengths) != batch
        or capacity < KEEP
        or capacity % TILE
        or sum(counts) > capacity
        or any(n < 1 or k < n for n, k in zip(counts, lengths, strict=True))
    ):
        raise ValueError("Invalid aligned Prefill geometry")

    # Each request needs at most one tile to contain its last live token.
    # Thus after the loop any remaining excess is padding of the last request.
    # Prefer retaining stable, already-padded endpoints while the live row moves.
    excess = capacity - KEEP
    spans = []
    start = 0
    for count in counts:
        drop = min(excess, (count - 1) // TILE * TILE)
        spans.append((start + drop, start + count))
        excess -= drop
        start += count

    padded = capacity - excess
    assert padded >= start
    spans[-1] = (spans[-1][0], padded)
    lengths = list(lengths)
    lengths[-1] += padded - start
    ends = list(accumulate(stop - first for first, stop in spans))
    assert ends[-1] == KEEP
    return tuple(spans), ends, lengths


class FinalQuery:
    """Keep index uploads independent of FIA argument updates and sampling rows."""

    def __init__(self, name, lengths, device):
        self.name = name
        self.capacity = sum(lengths)
        self.rows = torch.empty(KEEP, dtype=torch.long, device=device)
        self._binding = None
        self.handle = None
        self.stage(lengths, lengths)

    def stage(self, counts, lengths):
        spans, self.ends, self.lengths = tail_plan(counts, lengths, self.capacity)
        binding = (torch.npu.current_stream(), spans)
        if binding != self._binding:
            self._binding = None
            indices = [row for first, stop in spans for row in range(first, stop)]
            self.rows.copy_(torch.tensor(indices, dtype=torch.long, device="cpu"))
            self._binding = binding

    def fia(self, entry, kwargs, output):
        # All K/V rows have already been written. Restore the full output shape
        # so the residual stream and both BF16 normalization kernels stay intact.
        q = kwargs["query"].index_select(0, self.rows)
        tmp = torch.empty_like(q)
        args = dict(kwargs, query=q, actual_seq_qlen=self.ends, actual_seq_kvlen=self.lengths)
        entry.fia(args, tmp)
        if entry.capturing:
            if self.handle is not None:
                raise RuntimeError("Duplicate terminal TND attention task")
            self.handle = entry.tasks[-1][0]
        output.zero_()
        output.index_copy_(0, self.rows, tmp)
