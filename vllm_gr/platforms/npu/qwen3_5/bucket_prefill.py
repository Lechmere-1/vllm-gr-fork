# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Right-padded full Prefill for a group of equal-size GDN chunks."""

from contextlib import contextmanager
from functools import lru_cache

import torch
from torch.nn.functional import linear

from .suffix_projection import SHAPES, _dense_probe, _markers
from .user_cache import GDN_CHUNK_SIZE, SUFFIX_CHECKPOINT

COMMON_PREFILL_BUCKETS = (1080, 1088, 1120, 1152, 1200, 1216)
EXTENDED_BUCKETS = (1082, *COMMON_PREFILL_BUCKETS[1:])

# Candidate families validated with complete 1K GDN and GQA histories. Recheck
# each pair on the installed runtime before allowing cross-bucket reads.
_PREFIX_CANDIDATES = ((1080, 1082), (1088, 1152, 1216), (1120, 1200))
CHECKPOINT_BUCKETS = tuple(group[0] for group in _PREFIX_CANDIDATES)


def startup_buckets(configured: tuple[int, ...] | None, limit: int) -> tuple[int, ...]:
    """Bound startup work independently of the paged backend's large default list."""
    from vllm_gr.config.models import DEFAULT_PREFILL_TOKEN_BUCKETS

    if configured == DEFAULT_PREFILL_TOKEN_BUCKETS:
        # 1K history plus 1..192 new tokens. Cube tiling can change within a chunk.
        configured = COMMON_PREFILL_BUCKETS
    return tuple(n for n in configured or () if 3 <= n <= limit)[:6]


def startup_routes(device, capacities: tuple[int, ...]) -> dict[int, int]:
    """Resolve the length checks before serving. Prefer the largest compatible graph."""
    routes: dict[int, int] = {}
    try:
        if capacities == EXTENDED_BUCKETS:
            return _extended_routes(device)
        for capacity in reversed(capacities):
            start = (capacity - 1) // GDN_CHUNK_SIZE * GDN_CHUNK_SIZE + 1
            for actual in range(max(3, start), capacity + 1):
                if actual not in routes and compatible_rows(device, actual, capacity):
                    routes[actual] = capacity
    finally:
        # Only the decisions survive calibration. No graph refers to the probe weights.
        _weights.cache_clear()
    return routes


def _extended_routes(device: torch.device) -> dict[int, int]:
    """Test all M values once per shape. Share only the two references in each chunk."""
    result: dict[int, int] = {}
    for small, large in zip(EXTENDED_BUCKETS[::2], EXTENDED_BUCKETS[1::2], strict=True):
        start = large - GDN_CHUNK_SIZE + 1
        pairs = [(m, cap) for m in range(start, large) for cap in (large, small) if m < cap]
        checks = []
        for k, n in SHAPES:
            x = torch.ones((large, k), dtype=torch.bfloat16, device=device)
            for weight in _weights(k, n, device):
                big = linear(x, weight)
                little = linear(x[:small], weight)
                flags = []
                for m in range(start, large):
                    value = little if m == small else linear(x[:m], weight)
                    flags.append((value == big[:m]).all())
                    if m < small:
                        flags.append((value == little[:m]).all())
                    del value
                checks.append(torch.stack(flags))
                del big, little
        matched = torch.stack(checks).cpu().all(dim=0).tolist()
        for (m, cap), same in zip(pairs, matched, strict=True):
            if same:
                result.setdefault(m, cap)
        result.setdefault(small, small)
        result[large] = large
    return result


@lru_cache(maxsize=6)
def _weights(k, n, device):
    return _markers(k).to(device).repeat(n // 16, 1), _dense_probe(k, n, device)


def _same_reductions(device, left: int, right: int, rows: int) -> bool:
    checks = []
    for k, n in SHAPES:
        x = torch.ones((right, k), dtype=torch.bfloat16, device=device)
        for weight in _weights(k, n, device):
            ref = linear(x[:left], weight)[:rows]
            checks.append((linear(x, weight)[:rows] == ref).all())
    return bool(torch.stack(checks).all().item())


def suffix_layout(device, buckets, full_routes):
    """Keep physical suffix graph selection separate from history compatibility."""
    capacities = (
        buckets
        if buckets == EXTENDED_BUCKETS
        else tuple(n for n in buckets if n in COMMON_PREFILL_BUCKETS)
    )
    routes = {n: cap for n, cap in full_routes.items() if cap in capacities}
    classes: dict[int, int] = {}
    try:
        if 1080 in capacities and 1088 in capacities:
            # 57 and 58 rows cannot pad to 64 on some Cube schedules. Use one
            # small continuation graph without adding another full Prefill.
            capacities = tuple(sorted((*capacities, 1082)))
            routes[1082] = 1082
            if compatible_rows(device, 1081, 1082):
                routes[1081] = 1082
        for family in _PREFIX_CANDIDATES:
            present = [n for n in family if n in capacities]
            for n in present[1:]:
                if _same_reductions(device, present[0], n, SUFFIX_CHECKPOINT):
                    classes[n] = present[0]
    finally:
        _weights.cache_clear()
    return capacities, routes, classes


@lru_cache(maxsize=256)
def compatible_rows(device, actual: int, capacity: int) -> bool:
    """Check the installed Cube reduction schedule before using a larger M."""
    if (
        actual < 3
        or actual > capacity
        or (actual - 1) // GDN_CHUNK_SIZE != (capacity - 1) // GDN_CHUNK_SIZE
    ):
        return False
    if actual == capacity:
        return True
    # Matching linear probes alone cannot guarantee parity of attention kernels
    # (e.g. padding 2047 to 2048). Restrict padding to the validated GDN chunks.
    if not 1025 <= actual <= 1216:
        return False
    return _same_reductions(device, actual, capacity, actual)


class BucketPrefill:
    """Own mutable true-length inputs without keeping a request's KV alive."""

    min_rows = 3

    @classmethod
    def select(cls, device, rows, limit):
        # Prefer a single graph per 64-row GDN chunk. A Cube schedule can
        # change inside the chunk. Narrow by 8 rows until the reductions match.
        ceiling = min(cls.capacity_for(rows), limit)
        try:
            for capacity in range(ceiling, rows - 1, -8):
                if compatible_rows(device, rows, capacity):
                    return capacity
            return None
        finally:
            # Reuse probes across candidate capacities, then keep only the decisions.
            _weights.cache_clear()

    def __init__(self, capacity, ids, positions):
        self.capacity = capacity
        self.ids = ids.new_zeros(capacity)
        self.positions = positions.new_zeros(capacity)
        self.padding = torch.empty(capacity, device=ids.device, dtype=torch.bool)
        self.window = positions.new_empty(3)

    @staticmethod
    def capacity_for(rows: int) -> int:
        return (rows + GDN_CHUNK_SIZE - 1) // GDN_CHUNK_SIZE * GDN_CHUNK_SIZE

    def update(self, ids, positions):
        rows = ids.numel()
        if (
            rows < self.min_rows
            or rows > self.capacity
            or self.capacity_for(rows) != self.capacity_for(self.capacity)
            or positions.shape != ids.shape
        ):
            raise ValueError("Invalid single-request Prefill bucket shape")
        self.ids[:rows].copy_(ids)
        self.positions[:rows].copy_(positions)
        self.ids[rows:].zero_()
        self.positions[rows:].zero_()
        self.padding[:rows].fill_(False)
        self.padding[rows:].fill_(True)
        self._update_window(positions)

    def _update_window(self, positions):
        self.window.copy_(positions[-3:])

    def update_history(self, ids, positions, length):
        """Replay a calibrated full shape for its causal prefix outputs only."""
        self.ids[:length].copy_(ids[:length])
        self.positions[:length].copy_(positions[:length])
        self.ids[length:].zero_()
        self.positions[length:].zero_()
        self.padding[:length].fill_(False)
        self.padding[length:].fill_(True)
        self._update_window(positions[:length])

    @contextmanager
    def bind(self, state):
        actual = state.total_rows
        state.prefill_bucket = self
        state.rows = state.total_rows = self.capacity
        try:
            yield
        finally:
            state.prefill_bucket = None
            state.rows = state.total_rows = actual

    def mask(self, value):
        # Preserve the original 2-D or 3-D shape of the Ascend gating outputs.
        return value.reshape(self.capacity, -1).masked_fill(self.padding[:, None], 0).view_as(value)

    @staticmethod
    def restore(state, entry, actual):
        state.restore(entry.history)
        length = actual + (
            state.initial.length if getattr(state, "initial", None) is not None else 0
        )
        state.prefix_kv = {
            name: (k[:length], v[:length]) for name, (k, v) in state.prefix_kv.items()
        }
        return entry.output[actual - 1 : actual]


class SuffixBucket(BucketPrefill):
    """Suffix positions are absolute. Only the convolution window is relative."""

    min_rows = 1

    def __init__(self, capacity, ids, positions):
        super().__init__(capacity, ids, positions)
        self.offsets = torch.arange(capacity + 3, dtype=positions.dtype, device=ids.device)

    def _update_window(self, positions):
        rows = positions.numel()
        self.window.copy_(self.offsets[rows : rows + 3])
