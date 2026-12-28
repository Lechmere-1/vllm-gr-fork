# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""One calibrated, branching history forward for the native Dense 0.8B worker."""

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, ClassVar

import torch
from torch.nn.functional import linear

from .user_cache import SUFFIX_CHECKPOINT, LayerPairs

if TYPE_CHECKING:
    from ..ops.qwen35_branch import Plan


def _same_bits(a: torch.Tensor, b: torch.Tensor) -> bool:
    return torch.equal(a.view(torch.int16), b.view(torch.int16))


@dataclass
class HistoryFork:
    """Share two chunks across all histories and two more across the aligned pair."""

    capacity: ClassVar[int] = SUFFIX_CHECKPOINT
    boundary: ClassVar[int] = SUFFIX_CHECKPOINT
    shared: ClassVar[int] = 128
    pair_shared: ClassVar[int] = 256
    offsets: ClassVar[tuple[int, ...]] = (0, shared, pair_shared)
    sizes: ClassVar[tuple[int, ...]] = (boundary, boundary - shared, boundary - pair_shared)
    main_family: ClassVar[int] = 1088
    families: ClassVar[tuple[int, int]] = (1082, 1120)
    joint: frozenset[tuple[int, int]]
    projection_rows: dict[tuple[int, int], tuple[int, ...]] = field(default_factory=dict)
    gdn: tuple[LayerPairs, LayerPairs] = field(default_factory=lambda: ({}, {}))
    gqa: tuple[LayerPairs, LayerPairs] = field(default_factory=lambda: ({}, {}))
    # Calibrated schedules are pinned for the entire graph lifetime.
    compact: dict[tuple[int, int], "Plan"] = field(default_factory=dict)
    initial_output: "Plan | None" = None
    initial_down: "Plan | None" = None
    second_input: bool = False
    final_kv: "Plan | None" = None
    tile_rows: torch.Tensor | None = None
    entry: Any = None
    replays: int = 0
    fast_norm: bool = False
    gdn_masks: tuple[torch.Tensor, ...] | None = None

    @classmethod
    def calibrate(cls, device, layout):
        from .bucket_prefill import EXTENDED_BUCKETS, _weights
        from .suffix_projection import SHAPES

        buckets, routes, classes = layout
        if buckets != EXTENDED_BUCKETS or classes != {1152: 1088, 1216: 1088, 1200: 1120}:
            return None
        if not all(n in routes for n in range(cls.boundary + 1, 1217)):
            return None
        joint = set()
        fork = cls(frozenset())
        small_gate = True
        short_input = True
        # Probe synthetic BF16 reduction signatures before admitting any
        # shared computation. A different kernel selection must fail closed.
        try:
            for k, n in SHAPES:
                shape = (k, n)
                x = torch.ones((sum(cls.sizes), k), device=device, dtype=torch.bfloat16)
                # The first eligible prompt and the start of the next bucket
                # can use fewer padding rows than the family representative.
                candidates = (cls.boundary + 1, cls.families[0] + 1)
                eligible = [set(candidates) for _ in cls.offsets]
                match = True
                for index, w in enumerate(_weights(k, n, device)):
                    native = [
                        linear(x[:family], w)[: cls.boundary]
                        for family in (cls.main_family, *cls.families)
                    ]
                    main, first, second = native
                    if not _same_bits(main[: cls.shared], first[: cls.shared]) or not _same_bits(
                        main[: cls.pair_shared], second[: cls.pair_shared]
                    ):
                        return None
                    if shape in ((1024, 8192), (1024, 32)):
                        # The first GDN projections can run on the original history.
                        if not all(
                            _same_bits(main, y)
                            for y in (first, second, linear(x[: cls.boundary], w))
                        ):
                            return None
                        # The next GDN receives only 16 distinct tiles if
                        # both early GEMMs preserve the identity map below.
                        compact_input = torch.cat((main, first[128:896], second[256:512]))
                        short_input &= _same_bits(linear(x[:2048], w), compact_input)
                    if shape == (2048, 1024) and not _same_bits(main, first):
                        return None
                    if shape == (1024, 7168):
                        # Layer zero only forks off the second tail before down_proj.
                        short = torch.cat((main, second[cls.pair_shared :]))
                        if not _same_bits(main, first) or not _same_bits(
                            short, linear(x[: len(short)], w)
                        ):
                            return None
                        small_gate &= _same_bits(main[512:], second[512:])
                        small_gate &= _same_bits(short[:1280], linear(x[:1280], w))
                    combined = torch.cat([y[start:] for y, start in zip(native, cls.offsets)])
                    if not _same_bits(linear(x, w), combined):
                        match = False
                    # Both probes must agree. If only the second one
                    # diverges, keep the complete native branch layouts.
                    if index == 0 and match:
                        eligible = [set() for _ in cls.offsets]
                    if match:
                        continue
                    fork._check_compact(shape, x, w, combined, first_probe=(index == 0))
                    for m in candidates:
                        if not any(m in choices for choices in eligible):
                            continue
                        probe = linear(x[:m], w)[: cls.boundary]
                        for j, ref in enumerate(native):
                            if not _same_bits(probe, ref):
                                eligible[j].discard(m)
                if match:
                    joint.add(shape)
                else:
                    fork.projection_rows[shape] = tuple(
                        min(choices | {family})
                        for choices, family in zip(eligible, (cls.main_family, *cls.families))
                    )
        finally:
            _weights.cache_clear()
        from ..ops.qwen35_joint_norm import calibrated

        fork.fast_norm = calibrated(device, 1e-6)
        fork.joint = frozenset(joint)
        from .recurrence import joint_gdn_masks, joint_gdn_order

        # All layers and replays share the fork's read-only device tensors.
        fork.tile_rows = joint_gdn_order(device, cls.boundary, cls.shared, cls.pair_shared)
        fork.gdn_masks = joint_gdn_masks(device)
        if small_gate:
            fork._unique_rows()
        fork.second_input = short_input and fork.initial_down is not None
        return fork

    def _check_compact(self, shape, x, weight, expected, *, first_probe):
        """Reuse both native calibration tensors rather than rebuilding probes."""
        from ..ops.qwen35_branch import Plan, infer_schedule
        from .projections import fork_mm
        from .suffix_projection import _decode

        if shape not in ((1024, 5120), (2048, 1024), (3584, 1024)):
            return
        if first_probe:
            schedule = infer_schedule(expected, shape[0], shape[1], _decode)
            if schedule is None:
                return
            self.compact[shape] = schedule
            if shape == (1024, 5120):
                # Skip Q and its gate when only the final history KV is needed.
                self.final_kv = Plan(schedule.indices[:, -8:].contiguous(), schedule.bk)
        plan = self.compact.get(shape)
        if plan is None:
            return
        if not _same_bits(fork_mm(x, weight, plan), expected):
            self.compact.pop(shape)
            if shape == (1024, 5120):
                self.final_kv = None
        if shape == (1024, 5120) and self.final_kv is not None:
            kv = fork_mm(x, weight[-1024:], self.final_kv)
            if not _same_bits(kv, expected[:, -1024:]):
                self.final_kv = None

    def _unique_rows(self):
        """Use only proven equivalence classes of layer-zero linear tiles."""
        from ..ops.qwen35_branch import Plan

        out = self.compact.get((2048, 1024))
        down = self.compact.get((3584, 1024))
        if out is None or down is None or (1024, 7168) not in self.joint:
            return
        # Each unit is a 128-row tile. The first GDN yields identical input
        # vectors in all three histories. A tile is reusable iff its input and
        # every output column's ordered reduction are identical to the source.
        # Packed input tile order: main 0..7, first 1..7, second 2..7.
        # After output projection only second 2..3 differs. After down
        # projection first 1..6 may differ too. The remaining tiles are
        # exact copies and can stay shared through the second GDN input.
        if not (
            torch.equal(out.indices[8:15], out.indices[1:8])
            and torch.equal(out.indices[17:], out.indices[4:8])
            and torch.equal(down.indices[14], down.indices[7])
            and torch.equal(down.indices[17:], down.indices[4:8])
        ):
            return
        self.initial_output = Plan(torch.cat((out.indices[:8], out.indices[15:17])), out.bk)
        self.initial_down = Plan(torch.cat((down.indices[:14], down.indices[15:17])), down.bk)

    def replay(self, ids, positions):
        """Export views consumed before any later graph can reuse scratch."""
        entry = self.entry
        entry.ids.copy_(ids[: self.boundary])
        entry.positions.copy_(positions[: self.boundary])
        entry.graph.replay()
        self.replays += 1
        _, gqa, _, _, gdn = entry.history
        outputs = {self.main_family: (gdn, gqa)}
        for i, family in enumerate(self.families):
            outputs[family] = self.gdn[i], self.gqa[i]
        return outputs
