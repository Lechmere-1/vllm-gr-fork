# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""One committed Qwen3.5 checkpoint per user and cache namespace."""

import os
from collections import OrderedDict
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING

import torch

from vllm_gr.platforms.npu.beam.qwen3_5 import GDN_CHUNK_SIZE
from vllm_gr.user_kv import UserKVRef

if TYPE_CHECKING:
    from .history_delta import HistoryDelta
    from .joint_history import HistoryFork
    from .suffix_projection import Reduction

LayerPairs = dict[str, tuple[torch.Tensor, torch.Tensor]]
UserKey = tuple[str | None, str]
Owner = tuple[str, int]

# AscendC's chunk GDN rounds intermediate states at 64-token boundaries.
# A partial chunk must be recomputed together with the new suffix.
SUFFIX_CHECKPOINT = 1024


def _minimum_extended_bytes() -> int:
    """Lower bound before allocating extra GDN outputs during warmup."""
    from .layout import DENSE_08

    _, linear, full = DENSE_08.layers
    recurrent = linear * DENSE_08.value_dim * 128
    short = linear * 3 * DENSE_08.conv_dim + full * 2 * SUFFIX_CHECKPOINT * DENSE_08.kv_heads * 256
    # Base plus two nibble streams, FP32 low words and no escapes, assuming
    # that the first recurrent matrix is identical across projection families.
    # A sparse low-word prefix can omit up to one layer per correction,
    # retaining one bit per element in each of the two masks.
    layer = DENSE_08.value_dim * 128
    return recurrent * 4 + short * 3 + (linear - 1) * layer * 5 - 2 * (layer * 2 - layer // 8)


def checkpoint_length(ref: UserKVRef) -> int:
    return ref.history_length // GDN_CHUNK_SIZE * GDN_CHUNK_SIZE


@dataclass(frozen=True, slots=True)
class History:
    ref: UserKVRef
    prompt_length: int
    # The recurrent matrix is kept in chunk Prefill layout, before Decode's transpose.
    gdn: LayerPairs
    gqa: LayerPairs
    projections: dict[tuple[int, int], "Reduction"] | None = None
    corrections: dict[int, "HistoryDelta"] = field(default_factory=dict)
    generation: object = field(default_factory=object, init=False, compare=False, repr=False)
    # A view of the immutable GDN snapshot, excluding the shared first layer.
    packed_recurrent: torch.Tensor | None = field(default=None, compare=False, repr=False)

    @property
    def length(self) -> int:
        return checkpoint_length(self.ref)

    def minimum_correction_bytes(self) -> int:
        # Optimistic sizes: no high-word escapes, one shared matrix and an
        # empty low-word patch. Actual size is checked again after encoding.
        matrices = [self.gdn[name][1].numel() for name in sorted(self.gdn)]
        sparse = matrices[1] if len(matrices) > 1 and matrices[1] % 8 == 0 else 0
        recurrent = sum(matrices[1:]) if len(matrices) > 1 else sum(matrices)
        short = sum(conv.numel() for conv, _ in self.gdn.values())
        short += sum(t.numel() for pair in self.gqa.values() for t in pair)
        return (recurrent + 1) // 2 + (short + 1) // 2 + 2 * (recurrent - sparse) + sparse // 8

    @property
    def nbytes(self) -> int:
        return sum(d.nbytes for d in self.corrections.values()) + sum(
            t.nbytes for layers in (self.gdn, self.gqa) for pair in layers.values() for t in pair
        )


@dataclass(slots=True)
class GraphHistory:
    """Fixed-address inputs owned by the graph, independent of the user LRU."""

    length: int
    prompt_length: int
    projections: dict[tuple[int, int], "Reduction"] | None
    gdn: LayerPairs
    gqa: LayerPairs
    generation: object | None = None

    @classmethod
    def prepare(cls, slot: "GraphHistory | None", source: History) -> "GraphHistory":
        if slot is not None and slot.generation is source.generation:
            return slot
        if (
            slot is None
            or slot.length != source.length
            or slot.prompt_length != source.prompt_length
            or slot.projections is not source.projections
        ):

            def allocate(pairs: LayerPairs) -> LayerPairs:
                return {
                    name: (torch.empty_like(a), torch.empty_like(b))
                    for name, (a, b) in pairs.items()
                }

            slot = cls(
                source.length,
                source.prompt_length,
                source.projections,
                allocate(source.gdn),
                allocate(source.gqa),
            )
        slot.refresh(source)
        return slot

    def refresh(self, source: History, correction: "HistoryDelta | None" = None) -> None:
        """Copy a new immutable checkpoint into the serial worker's graph bindings."""
        if self.length != source.length:
            raise ValueError("Hybrid checkpoint length changed")
        generation = source.generation if correction is None else correction.generation
        if self.generation is generation:
            return
        if correction is not None:
            self.generation = None
            correction.restore(source, self)
            self.generation = generation
            return
        self.load(source.gdn, source.gqa, generation)

    def load(self, gdn: LayerPairs, gqa: LayerPairs, generation: object) -> None:
        # A failed partial copy must never look reusable.
        self.generation = None
        for target, inputs in ((self.gdn, gdn), (self.gqa, gqa)):
            if target.keys() != inputs.keys():
                raise ValueError("Hybrid checkpoint layers changed")
            for name, (a, b) in inputs.items():
                left, right = target[name]
                left.copy_(a)
                right.copy_(b)
        self.generation = generation


class HybridCapacityError(ValueError):
    """A valid history cannot be published in this worker's HBM budget."""


class HybridUserCache:
    """One serial Beam owner, one pending write and a user-level LRU."""

    DEFAULT_USERS = 4
    DEFAULT_BYTES = 128 << 20

    @classmethod
    def from_env(cls) -> "HybridUserCache":
        def limit(name: str, default: int) -> int:
            key = f"GR_QWEN3_5_USER_KV_{name}"
            raw = os.getenv(key, str(default))
            if not raw.isascii() or not raw.isdecimal() or int(raw) < 1:
                raise ValueError(f"{key} must be a positive integer")
            return int(raw)

        cache = cls(limit("MAX_USERS", cls.DEFAULT_USERS), limit("MAX_BYTES", cls.DEFAULT_BYTES))
        cache.all_suffixes = (
            os.getenv("GR_QWEN3_5_USER_KV_ALL_SUFFIXES") == "1"
            and cache.max_bytes >= _minimum_extended_bytes()
        )
        cache.lazy_corrections = (
            cache.all_suffixes and os.getenv("GR_QWEN3_5_USER_KV_LAZY_CORRECTIONS") == "1"
        )
        cache.use_joint = (
            cache.all_suffixes
            and not cache.lazy_corrections
            and os.getenv("GR_QWEN3_5_USER_KV_JOINT") == "1"
        )
        return cache

    def __init__(self, max_users: int = DEFAULT_USERS, max_bytes: int = DEFAULT_BYTES):
        if max_users < 1 or max_bytes < 1:
            raise ValueError("Hybrid cache limits must be positive")
        self.max_users = max_users
        self.max_bytes = max_bytes
        self.resident_bytes = 0
        self.entries: OrderedDict[UserKey, History] = OrderedDict()
        self.pending: tuple[UserKey, History] | None = None
        self._owner: Owner | None = None
        self._ready = False
        self.hits = self.misses = self.saved_tokens = 0
        self.evictions = self.replacements = self.publishes = self.resets = 0
        self.peak_bytes = 0
        self.suffix_routes: dict[int, int] = {}
        self.prefix_classes: dict[int, int] = {}
        self.all_suffixes = False
        self.lazy_corrections = False
        self.use_joint = False
        self.fork: "HistoryFork | None" = None
        self._derived_from: History | None = None
        self.learned_corrections = 0
        self.corrected_hits = self.extra_prefills = self.budget_skips = 0

    @property
    def reservation_bytes(self) -> int:
        # An atomic update can stage one full-size snapshot alongside the LRU.
        # This counts persistent payload, not graph buffers or temporary workspaces.
        return 2 * self.max_bytes

    def stats(self) -> dict[str, int]:
        pending_bytes = 0
        if self.pending is not None:
            key, pending = self.pending
            pending_bytes = self._additional_bytes(self.entries.get(key), pending)
        return {
            "max_users": self.max_users,
            "max_bytes": self.max_bytes,
            "resident_users": len(self.entries),
            "resident_bytes": self.resident_bytes,
            "pending_bytes": pending_bytes,
            "peak_bytes": self.peak_bytes,
            "hits": self.hits,
            "misses": self.misses,
            "saved_tokens": self.saved_tokens,
            "publishes": self.publishes,
            "replacements": self.replacements,
            "evictions": self.evictions,
            "resets": self.resets,
            "corrected_hits": self.corrected_hits,
            "extra_prefills": self.extra_prefills,
            "joint_replays": self.fork.replays if self.fork is not None else 0,
            "learned_corrections": self.learned_corrections,
            "budget_skips": self.budget_skips,
            "correction_bytes": sum(
                delta.nbytes
                for entry in self.entries.values()
                for delta in entry.corrections.values()
            ),
        }

    def reset(self) -> bool:
        """Drop idle user data without invalidating the graph's fixed-address buffers."""
        if self.pending is not None:
            return False
        self.entries.clear()
        self.resident_bytes = 0
        self.resets += 1
        return True

    def _same_history(self, key: UserKey, ref: UserKVRef) -> bool:
        current = self.entries.get(key)
        if current is None or current.ref.history_version != ref.history_version:
            return False
        if (
            current.ref.history_length != ref.history_length
            or current.ref.history_digest != ref.history_digest
        ):
            raise ValueError("user_kv history changed without a new history_version")
        return True

    def _compatible(self, entry: History, prompt_length: int, allow_bucket: bool) -> bool:
        if entry.prompt_length == prompt_length:
            return True
        if not allow_bucket or entry.ref.history_length != SUFFIX_CHECKPOINT:
            return False
        source = self.suffix_routes.get(entry.prompt_length)
        target = self.suffix_routes.get(prompt_length)
        if source is None or target is None:
            return False
        family = self.prefix_classes.get(target, target)
        if self.prefix_classes.get(source, source) == family:
            return True
        return self.all_suffixes and family in entry.corrections

    @staticmethod
    def _additional_bytes(old: History | None, entry: History) -> int:
        # A replacement can share the immutable base and previously learned deltas.
        if old is not None and old.gdn is entry.gdn:
            return entry.nbytes - old.nbytes
        return entry.nbytes

    def _missing_family(self, entry: History, prompt_length: int) -> int | None:
        if not self.lazy_corrections or entry.ref.history_length != SUFFIX_CHECKPOINT:
            return None
        target = self.suffix_routes.get(prompt_length)
        if target is None or entry.prompt_length not in self.suffix_routes:
            return None
        if self._compatible(entry, prompt_length, allow_bucket=True):
            return None
        return self.prefix_classes.get(target, target)

    def wants_correction(self, ref: UserKVRef, salt: str | None, prompt_length: int) -> bool:
        key = (salt, ref.uid)
        return (
            self.lazy_corrections
            and ref.operation == "reuse"
            and self._same_history(key, ref)
            and self._missing_family(self.entries[key], prompt_length) is not None
        )

    def _with_correction(
        self, base: History, family: int, gdn: LayerPairs, gqa: LayerPairs
    ) -> History | None:
        from .history_delta import HistoryDelta

        # Learning a correction must never evict another published user.
        if self.max_bytes - self.resident_bytes >= base.minimum_correction_bytes():
            delta = HistoryDelta.encode(base, gdn, gqa)
            if self.resident_bytes + delta.nbytes <= self.max_bytes:
                return replace(base, corrections={**base.corrections, family: delta})
        self.budget_skips += 1
        return None

    def stage_correction(
        self,
        ref: UserKVRef,
        salt: str | None,
        prompt_length: int,
        gdn: LayerPairs,
        gqa: LayerPairs,
        *,
        staging: GraphHistory | None = None,
    ) -> None:
        """Use the current full Prefill on a miss. No auxiliary graph is replayed."""
        if self.pending is not None:
            raise RuntimeError("Unexpected concurrent hybrid correction")
        key = (salt, ref.uid)
        if ref.operation != "reuse" or not self._same_history(key, ref):
            return
        base = self.entries[key]
        family = self._missing_family(base, prompt_length)
        if family is None:
            return
        updated = self._with_correction(base, family, gdn, gqa)
        if updated is not None:
            if staging is not None and staging.length == base.length:
                # Seed the single existing suffix slot while the exact outputs are live.
                # A cancelled fill leaves an unreachable generation, never a cache hit.
                staging.load(gdn, gqa, updated.corrections[family].generation)
            self.pending = (key, updated)
            self._derived_from = base
            self.peak_bytes = max(
                self.peak_bytes, self.resident_bytes + self._additional_bytes(base, updated)
            )

    def stage_joint(
        self,
        ref: UserKVRef,
        salt: str | None,
        ids: torch.Tensor,
        positions: torch.Tensor,
        *,
        owner: Owner,
    ) -> History:
        """Stage one primary history plus lossless corrections from one graph."""
        from .history_delta import HistoryDelta

        key = (salt, ref.uid)
        length = ids.numel()
        assert self.fork is not None
        if self._same_history(key, ref):
            old = self.entries[key]
            if old.corrections and self._compatible(old, length, True):
                return self.stage(ref, salt, length, old.gdn, old.gqa, owner=owner)
        target = self.suffix_routes[length]
        family = self.prefix_classes.get(target, target)
        outputs = self.fork.replay(ids, positions)
        gdn, gqa = outputs.pop(family)
        base = self.stage(ref, salt, length, gdn, gqa, owner=owner)
        # The main family and the second tail split later than the first
        # tail. A user may populate from any of the three families.
        paired = {self.fork.main_family, self.fork.families[1]}
        corrections = {}
        for other, pair in outputs.items():
            rows = self.fork.pair_shared if {family, other} == paired else self.fork.shared
            corrections[other] = HistoryDelta.encode(base, *pair, shared_rows=rows)
        entry = replace(base, corrections=corrections)
        if entry.nbytes > self.max_bytes:
            self.budget_skips += 1
            return base
        self.pending = (key, entry)
        self.peak_bytes = max(self.peak_bytes, self.resident_bytes + entry.nbytes)
        return entry

    def extend_pending(self, graphs, ids: torch.Tensor, positions: torch.Tensor) -> None:
        """Attach corrections only to an unpublished, complete 1K checkpoint."""
        if not self.all_suffixes or self.lazy_corrections or self.use_joint or self.pending is None:
            return
        from .history_delta import HistoryDelta

        key, base = self.pending
        source = self.suffix_routes.get(base.prompt_length)
        if base.ref.history_length != SUFFIX_CHECKPOINT or source is None or base.corrections:
            return
        families = {self.prefix_classes.get(n, n) for n in self.suffix_routes.values()}
        families.discard(self.prefix_classes.get(source, source))
        if len(families) != 2 or any(n not in graphs or not graphs[n].history[4] for n in families):
            return
        corrections = {}
        for family in sorted(families):
            graph = graphs[family]
            graph.user_input.update_history(ids, positions, base.length)
            graph.graph.replay()
            self.extra_prefills += 1
            # Export the state at the boundary, never the padded final state.
            _, gqa, _, _, gdn = graph.history
            corrections[family] = HistoryDelta.encode(base, gdn, gqa)
        entry = replace(base, corrections=corrections)
        if entry.nbytes > self.max_bytes:
            self.budget_skips += 1
            return
        self.pending = (key, entry)
        self.peak_bytes = max(self.peak_bytes, self.resident_bytes + entry.nbytes)

    def lookup(
        self, ref: UserKVRef, salt: str | None, prompt_length: int, *, allow_bucket: bool = False
    ) -> History | None:
        key = (salt, ref.uid)
        if self._same_history(key, ref) and ref.operation == "reuse":
            entry = self.entries[key]
            if self._compatible(entry, prompt_length, allow_bucket):
                if entry.corrections and (target := self.suffix_routes.get(prompt_length)):
                    self.corrected_hits += int(
                        self.prefix_classes.get(target, target) in entry.corrections
                    )
                self.entries.move_to_end(key)
                self.hits += 1
                self.saved_tokens += entry.length
                return entry
        if ref.operation == "reuse":
            self.misses += 1
        return None

    def stage(
        self,
        ref: UserKVRef,
        salt: str | None,
        prompt_length: int,
        gdn: LayerPairs,
        gqa: LayerPairs,
        *,
        projections: dict[tuple[int, int], "Reduction"] | None = None,
        owner: Owner | None = None,
    ) -> History:
        if self.pending is not None or ref.operation != "populate":
            raise RuntimeError("Unexpected hybrid user KV write")
        key = (salt, ref.uid)
        same = self._same_history(key, ref)
        if (
            not checkpoint_length(ref)
            or prompt_length <= ref.history_length
            or not gdn
            or not gqa
            or any(t.shape[0] != checkpoint_length(ref) for pair in gqa.values() for t in pair)
        ):
            raise ValueError("Hybrid history does not cover the requested boundary")
        size = History(ref, prompt_length, gdn, gqa).nbytes
        if size > self.max_bytes:
            raise HybridCapacityError("Hybrid user history exceeds the Worker cache budget")

        # Do not pin wider projection buffers or retain graph / request-owned storage.
        def freeze(pairs: LayerPairs) -> LayerPairs:
            return {
                name: (a.detach().clone(), b.detach().clone()) for name, (a, b) in pairs.items()
            }

        old = self.entries.get(key)
        entry = None
        if same and old is not None and self.all_suffixes and old.nbytes <= self.max_bytes:
            if (family := self._missing_family(old, prompt_length)) is not None:
                entry = self._with_correction(old, family, gdn, gqa)
            elif (old.corrections or self.lazy_corrections) and self._compatible(
                old, prompt_length, allow_bucket=True
            ):
                entry = old
        if entry is None:
            # An explicit populate must cover its requested shape even when
            # there is no space to retain another correction alongside the base.
            if self.fork is not None and next(iter(gdn.values()))[0].device.type == "npu":
                # Own one compact backing store for each component. The views in
                # gdn account for every byte exactly once, including layer zero.
                # Never let a later graph replay overwrite the cached snapshot.
                names = sorted(gdn)
                conv, state = (torch.stack([gdn[k][j].detach() for k in names]) for j in (0, 1))
                owned = dict(
                    zip(names, zip(conv.unbind(), state.unbind(), strict=True), strict=True)
                )
                entry = History(
                    ref,
                    prompt_length,
                    owned,
                    freeze(gqa),
                    projections,
                    packed_recurrent=state[1:].view(-1),
                )
            else:
                entry = History(ref, prompt_length, freeze(gdn), freeze(gqa), projections)
        else:
            size = self._additional_bytes(old, entry)
        self.pending = (key, entry)
        self._owner = owner
        self._ready = False
        self.peak_bytes = max(self.peak_bytes, self.resident_bytes + size)
        return entry

    def finish(self, *, success: bool) -> None:
        # Device completion alone cannot commit a cancelled scheduler session.
        if success and self._owner is not None:
            self._ready = True
            return
        self._complete(success)

    def resolve(self, owner: Owner, *, publish: bool) -> bool:
        if self.pending is None or owner != self._owner or (publish and not self._ready):
            return False
        self._complete(publish)
        return True

    def _complete(self, success: bool) -> None:
        pending, self.pending = self.pending, None
        self._owner = None
        self._ready = False
        base, self._derived_from = self._derived_from, None
        if pending is None or not success:
            return
        key, entry = pending
        if base is not None:
            # Reuse has no publish RPC. Only enrich the exact committed generation
            # after successful worker completion, without publishing new history.
            if self.entries.get(key) is base:
                self.resident_bytes += self._additional_bytes(base, entry)
                self.entries[key] = entry
                self.entries.move_to_end(key)
                self.learned_corrections += 1
            return
        self.publishes += 1
        # Preserve the old generation until the complete request succeeds.
        old = self.entries.pop(key, None)
        if old is not None:
            self.replacements += 1
            self.resident_bytes -= old.nbytes
        self.entries[key] = entry
        self.resident_bytes += entry.nbytes
        while len(self.entries) > self.max_users or self.resident_bytes > self.max_bytes:
            _, victim = self.entries.popitem(last=False)
            self.evictions += 1
            self.resident_bytes -= victim.nbytes
