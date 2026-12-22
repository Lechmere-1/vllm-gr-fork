# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""One committed Qwen3.5 checkpoint per user and cache namespace."""

import os
from collections import OrderedDict
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING

import torch

from vllm_gr.platforms.ascend.beam.qwen3_5 import GDN_CHUNK_SIZE
from vllm_gr.user_kv import UserKVRef

if TYPE_CHECKING:
    from .history_delta import HistoryDelta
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
    return recurrent * 4 + short * 3 + (linear - 1) * DENSE_08.value_dim * 128 * 5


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

    @property
    def length(self) -> int:
        return checkpoint_length(self.ref)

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
        # Clear the marker first. A failed partial copy must never look reusable.
        self.generation = None
        if correction is not None:
            correction.restore(source, self)
            self.generation = generation
            return
        for target, inputs in ((self.gdn, source.gdn), (self.gqa, source.gqa)):
            if target.keys() != inputs.keys():
                raise ValueError("Hybrid checkpoint layers changed")
            for name, (a, b) in inputs.items():
                left, right = target[name]
                left.copy_(a)
                right.copy_(b)
        self.generation = source.generation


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
            if pending is not self.entries.get(key):
                pending_bytes = pending.nbytes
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

    def extend_pending(self, graphs, ids: torch.Tensor, positions: torch.Tensor) -> None:
        """Attach corrections only to an unpublished, complete 1K checkpoint."""
        from .history_delta import HistoryDelta

        if not self.all_suffixes or self.pending is None:
            return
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
        if (
            same
            and old is not None
            and old.corrections
            and self.all_suffixes
            and self._compatible(old, prompt_length, allow_bucket=True)
            and old.nbytes <= self.max_bytes
        ):
            # Keep the original physical shape and its correction map when
            # only the suffix changes. Still wait for scheduler acknowledgement.
            entry = old
            size = 0
        else:
            entry = History(ref, prompt_length, freeze(gdn), freeze(gqa), projections)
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
        if pending is None or not success:
            return
        key, entry = pending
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
