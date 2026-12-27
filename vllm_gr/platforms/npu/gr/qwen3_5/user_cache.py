# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Worker-local eager Qwen3.5 checkpoints. One immutable boundary per user."""

from collections import OrderedDict
from dataclasses import dataclass

import torch

from vllm_gr.user_kv import UserKVRef

LayerPairs = dict[str, tuple[torch.Tensor, torch.Tensor]]
UserKey = tuple[str | None, str]

# AscendC's chunk GDN rounds intermediate states at 64-token boundaries.
# A partial chunk must be recomputed together with the new suffix.
GDN_CHUNK_SIZE = 64


def checkpoint_length(ref: UserKVRef) -> int:
    return ref.history_length // GDN_CHUNK_SIZE * GDN_CHUNK_SIZE


@dataclass(frozen=True, slots=True)
class History:
    ref: UserKVRef
    prompt_length: int
    # The recurrent matrix is kept in chunk Prefill layout, before Decode's transpose.
    gdn: LayerPairs
    gqa: LayerPairs

    @property
    def length(self) -> int:
        return checkpoint_length(self.ref)

    @property
    def nbytes(self) -> int:
        return sum(
            t.nbytes for layers in (self.gdn, self.gqa) for pair in layers.values() for t in pair
        )


class HybridUserCache:
    """One serial Beam owner, one pending write, bounded read-only snapshots."""

    def __init__(self, max_users: int = 4, max_bytes: int = 128 << 20):
        if max_users < 1 or max_bytes < 1:
            raise ValueError("Hybrid cache limits must be positive")
        self.max_users = max_users
        self.max_bytes = max_bytes
        self.resident_bytes = 0
        self.entries: OrderedDict[UserKey, History] = OrderedDict()
        self.pending: tuple[UserKey, History] | None = None
        self.hits = self.misses = self.saved_tokens = 0

    def lookup(self, ref: UserKVRef, salt: str | None, prompt_length: int) -> History | None:
        key = (salt, ref.uid)
        entry = self.entries.get(key)
        if entry is not None and entry.ref.history_version == ref.history_version:
            if (
                entry.ref.history_length != ref.history_length
                or entry.ref.history_digest != ref.history_digest
            ):
                raise ValueError("user_kv history changed without a new history_version")
            # Ascend BF16 projections depend on the full Prefill row count,
            # including for the history rows shared by different prompts.
            if ref.operation == "reuse" and entry.prompt_length == prompt_length:
                self.entries.move_to_end(key)
                self.hits += 1
                self.saved_tokens += entry.length
                return entry
        if ref.operation == "reuse":
            self.misses += 1
        return None

    def stage(
        self, ref: UserKVRef, salt: str | None, prompt_length: int, gdn: LayerPairs, gqa: LayerPairs
    ) -> History:
        if self.pending is not None or ref.operation != "populate":
            raise RuntimeError("Unexpected hybrid user KV write")
        if (
            not checkpoint_length(ref)
            or prompt_length <= ref.history_length
            or not gdn
            or not gqa
            or any(t.shape[0] != checkpoint_length(ref) for pair in gqa.values() for t in pair)
        ):
            raise ValueError("Hybrid history does not cover the requested boundary")
        if History(ref, prompt_length, gdn, gqa).nbytes > self.max_bytes:
            raise ValueError("Hybrid user history exceeds the Worker cache budget")

        # Do not pin wider projection buffers or retain graph / request-owned storage.
        def freeze(pairs: LayerPairs) -> LayerPairs:
            return {
                name: (a.detach().clone(), b.detach().clone()) for name, (a, b) in pairs.items()
            }

        entry = History(ref, prompt_length, freeze(gdn), freeze(gqa))
        self.pending = ((salt, ref.uid), entry)
        return entry

    def finish(self, *, success: bool) -> None:
        pending, self.pending = self.pending, None
        if pending is None or not success:
            return
        key, entry = pending
        size = entry.nbytes
        old = self.entries.pop(key, None)
        if old is not None:
            self.resident_bytes -= old.nbytes
        while len(self.entries) >= self.max_users or self.resident_bytes + size > self.max_bytes:
            _, victim = self.entries.popitem(last=False)
            self.resident_bytes -= victim.nbytes
        self.entries[key] = entry
        self.resident_bytes += size
