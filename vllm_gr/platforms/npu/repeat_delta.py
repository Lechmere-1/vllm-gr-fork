# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Bounded, lossless BF16 corrections for incompatible repeated-write graphs.

The original history remains pinned and immutable. A single active Beam session
uses the worker's private page range through Prefill and all of its Decode steps.
On Ascend only packed codes, their offsets and exception words survive.
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, replace
from typing import Protocol

import torch

from vllm_gr.v1.worker.model_runner_contracts import UserKVGraphReplayRejected

_LAYERS_PER_CHUNK = 4


def _allocation_bytes(size: int) -> int:
    # Include the 32-byte A2 pad even on devices that omit it. With the
    # default non-expandable TorchNPU allocator, large blocks keep up to
    # 1 MiB of unsplit space, including when reusing a larger cached block.
    rounded = ((size + 32 + 511) // 512) * 512
    small_pool_limit = 1 << 20
    return rounded if rounded <= small_pool_limit else rounded + small_pool_limit


def _packed_bytes(offsets: int, payload: int) -> int:
    return _allocation_bytes(offsets) + _allocation_bytes(payload)


def _pending_bytes(tile_bytes: int, pages: int, layers: int) -> int:
    # PendingFill holds the int32 counts, page IDs and layer pointers from
    # before Prefill through Beam selection. Its host copy uses pinned CPU RAM.
    return (
        _allocation_bytes(tile_bytes) + _allocation_bytes(pages * 4) + _allocation_bytes(layers * 8)
    )


def _can_index_correction(cache, blocks, first, *, scratch=False) -> bool:
    """Reject invalid pages even when the codec cannot index this history."""
    layer = next(iter(cache.caches.values()))
    if (
        not blocks
        or not cache.num_blocks <= first <= layer.shape[1] - len(blocks)
        or any(not 0 <= i < (first if scratch else cache.num_blocks) for i in blocks)
    ):
        raise ValueError("Invalid Ascend correction page layout")
    # Each word may need an exception plus its four-bit code. The Ascend
    # kernel indexes layer storage and the packed payload in signed int32.
    words = 2 * len(cache.caches) * len(blocks) * layer.stride(1)
    return layer.numel() < 2**31 and words + words // 4 < 2**31


@dataclass(frozen=True)
class _Words:
    difference: torch.Tensor
    indices: torch.Tensor
    replacements: torch.Tensor

    @property
    def nbytes(self):
        return self.difference.nbytes + self.indices.nbytes + self.replacements.nbytes

    @classmethod
    def encode(cls, original, target):
        # BF16 bit patterns, not arithmetic differences in the model dtype.
        # Use int32 arithmetic so that sign changes cannot overflow.
        src = original.view(torch.int16).flatten()
        dst = target.view(torch.int16).flatten()
        diff = dst.int() - src.int()
        small = diff.to(torch.int8)
        exceptions = (diff != small.int()).nonzero().view(-1)
        return cls(small, exceptions.int(), dst[exceptions])

    def apply(self, original):
        source = original.view(torch.int16).flatten()
        restored = (source.int() + self.difference.int()).short()
        if self.indices.numel():
            restored.index_put_((self.indices.long(),), self.replacements)
        return restored.view(original.dtype).view_as(original)


@dataclass(frozen=True)
class _Key:
    serial: int
    source_length: int
    group: int
    blocks: tuple[int, ...]


@dataclass(frozen=True)
class _Delta:
    shared: int
    parts: tuple[_Words, ...]
    nbytes: int

    @property
    def storage_bytes(self) -> int:
        return self.nbytes

    def restore(self, cache, key, first):
        chunks = _chunks(cache, key, first, self.shared)
        for part, (original, work) in zip(self.parts, chunks, strict=True):
            for dst, restored in zip(work, part.apply(original).unbind(), strict=True):
                dst.copy_(restored)


@dataclass(frozen=True)
class Packed:
    offsets: torch.Tensor
    payload: torch.Tensor
    shared: int

    @property
    def nbytes(self) -> int:
        return _packed_bytes(self.offsets.nbytes, self.payload.nbytes)

    @property
    def storage_bytes(self) -> int:
        return self.offsets.nbytes + self.payload.nbytes

    def restore(self, cache, key, first):
        from .ops.repeat_delta_kernel import _Layout

        layout = _Layout(cache, key.blocks[self.shared :], first + self.shared)
        if layout.tiles + 1 != self.offsets.numel():
            raise ValueError("History correction shape changed")
        layout.run(2, self.offsets, self.payload)


class _Correction(Protocol):
    @property
    def shared(self) -> int: ...

    @property
    def nbytes(self) -> int: ...

    @property
    def storage_bytes(self) -> int: ...

    def restore(self, cache, key, first) -> None: ...


def _chunks(cache, key, first, shared=0):
    # Bound transient packing and restoration memory independently of depth.
    tensors = list(cache.caches.values())
    n = len(key.blocks)
    ids = torch.tensor(key.blocks[shared:], device=cache.device, dtype=torch.long)
    for i in range(0, len(tensors), _LAYERS_PER_CHUNK):
        chunk = tensors[i : i + _LAYERS_PER_CHUNK]
        original = torch.stack([layer.index_select(1, ids) for layer in chunk])
        yield original, [layer[:, first + shared : first + n] for layer in chunk]


def _shared_pages(cache, key, first):
    # On a cold fill only, compare raw words across *all* K/V heads and layers.
    # The initial matching pages can be mapped directly on subsequent calls.
    # Probe a bounded prefix (at most 256 tokens), not the entire history.
    # The remainder is always encoded, so the LRU charges at least one page.
    pages = min(2, len(key.blocks) - 1)
    if not pages:
        return 0
    probe = replace(key, blocks=key.blocks[:pages])
    for src, dst in _chunks(cache, probe, first):
        if not torch.equal(src.view(torch.int32), torch.stack(dst).view(torch.int32)):
            return 0
    return pages


class RepeatDeltas:
    def __init__(self, budget: int, page_offset: int, pages: int):
        self.budget = budget
        self.page_offset = page_offset
        self.pages = pages
        self.epoch: int | None = None
        self.compiled = False
        self.entries: OrderedDict[_Key, _Correction] = OrderedDict()
        self.nbytes = self.hits = self.fills = self.bypasses = self.evictions = 0

    def reserved_bytes(self, layer_page_bytes: int, layers: int) -> int:
        if not self.pages:
            return 0
        # Keep the LRU intact until the new entry fits. The NPU codec works
        # in place with one int32 size and at most one index per 2048 words.
        history = self.pages * layer_page_bytes * layers
        # Counts and active indices are separate allocations. Only the
        # latter includes a copy of the page IDs after the active tiles.
        tile_bytes = history // 1024
        staging = (
            _pending_bytes(tile_bytes, self.pages, layers)
            + _allocation_bytes(tile_bytes + self.pages * 4)
            + _allocation_bytes(layers * 8)
            + 4096
        )
        return self.budget + min(self.budget, history) + staging

    def activation_reserve_bytes(self, cache) -> int:
        # The LRU charge includes allocator tails a split block may not use.
        # Only live tensor bytes are guaranteed to be occupied before eviction.
        resident = sum(entry.storage_bytes for entry in self.entries.values())
        layer = next(iter(cache.caches.values()))
        layers = len(cache.caches)
        history = layer[:, : self.pages].nbytes * layers
        return self.budget - resident + _pending_bytes(history // 1024, self.pages, layers)

    def precompile(self, device, layers, span):
        from .ops.repeat_delta_kernel import precompile

        precompile(device, layers, span)

    def warm_with_model(self, cache, warm_model, forward):
        if not self.pages or self.compiled or cache.device.type != "npu":
            return warm_model(forward)
        from concurrent.futures import ThreadPoolExecutor

        # Compile from types and dimensions only. Join before entering capture;
        # even on failure no background work can outlive this warmup.
        span = next(iter(cache.caches.values())).stride(1)
        with ThreadPoolExecutor(max_workers=1) as pool:
            future = pool.submit(self.precompile, cache.device, len(cache.caches), span)
            warm_model(forward)
            future.result()
        self.compiled = True

    def warmup(self, cache):
        if self.pages and cache.device.type == "npu":
            from .ops.repeat_delta_kernel import warmup

            warmup(cache, cache.num_blocks + self.page_offset)

    def stage(self, cache, key):
        from .ops.repeat_delta_kernel import PendingFill

        layer = next(iter(cache.caches.values()))
        history_bytes = layer[:, : len(key.blocks)].nbytes * len(cache.caches)
        return PendingFill(
            self,
            cache,
            key,
            cache.num_blocks + self.page_offset,
            min(self.budget, history_bytes - 1),
        )

    def clear(self):
        self.entries.clear()
        self.nbytes = 0

    def status(self):
        return dict(
            bytes=self.nbytes,
            entries=len(self.entries),
            hits=self.hits,
            fills=self.fills,
            bypasses=self.bypasses,
            evictions=self.evictions,
            private_pages=self.pages,
            direct_pages=sum(delta.shared for delta in self.entries.values()),
        )

    def prepare(self, cache, batch, request, source, group, cached):
        # Registered sources are unique for the lifetime of this scheduler.
        count = cached // cache.block_size
        first = cache.num_blocks + self.page_offset
        if not 0 < count <= self.pages or not self.budget:
            raise UserKVGraphReplayRejected("No dedicated history correction pages")
        serial, length, epoch = source
        if self.epoch != epoch:
            # The scheduler reset its directory. Reclaim before the next fill.
            self.clear()
            self.epoch = epoch
        key = _Key(serial, length, group, batch.block_tables[0][:count])
        if len(key.blocks) != count:
            raise ValueError("Incomplete Ascend correction page layout")
        private = tuple(range(first, first + count))
        packed = self.entries.get(key)
        if packed is not None:
            private = key.blocks[: packed.shared] + private[packed.shared :]
            packed.restore(cache, key, first)
            self.entries.move_to_end(key)
            self.hits += 1
            table = (private + batch.block_tables[0][count:],)
            return replace(batch, block_tables=table), private, None

        # One exact full forward writes the temporary prefix and the live suffix.
        # Do not run a second forward or publish these pages to the directory.
        full = batch.seq_lens[0]
        prompt = request.prefill_token_ids
        if len(prompt) != full or request.req_id != batch.req_ids[0]:
            raise UserKVGraphReplayRejected("Missing original tokens for repeat calibration")
        start = first * cache.block_size
        batch = replace(
            batch,
            token_ids=tuple(prompt),
            positions=tuple(range(full)),
            query_start_loc=(0, full),
            block_tables=(private + batch.block_tables[0][count:],),
            slot_mapping=tuple(range(start, start + cached)) + tuple(batch.slot_mapping),
            logits_indices=(full - 1,),
        )
        if not _can_index_correction(cache, key.blocks, first):
            # Keep the full Prefill and its private pages for Decode, but
            # do not stage or remember a correction with overflowing offsets.
            self.bypasses += 1
            return batch, private, None
        return batch, private, key

    def remember(self, cache, key):
        first = cache.num_blocks + self.page_offset
        layer = next(iter(cache.caches.values()))
        history_bytes = layer[:, : len(key.blocks)].nbytes * len(cache.caches)
        budget = min(self.budget, history_bytes - 1)
        if cache.device.type == "npu":
            from .ops.repeat_delta_kernel import encode

            entry = encode(cache, key, first, budget)
        else:
            entry = self._encode_reference(cache, key, first, budget)
        self.publish(key, entry)

    def publish(self, key, entry):
        if entry is None or entry.nbytes > self.budget:
            self.bypasses += 1
            return
        previous = self.entries.get(key)
        if previous is entry:
            return
        if previous is not None:
            del self.entries[key]
            self.nbytes -= previous.nbytes
        while self.nbytes + entry.nbytes > self.budget:
            _, victim = self.entries.popitem(last=False)
            self.nbytes -= victim.nbytes
            self.evictions += 1
        self.entries[key] = entry
        self.nbytes += entry.nbytes
        self.fills += 1

    @staticmethod
    def _encode_reference(cache, key, first, budget):
        size = 0
        parts = []
        shared = _shared_pages(cache, key, first)
        for original, work in _chunks(cache, key, first, shared):
            if original.numel() > min(budget - size, 2**31 - 1):
                return None
            part = _Words.encode(original, torch.stack(work))
            size += part.nbytes
            if size > budget:
                return None
            parts.append(part)
        return _Delta(shared, tuple(parts), size)
