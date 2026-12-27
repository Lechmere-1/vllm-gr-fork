# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Lossless packed corrections for native Ascend 128-token history pages.

Every 2048-word tile is either unchanged (zero payload), or contains four
4-bit codes per word followed by the exact exception words, aligned to 32 B.
Code 15 escapes the signed range [-7, 7]. No per-element indices are stored.
Offsets and payload sizes are in 16-bit words. Only tile sizes reach the host.
"""

from __future__ import annotations

import numpy as np
import torch
import triton
import triton.language as tl
from triton.language.extra.cann.extension import sort

from ..repeat_delta import Packed, _can_index_correction, _packed_bytes

_T = 2048


# Inclusive prefix sum over the 2048 escape flags in a tile.
@triton.jit
def _scan(m, T: tl.constexpr):
    ids = tl.arange(0, T)
    s = m
    for d in tl.static_range(0, 11):
        s += tl.where(ids >= (1 << d), tl.gather(s, tl.maximum(ids - (1 << d), 0), 0), 0)
    return s


@triton.jit(do_not_specialize_on_alignment=["First"])
def _code(
    P,
    B,
    Offsets,
    Payload,
    First,
    Span,
    Jump,
    BlocksPerPage: tl.constexpr,
    Layers: tl.constexpr,
    T: tl.constexpr,
    M: tl.constexpr,
):
    # M=0 measures, M=1 encodes, M=2 restores into private pages.
    prog = tl.program_id(0)
    if M == 1:
        # Only changed tiles have a program. The block table follows the
        # compact list of tile indices in the same transfer.
        pid = tl.load(B + prog)
        B = B + tl.num_programs(0)
    else:
        pid = prog
    part = pid // BlocksPerPage
    page = part // (Layers * 2)
    lay = part // 2 % Layers
    kv = part % 2
    ptr = tl.load(P + lay).to(tl.pointer_type(tl.int16))
    srcpage = tl.load(B + page)
    i = tl.arange(0, T)
    index = kv * Jump + (pid % BlocksPerPage) * T + i
    src = tl.load(ptr + srcpage * Span + index).to(tl.int32)
    dstptr = ptr + (First + page) * Span + index
    if M == 0:
        y = tl.load(dstptr).to(tl.int32)
        delta = tl.abs(y - src)
        ex = tl.sum((delta > 7).to(tl.int32), 0)
        changed = tl.max(delta, 0)
        tl.store(Offsets + pid, tl.where(changed == 0, 0, (ex + 15) // 16 * 16 + T // 4))
    else:
        start = tl.load(Offsets + pid)
        length = tl.load(Offsets + pid + 1) - start
        if length > 0:
            count = length - T // 4
            j = tl.arange(0, T // 4)
            if M == 1:
                y = tl.load(dstptr).to(tl.int32)
                d = y - src
                flags = tl.abs(d) > 7
                v = tl.where(flags, 15, d + 7)
                # Constant powers of 16 avoid variable shifts on Ascend.
                scale = tl.where(
                    i < T // 2, tl.where(i < T // 4, 1, 16), tl.where(i < 3 * T // 4, 256, 4096)
                )
                w = tl.sum((v * scale).reshape((4, T // 4)), 0)
                tl.store(Payload + start + j, w.to(tl.int16))
                if count > 0:
                    # Keep the original word in the low bits of a positive,
                    # normal float. The high 16 bits (0x4000..0x47ff) sort
                    # escapes by position. The larger sentinel pads with zeros.
                    tagged = (i + 0x4000) * 65536 + (y & 65535)
                    keys = tl.where(flags, tagged, 0x50000000)
                    dense = sort(keys.to(tl.float32, bitcast=True)).to(tl.int32, bitcast=True)
                    tl.store(
                        Payload + start + (T // 4) + i,
                        dense.to(tl.int16),
                        mask=i < count,
                    )
            else:
                w = tl.load(Payload + start + j).to(tl.int32)
                q = tl.broadcast_to(w[None, :], (4, T // 4)).reshape((T,))
                # A 16-bit unsigned word times 16**(-k) is exact in FP32.
                scale = tl.where(
                    i < T // 2,
                    tl.where(i < T // 4, 1.0, 0.0625),
                    tl.where(i < 3 * T // 4, 0.00390625, 0.000244140625),
                )
                codes = (((q & 65535).to(tl.float32) * scale).to(tl.int32)) & 15
                value = src + codes - 7
                if count > 0:
                    flags = codes == 15
                    pos = _scan(flags.to(tl.int32), T)
                    exc = tl.load(Payload + start + (T // 4) + i, mask=i < count, other=0).to(
                        tl.int32
                    )
                    value = tl.where(flags, tl.gather(exc, tl.maximum(pos - 1, 0), 0), value)
                tl.store(dstptr, value.to(tl.int16))
        else:
            if M == 2:
                tl.store(dstptr, src.to(tl.int16))


class _Layout:
    """Keep references to every storage used by this launch."""

    def __init__(self, cache, blocks, first, *, scratch=False):
        self.layers = tuple(cache.caches.values())
        layer = self.layers[0]
        # PagedKVCache has already validated a homogeneous LBNHC layout.
        self.span = layer.stride(1)
        self.stride = layer.stride(0)
        self.first = first
        self.blocks = blocks
        self.tiles_per_page = 2 * len(self.layers) * (self.span // _T)
        self.tiles = self.tiles_per_page * len(blocks)
        if (
            not self.span
            or self.span % _T
            or not _can_index_correction(cache, blocks, first, scratch=scratch)
            or any(
                not t.is_contiguous()
                or t.dtype not in (torch.bfloat16, torch.float16)
                or t.device != layer.device
                or t.shape != layer.shape
                for t in self.layers
            )
        ):
            raise ValueError("Invalid Ascend correction page layout or index range")
        self.ptrs = torch.tensor(
            [t.data_ptr() for t in self.layers], dtype=torch.int64, device=layer.device
        )
        self.ids = torch.tensor(blocks, dtype=torch.int32, device=layer.device)

    def run(self, mode, offsets, payload, *, active_table=None, shared=0):
        ids = self.ids
        count = self.tiles
        if mode == 1:
            # The table ends with one block ID per non-shared page.
            ids = active_table
            count = ids.numel() - (len(self.blocks) - shared)
        _code[(count,)](
            self.ptrs,
            ids,
            offsets,
            payload,
            self.first + shared,
            self.span,
            self.stride,
            self.span // _T,
            len(self.layers),
            _T,
            mode,
        )


def precompile(device, layer_count, span):
    """Compile only. The real page addresses remain owned by the main thread."""
    with torch.npu.device(device):
        for mode in (0, 1, 2):
            kernel = _code.warmup(
                torch.int64,
                torch.int32,
                torch.int32,
                torch.int16,
                2,
                span,
                2 * span,
                span // _T,
                layer_count,
                _T,
                mode,
                grid=(1,),
            )
            # Ascend builds its host launcher lazily on the first access to
            # run. Resolve it here without submitting work to a device stream.
            if not callable(kernel.run):
                raise RuntimeError("Unable to prepare the history correction launcher")


def warmup(cache, first):
    # Both pages are worker-private. Use empty offsets to compile both passes
    # without reading any request data or binding pointers to a captured graph.
    blocks = (cache.num_blocks,)
    # Even a single scratch page needs int32 offsets into the whole layer.
    # Oversized pools will also bypass packing on the first real Prefill.
    if not _can_index_correction(cache, blocks, first, scratch=True):
        return
    layout = _Layout(cache, blocks, first, scratch=True)
    offsets = torch.zeros(layout.tiles + 1, dtype=torch.int32, device=cache.device)
    dummy = torch.empty(16, dtype=torch.int16, device=cache.device)
    layout.run(0, offsets, dummy)
    offsets.zero_()
    table = torch.tensor([0, *blocks], dtype=torch.int32, device=cache.device)
    layout.run(1, offsets, dummy, active_table=table)
    layout.run(2, offsets, dummy)


def encode(cache, key, first, budget: int) -> Packed | None:
    layout = _Layout(cache, key.blocks, first)
    sizes = torch.empty(layout.tiles, dtype=torch.int32, device=cache.device)
    layout.run(0, sizes, torch.empty(16, dtype=torch.int16, device=cache.device))
    # One small transfer and one allocation decision for the entire history.
    return _encode_tiles(layout, sizes.cpu().numpy(), budget)


def _encode_tiles(layout, lengths, budget, *, deferred=False):
    device = layout.ids.device
    pages = lengths.reshape(-1, layout.tiles_per_page)
    changed = pages.any(axis=1)
    shared = int(np.argmax(changed)) if changed.any() else len(pages) - 1
    lengths = lengths[shared * layout.tiles_per_page :]
    staging = torch.empty(len(lengths) + 1, dtype=torch.int32, device="cpu", pin_memory=True)
    starts = staging.numpy()
    starts[0] = 0
    np.cumsum(lengths, dtype=np.int32, out=starts[1:])
    words = max(16, int(starts[-1]))
    if _packed_bytes(starts.nbytes, words * 2) > budget:
        return None
    active = np.flatnonzero(lengths)
    # A Trie reload can consume headroom after Prefill. Only the optional
    # deferred allocations may bypass the fill. Keep copies and kernels outside.
    try:
        offsets = torch.empty(starts.size, dtype=torch.int32, device=device)
        payload = torch.empty(words, dtype=torch.int16, device=device)
        if active.size:
            indices = torch.empty(
                active.size + len(pages) - shared, dtype=torch.int32, device=device
            )
    except RuntimeError as exc:
        # Some torch-npu releases report allocator OOM as a plain RuntimeError.
        if not deferred or not (
            isinstance(exc, torch.OutOfMemoryError)
            or str(exc).startswith("NPU out of memory. Tried to allocate ")
        ):
            raise
        return None
    offsets.copy_(staging, non_blocking=True)
    if active.size:
        table = torch.empty(indices.numel(), dtype=torch.int32, device="cpu", pin_memory=True)
        table.numpy()[: active.size] = active
        table.numpy()[active.size :] = layout.blocks[shared:]
        indices.copy_(table, non_blocking=True)
        layout.run(1, offsets, payload, active_table=indices, shared=shared)
    return Packed(offsets, payload, shared)


class PendingFill:
    """Beam-owned two-pass fill. Retained until the terminal or retirement fence."""

    def __init__(self, store, cache, key, first, budget):
        self.store = store
        self.key = key
        self.layout = _Layout(cache, key.blocks, first)
        self.budget = budget
        self.counts = torch.empty(self.layout.tiles, dtype=torch.int32, device=cache.device)
        self.host = torch.empty(self.layout.tiles, dtype=torch.int32, device="cpu", pin_memory=True)
        self.ready = torch.npu.Event()
        self.entry: Packed | None = None
        self.submitted = False
        self.published = False

    def start(self):
        self.layout.run(
            0, self.counts, torch.empty(16, dtype=torch.int16, device=self.counts.device)
        )
        self.host.copy_(self.counts, non_blocking=True)
        self.ready.record(torch.npu.current_stream(self.counts.device))

    def finish(self):
        if self.submitted:
            return
        self.ready.synchronize()
        self.entry = _encode_tiles(self.layout, self.host.numpy(), self.budget, deferred=True)
        self.submitted = True

    def publish(self):
        if not self.submitted:
            raise RuntimeError("History correction has not been submitted")
        if not self.published:
            self.store.publish(self.key, self.entry)
            self.published = True
