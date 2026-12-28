# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Bit-exact high-word coding for aligned Qwen3.5 joint-history outputs.

The on-device format is identical to Difference's reference implementation.
Every zero nibble consumes a signed byte. Each -128 byte consumes a signed
16-bit residual. Offsets and masks derived during decoding are transient.
"""

from functools import lru_cache
from typing import TYPE_CHECKING

import torch
from vllm.triton_utils import tl, triton

from vllm_gr.platforms.npu.soc import get_vector_core_count

if TYPE_CHECKING:
    from ..qwen3_5.history_delta import Difference

Packed = tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None]


@triton.jit(do_not_specialize=["half", "cores"])
def _pack_high(
    Base,
    Target,
    Diff,
    High,
    Wide,
    Tail,
    half,
    cores,
    BLOCK: tl.constexpr,
    FP32: tl.constexpr,
):
    for tile in tl.range(tl.program_id(0), (half - 1) // BLOCK + 1, cores):
        i = tile * BLOCK + tl.arange(0, BLOCK)
        j = i + half
        valid = i < half
        a = tl.load(Base + i, valid, other=0).to(tl.int32)
        b = tl.load(Base + j, valid, other=0).to(tl.int32)
        x = tl.load(Target + i, valid, other=0).to(tl.int32)
        y = tl.load(Target + j, valid, other=0).to(tl.int32)
        if FP32:
            lo0 = x & 65535
            lo1 = y & 65535
            tl.store(Tail + i, (((lo0 + 32768) & 65535) - 32768).to(tl.int16), valid)
            tl.store(Tail + j, (((lo1 + 32768) & 65535) - 32768).to(tl.int16), valid)
            a = a >> 16
            b = b >> 16
            x = x >> 16
            y = y >> 16
        left = ((x - a + 32768) & 65535) - 32768
        right = ((y - b + 32768) & 65535) - 32768
        tl.store(Diff + i, left.to(tl.int16), valid)
        tl.store(Diff + j, right.to(tl.int16), valid)
        tl.store(Wide + i, tl.abs(left) > 7, valid)
        tl.store(Wide + j, tl.abs(right) > 7, valid)
        top = tl.where(tl.abs(left) > 7, 0, left + 8)
        bottom = tl.where(tl.abs(right) > 7, 0, right + 8)
        tl.store(High + i, (top * 16 + bottom - 128).to(tl.int8), valid)


@triton.jit(do_not_specialize=["half", "cores"])
def _exception_counts(High, Count, half, cores, BLOCK: tl.constexpr):
    for tile in tl.range(tl.program_id(0), half // BLOCK, cores):
        i = tile * BLOCK + tl.arange(0, BLOCK)
        packed = tl.load(High + i).to(tl.int32) + 128
        left = tl.sum((packed < 16).to(tl.int32), 0)
        right = tl.sum(((packed & 15) == 0).to(tl.int32), 0)
        tl.store(Count + tile, left)
        tl.store(Count + tile + half // BLOCK, right)


@triton.jit
def _scan128(col):
    # Inclusive scan of 128 group totals in seven doubling steps.
    i = tl.arange(0, 128)
    s = col
    for d in tl.static_range(0, 7):
        s += tl.where(i >= (1 << d), tl.gather(s, tl.maximum(i - (1 << d), 0), 0), 0)
    return s


@triton.jit
def _rank(flags, BLOCK: tl.constexpr):
    # Scan 128 small groups in parallel, then add all earlier group totals.
    # The resulting one-based ranks map escape nibbles to the compact stream.
    v = tl.trans(flags.to(tl.int32).reshape((128, BLOCK // 128)))
    within = tl.cumsum(v, axis=0)
    col = tl.sum(v, axis=0)
    prev = _scan128(col) - col
    return tl.trans(within + prev[None, :]).reshape((BLOCK,))


@triton.jit(do_not_specialize=["size", "cores", "length"])
def _decode_high(
    Base,
    High,
    Extra,
    Offsets,
    Low,
    Out,
    length,
    size,
    cores,
    BLOCK: tl.constexpr,
    FP32: tl.constexpr,
):
    for tile in tl.range(tl.program_id(0), size // BLOCK, cores):
        k = tl.arange(0, BLOCK)
        i = tile * BLOCK + k
        j = (tile % (size // BLOCK // 2)) * BLOCK + k
        packed = tl.load(High + j).to(tl.int32) + 128
        nibble = tl.where(tile < size // BLOCK // 2, packed >> 4, packed & 15)
        offset = tl.load(Offsets + tile)
        dense = tl.load(Extra + offset + k, mask=offset + k < length, other=0).to(tl.int32)
        rank = _rank(nibble == 0, BLOCK)
        wide = tl.gather(dense, tl.maximum(rank - 1, 0), 0)
        d = tl.where(nibble == 0, wide, nibble - 8)
        b = tl.load(Base + i).to(tl.int32)
        if FP32:
            b = b >> 16
        hi = ((b + d + 32768) & 65535) - 32768
        if FP32:
            lo = tl.load(Low + i).to(tl.int32)
            # hi is a signed 16-bit value, so this is exact even at INT32_MIN.
            tl.store(Out + i, hi * 65536 + (lo & 65535))
        else:
            tl.store(Out + i, hi.to(tl.int16))


@triton.jit(do_not_specialize=["width", "cores"])
def _sparse_words(
    Base,
    Target,
    Selected,
    Flags,
    Mask,
    width,
    cores,
    BLOCK: tl.constexpr,
    BUILD: tl.constexpr,
):
    # One byte holds the changes at the same position across eight slices.
    for tile in tl.range(tl.program_id(0), width // BLOCK, cores):
        i = tile * BLOCK + tl.arange(0, BLOCK)
        if BUILD:
            value = tl.full((BLOCK,), 0, tl.int32)
        else:
            value = tl.load(Mask + i).to(tl.int32)
        for bit in tl.static_range(0, 8):
            j = i + bit * width
            a = tl.load(Base + j)
            if BUILD:
                b = tl.load(Target + j)
                changed = (a & 65535) != (b & 65535)
                value = value + changed.to(tl.int32) * (1 << bit)
            else:
                changed = (value & (1 << bit)) != 0
                lo = (((a & 65535) + 32768) & 65535) - 32768
                tl.store(Selected + j, lo.to(tl.int16))
            tl.store(Flags + j, changed)
        if BUILD:
            tl.store(Mask + i, value.to(tl.uint8))


def _vector_tiles(x: torch.Tensor, size: int, block: int = 2048) -> tuple[int, int, int]:
    cores = min(get_vector_core_count(x.get_device()), triton.cdiv(size, block))
    return size, cores, block


def _supported(x: torch.Tensor, y: torch.Tensor) -> bool:
    # Every half-stream must cover complete 1024- or 2048-element tiles.
    # Leave one tile of headroom for masked int32 pointer offsets.
    return (
        x.ndim == 1
        and x.shape == y.shape
        and x.dtype == y.dtype
        and x.dtype in (torch.bfloat16, torch.float32)
        and x.device.type == "npu"
        and x.device == y.device
        and x.is_contiguous()
        and y.is_contiguous()
        and 4096 <= x.numel() <= 2**31 - 2048
        and x.numel() % 2048 == 0
    )


def try_pack(base: torch.Tensor, target: torch.Tensor, sparse_prefix: int) -> Packed | None:
    """Return owned correction buffers, or request the tensor fallback."""
    if not _supported(base, target):
        return None
    fp32 = base.dtype == torch.float32
    n = sparse_prefix if fp32 else 0
    if n < 0 or n > base.numel() or n % 2048 or not warmup(base.device):
        return None
    return _pack(base, target, n)


def _pack(base: torch.Tensor, target: torch.Tensor, n: int) -> Packed:
    fp32 = base.dtype == torch.float32
    word = torch.int32 if fp32 else torch.int16
    low = base.new_empty(base.numel(), dtype=torch.int16) if fp32 else None
    packed = base.new_empty(base.numel() // 2, dtype=torch.int8)
    diff = torch.empty_like(base, dtype=torch.int16)
    wide = torch.empty_like(base, dtype=torch.bool)
    tiles = _vector_tiles(base, packed.numel())
    _pack_high[(tiles[1],)](
        base.view(word),
        target.view(word),
        diff,
        packed,
        wide,
        low if low is not None else diff,
        *tiles,
        fp32,
    )

    extra = diff.masked_select(wide).int()
    del diff, wide
    rare = extra.abs() > 127
    repair = extra.masked_select(rare).short()
    overflow = extra.masked_fill(rare, -128).to(torch.int8)
    del extra, rare

    if low is not None and n:
        flags = low.new_empty(n, dtype=torch.bool)
        changed = low.new_empty(n // 8, dtype=torch.uint8)
        tiles = _vector_tiles(low, n // 8, 256)
        _sparse_words[(tiles[1],)](
            base.view(torch.int32), target.view(torch.int32), low, flags, changed, *tiles, True
        )
        patch = low[:n].masked_select(flags)
        if patch.nbytes + changed.nbytes < 2 * n:
            return packed, overflow, repair, torch.cat((patch, low[n:])), changed
    return packed, overflow, repair, low, None


def _low_words(delta: "Difference", base: torch.Tensor) -> torch.Tensor:
    low = delta.low
    if low is None:
        raise ValueError("Missing FP32 low words")
    if delta.changed is None:
        if low.numel() != base.numel():
            raise ValueError("Incorrect FP32 low word count")
        return low
    n = delta.changed.numel() * 8
    end = low.numel() - (base.numel() - n)
    if not 0 < n <= base.numel() or n % 2048 or not 0 <= end <= n:
        raise ValueError("Invalid sparse FP32 prefix")
    prefix = low.new_empty(n)
    flags = low.new_empty(n, dtype=torch.bool)
    tiles = _vector_tiles(base, n // 8, 256)
    _sparse_words[(tiles[1],)](base, base, prefix, flags, delta.changed, *tiles, False)
    if end:
        prefix.masked_scatter_(flags, low[:end])
    return torch.cat((prefix, low[end:]))


def restore(delta: "Difference", base: torch.Tensor, out: torch.Tensor) -> None:
    """Expand the compact streams into an existing, same-sized output."""
    if (
        not _supported(base, out)
        or base.numel() != 2 * delta.high.numel()
        or base.device != delta.high.device
    ):
        raise ValueError("Incompatible packed history buffers")
    fp32 = base.dtype == torch.float32
    if fp32 != (delta.low is not None):
        raise ValueError("History dtype changed")
    word = torch.int32 if fp32 else torch.int16
    raw = base.view(word)
    block = 2048 if raw.numel() % 4096 == 0 else 1024
    tiles = _vector_tiles(raw, delta.high.numel(), block)
    counts = raw.new_empty(raw.numel() // block, dtype=torch.int32)
    _exception_counts[(tiles[1],)](delta.high, counts, *tiles)
    offsets = counts.cumsum(0, dtype=torch.int32).sub_(counts)

    extra = delta.overflow.int()
    if delta.repair.numel():
        extra.masked_scatter_(extra == -128, delta.repair.int())

    low = _low_words(delta, raw) if fp32 else raw
    tiles = _vector_tiles(raw, raw.numel(), block)
    _decode_high[(tiles[1],)](
        raw,
        delta.high,
        extra if extra.numel() else offsets,
        offsets,
        low,
        out.view(word),
        extra.numel(),
        *tiles,
        fp32,
    )


@lru_cache(maxsize=None)
def warmup(device: torch.device) -> bool:
    """Compile and verify both joint-history layouts. Cache only a per-device bool."""
    from ..qwen3_5.history_delta import Difference

    # The 0.8B recurrent stream uses 2048-element decode tiles. A convolution
    # tail leaves half that alignment for the BF16 stream. Both have escapes.
    for dtype, count in ((torch.float32, 4096), (torch.bfloat16, 6144)):
        index = torch.arange(count, dtype=torch.int32, device="cpu")
        residual = (index & 511) - 256
        fp32 = dtype == torch.float32
        words = residual * 65536 + (index & 1) if fp32 else residual.short()
        target = words.to(device).view(dtype)
        base = torch.zeros_like(target)
        packed = Difference(*_pack(base, target, 2048 if fp32 else 0), fused=True)
        out = torch.empty_like(base)
        restore(packed, base, out)
        if not torch.equal(out.view(words.dtype).cpu(), words):
            return False
    return True
