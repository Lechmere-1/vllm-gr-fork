# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Lossless corrections for the three verified historical projection orders."""

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from .user_cache import GraphHistory, History, LayerPairs


@dataclass(frozen=True, slots=True)
class Difference:
    """Pack common high-word residuals into four bits without rounding.

    Ascend and the host reference are little-endian. Preserve FP32 low
    words verbatim and compare integer bits even for NaNs and signed zeros.
    """

    high: torch.Tensor
    overflow: torch.Tensor
    repair: torch.Tensor
    low: torch.Tensor | None
    changed: torch.Tensor | None = None
    fused: bool = field(default=False, repr=False, compare=False)

    @property
    def nbytes(self) -> int:
        return (
            self.high.nbytes
            + self.overflow.nbytes
            + self.repair.nbytes
            + (0 if self.low is None else self.low.nbytes)
            + (0 if self.changed is None else self.changed.nbytes)
        )

    @staticmethod
    def _parts(x: torch.Tensor):
        if x.dtype == torch.float32:
            words = x.view(torch.int16).view(-1, 2)
            return words[:, 1].contiguous(), words[:, 0]
        if x.dtype != torch.bfloat16:
            raise ValueError("Expected FP32 or BF16 checkpoint components")
        return x.view(torch.int16), None

    @staticmethod
    def _bit_weights(device: torch.device) -> torch.Tensor:
        shifts = torch.arange(8, device=device, dtype=torch.int32)
        return (torch.ones_like(shifts) << shifts)[:, None]

    @classmethod
    def encode(
        cls,
        base: torch.Tensor,
        target: torch.Tensor,
        *,
        sparse_prefix: int = 0,
        joint: bool = False,
    ) -> "Difference":
        if base.dtype != target.dtype or base.shape != target.shape or base.ndim != 1:
            raise ValueError("Incompatible history buffers")
        if joint and base.device.type == "npu":
            from ..ops.qwen35_history import try_pack

            packed_words = try_pack(base, target, sparse_prefix)
            if packed_words is not None:
                return cls(*packed_words, fused=True)
        a, low = cls._parts(base)
        b, tail = cls._parts(target)
        # Work modulo 2**16, including transitions across the sign bit. Each
        # zero nibble consumes one signed byte. -128 consumes a signed word.
        # Only mutate private int32 scratch, never either checkpoint.
        diff = b.int().sub_(a.int())
        diff.add_(32768).bitwise_and_(65535).sub_(32768)
        wide = diff.abs() > 7
        extra = diff.masked_select(wide)
        rare = extra.abs() > 127
        repair = extra.masked_select(rare).short()
        overflow = extra.masked_fill(rare, -128).to(torch.int8)
        codes = diff.add_(8).masked_fill_(wide, 0)
        if codes.numel() % 2:
            codes = torch.cat((codes, codes.new_full((1,), 8)))
        top, bottom = codes.chunk(2)
        packed = top.mul_(16).add_(bottom).sub_(128).to(torch.int8)
        del diff, codes, top, bottom, extra, wide, rare
        # The first non-shared GDN layer often has many unchanged low
        # words. Store one bit per word here and a dense tail for later layers.
        # Never retain a view into a request or the next replay's export slot.
        mask = bits = None
        if tail is not None:
            n = sparse_prefix
            if 0 < n <= tail.numel() and n % 8 == 0:
                tail = tail.contiguous()
                prefix = tail[:n].int()
                different = low[:n].contiguous().int() != prefix
                patch = prefix.masked_select(different).short()
                if patch.nbytes + n // 8 < 2 * n:
                    weights = cls._bit_weights(tail.device)
                    mask = (
                        (different.int().view(8, -1) * weights)
                        .sum(0, dtype=torch.int32)
                        .to(torch.uint8)
                    )
                    bits = torch.cat((patch, tail[n:]))
            if bits is None:
                bits = tail.clone(memory_format=torch.contiguous_format)
        return cls(packed, overflow, repair, bits, mask)

    def apply(self, base: torch.Tensor, out: torch.Tensor) -> None:
        if self.fused:
            from ..ops.qwen35_history import restore

            restore(self, base, out)
            return
        a, low = self._parts(base)
        codes = self.high.int().add_(128)
        diff = torch.cat((torch.div(codes, 16, rounding_mode="trunc"), codes & 15)).sub_(8)
        del codes
        if self.overflow.numel():
            extra = self.overflow.int()
            if self.repair.numel():
                extra.masked_scatter_(extra == -128, self.repair.int())
            diff.masked_scatter_(diff == -8, extra)
            del extra
        high = diff[: a.numel()].add_(a.int())
        high.add_(32768).bitwise_and_(65535).sub_(32768)
        if low is not None:
            assert self.low is not None
            bits = self.low
            if self.changed is not None:
                n = self.changed.numel() * 8
                end = bits.numel() - (a.numel() - n)
                weights = self._bit_weights(a.device)
                mask = (self.changed.int()[None, :] & weights).bool().flatten()
                prefix = low[:n].contiguous().int()
                if end:
                    prefix.masked_scatter_(mask, bits[:end].int())
                bits = torch.cat((prefix.short(), bits[end:]))
            torch.stack(
                (bits, high.short()),
                dim=1,
                out=out.view(torch.int16).view(-1, 2),
            )
        else:
            out.view(torch.int16).copy_(high.short())


def _shared_parts(gdn: "LayerPairs", gqa: "LayerPairs", rows: int) -> list[torch.Tensor]:
    # Layer zero is common through the convolution and recurrent update.
    # Subsequent GQA layers can diverge only after the last shared row.
    return [gdn[min(gdn)][0], *(x[:rows] for name in sorted(gqa) for x in gqa[name])]


def _parts(gdn: "LayerPairs", gqa: "LayerPairs", length: int, skip: int, rows: int):
    # The two graph families need not enumerate the layers in the same order.
    recurrent = [gdn[name][1] for name in sorted(gdn)[skip:]]
    short = [gdn[name][0] for name in sorted(gdn)[int(rows > 0) :]]
    short.extend(x[rows:length] for name in sorted(gqa) for x in gqa[name])
    return recurrent, short


def _flat(tensors: list[torch.Tensor]) -> torch.Tensor:
    return torch.cat([t.reshape(-1) for t in tensors])


@dataclass(frozen=True, slots=True)
class HistoryDelta:
    recurrent: Difference
    short: Difference
    shared_first: bool
    shared_rows: int = 0
    generation: object = field(default_factory=object, init=False, compare=False, repr=False)

    @property
    def nbytes(self) -> int:
        return self.recurrent.nbytes + self.short.nbytes

    @classmethod
    def encode(
        cls, source: "History", gdn: "LayerPairs", gqa: "LayerPairs", *, shared_rows: int = 0
    ) -> "HistoryDelta":
        if source.gdn.keys() != gdn.keys() or source.gqa.keys() != gqa.keys():
            raise ValueError("Missing history outputs for projection family")
        checks = []
        corrections: list[Difference] = []
        first = min(gdn)
        if shared_rows:
            if not 0 < shared_rows < source.length or len(gdn) < 2:
                raise ValueError("Invalid joint history boundary")
            # Check omitted data with the other round-trip checks so that
            # sharing does not introduce another device synchronization.
            share = True
            checks.append(
                (source.gdn[first][1].view(torch.int32) == gdn[first][1].view(torch.int32)).all()
            )
            common = _flat(_shared_parts(source.gdn, source.gqa, shared_rows))
            branch = _flat(_shared_parts(gdn, gqa, shared_rows))
            word = torch.int32 if common.nbytes % 4 == 0 else torch.int16
            checks.append((common.view(word) == branch.view(word)).all())
            del common, branch
        else:
            share = len(gdn) > 1 and torch.equal(
                source.gdn[first][1].view(torch.int32), gdn[first][1].view(torch.int32)
            )
        for left, right in zip(
            _parts(source.gdn, source.gqa, source.length, int(share), shared_rows),
            _parts(gdn, gqa, source.length, int(share), shared_rows),
        ):
            if share and not corrections and source.packed_recurrent is not None:
                base = source.packed_recurrent
            else:
                base = _flat(left)
            target = _flat(right)
            delta = Difference.encode(
                base,
                target,
                sparse_prefix=left[0].numel() if share and not corrections else 0,
                joint=bool(shared_rows),
            )
            out = torch.empty_like(target)
            delta.apply(base, out)
            # Compare both words at once for aligned buffers, including NaN payloads.
            word = torch.int32 if target.nbytes % 4 == 0 else torch.int16
            checks.append((target.view(word) == out.view(word)).all())
            corrections.append(delta)
            del base, target, out
        if not torch.stack(checks).all().item():
            raise RuntimeError("Lossless history correction did not round-trip")
        recurrent, short = corrections
        return cls(recurrent, short, shared_first=share, shared_rows=shared_rows)

    def restore(self, source: "History", slot: "GraphHistory") -> None:
        if self.shared_first:
            first = min(source.gdn)
            slot.gdn[first][1].copy_(source.gdn[first][1])
        if self.shared_rows:
            shared = _shared_parts(source.gdn, source.gqa, self.shared_rows)
            destinations = _shared_parts(slot.gdn, slot.gqa, self.shared_rows)
            if self.short.fused and hasattr(torch, "_foreach_copy_"):
                torch._foreach_copy_(destinations, shared)
            else:
                for src, dst in zip(shared, destinations, strict=True):
                    dst.copy_(src)
        for delta, inputs, outputs in zip(
            (self.recurrent, self.short),
            _parts(source.gdn, source.gqa, source.length, int(self.shared_first), self.shared_rows),
            _parts(slot.gdn, slot.gqa, slot.length, int(self.shared_first), self.shared_rows),
        ):
            if (
                self.shared_first
                and delta is self.recurrent
                and source.packed_recurrent is not None
            ):
                base = source.packed_recurrent
            else:
                base = _flat(inputs)
            out = torch.empty_like(base)
            delta.apply(base, out)
            # Group the copies without rebinding any captured graph inputs.
            if delta.fused and hasattr(torch, "_foreach_copy_"):
                pieces = out.split([t.numel() for t in outputs])
                torch._foreach_copy_(
                    outputs, [part.view_as(dst) for part, dst in zip(pieces, outputs, strict=True)]
                )
                del pieces
            else:
                offset = 0
                for target in outputs:
                    target.copy_(out.narrow(0, offset, target.numel()).view_as(target))
                    offset += target.numel()
            del base, out
