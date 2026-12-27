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

    Ascend and the host reference are little-endian. FP32 low words are XORs,
    including when signs differ. No floating point subtraction is involved.
    """

    high: torch.Tensor
    overflow: torch.Tensor
    repair: torch.Tensor
    low: torch.Tensor | None

    @property
    def nbytes(self) -> int:
        return (
            self.high.nbytes
            + self.overflow.nbytes
            + self.repair.nbytes
            + (0 if self.low is None else self.low.nbytes)
        )

    @staticmethod
    def _parts(x: torch.Tensor):
        if x.dtype == torch.float32:
            words = x.view(torch.int16).view(-1, 2)
            return words[:, 1].contiguous(), words[:, 0].contiguous()
        if x.dtype != torch.bfloat16:
            raise ValueError("Expected FP32 or BF16 checkpoint components")
        return x.view(torch.int16), None

    @classmethod
    def encode(cls, base: torch.Tensor, target: torch.Tensor) -> "Difference":
        if base.dtype != target.dtype or base.shape != target.shape or base.ndim != 1:
            raise ValueError("Incompatible history buffers")
        a, low = cls._parts(base)
        b, tail = cls._parts(target)
        # Work modulo 2**16, including transitions across the sign bit. Each
        # zero nibble consumes one signed byte. -128 consumes a signed word.
        diff = ((b.int() - a.int() + 32768) & 65535) - 32768
        wide = diff.abs() > 7
        extra = diff.masked_select(wide)
        rare = extra.abs() > 127
        repair = extra.masked_select(rare).short()
        overflow = extra.masked_fill(rare, -128).to(torch.int8)
        codes = (diff + 8).masked_fill_(wide, 0)
        if codes.numel() % 2:
            codes = torch.cat((codes, codes.new_full((1,), 8)))
        top, bottom = codes.chunk(2)
        packed = (top * 16 + bottom - 128).to(torch.int8)
        bits = None if low is None else low.bitwise_xor(tail)
        return cls(packed, overflow, repair, bits)

    def apply(self, base: torch.Tensor, out: torch.Tensor) -> None:
        a, low = self._parts(base)
        codes = self.high.int() + 128
        diff = torch.cat((torch.div(codes, 16, rounding_mode="trunc"), codes & 15)) - 8
        if self.overflow.numel():
            extra = self.overflow.int()
            if self.repair.numel():
                extra.masked_scatter_(extra == -128, self.repair.int())
            diff.masked_scatter_(diff == -8, extra)
        high = ((a.int() + diff[: a.numel()] + 32768) & 65535) - 32768
        if low is not None:
            torch.stack(
                (low.bitwise_xor(self.low), high.short()),
                dim=1,
                out=out.view(torch.int16).view(-1, 2),
            )
        else:
            out.view(torch.int16).copy_(high.short())


def _parts(gdn: "LayerPairs", gqa: "LayerPairs", length: int, skip: int):
    # The two graph families need not enumerate the layers in the same order.
    recurrent = [gdn[name][1] for name in sorted(gdn)[skip:]]
    short = [gdn[name][0] for name in sorted(gdn)]
    short.extend(x[:length] for name in sorted(gqa) for x in gqa[name])
    return recurrent, short


def _flat(tensors: list[torch.Tensor]) -> torch.Tensor:
    return torch.cat([t.reshape(-1) for t in tensors])


@dataclass(frozen=True, slots=True)
class HistoryDelta:
    recurrent: Difference
    short: Difference
    shared_first: bool
    generation: object = field(default_factory=object, init=False, compare=False, repr=False)

    @property
    def nbytes(self) -> int:
        return self.recurrent.nbytes + self.short.nbytes

    @classmethod
    def encode(cls, source: "History", gdn: "LayerPairs", gqa: "LayerPairs") -> "HistoryDelta":
        if source.gdn.keys() != gdn.keys() or source.gqa.keys() != gqa.keys():
            raise ValueError("Missing history outputs for projection family")
        checks = []
        corrections = []
        first = min(gdn)
        share = len(gdn) > 1 and torch.equal(
            source.gdn[first][1].view(torch.int32), gdn[first][1].view(torch.int32)
        )
        for left, right in zip(
            _parts(source.gdn, source.gqa, source.length, int(share)),
            _parts(gdn, gqa, source.length, int(share)),
        ):
            base, target = _flat(left), _flat(right)
            delta = Difference.encode(base, target)
            out = torch.empty_like(target)
            delta.apply(base, out)
            checks.append((target.view(torch.int16).int() == out.view(torch.int16).int()).all())
            corrections.append(delta)
        if not torch.stack(checks).all().item():
            raise RuntimeError("Lossless history correction did not round-trip")
        recurrent, short = corrections
        return cls(recurrent, short, shared_first=share)

    def restore(self, source: "History", slot: "GraphHistory") -> None:
        if self.shared_first:
            first = min(source.gdn)
            slot.gdn[first][1].copy_(source.gdn[first][1])
        for delta, inputs, outputs in zip(
            (self.recurrent, self.short),
            _parts(source.gdn, source.gqa, source.length, int(self.shared_first)),
            _parts(slot.gdn, slot.gqa, slot.length, int(self.shared_first)),
        ):
            base = _flat(inputs)
            out = torch.empty_like(base)
            delta.apply(base, out)
            offset = 0
            for target in outputs:
                target.copy_(out.narrow(0, offset, target.numel()).view_as(target))
                offset += target.numel()
