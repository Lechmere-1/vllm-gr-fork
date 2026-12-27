# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Capture-only projection planning for repeated user-history writes."""

from __future__ import annotations

import torch
from torch.utils._python_dispatch import TorchDispatchMode


def _padded(x, rows, offset):
    if rows == x.shape[0]:
        return x
    padded = x.new_zeros((rows, x.shape[1]))
    padded.narrow(0, offset, x.shape[0]).copy_(x)
    return padded


class RepeatProjections(TorchDispatchMode):
    """Match the cold BF16 reduction order without padding every projection.

    A capture probes the first weight per matmul layout. Reusing its row
    placement avoids probing every layer with the same tiling inputs. Different
    weights can still round differently. Before admitting a shape,
    qualify_repeat_graph checks the final output and every layer's KV against
    full Prefill. A mismatch can cost a reuse opportunity even if another
    placement would have worked for that layer.

    This thread-local mode is scoped to warming and capturing one extra graph.
    No dispatch mode, probe or host synchronization runs on serving replays.
    """

    def __init__(self, full: int, query: int):
        super().__init__()
        self.full = full
        self.query = query
        self.plans: dict[tuple, tuple[int, int]] = {}

    def _plan(self, op, x, weight):
        q = self.query
        # Different M dimensions can change the reduction order over K.
        # Probe the actual weight layout without consuming the request RNG.
        generator = torch.Generator(device="cpu").manual_seed(1927)
        sample = torch.randn((q, x.shape[1]), generator=generator, device="cpu").to(x)
        ref = op(_padded(sample, self.full, self.full - q), weight)[-q:]
        if torch.equal(op(sample, weight), ref):
            return q, 0
        # Split M, never the reduction dimension. Some kernels also vary the
        # accumulation order across rows within one tile.
        if 128 < q <= 512:
            if torch.equal(self._project(op, sample, weight, 128, 0), ref):
                return 128, 0
        # Probe smaller M first. The nonzero offsets right-align 160, 192
        # and 256 rows in 448, 480 and 832 rows respectively. These were the
        # smallest matching padded layouts in a BF16 6144 -> 2048 sweep with
        # a 1024-token prefix. Recheck each candidate on the current device.
        for rows, offset in ((256, 0), (448, 288), (480, 288), (512, 0), (832, 576), (1024, 0)):
            if q + offset <= rows < self.full and torch.equal(
                self._project(op, sample, weight, rows, offset), ref
            ):
                return rows, offset
        return self.full, self.full - q

    @staticmethod
    def _project(op, x, weight, rows, offset):
        if rows < x.shape[0]:
            return torch.cat([op(part, weight) for part in x.split(rows)], dim=0)
        if rows == x.shape[0]:
            return op(x, weight)
        return op(_padded(x, rows, offset), weight).narrow(0, offset, x.shape[0])

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        if func not in (torch.ops.aten.matmul.default, torch.ops.aten.mm.default) or kwargs:
            return func(*args, **(kwargs or {}))
        x, weight = args
        if x.ndim != 2 or weight.ndim != 2 or x.shape[0] != self.query or x.dtype != torch.bfloat16:
            return func(x, weight)
        key = (func, x.shape[1], weight.shape[1], x.stride(), weight.stride())
        if key not in self.plans:
            self.plans[key] = self._plan(func, x, weight)
        rows, offset = self.plans[key]
        return self._project(func, x, weight, rows, offset)


def qualify_repeat_graph(manager, full, query, entry, anchor: int | None) -> int | None:
    """Return the compatible source group, or None if the suffix replay failed.

    The anchor is a shorter, qualified cold shape with the same whole-page
    prefix. It names a group of lengths and never owns live per-user KV.
    """
    cold = manager.prefill["TND", full, 0]
    cache = manager.runner.kv_cache
    block_size = cache.block_size
    prefix = full - query
    first = cache.num_blocks
    pages = (full + block_size - 1) // block_size
    start = first * block_size
    slots = torch.arange(start, start + full, device=manager.device, dtype=torch.int32)
    table = torch.arange(first, first + pages, device=manager.device, dtype=torch.int32)
    positions = torch.arange(full, device=manager.device, dtype=torch.long)

    def forward(graph, ids, count):
        length = ids.numel()
        capacity = graph.capacity
        padding = capacity - count
        needed = (length + block_size - 1) // block_size
        graph.ids[:count].copy_(ids[-count:])
        graph.positions[:count].copy_(positions[length - count : length])
        graph.slots[:count].copy_(slots[length - count : length])
        if padding:
            # Use a private page after the probe so padded writes cannot
            # overwrite any history. Padding never extends to another KV page.
            graph.ids[count:].zero_()
            graph.positions[count:].zero_()
            graph.slots[count:].copy_(graph.scratch_slots[:padding] + pages * block_size)
        graph.block_table.zero_()
        graph.block_table[0, :needed].copy_(table[:needed])
        graph.update(manager.update_stream, [capacity], [length + padding], graph.block_table[:1])
        graph.graph.replay()

    def scratch_kv():
        return [
            layer[:, first : first + pages].flatten(1, 2)[:, :full]
            for layer in cache.caches.values()
        ]

    vocab = manager.runner.vllm_config.model_config.get_vocab_size()
    for stride, offset in ((137, 41), (251, 19)):
        # Change only the suffix. Compare all layers with an independent full
        # pass so we detect missing writes and unintended changes to history.
        tokens = (positions * stride + offset) % vocab
        forward(cold, tokens, full)
        changed = tokens.clone()
        changed[-query:] = (changed[-query:] + 379) % vocab
        forward(entry, changed, query)
        candidate = entry.output[:query].clone()
        new_kv = [x.clone() for x in scratch_kv()]
        forward(cold, changed, full)
        reference = cold.output[-query:]
        if not torch.equal(reference, candidate) or not torch.isfinite(candidate).all().item():
            return None
        if not all(torch.equal(a, b) for a, b in zip(new_kv, scratch_kv(), strict=True)):
            return None
        if anchor is not None:
            # A different total length can change BF16 reduction order even
            # for token-identical history. Test all borrowed rows in all layers.
            forward(manager.prefill["TND", anchor, 0], tokens[:anchor], anchor)
            if not all(
                torch.equal(a[:, :prefix], b[:, :prefix])
                for a, b in zip(new_kv, scratch_kv(), strict=True)
            ):
                anchor = None
        del new_kv
    return full if anchor is None else anchor
