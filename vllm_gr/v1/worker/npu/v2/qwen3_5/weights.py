# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Validate rank-local Qwen3.5 weights without sharding native TP projections twice."""

from dataclasses import dataclass
from functools import cached_property

import torch

from ..parallel.layout import ParallelLayout
from .layout import Layout


@dataclass(frozen=True)
class GDNWeights:
    qkvz: torch.Tensor
    ba: torch.Tensor
    conv: torch.Tensor

    @cached_property
    def packed(self) -> torch.Tensor:
        """Replicated-expert Decode uses one matrix multiplication for QKVZ and BA."""
        return torch.cat((self.qkvz, self.ba), dim=0)


def gdn_weights(layer, layout: Layout, tp: ParallelLayout | None = None) -> GDNWeights:
    conv = layout.conv_dim
    value = layout.value_dim
    if (
        layer.gqa_interleaved_layout
        or layer.conv1d.bias is not None
        or layer.in_proj_qkvz.weight.shape != (conv + value, layout.hidden)
        or layer.out_proj.weight.shape != (layout.hidden, value)
        or layer.conv1d.weight.numel() != conv * 4
        or layer.A_log.shape != (layout.v_heads,)
        or layer.dt_bias.shape != (layout.v_heads,)
    ):
        raise ValueError("Unexpected Qwen3.5 GDN TP projection layout")

    # Some vLLM layers replicate BA. Slice B and A separately to preserve head order.
    ba = layer.in_proj_ba.weight
    if tp is not None and getattr(layer, "disable_tp_for_ba_proj", False):
        heads = layout.v_heads * tp.size
        if ba.shape == (2 * heads, layout.hidden):
            ba = torch.cat([tp.shard(part, heads) for part in ba.chunk(2, 0)], dim=0)
    if ba.shape != (2 * layout.v_heads, layout.hidden):
        raise ValueError("Unexpected Qwen3.5 GDN BA projection layout")
    return GDNWeights(
        layer.in_proj_qkvz.weight, ba, layer.conv1d.weight.view(conv, 4).T.contiguous()
    )


def gqa_weight(layer, layout: Layout):
    weight = layer.qkv_proj.weight
    if weight.shape != (layout.gated_qkv, layout.hidden) or layer.o_proj.weight.shape != (
        layout.hidden,
        layout.q_heads * 256,
    ):
        raise ValueError("Unexpected Qwen3.5 GQA TP projection layout")
    return weight
