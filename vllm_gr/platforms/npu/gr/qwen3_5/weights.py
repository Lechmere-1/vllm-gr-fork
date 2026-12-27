# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Validate native Qwen3.5 dense projection weights."""

from dataclasses import dataclass

import torch

from .layout import Layout


@dataclass(frozen=True)
class GDNWeights:
    qkvz: torch.Tensor
    gates: torch.Tensor
    conv: torch.Tensor


def gdn_weights(layer, layout: Layout) -> GDNWeights:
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
        raise ValueError("Unexpected Qwen3.5 GDN projection layout")

    gates = layer.in_proj_ba.weight
    if gates.shape != (2 * layout.v_heads, layout.hidden):
        raise ValueError("Unexpected Qwen3.5 GDN gate projection layout")
    return GDNWeights(
        layer.in_proj_qkvz.weight, gates, layer.conv1d.weight.view(conv, 4).T.contiguous()
    )


def gqa_weight(layer, layout: Layout):
    weight = layer.qkv_proj.weight
    if weight.shape != (layout.gated_qkv, layout.hidden) or layer.o_proj.weight.shape != (
        layout.hidden,
        layout.q_heads * 256,
    ):
        raise ValueError("Unexpected Qwen3.5 GQA projection layout")
    return weight
