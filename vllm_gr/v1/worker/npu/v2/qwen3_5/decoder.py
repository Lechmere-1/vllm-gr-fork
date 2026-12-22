# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Beam-only views of the loaded decoder. No writes to the native module tree."""

import torch
from torch import nn
from vllm.model_executor.models.qwen3_5 import Qwen3_5DecoderLayer
from vllm.model_executor.models.qwen3_next import Qwen3NextModel

from . import gdn, gqa, projections
from .beam_state import BeamAttention
from .layout import DENSE_08


class _DenseMLP(nn.Module):
    """Keep the original dense MLP and weights without modifying the native model."""

    def __init__(self, mlp, state):
        from weakref import proxy

        super().__init__()
        self.mlp = mlp
        self.state = proxy(state)

    def forward(self, x):
        return projections.project_rows(self.state, x, self.mlp)


class BeamDecoderLayer(Qwen3_5DecoderLayer):
    """Reuse the Ascend decoder forward, including its SP and residual logic."""

    def __init__(self, layer, state):
        # These modules already own loaded parameters. Never construct a second
        # copy or register a second cache layer with vLLM.
        nn.Module.__init__(self)
        self.layer_type = layer.layer_type
        self.input_layernorm = layer.input_layernorm
        self.post_attention_layernorm = layer.post_attention_layernorm
        self.mlp = (
            _DenseMLP(layer.mlp, state)
            if state.layout == DENSE_08 and state.user_kv_enabled
            else layer.mlp
        )
        self.use_attn_reduce_scatter_for_moe = layer.use_attn_reduce_scatter_for_moe
        self.layer_scale = layer.layer_scale
        if self.layer_scale:
            self.attn_layer_scale = layer.attn_layer_scale
            self.ffn_layer_scale = layer.ffn_layer_scale
        if self.layer_type == "linear_attention":
            self.linear_attn = BeamAttention(layer.linear_attn, state, gdn.forward)
        elif self.layer_type == "full_attention":
            self.self_attn = BeamAttention(layer.self_attn, state, gqa.forward)
        else:
            raise ValueError(f"Unexpected Qwen3.5 attention type: {self.layer_type}")


class BeamDecoder(Qwen3NextModel):
    """A text-only, single-pipeline-stage view for native decoder execution."""

    def __init__(self, model, state):
        nn.Module.__init__(self)
        backbone = model.language_model.model
        self.start_layer, self.end_layer = backbone.start_layer, backbone.end_layer
        if self.start_layer != 0 or self.end_layer != state.expected_layers[0]:
            raise ValueError("Beam requires a complete Qwen3.5 text decoder")
        if state.tp is not None and not state.tp.policy.replicated_experts:
            state._validate_layers(backbone.layers)
        self.embed_tokens = backbone.embed_tokens
        self.norm = backbone.norm
        self.aux_hidden_state_layers = ()
        self.layers = nn.ModuleList(BeamDecoderLayer(layer, state) for layer in backbone.layers)

    def run(self, ids: torch.Tensor, positions: torch.Tensor):
        # ACL capture belongs to AscendGraphManager. Skip the torch.compile
        # entry point on Qwen3NextModel and use its eager forward directly.
        return self.forward(input_ids=ids, positions=positions)
