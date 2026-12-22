# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Choose local, vLLM-parallel or fused projections before the shared attention math."""

import torch
from torch.nn.functional import linear, pad

from .weights import gdn_weights, gqa_weight


def project_rows(st, hidden, project, *args):
    """Retain the cold BF16 GEMM shape and row offsets on an eager history hit.

    Only zero placeholders reach the token-local projections. They never enter
    the recurrent state, attention context, or next layer's logical input.
    """
    if st.initial is None:
        return project(hidden, *args)
    offset = st.initial.length
    padded = pad(hidden, (0, 0, offset, 0))
    return project(padded, *args)[offset:]


def gqa(layer, st, hidden):
    tp = st.tp
    if tp is None:
        return project_rows(st, hidden, linear, gqa_weight(layer, st.layout))
    if st.prefill and tp.policy.local_input_rows:
        weight = gqa_weight(layer, st.layout)
        return tp.gather_matmul(hidden, weight, keep_input=False)[0]
    return layer.qkv_proj(tp.gather_input(hidden))[0]


def gdn(layer, st, hidden):
    tp = st.tp
    weights = st.gdn_weights.get(layer.prefix)
    if weights is None:
        weights = gdn_weights(layer, st.layout, tp.layout if tp is not None else None)
        st.gdn_weights[layer.prefix] = weights

    if tp is None:
        return (
            project_rows(st, hidden, linear, weights.qkvz),
            project_rows(st, hidden, linear, weights.ba),
            weights.conv,
        )
    if st.prefill and tp.policy.local_input_rows:
        qkvz, rows = tp.gather_matmul(hidden, weights.qkvz, keep_input=True)
        return qkvz, linear(rows, weights.ba), weights.conv

    rows = tp.gather_input(hidden)
    if not st.prefill and tp.policy.replicated_experts:
        packed = linear(rows, weights.packed)
        qkvz, ba = packed.split([weights.qkvz.shape[0], weights.ba.shape[0]], -1)
    else:
        qkvz, _ = layer.in_proj_qkvz(rows)
        ba, _ = layer.in_proj_ba(rows)
        if getattr(layer, "disable_tp_for_ba_proj", False):
            ba = torch.cat(layer._split_ba_for_tp(ba), dim=-1)
    return qkvz, ba, weights.conv


def output(projection, st, hidden, output):
    if st.tp is None:
        result = project_rows(st, hidden, linear, projection.weight)
    else:
        result = st.tp.project_output(projection, hidden)
    return result if output is None else output.copy_(result)
