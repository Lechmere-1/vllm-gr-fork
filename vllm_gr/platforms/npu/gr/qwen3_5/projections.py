# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Apply the dense decoder projections to the active prompt or suffix."""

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
    return project_rows(st, hidden, linear, gqa_weight(layer, st.layout))


def gdn(layer, st, hidden):
    weights = st.gdn_weights.get(layer.prefix)
    if weights is None:
        weights = gdn_weights(layer, st.layout)
        st.gdn_weights[layer.prefix] = weights
    return (
        project_rows(st, hidden, linear, weights.qkvz),
        project_rows(st, hidden, linear, weights.gates),
        weights.conv,
    )


def output(projection, st, hidden, output):
    result = project_rows(st, hidden, linear, projection.weight)
    return result if output is None else output.copy_(result)
