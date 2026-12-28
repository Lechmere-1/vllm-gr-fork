# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Apply the dense decoder projections to the active prompt or suffix."""

from torch.nn.functional import linear, pad

from .weights import gdn_weights, gqa_weight


def project_rows(st, hidden, project, *args):
    """Apply a verified suffix plan, preserving the cold layout if unavailable."""
    if st.initial is None:
        return project(hidden, *args)
    overrides = getattr(st.initial, "projections", None)
    if getattr(st.initial, "prompt_length", None) != getattr(st, "prefill_tokens", None):
        # A different source prompt cannot supply the target reduction plan.
        overrides = None
    if overrides is not None and hidden.is_contiguous() and (not args or args[0].is_contiguous()):
        if not overrides:
            return project(hidden, *args)
        if args:
            (weight,) = args
            key = (weight.shape[1], weight.shape[0])
            if key not in overrides:
                return project(hidden, weight)
            return overrides[key](hidden, weight)
        else:
            # The unquantized Dense MLP has two bias-free linear maps.
            up = overrides.get((1024, 7168))
            down = overrides.get((3584, 1024))
            if up is None and down is None:
                return project(hidden)
            gate = project.gate_up_proj
            out = project.down_proj
            if (
                gate.weight.is_contiguous()
                and out.weight.is_contiguous()
                and gate.bias is None
                and out.bias is None
            ):
                x = up(hidden, gate.weight) if up else gate(hidden)[0]
                x = project.act_fn(x)
                return down(x.contiguous(), out.weight) if down else out(x)[0]

    # No verified reduction order for this shape or weight layout.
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
