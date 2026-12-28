# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Apply the dense decoder projections to the active prompt or suffix."""

import torch
from torch.nn.functional import linear, pad

from .weights import gdn_weights, gqa_weight


def fork_mm(x, weight, schedule):
    # Defer Triton imports until a worker selects the calibrated branch graph.
    from ..ops.qwen35_branch import fork_mm as compact_mm

    return compact_mm(x, weight, schedule)


def _expand_block_zero(y):
    # Distinct rows after the first MLP: main, first 128:896, second 256:512.
    return torch.cat((y[:1792], y[896:1024], y[1792:], y[512:1024]))


def expand_first(y):
    return torch.cat((y[:1024], y[128:1024], y[1024:], y[512:1024]))


def first_gdn(fork, norm, weight, *, compact=False):
    """Only rows 256:512 of the last branch need their own output projection."""
    if fork.initial_output is not None and weight.is_contiguous():
        unique = torch.cat((norm, norm[256:512]))
        y = fork_mm(unique, weight, fork.initial_output)
        return y if compact else expand_first(y)
    full = torch.cat((norm, norm[fork.shared :], norm[fork.pair_shared :]))
    return _fork_linear(fork, full, weight, duplicate_first=True)


def _fork_linear(fork, hidden, weight, *, duplicate_first=False):
    """Use calibrated projection heights. Discard all non-output rows."""
    shape = (weight.shape[1], weight.shape[0])
    if shape in fork.joint and not duplicate_first:
        return linear(hidden, weight)
    if (
        not duplicate_first
        and shape in fork.compact
        and hidden.is_contiguous()
        and weight.is_contiguous()
    ):
        return fork_mm(hidden, weight, fork.compact[shape])
    sizes = fork.projection_rows.get(shape, (fork.main_family, *fork.families))
    # Neighboring rows can fill unused leading/trailing padding. Linear
    # projections never mix rows. Only the final slice needs explicit padding.
    outputs: list[torch.Tensor] = []
    cursor = 0
    for i, (size, offset, m) in enumerate(zip(fork.sizes, fork.offsets, sizes)):
        if i == 1 and duplicate_first:
            outputs.append(outputs[0][offset:])
        else:
            rows = hidden[cursor - offset : cursor - offset + m]
            if rows.shape[0] < m:
                rows = pad(rows, (0, 0, 0, m - rows.shape[0]))
            outputs.append(linear(rows, weight)[offset : fork.boundary])
        cursor += size
    return torch.cat(outputs)


def project_rows(st, hidden, project, *args):
    """Apply a verified suffix plan, preserving the cold layout if unavailable."""
    fork = getattr(st, "fork", None)
    if fork is not None:
        if args:
            return _fork_linear(fork, hidden, args[0])
        # Dense 0.8B has bias-free, unquantized projections. The gate and
        # down matrices can have different reduction schedules.
        if len(st.seen) == 1:
            if fork.initial_down is not None and project.down_proj.weight.is_contiguous():
                # Gate the same ten distinct tiles as the first GDN output.
                rows = (
                    hidden
                    if hidden.shape[0] == 1280
                    else torch.cat((hidden[:1024], hidden[1920:2176]))
                )
                act = project.act_fn(linear(rows, project.gate_up_proj.weight))
                # Six tiles of the middle branch differ only by down order.
                unique = torch.cat((act[:1024], act[128:896], act[1024:]))
                y = fork_mm(unique, project.down_proj.weight, fork.initial_down)
                return _expand_block_zero(y)
            # The first tail starts to diverge at the first MLP down projection.
            rows = torch.cat((hidden[: fork.boundary], hidden[-fork.sizes[-1] :]))
            act = project.act_fn(linear(rows, project.gate_up_proj.weight))
            expanded = torch.cat((act[: fork.boundary], act[fork.shared :]))
            return _fork_linear(fork, expanded, project.down_proj.weight)
        up = _fork_linear(fork, hidden, project.gate_up_proj.weight)
        return _fork_linear(fork, project.act_fn(up), project.down_proj.weight)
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
    fork = getattr(st, "fork", None)
    if fork is not None and len(st.seen) == 1:
        # Before the first output projection all three histories are identical.
        x = hidden[: fork.boundary]
        return (
            linear(x, weights.qkvz),
            linear(x, weights.gates),
            weights.conv,
        )
    if (
        fork is not None
        and len(st.seen) == 2
        and fork.second_input
        and hidden.is_contiguous()
        and weights.qkvz.is_contiguous()
        and weights.gates.is_contiguous()
    ):
        # Residual addition and RMS normalization act row-wise. The first
        # recurrence is shared, so all repeated tiles remain bit-identical
        # through the next input projections. Expand before recurrence.
        rows = torch.cat((hidden[:1792], hidden[1920:2176]))
        return (
            _expand_block_zero(linear(rows, weights.qkvz)),
            _expand_block_zero(linear(rows, weights.gates)),
            weights.conv,
        )
    return (
        project_rows(st, hidden, linear, weights.qkvz),
        project_rows(st, hidden, linear, weights.gates),
        weights.conv,
    )


def output(projection, st, hidden, output):
    result = project_rows(st, hidden, linear, projection.weight)
    return result if output is None else output.copy_(result)
