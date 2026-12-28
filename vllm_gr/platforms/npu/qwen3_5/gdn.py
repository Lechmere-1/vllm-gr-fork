# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Gated DeltaNet for all local Qwen3.5 heads, with parent-indexed Beam history."""

import torch
from torch_npu import npu_recurrent_gated_delta_rule as recurrent_gated_delta_rule

from . import projections
from .beam_state import select_parents
from .layout import DENSE_08
from .recurrence import chunk_prefill, convolve, convolve_fork, l2norm_fwd


def _decode_history(st, name):
    conv, matrix = st.gdn[name]
    parents = st.all_parents
    if (
        st.step != 1
        or st.total_rows != 128
        or st.layout != DENSE_08
        or st.xattention
        or st.config.model_config.enforce_eager
    ):
        # D2 can select the same parent multiple times. Its outputs must never
        # alias the D1 rows that it is still reading.
        return select_parents(conv, parents), select_parents(matrix, parents)

    # One serial Beam owner per worker. Allocate outside capture during warmup.
    # Every D1 graph overwrites the full bank before its own D2 consumes it.
    target = st.decode_scratch.get(name)
    if target is None:
        target = (
            conv.new_empty((st.total_rows, *conv.shape[1:])),
            matrix.new_empty((st.total_rows, *matrix.shape[1:])),
        )
        st.decode_scratch[name] = target
    torch.index_select(conv, 0, parents, out=target[0])
    torch.index_select(matrix, 0, parents, out=target[1])
    return target


def _checkpoint_slot(st, name, qkv, state):
    """Keep the historical convolution window and FP32 matrix at one boundary."""
    end = st.capture_length
    window = qkv[end - 3 : end].unsqueeze(0)
    # Startup graphs share one export slot. Live Decode state stays graph-local.
    slots = st.export_slot if st.export_slot is not None else st.checkpoint_gdn
    if name not in slots:
        slots[name] = (torch.empty_like(window), torch.empty_like(state))
    saved, recurrent = slots[name]
    saved.copy_(window)
    st.checkpoint_gdn[name] = (saved, recurrent)
    return end, recurrent


def forward(self, st, hidden_states, output=None):
    name = self.prefix
    st.seen.add(name)
    qkvz, gates, wc = projections.gdn(self, st, hidden_states)
    n = qkvz.shape[0]
    fork = getattr(st, "fork", None)
    shared_layer = fork is not None and len(st.seen) == 1
    if n != (sum(fork.sizes) if fork is not None and not shared_layer else st.total_rows):
        raise RuntimeError("GDN input does not contain all token rows")
    layout = st.layout
    k_width, v_width = layout.key_dim, layout.value_dim
    qkv, z = qkvz.split([layout.conv_dim, v_width], -1)
    b, a = gates.chunk(2, -1)
    g = -self.A_log.float().exp() * torch.nn.functional.softplus(a.float() + self.dt_bias.float())
    g = g.unsqueeze(0)
    beta = b.float().sigmoid().to(qkv.dtype).unsqueeze(0)
    fast_fork = (
        fork is not None
        and not shared_layer
        and layout == DENSE_08
        and qkv.device.type == "npu"
        and qkv.dtype == wc.dtype == torch.bfloat16
        and (fork.boundary, fork.shared, fork.pair_shared) == (1024, 128, 256)
    )
    fast_norm = fast_fork and fork is not None and fork.fast_norm
    if not fast_fork:
        qkv = qkv.contiguous()
    if st.prefill and st.initial is not None:
        # The convolution updates its window in place. Never write into the user entry.
        conv, state = (t.clone() for t in st.initial.gdn[name])
    elif st.prefill:
        conv = hidden_states.new_zeros((1, 3, layout.conv_dim))
        state = hidden_states.new_zeros((1, layout.v_heads, 128, 128), dtype=torch.float32)
    else:
        conv, state = _decode_history(st, name)
    fork_inputs = None
    if fork is not None and not shared_layer:
        if (
            not st.prefill
            or st.initial is not None
            or st.prefill_bucket is not None
            or st.capture_length != fork.boundary
            or st.total_rows != fork.boundary
        ):
            raise ValueError("Only a complete unpadded history can fork GDN")
        if fast_fork:
            from ..ops.qwen35_fir import fork_convolution

            y = fork_convolution(qkv, wc, fork.boundary, fork.shared, fork.pair_shared)
        else:
            y = convolve_fork(qkv, conv, wc, fork.boundary, fork.shared, fork.pair_shared)
        end = fork.boundary
        for slots, span in zip(fork.gdn, fork.sizes[1:]):
            end += span
            window = qkv[end - 3 : end].unsqueeze(0)
            if name not in slots:
                slots[name] = (torch.empty_like(window), torch.empty_like(state))
            slots[name][0].copy_(window)
        fork_inputs = (fork.shared, fork.gdn[0][name][1], fork.gdn[1][name][1])
    else:
        y = convolve(qkv, conv, wc, prefill=st.prefill)
    if st.prefill and st.prefill_bucket is not None:
        # A padded row must neither decay the matrix nor update it. Keep
        # the last three real, unconvolved inputs for the first Decode.
        bucket = st.prefill_bucket
        y, g, beta = bucket.mask(y), bucket.mask(g), bucket.mask(beta)
        if st.initial is not None:
            # A 1- or 2-token suffix still consumes rows of the original
            # convolution window. The working conv has already been updated.
            qkv = torch.cat((st.initial.gdn[name][0][0], qkv))
        conv = qkv.index_select(0, bucket.window).unsqueeze(0)
    if fast_fork:
        q, k, v = y.unbind(0)
    else:
        q, k, v = [
            u.reshape(1, n, -1, 128).contiguous() for u in y.split([k_width, k_width, v_width], -1)
        ]
    if st.prefill:
        o, h = chunk_prefill(
            q=q,
            k=k,
            v=v,
            g=g,
            beta=beta,
            initial_state=state,
            fork=fork_inputs,
            tiled_qkv=fast_fork,
            fused_norm=fast_norm,
            joint_masks=fork.gdn_masks if fork is not None and not shared_layer else None,
            tile_rows=fork.tile_rows if fork is not None and not shared_layer else None,
            pair_shared=fork.pair_shared if fork is not None and not shared_layer else 0,
            checkpoint=_checkpoint_slot(st, name, qkv, state) if st.capture_length else None,
        )
        if fork is None:
            state = h.transpose(-1, -2).contiguous().to(state.dtype)
        else:
            # Decode consumes the suffix graph, never the history-only output.
            conv, state = st.checkpoint_gdn[name]
            if shared_layer:
                for branch in fork.gdn:
                    branch[name] = st.checkpoint_gdn[name]
    else:
        o = recurrent_gated_delta_rule(
            l2norm_fwd(q).squeeze(0),
            l2norm_fwd(k).squeeze(0),
            v.squeeze(0),
            state,
            g=g.squeeze(0),
            beta=beta.squeeze(0),
            scale=128**-0.5,
            actual_seq_lengths=st.decode_lengths,
            ssm_state_indices=st.slots,
        )
    if not st.is_last:
        st.gdn[name] = (conv, state)
    if (
        fast_norm
        and self.norm.eps == 1.0e-6
        and self.norm.norm_before_gate
        and self.norm.group_size is None
        and self.norm.activation in ("silu", "swish")
        and self.norm.weight.is_contiguous()
    ):
        from ..ops.qwen35_joint_norm import gated

        norm = gated(
            o.reshape(-1, 128).contiguous(),
            z.reshape(-1, 128).contiguous(),
            self.norm.weight,
            self.norm.eps,
        ).reshape(n, v_width)
    else:
        norm = self.norm.forward_native(o.reshape(-1, 128), z.reshape(-1, 128)).reshape(n, v_width)
    if fork is not None and shared_layer:
        result = projections.first_gdn(
            fork, norm, self.out_proj.weight, compact=hidden_states.shape[0] == 1280
        )
        return result if output is None else output.copy_(result)
    return projections.output(self.out_proj, st, norm, output)
