# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Gated DeltaNet for all local Qwen3.5 heads, with parent-indexed Beam history."""

import torch
from vllm_ascend.attention.gdn import (
    PAD_SLOT_ID,
    DeviceOperator,
    causal_conv1d_fn,
    causal_conv1d_update,
    l2norm_fwd,
    recurrent_gated_delta_rule,
)
from vllm_ascend.ops.triton.fla.chunk import chunk_gated_delta_rule

from . import projections
from .beam_state import select_parents
from .layout import DENSE_08


def _decode_history(st, name):
    conv, matrix = st.gdn[name]
    parents = st.all_parents
    if (
        st.step != 1
        or st.total_rows != 128
        or st.tp is not None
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


def _checkpoint(st, name, qkv, q, k, v, g, beta, initial_state):
    """Export the history using inputs from the unchanged full-shape forward."""
    end = st.capture_length
    # Expose the state after the last complete historical chunk.
    history_output, matrix = chunk_gated_delta_rule(
        q=q[:, :end].contiguous(),
        k=k[:, :end].contiguous(),
        v=v[:, :end].contiguous(),
        g=g[:, :end].contiguous(),
        beta=beta[:, :end].contiguous(),
        initial_state=torch.zeros_like(initial_state),
        cu_seqlens=st.checkpoint_start,
        prebuilt_meta=st.checkpoint_chunk,
        output_final_state=True,
        head_first=False,
        use_qk_l2norm_in_kernel=True,
    )
    # Keep only the last three *unconvolved* inputs, never the query tail.
    window = qkv[end - 3 : end].unsqueeze(0)
    if st.export_slot is None:
        st.checkpoint_gdn[name] = (window.clone(), matrix)
    else:
        # The serial worker consumes each export before the next replay.
        # Only the checkpoint is shared. The live D1 state stays graph-local.
        if name not in st.export_slot:
            st.export_slot[name] = (torch.empty_like(window), torch.empty_like(matrix))
        saved, recurrent = st.export_slot[name]
        saved.copy_(window)
        recurrent.copy_(matrix)
        st.checkpoint_gdn[name] = (saved, recurrent)
    return history_output, matrix


def _split_prefill(st, name, qkv, q, k, v, g, beta, state):
    """Continue the same aligned recurrence instead of computing its prefix twice."""
    output, matrix = _checkpoint(st, name, qkv, q, k, v, g, beta, state)
    start = st.capture_length
    tail, final = chunk_gated_delta_rule(
        q=q[:, start:].contiguous(),
        k=k[:, start:].contiguous(),
        v=v[:, start:].contiguous(),
        g=g[:, start:].contiguous(),
        beta=beta[:, start:].contiguous(),
        initial_state=matrix.clone(),
        cu_seqlens=st.tail_start,
        prebuilt_meta=st.tail_chunk,
        output_final_state=True,
        head_first=False,
        use_qk_l2norm_in_kernel=True,
    )
    return torch.cat((output, tail), dim=1), final


def forward(self, st, hidden_states, output=None):
    name = self.prefix
    st.seen.add(name)
    qkvz, gates, wc = projections.gdn(self, st, hidden_states)
    n = qkvz.shape[0]
    if n != st.total_rows:
        raise RuntimeError("GDN input does not contain all token rows")
    layout = st.layout
    k_width, v_width = layout.key_dim, layout.value_dim
    qkv, z = qkvz.split([layout.conv_dim, v_width], -1)
    b, a = gates.chunk(2, -1)
    g, beta = DeviceOperator.fused_gdn_gating(
        self.A_log, a.contiguous(), b.contiguous(), self.dt_bias
    )
    qkv = qkv.contiguous()
    if st.prefill and st.initial is not None:
        # The convolution updates its window in place. Never write into the user entry.
        conv, state = (t.clone() for t in st.initial.gdn[name])
    elif st.prefill:
        conv = hidden_states.new_zeros((1, 3, layout.conv_dim))
        state = hidden_states.new_zeros((1, layout.v_heads, 128, 128), dtype=self.kv_cache[1].dtype)
    elif st.onela_active:
        # Convolution updates a private window in place. The prompt matrix
        # and D1 transition remain read-only even with repeated parents.
        window, state = st.gdn[name]
        if st.shared_output is not None:
            # Write directly into the active rows of the shared convolution bank.
            conv = st.shared_output.gdn[name][0][:n]
            torch.index_select(window, 0, st.all_parents, out=conv)
        else:
            conv = select_parents(window, st.all_parents)
    else:
        conv, state = _decode_history(st, name)
    if st.prefill:
        y = causal_conv1d_fn(
            qkv,
            wc,
            None,
            conv_states=conv,
            query_start_loc=st.query_start,
            cache_indices=st.static_slot,
            has_initial_state=st.has_initial_state,
            activation="silu",
            pad_slot_id=PAD_SLOT_ID,
            null_block_id=-1,
        )
        if st.prefill_bucket is not None:
            # A padded row must neither decay the matrix nor update it. Keep
            # the last three real, unconvolved inputs for the first Decode.
            bucket = st.prefill_bucket
            y, g, beta = bucket.mask(y), bucket.mask(g), bucket.mask(beta)
            if st.initial is not None:
                # A 1- or 2-token suffix still consumes rows of the original
                # convolution window. The working conv has already been updated.
                qkv = torch.cat((st.initial.gdn[name][0][0], qkv))
            conv = qkv.index_select(0, bucket.window).unsqueeze(0)
    else:
        y = causal_conv1d_update(
            qkv,
            conv,
            wc,
            bias=None,
            activation="silu",
            conv_state_indices=st.slots,
            query_start_loc=st.query_start,
            max_query_len=1,
            null_block_id=-1,
            out=torch.empty_like(qkv),
        )
    q, k, v = [
        u.reshape(1, n, -1, 128).contiguous() for u in y.split([k_width, k_width, v_width], -1)
    ]
    if st.prefill and st.capture_length and st.prefill_bucket is not None:
        o, h = _split_prefill(st, name, qkv, q, k, v, g, beta, state)
        state = h.transpose(-1, -2).contiguous().to(state.dtype)
    elif st.prefill:
        o, h = chunk_gated_delta_rule(
            q=q,
            k=k,
            v=v,
            g=g,
            beta=beta,
            initial_state=state,
            cu_seqlens=st.query_start,
            prebuilt_meta=st.prefill_chunk,
            output_final_state=True,
            head_first=False,
            use_qk_l2norm_in_kernel=True,
        )
        if st.capture_length:
            _checkpoint(st, name, qkv, q, k, v, g, beta, state)
        state = h.transpose(-1, -2).contiguous().to(state.dtype)
    elif st.onela_active:
        from vllm_gr.ops.npu.qwen35_onela import delta_decode

        o, state = delta_decode(
            l2norm_fwd(q).squeeze(0),
            l2norm_fwd(k).squeeze(0),
            v.squeeze(0),
            g.squeeze(0),
            beta.squeeze(0),
            state,
            st.all_parents,
            step=st.step,
            destination=st.shared_output.gdn[name][1] if st.shared_output is not None else None,
        )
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
        st.gdn[name] = (conv, state) if st.shared_output is None else st.shared_output.gdn[name]
    norm = self.norm(o.reshape(-1, 128), z.reshape(-1, 128)).reshape(n, v_width)
    return projections.output(self.out_proj, st, norm, output)
