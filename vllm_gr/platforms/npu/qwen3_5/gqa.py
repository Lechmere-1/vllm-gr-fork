# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Gated GQA with a shared prefix and parent-selected suffix for local heads."""

import torch
import torch_npu

from . import projections
from .beam_state import reference_decode, select_parents


def _fork_kv(fork, values):
    """Materialize three independent causal sequences for TND attention."""
    main, first, second = values.split(fork.sizes)
    return torch.cat((main, main[: fork.shared], first, main[: fork.pair_shared], second))


def _save_history(st, fork, name, k, v):
    """Publish all three K/V slices and return the TND boundaries."""
    k, v = _fork_kv(fork, k), _fork_kv(fork, v)
    start = fork.capacity
    st.prefix_kv[name] = (k[:start], v[:start])
    q_ends = [start]
    kv_ends = [start]
    for target, span in zip(fork.gqa, fork.sizes[1:]):
        end = start + fork.boundary
        target[name] = (k[start:end], v[start:end])
        q_ends.append(q_ends[-1] + span)
        kv_ends.append(end)
        start = end
    return k, v, q_ends, kv_ends


def forward(self, st, positions, hidden_states, output=None, *, history_only=False):
    heads, kv_heads = st.layout.q_heads, st.layout.kv_heads
    n = st.total_rows
    fork = getattr(st, "fork", None)
    full_pos = st.full_pos
    if fork is not None:
        n = sum(fork.sizes)
        # All six GQA layers use the same concatenated position IDs.
        full_pos = positions
    name = self.attn.layer_name
    st.seen.add(name)
    if history_only and fork is not None and fork.final_kv is not None:
        weight = projections.gqa_weight(self, st.layout)
        if weight.is_contiguous() and hidden_states.is_contiguous():
            kv_weight = weight[-2 * kv_heads * 256 :]
            kv = projections.fork_mm(hidden_states, kv_weight, fork.final_kv)
            k, v = kv.chunk(2, dim=-1)
            k = self.k_norm(k.contiguous().view(n, kv_heads, 256)).view(n, -1)
            # The native rotary helper accepts a query/key pair. A key-sized
            # query preserves standard RoPE without projecting unused heads.
            _, k = self.rotary_emb.forward_native(full_pos, k.clone(), k)
            _save_history(
                st,
                fork,
                name,
                k.reshape(n, kv_heads, 256).contiguous(),
                v.reshape(n, kv_heads, 256).contiguous(),
            )
            return None
    qkv = projections.gqa(self, st, hidden_states)
    # Qwen3.5 interleaves the gate within each query head. Keep the native
    # Gemma RMSNorm and partial RoPE, including the untouched tail of each head.
    q_gate, k, v = qkv.split((2 * heads * 256, kv_heads * 256, kv_heads * 256), -1)
    q, gate = q_gate.view(n, heads, 512).chunk(2, dim=-1)
    q = self.q_norm(q.contiguous()).view(n, -1)
    k = self.k_norm(k.contiguous().view(n, kv_heads, 256)).view(n, -1)
    q, k = self.rotary_emb.forward_native(full_pos, q, k)
    q = q.reshape(n, heads, 256).contiguous()
    k = k.reshape(n, kv_heads, 256).contiguous()
    v = v.reshape(n, kv_heads, 256).contiguous()
    opts = {
        "input_layout": "TND",
        "num_query_heads": heads,
        "num_key_value_heads": kv_heads,
        "softmax_scale": self.attn.impl.scale,
    }
    fia = torch_npu.npu_fused_infer_attention_score_v2
    if fork is not None:
        # The two tails have no queries for the shared rows. Sparse mode 3
        # right-aligns each tail with its own full history, including those rows.
        k, v, q_ends, kv_ends = _save_history(st, fork, name, k, v)
        if history_only:
            return None
        o, _ = fia(
            q,
            k,
            v,
            actual_seq_qlen=q_ends,
            actual_seq_kvlen=kv_ends,
            atten_mask=st.mask,
            sparse_mode=3,
            **opts,
        )
    elif st.prefill:
        query_offset = 0
        if st.initial is not None:
            pk, pv = st.initial.gqa[name]
            k, v = torch.cat((pk, k)), torch.cat((pv, v))
            # TND FIA partitions queries into 128-row tiles. A 64-aligned
            # GDN checkpoint may begin halfway through a tile. Preserve its
            # alignment inside FIA only. Sparse mode 3 aligns from the right.
            query_offset = st.initial.length % 128
            if query_offset:
                q = torch.nn.functional.pad(q, (0, 0, 0, 0, query_offset, 0))
        st.prefix_kv[name] = (k, v)
        o, _ = fia(
            q,
            k,
            v,
            actual_seq_qlen=[n + query_offset],
            actual_seq_kvlen=[k.shape[0]],
            atten_mask=st.mask,
            sparse_mode=3,
            **opts,
        )
        if query_offset:
            o = o[query_offset:]
    else:
        pk, pv = st.prefix_kv[name]
        k, v = k.unsqueeze(1), v.unsqueeze(1)
        if st.step == 2:
            hk, hv = st.suffix_kv[name]
            k = torch.cat((select_parents(hk, st.all_parents), k), 1)
            v = torch.cat((select_parents(hv, st.all_parents), v), 1)
        else:
            st.suffix_kv[name] = (k, v)
        if st.use_xattention:
            from ..ops.xllm import require_ops

            bt, pl, step = st.xattention_metadata
            keys, values = [u.view(-1, st.xattention_page_size, kv_heads, 256) for u in (pk, pv)]
            o = require_ops("x_attention").x_attention(
                q.contiguous(),
                keys,
                values,
                k.transpose(1, 2).contiguous(),
                v.transpose(1, 2).contiguous(),
                bt,
                None,
                pl,
                step,
                self.attn.impl.scale,
            )
        elif st.split_attention is not None:
            o = st.split_attention(name, q, k, v, self.attn.impl.scale)
        else:
            o = reference_decode(q, pk, pv, k, v, self.attn.impl.scale)
    gated = o.reshape(n, heads * 256) * gate.sigmoid().reshape(n, heads * 256)
    return projections.output(self.o_proj, st, gated, output)
