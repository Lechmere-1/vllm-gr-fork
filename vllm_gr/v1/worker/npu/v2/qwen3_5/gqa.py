# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Gated GQA with a shared prefix and parent-selected suffix for local heads."""

import torch
import torch_npu

from . import projections
from .beam_state import reference_decode, select_parents


def forward(self, st, positions, hidden_states, output=None):
    heads, kv_heads = st.layout.q_heads, st.layout.kv_heads
    n = st.total_rows
    name = self.attn.layer_name
    st.seen.add(name)
    qkv = projections.gqa(self, st, hidden_states)
    pos = st.full_pos if st.full_pos.ndim == 2 else st.full_pos[None].expand(3, -1)
    cs = self.rotary_emb.cos_sin_cache[pos].to(qkv)
    q, k, v, gate = torch.ops.vllm.triton_split_qkv_rmsnorm_mrope(
        qkv=qkv,
        q_weight=1.0 + self.q_norm.weight,
        k_weight=1.0 + self.k_norm.weight,
        cos_sin=cs,
        num_q_heads=heads,
        num_kv_heads=kv_heads,
        head_size=256,
        eps=self.config.rms_norm_eps,
        mrope_section=self.rotary_emb.mrope_section,
        is_interleaved=self.rotary_emb.mrope_interleaved,
        rope_dim=self.rotary_emb.rotary_dim,
        has_gate=True,
    )
    q = q.reshape(n, heads, 256)
    k = k.reshape(n, kv_heads, 256)
    v = v.reshape(n, kv_heads, 256)
    opts = {
        "input_layout": "TND",
        "num_query_heads": heads,
        "num_key_value_heads": kv_heads,
        "softmax_scale": self.attn.impl.scale,
    }
    fia = torch_npu.npu_fused_infer_attention_score_v2
    if st.prefill:
        query_offset = 0
        if st.tp is None and st.initial is not None:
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
        elif st.shared_output is not None:
            sk, sv = st.shared_output.suffix[name]
            sk[:n].copy_(k)
            sv[:n].copy_(v)
            st.suffix_kv[name] = sk, sv
        else:
            st.suffix_kv[name] = (k, v)
        if st.use_xattention:
            from vllm_gr.ops.npu import beam_ops

            bt, pl, step = st.xattention_metadata
            keys, values = [u.view(-1, st.xattention_page_size, kv_heads, 256) for u in (pk, pv)]
            o = beam_ops.x_attention(
                q.contiguous(),
                keys,
                values,
                k.transpose(1, 2).contiguous(),
                v.transpose(1, 2).contiguous(),
                bt,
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
