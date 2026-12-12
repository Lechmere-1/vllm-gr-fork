# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Eager Beam Decode with separate paged prefix and per-beam suffix attention."""

import torch_npu

from vllm_gr.v1.attention.backends.beam_attn_npu import merge_tnd_attention_outputs

DECODE_MODE = "cascade"


def is_available() -> bool:
    return callable(getattr(torch_npu, "npu_fused_infer_attention_score_v2", None))


def decode(query, key, value, paged_kv, suffix_k, suffix_v, metadata, scale, output):
    batch, width, heads, steps, dim = suffix_k.shape
    step = metadata.decode_step
    if not 0 <= step < steps or metadata.prefix_lens_cpu is None:
        raise ValueError("Cascade decode requires a valid step and host prefix lengths")
    # Each beam owns its suffix and reads the same immutable prefix as its siblings.
    suffix_k[:, :, :, step, :].copy_(key.reshape(batch, width, heads, dim))
    suffix_v[:, :, :, step, :].copy_(value.reshape(batch, width, heads, dim))
    kwargs = dict(
        input_layout="TND",
        num_key_value_heads=heads,
        num_query_heads=query.shape[1],
        softmax_scale=scale,
        return_softmax_lse=True,
        sparse_mode=0,
    )
    prefix, prefix_lse = torch_npu.npu_fused_infer_attention_score_v2(
        query,
        paged_kv[0].flatten(2),
        paged_kv[1].flatten(2),
        block_table=metadata.block_table,
        block_size=paged_kv[0].shape[1],
        actual_seq_qlen=[(i + 1) * width for i in range(batch)],
        actual_seq_kvlen=list(metadata.prefix_lens_cpu),
        **kwargs,
    )
    length = step + 1
    rows = batch * width
    suffix, suffix_lse = torch_npu.npu_fused_infer_attention_score_v2(
        query,
        suffix_k[:, :, :, :length].transpose(2, 3).reshape(-1, heads, dim),
        suffix_v[:, :, :, :length].transpose(2, 3).reshape(-1, heads, dim),
        actual_seq_qlen=list(range(1, rows + 1)),
        actual_seq_kvlen=[(i + 1) * length for i in range(rows)],
        **kwargs,
    )
    merged, _ = merge_tnd_attention_outputs(prefix, prefix_lse, suffix, suffix_lse)
    output.copy_(merged)
    return output
