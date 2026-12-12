# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Eager xLLM Beam decode using the fused XAttention operator."""

from __future__ import annotations

import torch

from vllm_gr.ops.npu import beam_ops
from vllm_gr.ops.npu._xllm_loader import has_op

DECODE_MODE = "xllm"


def is_available() -> bool:
    return has_op("cache_unshared_kv") and has_op("x_attention")


def decode(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    paged_kv: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
    suffix_k: torch.Tensor,
    suffix_v: torch.Tensor,
    metadata,
    scale: float,
    output: torch.Tensor,
) -> torch.Tensor:
    """Append the current Beam KV and run fused shared/unshared attention.

    Query/key/value rows use request-major order: [B*W, heads, D]. The
    native paged cache has separate contiguous K/V planes [2, pages, N,
    Hkv, D]. The active suffix banks have shape [B, W, Hkv, max_steps, D].
    The block table and prefix lengths are int32 NPU tensors with one row
    per request. ``decode_step`` is zero-based; xLLM consumes a one-based
    int32 device tensor for both the write and the attention valid length.

    Only suffix storage is updated. Shared prefix pages remain unchanged.
    The returned tensor has the same shape as ``query``.
    """
    block_table, prefix_lens = metadata.block_table, metadata.prefix_lens
    decode_step, step_tensor, beam_slots = (
        metadata.decode_step,
        metadata.step_tensor,
        metadata.beam_slots,
    )
    batch, width, kv_heads, max_steps, head_dim = suffix_k.shape
    if not 0 <= decode_step < max_steps:
        raise ValueError("Beam decode step exceeds the suffix KV capacity")
    kv_shape = (batch * width, kv_heads, head_dim)
    if (
        suffix_v.shape != suffix_k.shape
        or key.shape != kv_shape
        or value.shape != kv_shape
        or query.shape[0] != batch * width
        or query.shape[-1] != head_dim
        or block_table.shape[0] != batch
        or prefix_lens.shape != (batch,)
    ):
        raise ValueError("XAttention inputs do not match the active Beam geometry")

    step = (
        step_tensor
        if step_tensor is not None
        else torch.tensor([decode_step + 1], dtype=torch.int32, device=query.device)
    )
    slots = (
        beam_slots
        if beam_slots is not None
        else torch.arange(batch, dtype=torch.int32, device=query.device)
    )
    beam_ops.cache_unshared_kv(
        suffix_k,
        suffix_v,
        key.contiguous(),
        value.contiguous(),
        slots,
        step,
    )

    return beam_ops.x_attention(
        query.contiguous(),
        paged_kv[0],
        paged_kv[1],
        suffix_k.view(batch * width, kv_heads, max_steps, head_dim),
        suffix_v.view(batch * width, kv_heads, max_steps, head_dim),
        block_table.contiguous(),
        prefix_lens.contiguous(),
        step,
        float(scale),
        out=output,
    )


__all__ = ["is_available", "decode"]
