# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Bind the NPU fixed-width KV reorder to one dynamic Beam session."""

from collections.abc import Callable
from functools import partial
from typing import Any

import torch

from vllm_gr.ops.npu import beam_ops, kv_reorder_layout
from vllm_gr.v1.beam.dynamic_width import reorder_stage_kv


def _can_bind_native(context: Any, pool_slots: tuple[int, ...]) -> bool:
    table = getattr(context, "xllm_block_table_buf", None)
    return (
        context.max_beams == 128
        and pool_slots == tuple(range(context.max_batch))
        and getattr(context, "decode_mode", None) == "xllm"
        and getattr(context, "_npu_packed_width_pools", None) is None
        and isinstance(table, torch.Tensor)
        and table.device.type == "npu"
        and table.dtype == torch.int32
        and table.shape == (context.max_batch,)
        and table.is_contiguous()
    )


def bind_npu_dynamic_kv_reorder(context: Any, pool_slots: tuple[int, ...]) -> Callable[..., None]:
    """Prepare native arguments once for the lifetime of these active sessions."""
    if not _can_bind_native(context, pool_slots) or not beam_ops.is_available():
        return reorder_stage_kv
    table = context.xllm_block_table_buf
    native_pools = kv_reorder_layout.prepare_select_unshared_kv_pools(
        context.pools,
        batch=context.max_batch,
        width=context.max_beams,
        capacity=context.max_decode_steps,
        device=table.device,
    )
    if native_pools is None:
        return reorder_stage_kv
    # The context owns fixed-address pools. Packing is only legal before a
    # session starts; a new batch binds its own pools, slots and positions.
    return partial(
        reorder_npu_dynamic_stage_kv,
        pool_bank=context.pools,
        native_pools=native_pools,
        positions=torch.arange(context.max_beams, dtype=torch.int32, device=table.device),
    )


def reorder_npu_dynamic_stage_kv(
    context: Any,
    source_width: int,
    target_width: int,
    parents: torch.Tensor,
    history_steps: int,
    *,
    pool_bank: object,
    native_pools: tuple[list[torch.Tensor], list[torch.Tensor]],
    positions: torch.Tensor,
) -> None:
    """Reorder a fixed-width bank after nonfinal winners are grouped by parent.

    The caller supplies ascending, request-local parent IDs within each row.
    The current Decode execution must have filled xllm_block_table_buf with
    the identity slot mapping verified at bind time, before this call.
    Neither device input is copied back to the host for revalidation.
    """
    keys, values = native_pools
    batch, _, _, capacity, _ = keys[0].shape
    table = getattr(context, "xllm_block_table_buf", None)
    if (
        context.pools is not pool_bank
        or getattr(context, "_npu_packed_width_pools", None) is not None
        or getattr(context, "decode_mode", None) != "xllm"
        or source_width != positions.numel()
        or target_width != source_width
        or parents.shape != (batch, target_width)
        or parents.dtype not in (torch.int32, torch.int64)
        or parents.device != positions.device
        or type(history_steps) is not int
        or not 1 <= history_steps <= capacity
        or not isinstance(table, torch.Tensor)
        or table.dtype != torch.int32
        or table.device != parents.device
        or table.shape != (batch,)
        or not table.is_contiguous()
    ):
        reorder_stage_kv(context, source_width, target_width, parents, history_steps)
        return
    local_parents = parents.to(torch.int32).contiguous()
    # Count children whose parent is <= each source beam, producing the
    # request-local child-count prefix expected by the native operator.
    prefix = (local_parents[:, None, :] <= positions[None, :, None]).sum(dim=2, dtype=torch.int32)
    # Native writes are in place. Never retry a partially written bank.
    beam_ops.select_unshared_kv(
        local_parents.reshape(-1),
        keys,
        values,
        table,
        prefix.reshape(-1),
        history_steps,
        source_width,
        len(keys),
    )
