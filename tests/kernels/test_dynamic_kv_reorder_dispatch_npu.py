# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
# mypy: disable-error-code="misc"
"""Check dynamic Beam KV dispatch against request-local gathers on Ascend."""

from typing import Any
from unittest.mock import Mock

import pytest
import torch

from vllm_gr.ops.npu import beam_ops, kv_reorder_layout
from vllm_gr.v1.attention.backends.ascend.context import AscendBeamAttentionContext
from vllm_gr.v1.beam.dynamic_width import initialize_packed_stage_pools
from vllm_gr.v1.worker.npu import dynamic_kv_reorder as reorder_module

pytestmark = [pytest.mark.npu_test, pytest.mark.l2]

try:
    import torch_npu  # noqa: F401
except (ImportError, RuntimeError) as exc:
    pytest.skip(f"torch-npu is unavailable: {exc}", allow_module_level=True)

if not hasattr(torch, "npu") or not torch.npu.is_available():
    pytest.skip("Ascend NPU is unavailable", allow_module_level=True)


def _context(
    batch: int,
    dtype: torch.dtype,
    width: int = 128,
    capacity: int = 3,
    heads: int = 2,
) -> AscendBeamAttentionContext:
    context = AscendBeamAttentionContext(
        batch, width, heads, capacity, 128, 2, torch.device("npu"), dtype, decode_mode="xllm"
    )
    context.xllm_block_table_buf.copy_(torch.arange(batch, dtype=torch.int32, device="npu"))
    return context


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_native_reorder_at_safe_95_kib_physical_tile_boundary(
    monkeypatch: pytest.MonkeyPatch, dtype: torch.dtype
) -> None:
    if not beam_ops.is_available():
        pytest.fail(f"NPU execution operators are missing: {beam_ops.unavailable_reason()}")
    # 76 heads * 5 physical positions * 128 values * 2 bytes = 95 KiB.
    # This is the safe boundary; no oversized native call is executed here.
    context = _context(1, dtype, capacity=5, heads=76)
    parents = (torch.arange(128, device="npu", dtype=torch.int64) // 2).unsqueeze(0)
    before = []
    for layer, pool in enumerate(context.pools):
        layer_values = []
        for kind, name in enumerate(("unshared_key", "unshared_value")):
            values = torch.randn(
                pool.unshared_key.shape,
                generator=torch.Generator().manual_seed(83 + layer * 2 + kind),
                dtype=dtype,
            )
            getattr(pool, name).copy_(values.to("npu"))
            layer_values.append(values[:, parents[0].cpu()].clone())
        before.append(layer_values)
    native: Any = Mock(wraps=beam_ops.select_unshared_kv)
    monkeypatch.setattr(beam_ops, "select_unshared_kv", native)

    reorder = reorder_module.bind_npu_dynamic_kv_reorder(context, (0,))
    reorder(context, 128, 128, parents, 1)
    torch.npu.synchronize()

    native.assert_called_once()
    for layer, pool in enumerate(context.pools):
        for kind, name in enumerate(("unshared_key", "unshared_value")):
            torch.testing.assert_close(
                getattr(pool, name)[:, :, :, :1].cpu(),
                before[layer][kind][:, :, :, :1],
                rtol=0,
                atol=0,
            )


@pytest.mark.parametrize("batch", [1, 4])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("capacity,history", [(3, 1), (3, 2), (6, 3), (6, 5)])
@pytest.mark.parametrize("parent_pattern", ["paired", "all_first", "all_last", "irregular"])
def test_full_width_native_reorder_matches_request_local_parent_gather(
    monkeypatch: pytest.MonkeyPatch,
    batch: int,
    dtype: torch.dtype,
    capacity: int,
    history: int,
    parent_pattern: str,
) -> None:
    if not beam_ops.is_available():
        pytest.fail(f"NPU execution operators are missing: {beam_ops.unavailable_reason()}")
    context = _context(batch, dtype, capacity=capacity)
    if parent_pattern == "paired":
        parent_rows = [[child // 2 for child in range(128)] for _ in range(batch)]
    elif parent_pattern == "all_first":
        parent_rows = [[0] * 128 for _ in range(batch)]
    elif parent_pattern == "all_last":
        parent_rows = [[127] * 128 for _ in range(batch)]
    else:
        # Different request-local source gaps and fanout counts, with all
        # winners sorted exactly as DynamicBeamState publishes nonfinals.
        parent_rows = [
            sorted((child * child + 7 * child + 11 * row) % 128 for child in range(128))
            for row in range(batch)
        ]
    parents = torch.tensor(parent_rows, dtype=torch.int64)
    before = []
    for layer, pool in enumerate(context.pools):
        layer_values = []
        for kind, name in enumerate(("unshared_key", "unshared_value")):
            values = torch.randn(
                pool.unshared_key.shape,
                generator=torch.Generator().manual_seed(51 + layer * 2 + kind),
                dtype=dtype,
            )
            getattr(pool, name).copy_(values.to("npu"))
            layer_values.append(values)
        before.append(layer_values)
    native: Any = Mock(wraps=beam_ops.select_unshared_kv)
    monkeypatch.setattr(beam_ops, "select_unshared_kv", native)
    reorder = reorder_module.bind_npu_dynamic_kv_reorder(context, tuple(range(batch)))
    reorder(context, 128, 128, parents.to("npu"), history)
    torch.npu.synchronize()
    native.assert_called_once()
    expected_prefix = [
        [sum(parent <= source for parent in parent_row) for source in range(128)]
        for parent_row in parent_rows
    ]
    assert native.call_args.args[4].cpu().reshape(batch, 128).tolist() == expected_prefix
    for layer, pool in enumerate(context.pools):
        for kind, name in enumerate(("unshared_key", "unshared_value")):
            expected = torch.stack(
                [before[layer][kind][row, indices] for row, indices in enumerate(parents)]
            )
            torch.testing.assert_close(
                getattr(pool, name)[:, :, :, :history].cpu(),
                expected[:, :, :, :history],
                rtol=0,
                atol=0,
            )


@pytest.mark.parametrize(
    "layout", ["packed", "cross_width", "nonidentity_slots", "partial_batch", "cascade"]
)
def test_unqualified_layout_keeps_original_gather_dispatch(
    monkeypatch: pytest.MonkeyPatch, layout: str
) -> None:
    context = _context(4, torch.bfloat16)
    source = target = 128
    batch = 4
    slots: tuple[int, ...] = (0, 1, 2, 3)
    if layout == "packed":
        initialize_packed_stage_pools(context)
    elif layout == "cross_width":
        target = 64
    elif layout == "nonidentity_slots":
        slots = (1, 0, 2, 3)
    elif layout == "partial_batch":
        batch, slots = 1, (0,)
    else:
        context.decode_mode = "cascade"
    parents = torch.zeros((batch, target), dtype=torch.int64, device="npu")
    fallback: Any = Mock()
    native: Any = Mock(side_effect=AssertionError("unqualified native reorder"))
    monkeypatch.setattr(reorder_module, "reorder_stage_kv", fallback)
    monkeypatch.setattr(beam_ops, "select_unshared_kv", native)
    reorder = reorder_module.bind_npu_dynamic_kv_reorder(context, slots)
    reorder(context, source, target, parents, 1)
    fallback.assert_called_once_with(context, source, target, parents, 1)
    native.assert_not_called()


def test_consecutive_native_reorders_prepare_pools_only_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    if not beam_ops.is_available():
        pytest.fail(f"NPU execution operators are missing: {beam_ops.unavailable_reason()}")
    context = _context(1, torch.float16)
    rows = torch.arange(128, device="npu", dtype=torch.int64)
    first_parents, next_parents = rows // 2, (rows + 1) // 2
    tensors = [
        tensor for pool in context.pools for tensor in (pool.unshared_key, pool.unshared_value)
    ]
    for offset, tensor in enumerate(tensors):
        tensor[:, :, :, 0, :].copy_((rows + offset * 128).view(1, 128, 1, 1))

    prepare: Any = Mock(wraps=kv_reorder_layout.prepare_select_unshared_kv_pools)
    native: Any = Mock(wraps=beam_ops.select_unshared_kv)
    monkeypatch.setattr(kv_reorder_layout, "prepare_select_unshared_kv_pools", prepare)
    monkeypatch.setattr(beam_ops, "select_unshared_kv", native)
    reorder = reorder_module.bind_npu_dynamic_kv_reorder(context, (0,))
    reorder(context, 128, 128, first_parents.unsqueeze(0), 1)
    # The next attention step appends its token's KV to each surviving row.
    for offset, tensor in enumerate(tensors):
        tensor[:, :, :, 1, :].copy_((rows + offset * 128 + 512).view(1, 128, 1, 1))
    reorder(context, 128, 128, next_parents.unsqueeze(0), 2)
    torch.npu.synchronize()

    prepare.assert_called_once()
    first_call, next_call = native.call_args_list
    assert first_call.args[1] is next_call.args[1] and first_call.args[2] is next_call.args[2]
    for offset, tensor in enumerate(tensors):
        expected = torch.stack((first_parents[next_parents], next_parents + 512), dim=1)
        expected = (expected + offset * 128).to(tensor.dtype).view(1, 128, 1, 2, 1)
        actual = tensor[:, :, :, :2, :]
        torch.testing.assert_close(actual.cpu(), expected.expand_as(actual).cpu(), rtol=0, atol=0)


@pytest.mark.parametrize(
    "invalid",
    ["width", "parent_dtype", "parent_device", "parent_shape", "history", "table", "pool_bank"],
)
def test_bound_dispatch_rechecks_step_inputs(monkeypatch: pytest.MonkeyPatch, invalid: str) -> None:
    context = _context(1, torch.float16)
    fallback: Any = Mock()
    native: Any = Mock(side_effect=AssertionError("invalid step must not mutate the native pools"))
    monkeypatch.setattr(beam_ops, "is_available", lambda: True)
    monkeypatch.setattr(reorder_module, "reorder_stage_kv", fallback)
    monkeypatch.setattr(beam_ops, "select_unshared_kv", native)
    reorder = reorder_module.bind_npu_dynamic_kv_reorder(context, (0,))
    assert reorder is not fallback
    width, history = 128, 1
    parents = torch.zeros((1, width), dtype=torch.int64, device="npu")
    if invalid == "width":
        width = 64
        parents = parents[:, :width]
    elif invalid == "parent_dtype":
        parents = parents.to(torch.float32)
    elif invalid == "parent_device":
        parents = parents.cpu()
    elif invalid == "parent_shape":
        parents = parents.squeeze(0)
    elif invalid == "history":
        history = context.max_decode_steps + 1
    elif invalid == "table":
        context.xllm_block_table_buf = context.xllm_block_table_buf.to(torch.int64)
    else:
        context.pools = list(context.pools)

    reorder(context, width, width, parents, history)

    fallback.assert_called_once_with(context, width, width, parents, history)
    native.assert_not_called()


@pytest.mark.parametrize("batch", [1, 4])
@pytest.mark.parametrize("width", [1, 2, 3, 7, 8, 16, 32, 64, 256])
def test_unverified_full_width_keeps_original_gather(
    monkeypatch: pytest.MonkeyPatch, batch: int, width: int
) -> None:
    context = _context(batch, torch.bfloat16, width)
    parents = torch.zeros((batch, width), dtype=torch.int64, device="npu")
    fallback: Any = Mock()
    native: Any = Mock(side_effect=AssertionError("unverified native width"))
    monkeypatch.setattr(reorder_module, "reorder_stage_kv", fallback)
    monkeypatch.setattr(beam_ops, "is_available", lambda: True)
    monkeypatch.setattr(beam_ops, "select_unshared_kv", native)
    reorder = reorder_module.bind_npu_dynamic_kv_reorder(context, tuple(range(batch)))
    reorder(context, width, width, parents, 1)
    fallback.assert_called_once_with(context, width, width, parents, 1)
    native.assert_not_called()


def test_partial_native_write_propagates_without_gather_retry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    context = _context(1, torch.bfloat16)
    failure = RuntimeError("injected partial native reorder write")
    fallback: Any = Mock(side_effect=AssertionError("unsafe native retry"))
    monkeypatch.setattr(reorder_module, "reorder_stage_kv", fallback)
    monkeypatch.setattr(beam_ops, "is_available", lambda: True)

    def native(*args: Any) -> None:
        context.pools[0].unshared_key[0, 0].fill_(37)
        raise failure

    monkeypatch.setattr(beam_ops, "select_unshared_kv", native)
    reorder = reorder_module.bind_npu_dynamic_kv_reorder(context, (0,))
    with pytest.raises(RuntimeError) as caught:
        reorder(context, 128, 128, torch.zeros((1, 128), dtype=torch.int64, device="npu"), 1)
    assert caught.value is failure
    assert context.pools[0].unshared_key[0, 0].eq(37).all().item()
    fallback.assert_not_called()
