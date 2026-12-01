# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
# mypy: disable-error-code="misc"
"""NPU dynamic Beam KV reorder admission, delegation, and selection."""

from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import pytest
import torch

from vllm_gr.constraints.backend import ConstraintOutput
from vllm_gr.ops.npu import beam_ops
from vllm_gr.ops.npu.kv_reorder_layout import (
    fits_select_unshared_kv_tile,
    prepare_select_unshared_kv_pools,
)
from vllm_gr.v1.beam.attention_pool import BeamAttentionPool
from vllm_gr.v1.beam.dynamic_width import DynamicBeamState, reorder_stage_kv
from vllm_gr.v1.worker.npu import dynamic_kv_reorder as reorder_module

pytestmark = [pytest.mark.cpu_test, pytest.mark.l1]


def _context(batch: int, width: int = 4) -> Any:
    return SimpleNamespace(
        max_batch=batch,
        max_beams=width,
        max_decode_steps=3,
        pools=[BeamAttentionPool(batch, width, 1, 3, 2, torch.device("cpu"), torch.float16)],
        decode_mode="xllm",
        xllm_block_table_buf=torch.arange(batch, dtype=torch.int32),
    )


def _geometry_context(heads: int, capacity: int, head_dim: int) -> Any:
    shape = (1, 128, heads, capacity, head_dim)
    return SimpleNamespace(
        max_batch=1,
        max_beams=128,
        max_decode_steps=capacity,
        xllm_block_table_buf=torch.empty(1, dtype=torch.int32, device="meta"),
        pools=[
            SimpleNamespace(
                unshared_key=torch.empty(shape, dtype=torch.float16, device="meta"),
                unshared_value=torch.empty(shape, dtype=torch.float16, device="meta"),
            )
            for _ in range(2)
        ],
    )


@pytest.mark.parametrize(
    "heads,capacity,head_dim,eligible",
    [
        (126, 3, 128, True),
        (127, 3, 128, False),
        (128, 3, 128, False),
        (76, 5, 128, True),  # Exactly 95 KiB per K/V tile.
        (77, 5, 128, False),
        (63, 6, 128, True),
        (64, 6, 128, False),
        (1, 1, 48641, False),  # Native tiling would compute zero heads.
        (0, 3, 128, False),
        (2, 0, 128, False),
        (2, 3, 0, False),
    ],
)
def test_native_geometry_uses_the_physical_suffix_capacity(
    heads: int, capacity: int, head_dim: int, eligible: bool
) -> None:
    assert fits_select_unshared_kv_tile(heads, capacity, head_dim) is eligible


@pytest.mark.parametrize("heads,capacity", [(127, 3), (128, 3), (77, 5), (64, 6)])
def test_oversized_native_geometry_delegates_before_native_dispatch(
    monkeypatch: pytest.MonkeyPatch, heads: int, capacity: int
) -> None:
    context = _geometry_context(heads, capacity, 128)
    monkeypatch.setattr(reorder_module, "_can_bind_native", lambda *args: True)
    native: Any = Mock(side_effect=AssertionError("unsafe native buffer must not be used"))
    fallback: Any = Mock()
    monkeypatch.setattr(beam_ops, "select_unshared_kv", native)
    monkeypatch.setattr(beam_ops, "is_available", lambda: True)
    monkeypatch.setattr(reorder_module, "reorder_stage_kv", fallback)
    parents = torch.zeros((1, 128), dtype=torch.int64)

    # A single valid history position must not hide an oversized physical T.
    reorder = reorder_module.bind_npu_dynamic_kv_reorder(context, (0,))
    assert reorder is fallback
    reorder(context, 128, 128, parents, 1)

    fallback.assert_called_once_with(context, 128, 128, parents, 1)
    native.assert_not_called()


@pytest.mark.parametrize(
    "invalid", ["shape", "value_shape", "dtype", "device", "strided", "capacity"]
)
def test_native_geometry_does_not_reuse_first_layer_tiling_for_incompatible_pools(
    invalid: str,
) -> None:
    context = _geometry_context(2, 3, 128)
    last = context.pools[-1]
    reference = last.unshared_key
    if invalid in ("shape", "value_shape"):
        name = "unshared_key" if invalid == "shape" else "unshared_value"
        setattr(last, name, torch.empty((1, 128, 3, 3, 128), device="meta", dtype=torch.float16))
    elif invalid == "dtype":
        last.unshared_value = reference.to(dtype=torch.bfloat16)
    elif invalid == "device":
        last.unshared_value = torch.empty(reference.shape, dtype=reference.dtype)
    elif invalid == "strided":
        last.unshared_value = torch.empty((1, 128, 2, 3, 256), device="meta", dtype=torch.float16)[
            ..., ::2
        ]
    else:
        context.max_decode_steps = 2

    assert (
        prepare_select_unshared_kv_pools(
            context.pools,
            batch=1,
            width=128,
            capacity=context.max_decode_steps,
            device=torch.device("meta"),
        )
        is None
    )


@pytest.mark.parametrize("batch", [1, 4])
def test_optional_reorder_keeps_default_shared_selection_and_state(batch: int) -> None:
    default_context, callback_context = _context(batch), _context(batch)
    default = DynamicBeamState(default_context, batch, 3)
    callback: Any = Mock(wraps=reorder_stage_kv)
    specialized = DynamicBeamState(callback_context, batch, 3, kv_reorder=callback)
    prefill = ConstraintOutput(
        torch.arange(4, dtype=torch.int32).repeat(batch, 1),
        -torch.arange(1, 5, dtype=torch.float32).repeat(batch, 1),
        torch.ones((batch, 4), dtype=torch.bool),
    )
    for state in (default, specialized):
        state.initialize(prefill, 4)
    for stage in (1, 2):
        candidates = ConstraintOutput(
            torch.arange(8 * batch, dtype=torch.int32).reshape(4 * batch, 2),
            -torch.arange(1, 8 * batch + 1, dtype=torch.float32).reshape(4 * batch, 2) / 32,
            torch.ones((4 * batch, 2), dtype=torch.bool),
        )
        expected = default.select(candidates, 4, 4, stage, is_last=stage == 2)
        actual = specialized.select(candidates, 4, 4, stage, is_last=stage == 2)
        for name in expected:
            torch.testing.assert_close(actual[name], expected[name], rtol=0, atol=0)
    callback.assert_called_once()
    assert callback.call_args.args[:3] == (callback_context, 4, 4)
    assert callback.call_args.kwargs == {"history_steps": 1}
    assert default._kv_reorder is reorder_stage_kv


@pytest.mark.parametrize("batch", [1, 4])
def test_bound_reorder_reuses_native_pool_lists_and_matches_duplicate_parent_counts(
    monkeypatch: pytest.MonkeyPatch, batch: int
) -> None:
    context = _context(batch, width=128)
    parents = torch.arange(128, dtype=torch.int64).repeat(batch, 1)
    parents[:, 1] = 0
    monkeypatch.setattr(reorder_module, "_can_bind_native", lambda *args: True)
    monkeypatch.setattr(beam_ops, "is_available", lambda: True)
    native: Any = Mock()
    fallback: Any = Mock(side_effect=AssertionError("qualified native dispatch must not gather"))
    monkeypatch.setattr(beam_ops, "select_unshared_kv", native)
    monkeypatch.setattr(reorder_module, "reorder_stage_kv", fallback)

    reorder = reorder_module.bind_npu_dynamic_kv_reorder(context, tuple(range(batch)))
    reorder(context, 128, 128, parents, 1)
    reorder(context, 128, 128, parents, 2)

    first, second = native.call_args_list
    assert first.args[1] is second.args[1] and first.args[2] is second.args[2]
    assert first.args[1][0] is context.pools[0].unshared_key
    assert first.args[2][0] is context.pools[0].unshared_value
    for step, call in enumerate((first, second), start=1):
        args = call.args
        assert args[0].dtype == torch.int32
        assert args[0].reshape(batch, 128).tolist() == parents.tolist()
        assert args[3] is context.xllm_block_table_buf
        assert args[4].reshape(batch, 128).tolist() == [[2, 2, *range(3, 129)]] * batch
        assert args[5:] == (step, 128, 1)
    fallback.assert_not_called()


def test_native_partial_write_error_is_not_retried(monkeypatch: pytest.MonkeyPatch) -> None:
    context = _context(1, width=128)
    failure = RuntimeError("injected partial native write")
    fallback: Any = Mock(side_effect=AssertionError("must not retry modified KV"))
    monkeypatch.setattr(reorder_module, "_can_bind_native", lambda *args: True)
    monkeypatch.setattr(beam_ops, "is_available", lambda: True)
    monkeypatch.setattr(reorder_module, "reorder_stage_kv", fallback)

    def native(*args: Any) -> None:
        context.pools[0].unshared_key[0, 0].fill_(23)
        raise failure

    monkeypatch.setattr(beam_ops, "select_unshared_kv", native)
    reorder = reorder_module.bind_npu_dynamic_kv_reorder(context, (0,))
    with pytest.raises(RuntimeError) as caught:
        reorder(context, 128, 128, torch.zeros((1, 128), dtype=torch.int64), 1)
    assert caught.value is failure
    assert context.pools[0].unshared_key[0, 0].eq(23).all()
    fallback.assert_not_called()


def test_unqualified_and_unavailable_dispatch_use_existing_gather(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    context = _context(1, width=128)
    parents = torch.zeros((1, 128), dtype=torch.int64)
    fallback: Any = Mock()
    native: Any = Mock(side_effect=AssertionError("native must not start"))
    monkeypatch.setattr(reorder_module, "reorder_stage_kv", fallback)
    monkeypatch.setattr(beam_ops, "select_unshared_kv", native)
    # CPU contexts are unqualified even when the extension exists.
    monkeypatch.setattr(beam_ops, "is_available", lambda: True)
    reorder = reorder_module.bind_npu_dynamic_kv_reorder(context, (0,))
    reorder(context, 128, 128, parents, 1)
    fallback.assert_called_once_with(context, 128, 128, parents, 1)
    fallback.reset_mock()
    # A qualified NPU layout still needs the native extension before mutation.
    monkeypatch.setattr(reorder_module, "_can_bind_native", lambda *args: True)
    monkeypatch.setattr(beam_ops, "is_available", lambda: False)
    reorder = reorder_module.bind_npu_dynamic_kv_reorder(context, (0,))
    reorder(context, 128, 128, parents, 1)
    fallback.assert_called_once_with(context, 128, 128, parents, 1)
    native.assert_not_called()
