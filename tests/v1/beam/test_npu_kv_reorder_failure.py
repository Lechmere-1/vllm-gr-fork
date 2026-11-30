# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Host fault injection for NPU in-place Beam KV reorder dispatch."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest
import torch

from vllm_gr.ops.npu import beam_ops
from vllm_gr.v1.worker.npu import beam_decision

pytestmark = [pytest.mark.cpu_test, pytest.mark.l2]


class _NPUParentView:
    """Select NPU dispatch while the fake native operator uses host tensors."""

    def __init__(self, tensor: torch.Tensor) -> None:
        self.tensor = tensor
        self.device = SimpleNamespace(type="npu")
        self.shape = tensor.shape

    def numel(self) -> int:
        return int(self.tensor.numel())

    def contiguous(self) -> torch.Tensor:
        return self.tensor.contiguous()

    def reshape(self, *shape: int) -> torch.Tensor:
        return self.tensor.reshape(*shape)

    def __getitem__(self, index: int) -> _NPUParentView:
        return _NPUParentView(self.tensor[index])


def _setup(
    batch: int, pool_width: int = 4
) -> tuple[Any, tuple[Any, ...], _NPUParentView, torch.Tensor, list[int]]:
    width = 4
    keys = torch.arange(batch * pool_width).reshape(batch, pool_width, 1, 1, 1)
    context = SimpleNamespace(
        pools=[
            SimpleNamespace(
                unshared_key=keys,
                unshared_value=keys + 100,
            )
        ],
        xllm_block_table_buf=torch.arange(batch, dtype=torch.int32),
    )
    fallback_slots: list[int] = []

    def make_session(slot: int) -> Any:
        state = SimpleNamespace(decode_step=0)

        def step_complete(_parents: Any, *, layout_prevalidated: bool) -> None:
            assert layout_prevalidated
            fallback_slots.append(slot)
            state.decode_step += 1

        return SimpleNamespace(
            context=context, slot=slot, beam_width=width, _state=state, step_complete=step_complete
        )

    sessions = tuple(make_session(slot) for slot in range(batch))
    parents = torch.tensor([[0, 0, 1, 1]], dtype=torch.int32).expand(batch, -1).clone()
    prefix = torch.tensor([[2, 4, 4, 4]], dtype=torch.int32).expand(batch, -1).clone()
    batch_view = SimpleNamespace(context=context, beam_width=width)
    return batch_view, sessions, _NPUParentView(parents), prefix, fallback_slots


def _reorder(batch_view: Any, sessions: tuple[Any, ...], parents: Any, prefix: Any) -> None:
    if len(sessions) == 1:
        beam_decision._reorder_kv_same_step(sessions[0], parents[0], prefix[0])
    else:
        beam_decision._reorder_kv_batch_same_step(batch_view, sessions, parents, prefix)


@pytest.mark.parametrize("batch", [1, 4])  # type: ignore[misc]
def test_native_reorder_partial_failure_is_not_retried(
    monkeypatch: pytest.MonkeyPatch, batch: int
) -> None:
    """Once a native call mutates KV, propagate its error without advancing."""
    batch_view, sessions, parents, prefix, fallback_slots = _setup(batch)
    failure = RuntimeError("injected failure after partial KV writes")
    calls = []

    def partial_write_then_fail(*args: Any) -> None:
        calls.append(args)
        args[1][0][0, :2].fill_(-1)
        raise failure

    monkeypatch.setattr(beam_ops, "is_available", lambda: True)
    monkeypatch.setattr(beam_ops, "select_unshared_kv", partial_write_then_fail)
    with pytest.raises(RuntimeError) as error:
        _reorder(batch_view, sessions, parents, prefix)

    assert error.value is failure
    assert len(calls) == 1
    assert fallback_slots == []
    assert [item._state.decode_step for item in sessions] == [0] * batch
    assert torch.equal(
        batch_view.context.pools[0].unshared_key[0, :2], torch.full((2, 1, 1, 1), -1)
    )


@pytest.mark.parametrize("batch", [1, 4])  # type: ignore[misc]
@pytest.mark.parametrize(("pool_width", "available"), [(4, False), (8, True)])  # type: ignore[misc]
def test_native_reorder_pre_dispatch_fallback(
    monkeypatch: pytest.MonkeyPatch, batch: int, pool_width: int, available: bool
) -> None:
    batch_view, sessions, parents, prefix, fallback_slots = _setup(batch, pool_width)
    monkeypatch.setattr(beam_ops, "is_available", lambda: available)

    def unexpected_native_call(*_args: Any) -> None:
        pytest.fail("an ineligible native reorder must not be invoked")

    monkeypatch.setattr(beam_ops, "select_unshared_kv", unexpected_native_call)
    _reorder(batch_view, sessions, parents, prefix)
    assert fallback_slots == list(range(batch))
    assert [item._state.decode_step for item in sessions] == [1] * batch


@pytest.mark.parametrize("batch", [1, 4])  # type: ignore[misc]
def test_native_reorder_success_advances_once(monkeypatch: pytest.MonkeyPatch, batch: int) -> None:
    batch_view, sessions, parents, prefix, fallback_slots = _setup(batch)
    calls = []

    def native_reorder(*args: Any) -> None:
        calls.append(args)
        parent = args[0].reshape(batch, 4).to(torch.int64)
        for tensors in args[1:3]:
            for tensor in tensors:
                tensor.copy_(tensor.gather(1, parent[:, :, None, None, None]))

    original = batch_view.context.pools[0].unshared_key.clone()
    monkeypatch.setattr(beam_ops, "is_available", lambda: True)
    monkeypatch.setattr(beam_ops, "select_unshared_kv", native_reorder)
    _reorder(batch_view, sessions, parents, prefix)
    assert len(calls) == 1
    assert fallback_slots == []
    assert [item._state.decode_step for item in sessions] == [1] * batch
    expected = original[:, [0, 0, 1, 1]]
    assert torch.equal(batch_view.context.pools[0].unshared_key, expected)
    assert torch.equal(batch_view.context.pools[0].unshared_value, expected + 100)
