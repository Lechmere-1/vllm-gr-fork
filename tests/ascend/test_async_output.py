# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Native async Beam terminal output, transfer slot ownership and columns."""

from __future__ import annotations

from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import pytest
import torch


def _execution(device: str) -> tuple[Any, list[bool]]:
    pytest.importorskip("vllm")
    from vllm_gr.platforms.npu.gr import output
    from vllm_gr.platforms.npu.gr.beam.runner import AscendBeamExecution

    sync = []
    runner = SimpleNamespace(
        device=torch.device(device), requests={}, synchronize=lambda: sync.append(True)
    )
    return AscendBeamExecution(
        runner, SimpleNamespace(beam_sid_stage_vocab=False), {}, output_handler=output
    ), sync


def _enqueue(
    execution: Any,
    *,
    name: str = "batch",
    generation: int = 1,
    offset: int = 0,
    include_parents: bool = True,
    emptied: bool | None = None,
) -> tuple[Any, torch.Tensor, torch.Tensor, torch.Tensor]:
    from vllm_ascend_native.beam.state import BeamState
    from vllm_gr.v1.beam.batch_contracts import BeamOutputOptions
    from vllm_gr.v1.beam.dispatch import GRDeviceStateRef
    from vllm_gr.v1.worker.outputs import GRModelRunnerOutput

    width, steps = 128, 3
    tokens = (
        torch.arange(width * steps, dtype=torch.int32).reshape(1, width, steps) + 16777217 + offset
    )
    scores = -torch.arange(width, dtype=torch.float32).reshape(1, width) / 16
    parents = (
        torch.arange(width, dtype=torch.long).reshape(1, width, 1).expand(1, width, steps).clone()
    )
    valid = torch.ones((1, width), dtype=torch.bool)
    valid[0, -1] = False
    if emptied is not None:
        valid.zero_()
    device = execution.runner.device
    execution.session = SimpleNamespace(session_id=name)
    execution.owner_generation = generation
    execution.request_ids = (name,)
    execution.runner.requests[name] = object()
    execution.beams = BeamState(
        tokens.to(device), scores.to(device), parents.to(device), valid.to(device)
    )
    metadata = SimpleNamespace(
        session_id=name,
        dispatch_id=2,
        stage_index=2,
        owner_generation=generation,
        is_last_stage=True,
        output_device_state=GRDeviceStateRef(name, 2),
        beam_params=SimpleNamespace(max_tokens=steps, ignore_stop_tokens=True, stop_token_ids=()),
        output_options=BeamOutputOptions(width, False, True, include_parents),
    )
    view = SimpleNamespace(request_ids=(name,))
    status = None if emptied is None else torch.tensor([emptied], device=device)
    output = execution._terminal(metadata, view, GRModelRunnerOutput.logical((name,)), status)
    return output, tokens[0, :-1], scores[0, :-1], parents[0, :-1]


def _assert_output(
    output: Any, name: str, expected: Sequence[torch.Tensor], include_parents: bool = True
) -> Any:
    from vllm_gr.v1.beam.batch_contracts import BeamSequenceColumns, sequence_columns

    receipt = output.gr_worker_results[name]
    assert receipt.finished and receipt.resources_released
    terminal = receipt.terminal_result
    assert terminal.failure is None
    columns = terminal.output.items[0].sequences
    assert isinstance(columns, BeamSequenceColumns)
    assert (columns.count, columns.steps) == (127, 3)
    tokens, scores, parents = sequence_columns(columns)
    assert tokens.tolist() == expected[0].tolist()
    assert scores.tolist() == expected[1].tolist()
    if include_parents:
        assert parents.tolist() == expected[2].tolist()
    else:
        assert parents is None
    return columns


@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.cpu_test  # type: ignore[misc]
def test_terminal_receipt_waits_for_event_and_owns_columns(monkeypatch: pytest.MonkeyPatch) -> None:
    from vllm.v1.outputs import AsyncModelRunnerOutput

    execution, sync = _execution("cpu")
    waited = []
    monkeypatch.setattr(
        execution,
        "_copy_terminal",
        lambda packed: (packed.clone(), SimpleNamespace(synchronize=lambda: waited.append(True))),
    )
    pending, *expected = _enqueue(execution, include_parents=False)
    assert isinstance(pending, AsyncModelRunnerOutput)
    assert pending.get_kv_connector_output() is None
    assert not waited and not sync and execution.session is not None
    assert not hasattr(pending._model_output, "gr_worker_results")
    with pytest.raises(RuntimeError, match="terminal output must be consumed"):
        execution.execute(SimpleNamespace())
    with pytest.raises(RuntimeError, match="retirement frame"):
        execution.cancel_finished(["batch"])
    with pytest.raises(RuntimeError, match="drained"):
        execution.assert_drained()
    output = pending.get_output()
    _assert_output(output, "batch", expected, include_parents=False)
    assert pending.get_output() is output
    assert waited == [True] and not sync
    execution.assert_drained()
    assert not execution.runner.requests


@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.cpu_test  # type: ignore[misc]
def test_retirement_drains_async_owner_once(monkeypatch: pytest.MonkeyPatch) -> None:
    from vllm_gr.v1.beam.dispatch import GRRetireMetadata

    execution, sync = _execution("cpu")
    waited = []
    monkeypatch.setattr(
        execution,
        "_copy_terminal",
        lambda packed: (packed.clone(), SimpleNamespace(synchronize=lambda: waited.append(True))),
    )
    pending, *expected = _enqueue(execution)

    def frame(generation: int) -> SimpleNamespace:
        return SimpleNamespace(
            total_num_scheduled_tokens=0,
            gr_retire_metadata=GRRetireMetadata("batch", generation, 5),
        )

    with pytest.raises(ValueError, match="owner generation"):
        execution.retire(frame(2))
    assert not waited and execution.session is not None
    assert execution.retire(frame(1)).gr_retire_result.released
    _assert_output(pending.get_output(), "batch", expected)
    assert waited == [True] and not sync
    execution.assert_drained()


@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.cpu_test  # type: ignore[misc]
def test_failed_async_event_does_not_report_release(monkeypatch: pytest.MonkeyPatch) -> None:
    execution, sync = _execution("cpu")
    complete = Mock(wraps=execution._complete_terminal)
    monkeypatch.setattr(execution, "_complete_terminal", complete)

    def fail() -> None:
        raise RuntimeError("injected D2H event failure")

    monkeypatch.setattr(
        execution,
        "_copy_terminal",
        lambda packed: (packed.clone(), SimpleNamespace(synchronize=fail)),
    )
    pending, *_ = _enqueue(execution)
    for _ in range(2):
        with pytest.raises(RuntimeError, match="D2H event failure"):
            pending.get_output()
    assert execution._failed and execution._terminal_pending is pending
    complete.assert_not_called()
    assert execution.session is not None and execution.runner.requests
    assert pending._source is not None and not sync
    assert not hasattr(pending._model_output, "gr_worker_results")


@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.cpu_test  # type: ignore[misc]
def test_host_conversion_failure_still_fences_owner(monkeypatch: pytest.MonkeyPatch) -> None:
    execution, sync = _execution("cpu")
    complete = Mock(wraps=execution._complete_terminal)
    monkeypatch.setattr(execution, "_complete_terminal", complete)
    waited = []
    monkeypatch.setattr(
        execution,
        "_copy_terminal",
        lambda packed: (packed.clone(), SimpleNamespace(synchronize=lambda: waited.append(True))),
    )

    def fail(*args: Any) -> None:
        raise ValueError("injected host conversion failure")

    monkeypatch.setattr(execution.output_handler, "format_terminal", fail)
    pending, *_ = _enqueue(execution)
    for _ in range(2):
        with pytest.raises(ValueError, match="host conversion failure"):
            pending.get_output()
    complete.assert_called_once_with(pending)
    assert waited == [True] and not sync
    assert not hasattr(pending._model_output, "gr_worker_results")
    execution.assert_drained()
    assert pending._source is None


@pytest.mark.l2  # type: ignore[misc]
@pytest.mark.npu_test  # type: ignore[misc]
def test_real_npu_pinned_copy_event_and_slot_reuse() -> None:
    pytest.importorskip("torch_npu")
    if not torch.npu.is_available():
        pytest.skip("No usable Ascend NPU")
    execution, sync = _execution("npu:0")
    pending, *expected = _enqueue(execution)
    host = execution._terminal_host_buffer
    assert host.device.type == "cpu" and host.is_pinned()
    assert execution._terminal_pending is pending
    pointer = host.data_ptr()
    with ThreadPoolExecutor(max_workers=1) as pool:
        first = pool.submit(pending.get_output).result(timeout=30)
        columns = _assert_output(first, "batch", expected)
        immutable = columns.token_ids
        pending2, *expected2 = _enqueue(execution, name="next", generation=2, offset=1000)
        assert execution._terminal_host_buffer.data_ptr() == pointer
        second = pool.submit(pending2.get_output).result(timeout=30)
        _assert_output(second, "next", expected2)
    assert (
        columns.token_ids == immutable
        and columns.token_ids
        != second.gr_worker_results["next"].terminal_result.output.items[0].sequences.token_ids
    )
    assert not sync
    execution.assert_drained()
    execution.close()


@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.cpu_test  # type: ignore[misc]
def test_logical_output_preserves_request_rows() -> None:
    pytest.importorskip("vllm")
    from vllm_gr.v1.worker.outputs import GRModelRunnerOutput

    output = GRModelRunnerOutput.logical(iter(["a", "b"]))
    assert output.req_ids == ["a", "b"]
    assert output.sampled_token_ids == [[0], [0]]
    rejected = GRModelRunnerOutput.logical(output.req_ids, rejected=True)
    assert rejected.sampled_token_ids == [[], []]
    assert GRModelRunnerOutput.logical().sampled_token_ids == []


@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.cpu_test  # type: ignore[misc]
def test_empty_excluded_prompt_is_distinct_from_no_valid_beams() -> None:
    from vllm_gr.platforms.npu.gr.output import format_terminal
    from vllm_gr.v1.beam.batch_contracts import BeamOutputOptions

    metadata = SimpleNamespace(
        session_id="two-prompts",
        output_options=BeamOutputOptions(1, False, True, False),
        beam_params=SimpleNamespace(ignore_stop_tokens=True),
    )
    payload = torch.zeros((2, 1, 5), dtype=torch.int32)
    payload[0, 0, -1] = 1
    args = (payload, metadata, ("a", "b"), 3)
    payload[1, 0, -1] = -1
    failure = format_terminal(*args).failure
    assert failure.code == "excluded_sids_emptied_prompt"
    assert failure.item_index == 1 and "prompt 1" in failure.message
    payload[0, 0, -1] = 0
    failure = format_terminal(*args).failure
    assert failure.code == "excluded_sids_emptied_prompt"
    assert failure.item_index == 1
    payload[0, 0, -1] = 1
    payload[1, 0, -1] = 0
    assert format_terminal(*args).failure.code == "no_valid_beams"


@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.cpu_test  # type: ignore[misc]
@pytest.mark.parametrize("emptied", [True, False])  # type: ignore[misc]
def test_empty_prompt_releases_session_exclusions(
    monkeypatch: pytest.MonkeyPatch, emptied: bool
) -> None:
    from vllm_gr.platforms.npu.gr.beam.sid_exclusions import SidExclusions

    execution, _ = _execution("cpu")
    monkeypatch.setattr(
        execution,
        "_copy_terminal",
        lambda packed: (packed.clone(), SimpleNamespace(synchronize=lambda: None)),
    )
    key = torch.zeros((1, 1), dtype=torch.long)
    execution._exclusions = SidExclusions(key, key, (1,))
    pending, *_ = _enqueue(execution, emptied=emptied)
    receipt = pending.get_output().gr_worker_results["batch"]
    assert receipt.terminal_result.failure.code == (
        "excluded_sids_emptied_prompt" if emptied else "no_valid_beams"
    )
    assert receipt.resources_released and execution._exclusions is None
    execution.assert_drained()
    following, *expected = _enqueue(execution, name="next", generation=2)
    _assert_output(following.get_output(), "next", expected)
    execution.assert_drained()
