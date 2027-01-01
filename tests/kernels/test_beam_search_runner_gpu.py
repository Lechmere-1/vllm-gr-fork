# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Cross-step acceptance tests using real CUDA ops and an independent CPU oracle."""

from __future__ import annotations

import json
import os
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import triton
import triton.language as tl
from numpy.typing import NDArray

from tests.kernels.beam_runner_test_utils import make_request_runner as _runtime
from vllm_gr.ops.cuda.beam_kv_reorder import (
    _select_kv_gather_kernel,
    _select_kv_scatter_kernel,
)
from vllm_gr.ops.cuda.beam_selection import (
    _hierarchical_topk_out,
    allocate_beam_selection_scratch,
)
from vllm_gr.ops.cuda.beam_state import (
    ERROR_ALREADY_INITIALIZED,
    ERROR_CAPACITY,
    ERROR_INVALID_CANDIDATE,
    ERROR_NO_CANDIDATES,
    ERROR_NOT_INITIALIZED,
    FINISH_LENGTH,
    FINISH_STOP,
    _pack_final_beams_kernel,
    _validate_step_kernel,
)
from vllm_gr.v1.beam.batch_contracts import (
    BeamBatchParams,
    BeamOutputOptions,
    materialize_beam_result,
)
from vllm_gr.v1.beam.cpu_reference import (
    normalize_constraint_candidates,
    select_initial_beams,
    select_next_beams,
)
from vllm_gr.v1.beam.session import BeamSearchSession
from vllm_gr.v1.worker.cuda.beam_final_output import GPUBeamFinalOutput, _PayloadLayout
from vllm_gr.v1.worker.cuda.beam_search_runner import BeamSearchRunner

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
# Test fixtures and Triton DSL functions intentionally use untyped values.
# mypy: disable-error-code="misc,no-untyped-def,no-untyped-call"


def _gpu(tokens, scores, mask=None):
    tokens = np.asarray(tokens, dtype=np.int32)
    scores = np.asarray(scores, dtype=np.float32)
    mask = np.ones(tokens.shape, dtype=bool) if mask is None else np.asarray(mask, dtype=bool)
    return tuple(torch.tensor(x, device="cuda") for x in (tokens, scores, mask))


def _cpu_candidates(tokens, scores, mask, active):
    # CPU reference accepts only active physical rows. No GPU output is read.
    return (
        normalize_constraint_candidates(
            item_index=0,
            parent_beam_indices=np.arange(active, dtype=np.int64),
            token_ids=np.asarray(tokens, dtype=np.int64)[:active],
            logprobs=np.asarray(scores, dtype=np.float32)[:active],
            valid_mask=np.asarray(mask, dtype=bool)[:active],
        ),
    )


def _completed(state, index=0):
    count = int(state.num_completed[index].cpu())
    names = ("token_ids", "scores", "parent_ids", "lengths", "finish_reasons", "tie_break_indices")
    columns = [getattr(state, "completed_" + name)[index, :count].cpu().tolist() for name in names]
    history_tokens = state.history_token_ids[index].cpu().tolist()
    history_parents = state.history_parent_ids[index].cpu().tolist()
    result = []
    for token, score, parent, length, reason, tie in zip(*columns):
        tokens, parents = [token], [parent]
        row = parent
        for depth in range(length - 2, -1, -1):
            tokens.append(history_tokens[depth][row])
            parent = history_parents[depth][row]
            parents.append(parent)
            row = parent
        result.append((tuple(reversed(tokens)), score, tuple(reversed(parents)), reason, tie))
    return result


@triton.jit
def _write_test_kv(
    key,
    value,
    step_ptr,
    active,
    finished,
    WIDTH: tl.constexpr,
    STEPS: tl.constexpr,
    LAYER: tl.constexpr,
):
    row = tl.program_id(0)
    d = tl.arange(0, 8)
    step = tl.load(step_ptr)
    live = tl.load(active + row) & ~tl.load(finished) & (step < STEPS)
    offset = row * STEPS * 8 + step * 8 + d
    number = (LAYER * 100 + step * 20 + row * 8 + d).to(tl.float32)
    tl.store(key + offset, number, mask=live)
    tl.store(value + offset, -number, mask=live)


def _write_kv(runner: BeamSearchRunner) -> None:
    s = runner._state
    for layer, pool in enumerate(runner.session.pools):
        _write_test_kv[(runner.state.beam_width,)](
            pool.unshared_key[runner.session.slot],
            pool.unshared_value[runner.session.slot],
            s["num_decode_steps"],
            s["active_mask"],
            s["is_finished"],
            WIDTH=runner.state.beam_width,
            STEPS=pool.max_decode_steps,
            LAYER=layer,
        )


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_continuous_decode_without_intermediate_readback(dtype):
    runner = _runtime(dtype=dtype, stops=(99,), physical_steps=9)
    width = 4
    rng = np.random.default_rng(812)
    initial = ([[10, 99, 12, 13]], [[-0.4, -0.1, -0.2, -0.3]], [[True] * width])
    data = []
    for step in range(4):
        tokens: NDArray[np.int64] = np.arange(16).reshape(4, 4) + 100 + 20 * step
        tokens[0, 1] = 99
        scores = rng.integers(-10, 0, size=(4, 4)).astype(np.float32) / 8
        mask: NDArray[np.bool_] = np.ones((4, 4), dtype=bool)
        if step == 0:
            mask[:, 2:] = False
        data.append((tokens, scores, mask))
    # Inputs are allocated before any execution, and the CPU oracle uses only
    # its own state. All GPU results are compared after the entire chain.
    device_inputs = [_gpu(*entry) for entry in (initial, *data)]
    reference = select_initial_beams(
        _cpu_candidates(*initial, 1), beam_width=4, stop_token_ids=(99,)
    )
    expected_kv: list[NDArray[np.float32]] = [
        np.zeros((4, 9, 8), dtype=np.float32) for _ in range(2)
    ]
    runner.initialize_from_prefill(*device_inputs[0])
    for step, (host_input, device_input) in enumerate(zip(data, device_inputs[1:])):
        active = reference.items[0].num_active_beams
        for layer in range(2):
            expected_kv[layer][:active, step] = (
                layer * 100 + step * 20 + np.arange(active)[:, None] * 8 + np.arange(8)
            )
        reference = select_next_beams(
            reference, _cpu_candidates(*host_input, active), stop_token_ids=(99,)
        )
        parents = [
            beam.parent_beam_indices[-1] for beam in reference.items[0].beams if beam.is_active
        ]
        for layer in range(2):
            expected_kv[layer][: len(parents), : step + 1] = expected_kv[layer][
                parents, : step + 1
            ].copy()
        _write_kv(runner)
        runner.advance(*device_input)
    state = runner.state
    assert state.error_code.cpu().item() == 0
    assert state.num_generated_tokens.cpu().item() == 5
    assert state.num_decode_steps.cpu().item() == 4
    beams = reference.items[0].beams
    for row, beam in enumerate(beams):
        assert state.active_mask[0, row].cpu().item() == beam.is_active
        if beam.is_active:
            assert tuple(state.sequence[0, row, :5].cpu().tolist()) == beam.token_ids
            assert state.beam_scores[0, row].cpu().item() == beam.cumulative_logprob
    completed = _completed(state)
    assert len(completed) == len(reference.items[0].completed_beams)
    for actual, expected in zip(completed, reference.items[0].completed_beams):
        assert actual == (
            expected.token_ids,
            expected.cumulative_logprob,
            expected.parent_beam_indices,
            FINISH_STOP,
            expected.tie_break_index,
        )
    for layer, pool in enumerate(runner.session.pools):
        np.testing.assert_array_equal(
            pool.unshared_key[0, :, 0, :4].cpu().float(), expected_kv[layer][:, :4]
        )
        np.testing.assert_array_equal(
            pool.unshared_value[0, :, 0, :4].cpu().float(), -expected_kv[layer][:, :4]
        )


@pytest.mark.parametrize("ignore", [False, True])
def test_fixed_width_masks_can_shrink_grow_and_finish(ignore):
    runner = _runtime(stops=(99,), ignore=ignore, steps=4)
    state = runner.state
    addresses = [t.data_ptr() for t in state.owned_tensors()]
    runner.initialize_from_prefill(
        *_gpu([[10, 99, -1, -1]], [[0, -1, float("nan"), 0]], [[True, True, False, False]])
    )
    assert state.num_active_beams.cpu().item() == (2 if ignore else 1)
    tokens = [[20, 21, 22, 23]] * 4
    runner.advance(*_gpu(tokens, [[-0.1, -0.2, -0.3, -0.4]] * 4))
    assert state.active_mask.shape == (1, 4)
    assert state.active_mask.cpu().all()
    runner.advance(*_gpu([[99] * 4] * 4, [[-1] * 4] * 4))
    if ignore:
        assert not state.is_finished.cpu().item()
        runner.advance(*_gpu(tokens, [[-1] * 4] * 4))
    assert state.is_finished.cpu().item()
    assert not state.active_mask.cpu().any()
    assert state.error_code.cpu().item() == 0
    completed = _completed(state)
    assert len(completed) == (16 if ignore else 17)
    assert all(c[3] == (FINISH_LENGTH if ignore else FINISH_STOP) for c in completed)
    snapshots = [t.clone() for t in (*state.owned_tensors(), state.sequence, state.beam_scores)]
    kv = [p.unshared_key.clone() for p in runner.session.pools]
    runner.advance(*_gpu([[-1] * 4] * 4, [[float("nan")] * 4] * 4))
    for actual, expected in zip(
        (*state.owned_tensors(), state.sequence, state.beam_scores), snapshots
    ):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    for pool, expected in zip(runner.session.pools, kv):
        torch.testing.assert_close(pool.unshared_key, expected)
    assert [t.data_ptr() for t in state.owned_tensors()] == addresses


def test_single_token_and_initialization_errors():
    runner = _runtime(steps=1, stops=(99,))
    initial = _gpu([[10, 99, 12, 13]], [[-0.2, -0.1, -0.3, -0.4]])
    runner.initialize_from_prefill(*initial)
    assert runner.state.is_finished.cpu().item()
    assert runner.state.num_generated_tokens.cpu().item() == 1
    assert runner.state.num_decode_steps.cpu().item() == 0
    assert [c[3] for c in _completed(runner.state)] == [
        FINISH_LENGTH,
        FINISH_STOP,
        FINISH_LENGTH,
        FINISH_LENGTH,
    ]
    snapshot = runner.state.completed_scores.clone()
    runner.initialize_from_prefill(*initial)
    assert runner.state.error_code.cpu().item() == ERROR_ALREADY_INITIALIZED
    torch.testing.assert_close(snapshot, runner.state.completed_scores)
    runner.reset()
    runner.advance(*_gpu([[1] * 4] * 4, [[0] * 4] * 4))
    assert runner.state.error_code.cpu().item() == ERROR_NOT_INITIALIZED


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("graph", [False, True])
@pytest.mark.parametrize("invalid", [False, True])
def test_finished_uninitialized_row_ignores_prefill(dtype, graph, invalid):
    runner = _runtime(steps=3, dtype=dtype, batch=2, state_index=1)
    state = runner.state
    valid = _gpu([[10, 11, 12, 13]], [[0, -1, -2, -3]])
    candidates = _gpu([[10, 11, 12, 13]], [[float("nan")] * 4]) if invalid else valid
    runner.initialize_from_prefill(*candidates)
    runner.reset()

    def initialize():
        runner.initialize_from_prefill(*candidates)

    replay = initialize
    if graph:
        captured = torch.cuda.CUDAGraph()
        with torch.cuda.graph(captured):
            initialize()
        runner.reset()
        replay = captured.replay
    state.is_finished[1] = True
    snapshot = {
        name: value.clone()
        for name, value in vars(state).items()
        if isinstance(value, torch.Tensor)
    }
    replay()
    for name, expected in snapshot.items():
        torch.testing.assert_close(getattr(state, name), expected, rtol=0, atol=0)
    runner.reset()
    runner.initialize_from_prefill(*valid)
    assert state.num_generated_tokens[1].cpu().item() == 1
    assert state.error_code[1].cpu().item() == 0
    assert state.is_initialized[1].cpu().item()


def test_invalid_values_do_not_partially_commit():
    runner = _runtime(stops=(99,))
    runner.initialize_from_prefill(*_gpu([[1, 2, 3, 4]], [[0] * 4]))
    state = runner.state
    before = [
        state.sequence.clone(),
        state.beam_scores.clone(),
        state.num_generated_tokens.clone(),
        state.completed_token_ids.clone(),
        state.num_completed.clone(),
    ]
    runner.advance(*_gpu([[99, 2, 3, 4]] * 4, [[0, 0, float("nan"), 0]] * 4))
    assert state.error_code.cpu().item() == ERROR_INVALID_CANDIDATE
    for tensor, expected in zip(
        (
            state.sequence,
            state.beam_scores,
            state.num_generated_tokens,
            state.completed_token_ids,
            state.num_completed,
        ),
        before,
    ):
        torch.testing.assert_close(tensor, expected)


@pytest.mark.parametrize("graph_mode", [False, True], ids=["eager", "graph"])
@pytest.mark.parametrize(
    "fault", ["completed_overflow", "generated_zero", "generated_limit", "decode_mismatch"]
)
def test_capacity_errors_do_not_partially_commit(fault, graph_mode):
    runner = _runtime(stops=(99,))
    state = runner.state
    prefill = _gpu([[1, 2, 3, 99]], [[-0.4, -0.2, -0.3, -0.1]])
    # A successful step must append three EOS completions and select the
    # nonidentity, duplicate parent mapping [1, 1, 1, 2] for the next KV rows.
    decode = _gpu(
        [[10, 11, 12, 99], [20, 21, 22, 99], [30, 31, 32, 99], [40, 41, 42, 99]],
        [[-5, -6, -7, 0], [0, -0.125, -0.25, 0], [-0.5, -1, -2, 0], [0, 0, 0, 0]],
    )
    kv_sources = [
        torch.arange(pool.unshared_key.numel(), dtype=pool.unshared_key.dtype, device="cuda")
        .reshape(pool.unshared_key.shape)
        .add_(layer * 512)
        for layer, pool in enumerate(runner.session.pools)
    ]

    def seed():
        runner.reset()
        runner.initialize_from_prefill(*prefill)
        # Model-side KV writes precede advance. The graph under test contains
        # only postprocessing, so its failure must preserve this entire pool.
        for pool, source in zip(runner.session.pools, kv_sources):
            pool.unshared_key.copy_(source)
            pool.unshared_value.copy_(-source)

    graph = None
    if graph_mode:
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            seed()
            runner.advance(*decode)
            seed()
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            runner.advance(*decode)
        torch.cuda.current_stream().wait_stream(stream)

    seed()
    # Faults are injected only AFTER normal capture, with no change of tensor
    # addresses. Keep the other capacity conditions valid to isolate each one.
    if fault == "completed_overflow":
        state.num_completed.fill_(state.completed_capacity)
    elif fault == "generated_zero":
        state.num_generated_tokens.zero_()
        state.num_decode_steps.fill_(-1)  # Preserve decode == generated - 1.
    elif fault == "generated_limit":
        state.num_generated_tokens.fill_(state.max_new_tokens)
        state.num_decode_steps.fill_(state.max_new_tokens - 1)
    else:
        state.num_decode_steps.fill_(1)  # Prefill requires zero, still within KV capacity.

    protected = {
        name: tensor
        for name, tensor in vars(state).items()
        if isinstance(tensor, torch.Tensor) and name != "error_code"
    }
    for layer, pool in enumerate(runner.session.pools):
        protected[f"layer_{layer}_key"] = pool.unshared_key
        protected[f"layer_{layer}_value"] = pool.unshared_value
    # Snapshot after fault injection: the runner must not repair counters or
    # partially modify any persistent row. Workspace scratch may change.
    before = {name: tensor.clone() for name, tensor in protected.items()}
    for _ in range(2):
        if graph is None:
            runner.advance(*decode)
        else:
            graph.replay()
    # No intermediate result readback between the failing calls/replays.
    assert state.error_code.cpu().item() == ERROR_CAPACITY
    assert not runner._scratch["execute"].cpu().item()
    assert not runner._scratch["reorder"].cpu().item()
    for name, tensor in protected.items():
        torch.testing.assert_close(tensor, before[name], rtol=0, atol=0, msg=name)

    # Reuse the same captured graph after reset to prove this was a runtime
    # error guard, rather than a permanently disabled graph or inert fixture.
    seed()
    if graph is None:
        runner.advance(*decode)
    else:
        graph.replay()
    assert state.error_code.cpu().item() == 0
    assert state.num_generated_tokens.cpu().item() == 2
    assert state.num_decode_steps.cpu().item() == 1
    assert state.num_completed.cpu().item() == 4
    assert state.input_ids.cpu().tolist() == [[20, 21, 22, 30]]
    assert state.parent_ids.cpu().tolist() == [[1, 1, 1, 2]]
    for pool, source in zip(runner.session.pools, kv_sources):
        expected = source.clone()
        expected[0, :, :, :1] = source[0, [1, 1, 1, 2], :, :1]
        torch.testing.assert_close(pool.unshared_key, expected, rtol=0, atol=0)
        torch.testing.assert_close(pool.unshared_value, -expected, rtol=0, atol=0)


@pytest.mark.parametrize("kv_capacity", [1, 2], ids=["exhausted", "within_capacity"])
def test_capacity_guard_checks_kv_limit_independently(kv_capacity):
    runner = _runtime(stops=(99,))
    runner.initialize_from_prefill(*_gpu([[1, 2, 3, 99]], [[0, 0, 0, 0]]))
    s, w = runner._state, runner._scratch
    # Generated/Decode counters agree and generation/completed capacities are
    # not exhausted. The constructor's T <= KV capacity + 1 normally makes
    # the KV bound redundant; invoke the guard with its own independent limit.
    s["num_generated_tokens"].fill_(2)
    s["num_decode_steps"].fill_(1)
    w["row_counts"].copy_(torch.tensor([1, 1, 1, 0], dtype=torch.int32, device="cuda"))
    w["row_valid_counts"].copy_(torch.tensor([2, 2, 2, 0], dtype=torch.int32, device="cuda"))
    w["row_errors"].zero_()
    _validate_step_kernel[(1,)](
        s["is_initialized"],
        s["is_finished"],
        s["error_code"],
        s["num_generated_tokens"],
        s["num_decode_steps"],
        s["max_new_tokens_tensor"],
        s["num_completed"],
        w["row_counts"],
        w["row_errors"],
        w["row_valid_counts"],
        w["row_offsets"],
        w["execute"],
        w["reorder"],
        w["next_completed"],
        ROWS=4,
        BLOCK=4,
        CAPACITY=runner.state.completed_capacity,
        KV_CAPACITY=kv_capacity,
        PREFILL=False,
    )
    allowed = kv_capacity == 2
    assert s["error_code"].cpu().item() == (0 if allowed else ERROR_CAPACITY)
    assert w["execute"].cpu().item() == allowed
    assert w["reorder"].cpu().item() == allowed
    assert s["num_generated_tokens"].cpu().item() == 2
    assert s["num_decode_steps"].cpu().item() == 1
    assert s["num_completed"].cpu().item() == 1


def test_same_graph_replay_advances_device_steps_and_resets():
    runner = _runtime(steps=6, batch=2, state_index=1)
    state = runner.state
    state.sequence[0].fill_(321)
    state.history_token_ids[0].fill_(654)
    prefill = _gpu([[10, 11, 12, 13]], [[0, -1, -2, -3]])
    decode = _gpu([[20, 21, 22, 23]] * 4, [[0, -1, -2, -3]] * 4)
    # Warmup on a side stream, then reset before capture. Capture records one
    # update; reset again before replay so semantics do not depend on whether
    # capture itself executes the recorded kernels.
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        runner.initialize_from_prefill(*prefill)
        _write_kv(runner)
        runner.advance(*decode)
        runner.reset()
        runner.initialize_from_prefill(*prefill)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        _write_kv(runner)
        runner.advance(*decode)
    torch.cuda.current_stream().wait_stream(stream)
    runner.reset()
    runner.initialize_from_prefill(*prefill)
    addresses = [t.data_ptr() for t in (*state.owned_tensors(), *runner.workspace.device_tensors())]
    for _ in range(5):
        graph.replay()
    # First result read follows all replays.
    assert state.num_generated_tokens[1].cpu().item() == 6
    assert state.num_decode_steps[1].cpu().item() == 5
    assert state.is_finished[1].cpu().item()
    assert state.error_code[1].cpu().item() == 0
    final = _completed(state, 1)
    assert len(final) == 16
    assert final[0][0] == (10, 20, 20, 20, 20, 20)
    assert torch.all(state.sequence[0] == 321)
    assert torch.all(state.history_token_ids[0] == 654)
    runner.reset()
    prefill[0].fill_(77)
    runner.initialize_from_prefill(*prefill)
    for _ in range(5):
        graph.replay()
    assert all(c[0][0] == 77 for c in _completed(state, 1))
    assert [
        t.data_ptr() for t in (*state.owned_tensors(), *runner.workspace.device_tensors())
    ] == addresses


def test_graph_replay_changes_masks_and_eos_without_intermediate_readback():
    runner = _runtime(steps=7, stops=(99,))
    state = runner.state
    initial = ([[10, 11, 99, 12]], [[-0.4, -0.2, -0.1, -0.3]], [[True] * 4])
    data = [
        (
            [[20, 99, -1, -1]] * 4,
            [[0, -0.25, float("nan"), float("nan")]] * 4,
            [[True, True, False, False]] + [[False] * 4] * 3,
        ),
        ([[30, 31, 32, 33]] * 4, [[0, -0.1, -0.2, -0.3]] * 4, [[True] * 4] * 4),
        ([[99, 40, 99, 41]] * 4, [[0, -0.1, -0.2, -0.3]] * 4, [[True] * 4] * 4),
        ([[99] * 4] * 4, [[0, -0.1, -0.2, -0.3]] * 4, [[True] * 4] * 4),
    ]
    prefill = _gpu(*initial)
    sources = [_gpu(*entry) for entry in data]
    inputs = tuple(t.clone() for t in sources[0])
    invalid = _gpu([[-1] * 4] * 4, [[float("nan")] * 4] * 4)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        runner.initialize_from_prefill(*prefill)
        _write_kv(runner)
        runner.advance(*inputs)
        runner.reset()
        runner.initialize_from_prefill(*prefill)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        _write_kv(runner)
        runner.advance(*inputs)
    torch.cuda.current_stream().wait_stream(stream)
    # Clear capture/warmup KV only for independent reference comparison.
    # Production reset intentionally leaves invalid KV ranges unspecified.
    for pool in runner.session.pools:
        pool.unshared_key.zero_()
        pool.unshared_value.zero_()
    runner.reset()
    runner.initialize_from_prefill(*prefill)
    reference = select_initial_beams(
        _cpu_candidates(*initial, 1), beam_width=4, stop_token_ids=(99,)
    )
    expected_kv: list[NDArray[np.float32]] = [
        np.zeros((4, 7, 8), dtype=np.float32) for _ in range(2)
    ]
    for step, (host_input, source) in enumerate(zip(data, sources)):
        active = reference.items[0].num_active_beams
        for layer in range(2):
            expected_kv[layer][:active, step] = (
                layer * 100 + step * 20 + np.arange(active)[:, None] * 8 + np.arange(8)
            )
        reference = select_next_beams(
            reference, _cpu_candidates(*host_input, active), stop_token_ids=(99,)
        )
        assert reference.items[0].num_active_beams == (1, 4, 4, 0)[step]
        parents = [
            beam.parent_beam_indices[-1] for beam in reference.items[0].beams if beam.is_active
        ]
        for layer in range(2):
            expected_kv[layer][: len(parents), : step + 1] = expected_kv[layer][
                parents, : step + 1
            ].copy()
        for dest, source_tensor in zip(inputs, source):
            dest.copy_(source_tensor)
        graph.replay()
    # Even invalid candidate values cannot alter an already finished state.
    for dest, source_tensor in zip(inputs, invalid):
        dest.copy_(source_tensor)
    graph.replay()
    graph.replay()

    # First readback occurs only after every replay, including terminal no-ops.
    assert state.error_code.cpu().item() == 0
    assert state.num_generated_tokens.cpu().item() == 5
    assert state.num_decode_steps.cpu().item() == 4
    assert state.is_finished.cpu().item()
    assert not state.active_mask.cpu().any()
    assert _completed(state) == [
        (c.token_ids, c.cumulative_logprob, c.parent_beam_indices, FINISH_STOP, c.tie_break_index)
        for c in reference.items[0].completed_beams
    ]
    for layer, pool in enumerate(runner.session.pools):
        np.testing.assert_array_equal(pool.unshared_key[0, :, 0].cpu(), expected_kv[layer])
        np.testing.assert_array_equal(pool.unshared_value[0, :, 0].cpu(), -expected_kv[layer])


_STEADY_STATE_FORBIDDEN_EVENTS = (
    "dtoh",
    "device to host",
    "_local_scalar_dense",
    "aten::item",
    "cudamalloc",
)


def _assert_steady_state_profile_clean(profile, *, allocated_before, region_name):
    assert torch.accelerator.memory_allocated() == allocated_before
    events = profile.events()
    positive_allocs = [(e.name, e.device_memory_usage) for e in events if e.device_memory_usage > 0]
    assert not positive_allocs, f"unexpected device allocations: {positive_allocs}"
    forbidden_hits = [
        e.name
        for e in events
        if any(word in e.name.lower() for word in _STEADY_STATE_FORBIDDEN_EVENTS)
    ]
    assert not forbidden_hits, f"unexpected readback/malloc events: {forbidden_hits}"
    steady = next(e for e in events if e.name == region_name)
    synchronizations = [
        e
        for e in events
        if "synchronize" in e.name.lower()
        and steady.time_range.start <= e.time_range.start < steady.time_range.end
    ]
    assert not synchronizations, (
        f"unexpected synchronization in {region_name}: {[e.name for e in synchronizations]}"
    )
    return events, synchronizations


@pytest.mark.parametrize("graph_mode", [False, True])
def test_steady_state_profiler_has_no_readback_or_allocation(graph_mode):
    width = 32
    runner = _runtime(width=width, steps=40)
    ranks: NDArray[np.int32] = np.arange(width, dtype=np.int32)
    prefill = _gpu((ranks + 1)[None], -ranks[None])
    decode = _gpu(np.tile(ranks + 100, (width, 1)), np.tile(-ranks, (width, 1)))
    runner.initialize_from_prefill(*prefill)
    runner.advance(*decode)
    runner.reset()
    runner.initialize_from_prefill(*prefill)
    graph = None
    if graph_mode:
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            runner.advance(*decode)
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            runner.advance(*decode)
        torch.cuda.current_stream().wait_stream(stream)
        runner.reset()
        runner.initialize_from_prefill(*prefill)
    torch.accelerator.synchronize()
    allocated = torch.accelerator.memory_allocated()
    with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA],
        profile_memory=True,
    ) as profile:
        with torch.profiler.record_function("beam_state_steady"):
            for _ in range(16):
                if graph is None:
                    runner.advance(*decode)
                else:
                    graph.replay()
    events, synchronizations = _assert_steady_state_profile_clean(
        profile,
        allocated_before=allocated,
        region_name="beam_state_steady",
    )
    trace_dir = os.environ.get("BEAM_STATE_TRACE_DIR")
    if trace_dir:
        Path(trace_dir).mkdir(parents=True, exist_ok=True)
        mode = "graph" if graph_mode else "eager"
        profile.export_chrome_trace(str(Path(trace_dir) / f"beam_state_{mode}.json"))
        summary = {
            "mode": mode,
            "gpu": torch.cuda.get_device_name(),
            "torch": torch.__version__,
            "triton": triton.__version__,
            "steps": 16,
            "beam_width": runner.state.beam_width,
            "max_new_tokens": runner.state.max_new_tokens,
            "allocated_before": allocated,
            "allocated_after": torch.accelerator.memory_allocated(),
            "positive_allocation_events": sum(e.device_memory_usage > 0 for e in events),
            "steady_synchronizations": [e.name for e in synchronizations],
            "forbidden_events": [
                e.name
                for e in events
                if any(w in e.name.lower() for w in _STEADY_STATE_FORBIDDEN_EVENTS)
            ],
            "state_bytes": runner.state.device_memory_bytes,
            "state_scratch_bytes": sum(
                t.numel() * t.element_size()
                for t in runner.workspace.state_scratch.device_tensors()
            ),
            "event_names": sorted({e.name for e in events}),
        }
        (Path(trace_dir) / f"summary_{mode}.json").write_text(json.dumps(summary, indent=2) + "\n")
    assert runner.state.num_generated_tokens.cpu().item() == 17


@pytest.mark.parametrize("width", [1, 3, 32, 256])
def test_width_boundaries_and_final_candidate_history(width):
    runner = _runtime(width=width, steps=3)
    prefill_tokens: NDArray[np.int32] = np.arange(width, dtype=np.int32)[None] + 100
    prefill_scores = np.zeros((1, width), dtype=np.float32)
    decode_tokens: NDArray[np.int32] = (
        np.arange(width**2, dtype=np.int32).reshape(width, width) + 1000
    )
    decode_scores = np.zeros((width, width), dtype=np.float32)
    initial = _gpu(prefill_tokens, prefill_scores)
    decode = _gpu(decode_tokens, decode_scores)
    runner.initialize_from_prefill(*initial)
    runner.advance(*decode)
    runner.advance(*decode)
    state = runner.state
    assert state.error_code.cpu().item() == 0
    assert state.is_finished.cpu().item()
    completed = _completed(state)
    assert len(completed) == width**2
    for index, (tokens, score, parents, reason, tie) in enumerate(completed):
        parent, rank = divmod(index, width)
        assert tokens == (100, 1000 + parent, 1000 + parent * width + rank)
        assert parents == (0, 0, parent)
        assert score == 0
        assert reason == FINISH_LENGTH
        assert tie == index


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("steps", [1, 3])
def test_candidate_width_above_beam_width_completes_every_candidate(dtype, steps):
    """W=8, K=64: every finishing candidate fits in the completed buffer.

    With ``ignore_stop_tokens`` and finite candidates, a Prefill-only session
    finishes all K Prefill candidates and a three-step session finishes all
    W * K candidates of its last step.  The pre-decoupling bound
    ``W + (N-1) * W**2`` held 8 and 136 slots and reported ERROR_CAPACITY.
    Equal scores make the order the tie-break index, as in the K == W case.
    """
    width, k = 8, 64
    runner = _runtime(width=width, steps=steps, dtype=dtype, ignore=True, candidate_width=k)
    state = runner.state
    assert state.completed_capacity == k + (steps - 1) * width * k
    prefill_tokens: NDArray[np.int32] = np.arange(k, dtype=np.int32)[None] + 100
    decode_tokens: NDArray[np.int32] = np.arange(width * k, dtype=np.int32).reshape(width, k) + 1000
    runner.initialize_from_prefill(*_gpu(prefill_tokens, np.zeros((1, k), dtype=np.float32)))
    decode = _gpu(decode_tokens, np.zeros((width, k), dtype=np.float32))
    for _ in range(steps - 1):
        runner.advance(*decode)
    assert state.error_code.cpu().item() == 0
    assert state.is_finished.cpu().item()
    completed = _completed(state)
    if steps == 1:
        assert len(completed) == k
        for index, (tokens, score, parents, reason, tie) in enumerate(completed):
            assert (tokens, score, parents, reason, tie) == (
                (100 + index,),
                0,
                (0,),
                FINISH_LENGTH,
                index,
            )
        return
    assert len(completed) == width * k
    for index, (tokens, score, parents, reason, tie) in enumerate(completed):
        # Step 1 keeps parent 0's first W candidates; the last step finishes
        # all K candidates of each of those W parents.
        parent, rank = divmod(index, k)
        assert tokens == (100, 1000 + parent, 1000 + parent * k + rank)
        assert parents == (0, 0, parent)
        assert score == 0
        assert reason == FINISH_LENGTH
        assert tie == index


@pytest.mark.l2
@pytest.mark.parametrize("count", [1, 63, 130])
def test_final_decode_matches_general_path_and_packs_only_ids_and_scores(count):
    width = 64
    initial = _gpu([np.arange(width)], np.zeros((1, width)))
    ids = np.arange(width * width).reshape(width, width)
    middle = _gpu(ids + 100, np.zeros_like(ids))
    # Non-contiguous validity and tied scores exercise stable parent ordering.
    last = _gpu(ids + 5000, -(ids % 3), (ids % 2 == 1) & (ids < count * 2))
    reference = _runtime(width=width, steps=3)
    runner = _runtime(width=width, steps=3)
    for current in (reference, runner):
        current.initialize_from_prefill(*initial)
        current.advance(*middle)
        current.advance(*last, final_decode=current is runner)
    assert _completed(reference.state) == _completed(runner.state)
    for name in ("is_finished", "active_mask", "sequence", "beam_scores", "num_active_beams"):
        torch.testing.assert_close(getattr(runner.state, name), getattr(reference.state, name))

    binding = SimpleNamespace(state_row=0, item_index=0, session_id="s", native_request_id="r")
    owner = SimpleNamespace(beam=runner, last_work=torch.Event(), copy_stream=torch.cuda.Stream())
    owner.last_work.record()
    params = BeamBatchParams(width, 3, 0.0, (), True)
    options = BeamOutputOptions(width, False, True, False)
    output = GPUBeamFinalOutput(owner, binding, params, options)
    result = materialize_beam_result(output.consume(owner))
    assert output.final_d2h_bytes == (3 + 1 + width * 4) * 4
    assert len(result.output.items[0].sequences) == min(width, count)
    # Reusing the same buffers with lineage enabled must restore the general layout.
    output.reset(owner, binding, params, BeamOutputOptions(width, False, True, True))
    general = materialize_beam_result(output.consume(owner))
    assert not output.layout.fixed_columns
    assert [(s.token_ids, s.cumulative_logprob) for s in result.output.items[0].sequences] == [
        (s.token_ids, s.cumulative_logprob) for s in general.output.items[0].sequences
    ]


@pytest.mark.l2
def test_final_decode_rejects_mismatched_device_step():
    runner = _runtime(width=4, steps=3)
    runner.initialize_from_prefill(*_gpu([[1, 2, 3, 4]], [[0, -1, -2, -3]]))
    candidates = _gpu(np.arange(16).reshape(4, 4), np.zeros((4, 4)))
    runner.advance(*candidates, final_decode=True)
    assert runner.state.error_code.item() == ERROR_CAPACITY
    assert runner.state.num_generated_tokens.item() == 1
    assert runner.state.num_completed.item() == 0


def test_final_compaction_preserves_rank_and_parent_lineage():
    runner = _runtime(width=4, steps=3)
    runner.initialize_from_prefill(*_gpu([[100, 101, 102, 103]], [[0, -1, -2, -3]]))
    tokens = np.arange(16, dtype=np.int32).reshape(4, 4) + 1000
    runner.advance(*_gpu(tokens, np.zeros((4, 4), dtype=np.float32)))
    runner.advance(*_gpu(tokens, np.zeros((4, 4), dtype=np.float32)))
    state = runner.state
    scratch = allocate_beam_selection_scratch(
        1, 1, state.completed_capacity, state.beam_width, state.device
    )
    _, indices, _ = _hierarchical_topk_out(
        torch.zeros((1, 1), device="cuda"),
        state.completed_scores,
        None,
        1,
        1,
        state.completed_capacity,
        state.beam_width,
        scratch,
    )
    layout = _PayloadLayout.create(state.beam_width, state.max_new_tokens)
    payload = torch.zeros(layout.size, dtype=torch.int32, device="cuda")
    _pack_final_beams_kernel[(state.beam_width,)](
        indices,
        state.num_completed,
        state.completed_token_ids[0],
        state.completed_scores[0],
        state.completed_parent_ids[0],
        state.completed_lengths[0],
        state.completed_finish_reasons[0],
        state.history_token_ids[0],
        state.history_parent_ids[0],
        payload[3:],
        WIDTH=state.beam_width,
        STEPS=state.max_new_tokens,
        RESULT_WIDTH=state.beam_width,
        ROW_STRIDE=layout.row_stride,
        ROW_BLOCK=triton.next_power_of_2(2 * state.max_new_tokens),
    )
    compact = payload.cpu()
    assert compact[3].item() == 4
    rows = compact[4:].view(4, layout.row_stride)
    assert rows[:, :3].tolist() == [
        [100, 1000, 1000],
        [100, 1000, 1001],
        [100, 1000, 1002],
        [100, 1000, 1003],
    ]
    assert rows[:, 3:6].tolist() == [[0, 0, 0]] * 4
    assert rows[:, 7].tolist() == [3] * 4
    assert rows[:, 8].tolist() == [FINISH_LENGTH] * 4


def test_no_candidates_and_masked_kv_rows():
    runner = _runtime(stops=(99,))
    initial = _gpu(
        [[99, 10, -1, -1]], [[0, 0, float("nan"), float("nan")]], [[True, True, False, False]]
    )
    runner.initialize_from_prefill(*initial)
    for pool in runner.session.pools:
        pool.unshared_key.fill_(123)
        pool.unshared_value.fill_(-123)
    runner.advance(
        *_gpu(
            [[20, -1, -1, -1]] * 4, [[0, float("nan"), 0, 0]] * 4, [[True, False, False, False]] * 4
        )
    )
    assert runner.state.active_mask.cpu().tolist() == [[True, False, False, False]]
    for pool in runner.session.pools:
        assert torch.all(pool.unshared_key[0, 1:] == 123)
        assert torch.all(pool.unshared_value[0, 1:] == -123)
    empty = _gpu([[-1] * 4] * 4, [[float("nan")] * 4] * 4, [[False] * 4] * 4)
    runner.advance(*empty)
    assert runner.state.is_finished.cpu().item()
    assert runner.state.error_code.cpu().item() == 0
    assert len(_completed(runner.state)) == 1
    runner.reset()
    runner.initialize_from_prefill(*_gpu([[-1] * 4], [[float("nan")] * 4], [[False] * 4]))
    assert runner.state.error_code.cpu().item() == ERROR_NO_CANDIDATES
    assert runner.state.num_generated_tokens.cpu().item() == 0


def test_events_order_inputs_consumption_and_slot_reuse():
    runner = _runtime(steps=2)
    state, workspace = runner.state, runner.workspace
    addresses = [t.data_ptr() for t in (*state.owned_tensors(), *workspace.device_tensors())]
    producer = torch.cuda.Stream()
    producer.wait_stream(torch.cuda.current_stream())
    ready = torch.Event()
    with torch.cuda.stream(producer):
        initial = _gpu([[1, 2, 3, 4]], [[0] * 4])
        decode = _gpu([[10, 11, 12, 13]] * 4, [[0] * 4] * 4)
        ready.record()
    torch.cuda.current_stream().wait_event(ready)
    runner.initialize_from_prefill(*initial)
    runner.advance(*decode)
    beam_done = torch.Event()
    beam_done.record()
    consumer = torch.cuda.Stream()
    consumer.wait_event(beam_done)
    consumed = torch.Event()
    with torch.cuda.stream(consumer):
        snapshot = state.completed_token_ids.clone()
        consumed.record()
    context = runner.session.context
    runner.end_session(consumed)
    assert not context.registry.has_session("s")
    with pytest.raises(RuntimeError, match="released"):
        runner.advance(*decode)
    with pytest.raises(RuntimeError, match="released"):
        runner.reset()
    slot = context.registry.allocate("b", 4, 0)
    assert slot == runner.session.slot
    session_b = BeamSearchSession("b", slot, context)
    session_b.begin_session(4, 0, decision_index=0)
    runner_b = BeamSearchRunner(session_b, state, workspace)
    runner_b.reset()
    runner_b.initialize_from_prefill(*_gpu([[77, 78, 79, 80]], [[0] * 4]))
    runner_b.advance(*decode)
    assert [
        t.data_ptr() for t in (*state.owned_tensors(), *workspace.device_tensors())
    ] == addresses
    assert all(c[0][0] >= 77 for c in _completed(state))
    assert snapshot[0, :16].cpu().tolist() == [10, 11, 12, 13] * 4
    runner_b.end_session()


def test_device_kv_reorder_handles_unsorted_duplicate_parents():
    runner = _runtime(steps=5)
    state = runner.state
    state.parent_ids.copy_(torch.tensor([[3, 1, 1, 0]], device="cuda", dtype=torch.int32))
    state.active_mask.copy_(torch.tensor([[True, True, True, False]], device="cuda"))
    state.num_decode_steps.fill_(2)
    runner._scratch["reorder"].fill_(True)
    expected = []
    for layer, pool in enumerate(runner.session.pools):
        source = (
            torch.arange(
                pool.unshared_key.numel(), dtype=pool.unshared_key.dtype, device="cpu"
            ).reshape(pool.unshared_key.shape)
            + layer * 100
        )
        pool.unshared_key.copy_(source)
        pool.unshared_value.copy_(-source)
        reordered = source.clone()
        reordered[0, :3, :, :3] = source[0, [3, 1, 1], :, :3]
        expected.append(reordered)
    _select_kv_gather_kernel[runner._kv_grid](
        *runner._kv_args, runner._state["parent_ids"], **runner._kv_kwargs
    )
    _select_kv_scatter_kernel[runner._kv_grid](*runner._kv_args, **runner._kv_kwargs)
    for pool, reference in zip(runner.session.pools, expected):
        torch.testing.assert_close(pool.unshared_key.cpu(), reference, rtol=0, atol=0)
        torch.testing.assert_close(pool.unshared_value.cpu(), -reference, rtol=0, atol=0)


def test_prefill_all_eos_and_layout_validation():
    runner = _runtime(stops=(99,))
    prefill = _gpu([[99, 99, 99, 99]], [[0, -1, -2, -3]])
    with pytest.raises(ValueError, match="token_ids"):
        runner.initialize_from_prefill(prefill[0].to(torch.int64), *prefill[1:])
    with pytest.raises(ValueError, match="token_ids"):
        runner.advance(*prefill)
    runner.initialize_from_prefill(*prefill)
    assert runner.state.is_finished.cpu().item()
    assert runner.state.num_generated_tokens.cpu().item() == 1
    assert runner.state.num_decode_steps.cpu().item() == 0
    assert len(_completed(runner.state)) == 4


@pytest.mark.l2
def test_vec4_kv_reorder_guards_and_pair_kv_cache_parity():
    from vllm_gr.ops.cuda.beam_kv_cache import (
        cache_unshared_kv_graph,
        copy_suffix_kv_graph,
    )
    from vllm_gr.ops.cuda.beam_kv_reorder import (
        can_use_vec4_kv_reorder,
        select_unshared_kv_fused,
    )

    good_pool_strides = (4096, 1024, 512, 128, 1)
    good_aux_strides = (4096, 1024, 512, 128, 1)
    assert can_use_vec4_kv_reorder(
        128, 0, good_pool_strides, good_aux_strides, 64, 128, (256, 512), element_size=2
    )
    # Reject non-2-byte dtypes, bad dims/strides, empty/misaligned pointers, or misaligned slot.
    assert not can_use_vec4_kv_reorder(
        128, 0, good_pool_strides, good_aux_strides, 64, 128, (256, 512), element_size=1
    )
    assert not can_use_vec4_kv_reorder(
        128, 0, good_pool_strides, good_aux_strides, 64, 128, (256, 512), element_size=4
    )
    assert not can_use_vec4_kv_reorder(
        126, 0, good_pool_strides, good_aux_strides, 64, 128, (256, 512), element_size=2
    )
    assert not can_use_vec4_kv_reorder(
        0, 0, good_pool_strides, good_aux_strides, 64, 128, (256, 512), element_size=2
    )
    assert not can_use_vec4_kv_reorder(
        128, 4, good_pool_strides, good_aux_strides, 64, 128, (256, 512), element_size=2
    )
    assert not can_use_vec4_kv_reorder(
        128, 0, good_pool_strides, good_aux_strides, 66, 128, (256, 512), element_size=2
    )
    assert not can_use_vec4_kv_reorder(
        128, 0, good_pool_strides, good_aux_strides, 64, 130, (256, 512), element_size=2
    )
    assert not can_use_vec4_kv_reorder(
        128, 0, good_pool_strides, good_aux_strides, 64, 128, (), element_size=2
    )
    assert not can_use_vec4_kv_reorder(
        128, 0, good_pool_strides, good_aux_strides, 64, 128, (256, 514), element_size=2
    )
    assert not can_use_vec4_kv_reorder(
        128, 0, (4096, 1024, 512, 128, 2), good_aux_strides, 64, 128, (256, 512), element_size=2
    )
    assert not can_use_vec4_kv_reorder(
        128, 0, good_pool_strides, (4096, 1024, 512, 128, 2), 64, 128, (256, 512), element_size=2
    )
    assert not can_use_vec4_kv_reorder(
        128, 0, (4098, 1024, 512, 128, 1), good_aux_strides, 64, 128, (256, 512), element_size=2
    )
    assert not can_use_vec4_kv_reorder(
        128, 0, (1024, 512, 128, 1), good_aux_strides, 64, 128, (256, 512), element_size=2
    )
    assert not can_use_vec4_kv_reorder(
        128, 0, good_pool_strides, (1024, 512, 128, 1), 64, 128, (256, 512), element_size=2
    )

    # Verify vec4 KV reorder bit-exactness for power-of-2 D_VEC (D=128), non-power-of-2
    # D_VEC (D=96 -> D_VEC=24, BLOCK_D_VEC=32), and scalar fallback (D=10 -> D % 4 != 0).
    torch.manual_seed(2026)
    perm = torch.tensor([3, 1, 7, 0, 2, 6, 5, 4], device="cuda", dtype=torch.int32)
    for head_dim, expect_vec4 in ((128, True), (96, True), (10, False)):
        pool_k = [
            torch.randn((2, 8, 4, 4, head_dim), device="cuda", dtype=torch.bfloat16)
            for _ in range(2)
        ]
        pool_v = [
            torch.randn((2, 8, 4, 4, head_dim), device="cuda", dtype=torch.bfloat16)
            for _ in range(2)
        ]
        aux_k = torch.empty((2, 8, 4, 4, head_dim), device="cuda", dtype=torch.bfloat16)
        aux_v = torch.empty((2, 8, 4, 4, head_dim), device="cuda", dtype=torch.bfloat16)
        slot_off = 1 * pool_k[0].stride(0) * 2
        pool_addrs = tuple(t.data_ptr() for t in (*pool_k, *pool_v))
        assert (
            can_use_vec4_kv_reorder(
                head_dim,
                slot_off,
                pool_k[0].stride(),
                aux_k.stride(),
                aux_k.data_ptr(),
                aux_v.data_ptr(),
                pool_addrs,
            )
            is expect_vec4
        )
        ref_k = [p.clone() for p in pool_k]
        ref_v = [p.clone() for p in pool_v]
        for rk, rv in zip(ref_k, ref_v):
            rk[1, :, :, :3, :] = rk[1, perm, :, :3, :]
            rv[1, :, :, :3, :] = rv[1, perm, :, :3, :]
        assert select_unshared_kv_fused(perm, 1, pool_k, pool_v, 2, aux_k, aux_v)
        for k, v, rk, rv in zip(pool_k, pool_v, ref_k, ref_v):
            assert torch.equal(k, rk)
            assert torch.equal(v, rv)

    # Non-2-byte pools/aux, mixed-layer element sizes, and mismatched aux_value layout must
    # return False immediately (for Python fallback) without mutating pools.
    for bad_dtype in (torch.float32, torch.uint8):
        bad_k = [torch.ones((2, 8, 4, 4, 16), device="cuda", dtype=bad_dtype) for _ in range(2)]
        bad_v = [torch.ones((2, 8, 4, 4, 16), device="cuda", dtype=bad_dtype) for _ in range(2)]
        bad_ak = torch.empty((2, 8, 4, 4, 16), device="cuda", dtype=bad_dtype)
        bad_av = torch.empty((2, 8, 4, 4, 16), device="cuda", dtype=bad_dtype)
        assert not select_unshared_kv_fused(perm, 1, bad_k, bad_v, 2, bad_ak, bad_av)

    bf16_k = [torch.randn((2, 8, 4, 4, 16), device="cuda", dtype=torch.bfloat16) for _ in range(2)]
    bf16_v = [torch.randn((2, 8, 4, 4, 16), device="cuda", dtype=torch.bfloat16) for _ in range(2)]
    bf16_ak = torch.empty((2, 8, 4, 4, 16), device="cuda", dtype=torch.bfloat16)
    bf16_av = torch.empty((2, 8, 4, 4, 16), device="cuda", dtype=torch.bfloat16)
    # Layer 1 key has non-2-byte dtype (unshared_key_caches[1:] check)
    mixed_k = [bf16_k[0].clone(), torch.randn((2, 8, 4, 4, 16), device="cuda", dtype=torch.float32)]
    mixed_k0_snap = mixed_k[0].clone()
    assert not select_unshared_kv_fused(
        perm, 1, mixed_k, bf16_v, 2, bf16_ak, bf16_av, validate_layout=False
    )
    assert torch.equal(mixed_k[0], mixed_k0_snap)
    # Value pool has non-2-byte dtype
    fp32_v = [torch.randn((2, 8, 4, 4, 16), device="cuda", dtype=torch.float32) for _ in range(2)]
    bf16_k_snap = [t.clone() for t in bf16_k]
    assert not select_unshared_kv_fused(
        perm, 1, bf16_k, fp32_v, 2, bf16_ak, bf16_av, validate_layout=False
    )
    for t, snap in zip(bf16_k, bf16_k_snap):
        assert torch.equal(t, snap)
    # aux_value has non-2-byte dtype or mismatched stride
    fp32_av = torch.empty((2, 8, 4, 4, 16), device="cuda", dtype=torch.float32)
    assert not select_unshared_kv_fused(perm, 1, bf16_k, bf16_v, 2, bf16_ak, fp32_av)
    mismatched_av = torch.empty((2, 4, 8, 4, 16), device="cuda", dtype=torch.bfloat16).transpose(
        1, 2
    )
    assert not select_unshared_kv_fused(perm, 1, bf16_k, bf16_v, 2, bf16_ak, mismatched_av)

    # Verify paired K+V cache write & suffix copy (matching dtypes, mismatched pool dtypes,
    # and mismatched buffer dtypes).
    step_buf = torch.tensor([1], device="cuda", dtype=torch.int32)
    for v_dtype, buf_v_dtype in (
        (torch.bfloat16, torch.bfloat16),
        (torch.float16, torch.float16),
        (torch.bfloat16, torch.float16),
    ):
        pk = torch.zeros((2, 8, 4, 4, 128), device="cuda", dtype=torch.bfloat16)
        pv = torch.zeros((2, 8, 4, 4, 128), device="cuda", dtype=v_dtype)
        ck = torch.randn((8, 4, 128), device="cuda", dtype=torch.bfloat16)
        cv = torch.randn((8, 4, 128), device="cuda", dtype=buf_v_dtype)
        cache_unshared_kv_graph(pk, pv, ck, cv, 1, step_buf)
        assert torch.equal(pk[1, :, :, 1, :], ck)
        assert torch.equal(pv[1, :, :, 1, :], cv.to(v_dtype))
        sk = torch.empty((8 * 4, 4, 128), device="cuda", dtype=torch.bfloat16)
        sv = torch.empty((8 * 4, 4, 128), device="cuda", dtype=buf_v_dtype)
        copy_suffix_kv_graph(pk, pv, sk, sv, 1, step_buf, beam_width=8)
        assert torch.equal(sk[: 8 * 2].view(8, 2, 4, 128)[:, 1, :, :], ck)
        assert torch.equal(
            sv[: 8 * 2].view(8, 2, 4, 128)[:, 1, :, :], pv[1, :, :, 1, :].to(buf_v_dtype)
        )


@pytest.mark.l2
def test_pair_kv_cache_masked_and_out_of_range_step():
    from vllm_gr.ops.cuda.beam_kv_cache import (
        cache_unshared_kv_graph,
        copy_suffix_kv_graph,
    )

    torch.manual_seed(2027)
    max_steps = 4
    active_mask = torch.tensor([True, False, True, False], device="cuda", dtype=torch.bool)
    sentinel = 7.5

    # MASKED=True cache write: active beams written, inactive beams untouched.
    pk = torch.full((2, 4, 2, max_steps, 32), sentinel, device="cuda", dtype=torch.bfloat16)
    pv = torch.full((2, 4, 2, max_steps, 32), -sentinel, device="cuda", dtype=torch.bfloat16)
    ck = torch.randn((4, 2, 32), device="cuda", dtype=torch.bfloat16)
    cv = torch.randn((4, 2, 32), device="cuda", dtype=torch.bfloat16)
    step_buf = torch.tensor([1], device="cuda", dtype=torch.int32)
    cache_unshared_kv_graph(pk, pv, ck, cv, 1, step_buf, active_mask=active_mask)
    assert torch.equal(pk[1, [0, 2], :, 1, :], ck[[0, 2]])
    assert torch.equal(pv[1, [0, 2], :, 1, :], cv[[0, 2]])
    assert torch.all(pk[1, [1, 3], :, 1, :] == sentinel)
    assert torch.all(pv[1, [1, 3], :, 1, :] == -sentinel)

    # MASKED=True suffix copy: active beams copied, inactive beams zero-filled.
    sk = torch.full((4 * max_steps, 2, 32), sentinel, device="cuda", dtype=torch.bfloat16)
    sv = torch.full((4 * max_steps, 2, 32), -sentinel, device="cuda", dtype=torch.bfloat16)
    copy_suffix_kv_graph(pk, pv, sk, sv, 1, step_buf, beam_width=4, active_mask=active_mask)
    sk_view = sk[: 4 * 2].view(4, 2, 2, 32)
    sv_view = sv[: 4 * 2].view(4, 2, 2, 32)
    assert torch.equal(sk_view[[0, 2], 1, :, :], ck[[0, 2]])
    assert torch.equal(sv_view[[0, 2], 1, :, :], cv[[0, 2]])
    assert torch.all(sk_view[[1, 3]] == 0)
    assert torch.all(sv_view[[1, 3]] == 0)

    # Out-of-range decode_step (< 0 and >= max_steps): cache write skips all writes.
    for bad_step in (-1, max_steps):
        pk_before = pk.clone()
        pv_before = pv.clone()
        bad_buf = torch.tensor([bad_step], device="cuda", dtype=torch.int32)
        cache_unshared_kv_graph(pk, pv, ck, cv, 1, bad_buf, active_mask=active_mask)
        assert torch.equal(pk, pk_before)
        assert torch.equal(pv, pv_before)

    # Out-of-range decode_step in suffix copy:
    # - step < 0 with MASKED=True zero-fills extent=1 without reading OOB.
    sk.fill_(sentinel)
    sv.fill_(-sentinel)
    copy_suffix_kv_graph(
        pk,
        pv,
        sk,
        sv,
        1,
        torch.tensor([-1], device="cuda", dtype=torch.int32),
        beam_width=4,
        active_mask=active_mask,
    )
    assert torch.all(sk[:4] == 0)
    assert torch.all(sv[:4] == 0)
    # - step >= max_steps skips all writes.
    sk.fill_(sentinel)
    sv.fill_(-sentinel)
    copy_suffix_kv_graph(
        pk,
        pv,
        sk,
        sv,
        1,
        torch.tensor([max_steps], device="cuda", dtype=torch.int32),
        beam_width=4,
        active_mask=active_mask,
    )
    assert torch.all(sk == sentinel)
    assert torch.all(sv == -sentinel)


@pytest.mark.l2
def test_beam_search_runner_vec4_device_steps_and_rebind_slot():
    runner = _runtime(width=4, steps=5, batch=2, dtype=torch.bfloat16)
    assert runner._kv_vec4_kwargs is not None
    state = runner.state
    state.parent_ids.copy_(torch.tensor([[3, 1, 1, 0]], device="cuda", dtype=torch.int32))
    state.active_mask.copy_(torch.tensor([[True, True, True, False]], device="cuda"))
    state.num_decode_steps.fill_(2)

    sources = []
    for layer, pool in enumerate(runner.session.pools):
        source = (
            torch.arange(
                pool.unshared_key.numel(), dtype=pool.unshared_key.dtype, device="cpu"
            ).reshape(pool.unshared_key.shape)
            + layer * 100
        )
        pool.unshared_key.copy_(source)
        pool.unshared_value.copy_(-source)
        sources.append(source)

    # execute=False must early-exit without mutating KV pools.
    runner._scratch["reorder"].fill_(False)
    runner._reorder_kv()
    for pool, source in zip(runner.session.pools, sources):
        torch.testing.assert_close(pool.unshared_key.cpu(), source, rtol=0, atol=0)
        torch.testing.assert_close(pool.unshared_value.cpu(), -source, rtol=0, atol=0)

    # execute=True with active_mask=[True, True, True, False] reorders only active rows in slot 0.
    runner._scratch["reorder"].fill_(True)
    runner._reorder_kv()
    for pool, source in zip(runner.session.pools, sources):
        expected = source.clone()
        expected[0, :3, :, :3] = source[0, [3, 1, 1], :, :3]
        torch.testing.assert_close(pool.unshared_key.cpu(), expected, rtol=0, atol=0)
        torch.testing.assert_close(pool.unshared_value.cpu(), -expected, rtol=0, atol=0)

    # Rebind to a different slot (slot=1) and verify vec4 slot_off updates and leaves slot 0 intact.
    context = runner.session.context
    slot1 = context.registry.allocate("s1", 4, 0)
    assert slot1 == 1
    runner.end_session()
    session1 = BeamSearchSession("s1", slot1, context)
    session1.begin_session(4, 0, decision_index=0)
    runner.rebind_session(session1)
    assert runner._kv_vec4_kwargs is not None
    first = context.pools[0].unshared_key
    assert runner._kv_args[4] == slot1 * first.stride(0) * first.element_size()

    slot0_before = [(p.unshared_key[0].clone(), p.unshared_value[0].clone()) for p in context.pools]
    slot1_before = [(p.unshared_key[1].clone(), p.unshared_value[1].clone()) for p in context.pools]
    state.parent_ids.copy_(torch.tensor([[2, 0, 3, 1]], device="cuda", dtype=torch.int32))
    state.active_mask.copy_(torch.tensor([[True, False, True, True]], device="cuda"))
    runner._scratch["reorder"].fill_(True)
    runner._reorder_kv()
    for pool, (k0, v0), (k1, v1) in zip(context.pools, slot0_before, slot1_before):
        assert torch.equal(pool.unshared_key[0], k0)
        assert torch.equal(pool.unshared_value[0], v0)
        exp_k1 = k1.clone()
        exp_v1 = v1.clone()
        for dst_b, src_b in ((0, 2), (2, 3), (3, 1)):
            exp_k1[dst_b, :, :3] = k1[src_b, :, :3]
            exp_v1[dst_b, :, :3] = v1[src_b, :, :3]
        assert torch.equal(pool.unshared_key[1], exp_k1)
        assert torch.equal(pool.unshared_value[1], exp_v1)
    runner.end_session()


@pytest.mark.l2
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_batched_beam_runner_matches_per_request_oracle_and_kv_reorder(dtype, monkeypatch):
    """Batched BeamBatchSearchRunner must match per-request BeamSearchRunner bit-for-bit."""
    from vllm_gr.v1.attention.backends.cuda.context import (
        CudaBeamAttentionContext as BeamAttentionContext,
    )
    from vllm_gr.v1.beam.execution_batch import BeamBatchExecutionView
    from vllm_gr.v1.worker.cuda import beam_search_runner
    from vllm_gr.v1.worker.cuda.beam_search_runner import (
        BeamBatchSearchRunner,
        BeamCandidateBatch,
    )
    from vllm_gr.v1.worker.cuda.beam_state import BeamSearchState
    from vllm_gr.v1.worker.cuda.gpu_postprocess_workspace import (
        BeamPostprocessWorkspace,
    )

    batch, width, steps, head_dim = 4, 4, 4, 128
    # Allocate pool width wider than beam_width to exercise non-contiguous
    # sequence/beam_scores batch strides.
    pool_width = 6
    context = BeamAttentionContext(
        batch, pool_width, 2, steps + 2, head_dim, 2, torch.device("cuda"), dtype
    )
    state = BeamSearchState(
        context.decision,
        beam_width=width,
        max_new_tokens=steps,
        stop_token_ids=(99,),
    )
    workspace = BeamPostprocessWorkspace.allocate(
        max_batch=batch,
        beam_width=width,
        top_k=width,
        max_decode_steps=steps + 2,
        device="cuda",
        logits_dtype=dtype,
    )
    runners = []
    for idx in range(batch):
        slot = context.registry.allocate(f"req-{idx}", width, 0)
        session = BeamSearchSession(f"req-{idx}", slot, context)
        session.begin_session(width, 0, decision_index=idx)
        state.reset(idx)
        runners.append(
            BeamSearchRunner(session, state, workspace, state_index=idx, workspace_index=idx)
        )
    req_ids = tuple(f"req-{i}" for i in range(batch))
    prefill_layout = BeamBatchExecutionView(
        session_id="batch-session",
        dispatch_id=0,
        stage_index=0,
        kind="prefill",
        decode_step=None,
        owner_generation=0,
        request_ids=req_ids,
        num_prompt_tokens_by_request=(8,) * batch,
        beam_width=width,
        produces_output=True,
    )
    decode_layout = BeamBatchExecutionView(
        session_id="batch-session",
        dispatch_id=1,
        stage_index=1,
        kind="decode",
        decode_step=0,
        owner_generation=0,
        request_ids=req_ids,
        num_prompt_tokens_by_request=(8,) * batch,
        beam_width=width,
        produces_output=True,
    )
    batch_runner = BeamBatchSearchRunner(tuple(runners), prefill_layout)

    # Independent per-request reference runners.
    refs = [
        _runtime(width=width, steps=steps, dtype=dtype, stops=(99,), physical_steps=steps + 2)
        for _ in range(batch)
    ]

    rng = np.random.default_rng(2026)
    init_toks = rng.integers(10, 50, size=(batch, width), dtype=np.int32)
    init_toks[1, 1] = 99  # exercise stop completion on request 1
    init_scores = rng.integers(-10, 0, size=(batch, width)).astype(np.float32) / 8.0
    init_mask = np.ones((batch, width), dtype=bool)
    init_mask[2, 3] = False

    t_tok, t_sc, t_mk = _gpu(init_toks, init_scores, init_mask)
    batch_runner.initialize_from_prefill(BeamCandidateBatch(prefill_layout, t_tok, t_sc, t_mk))
    for idx, ref in enumerate(refs):
        ref.initialize_from_prefill(t_tok[idx : idx + 1], t_sc[idx : idx + 1], t_mk[idx : idx + 1])

    for step in range(2):
        dec_toks = rng.integers(50, 95, size=(batch * width, width), dtype=np.int32)
        dec_toks[width + 2, 0] = 99
        dec_scores = rng.integers(-12, 0, size=(batch * width, width)).astype(np.float32) / 8.0
        dec_mask = np.ones((batch * width, width), dtype=bool)
        dec_mask[3 * width + 1, 2:] = False
        dt, ds, dm = _gpu(dec_toks, dec_scores, dec_mask)

        # Write deterministic KV values to both batched and reference pools before reorder.
        for layer in range(2):
            for idx in range(batch):
                vals = torch.arange(width * 2 * head_dim, device="cuda", dtype=dtype).reshape(
                    width, 2, head_dim
                ) + (layer * 1000 + step * 100 + idx * 10)
                context.pools[layer].unshared_key[idx, :width, :, step, :].copy_(vals)
                context.pools[layer].unshared_value[idx, :width, :, step, :].copy_(-vals)
                refs[idx].session.pools[layer].unshared_key[0, :width, :, step, :].copy_(
                    vals[:, :1, :8]
                )
                refs[idx].session.pools[layer].unshared_value[0, :width, :, step, :].copy_(
                    -vals[:, :1, :8]
                )

        topk_batch_sizes: list[int] = []
        orig_topk = beam_search_runner._hierarchical_topk_out

        def _spy_topk(*args, **kwargs):
            topk_batch_sizes.append(args[3])
            return orig_topk(*args, **kwargs)

        with monkeypatch.context() as mp:
            mp.setattr(beam_search_runner, "_hierarchical_topk_out", _spy_topk)
            step_layout = replace(
                decode_layout, dispatch_id=step + 1, stage_index=step + 1, decode_step=step
            )
            batch_runner.advance(BeamCandidateBatch(step_layout, dt, ds, dm))
        assert topk_batch_sizes == [batch]
        for idx, ref in enumerate(refs):
            sl = slice(idx * width, (idx + 1) * width)
            ref.advance(dt[sl], ds[sl], dm[sl])

    for idx, ref in enumerate(refs):
        assert state.error_code[idx].item() == ref.state.error_code[0].item() == 0
        assert state.num_generated_tokens[idx].item() == ref.state.num_generated_tokens[0].item()
        assert state.num_decode_steps[idx].item() == ref.state.num_decode_steps[0].item()
        assert state.num_active_beams[idx].item() == ref.state.num_active_beams[0].item()
        assert state.is_finished[idx].item() == ref.state.is_finished[0].item()
        torch.testing.assert_close(state.active_mask[idx], ref.state.active_mask[0], rtol=0, atol=0)
        torch.testing.assert_close(state.sequence[idx], ref.state.sequence[0], rtol=0, atol=0)
        torch.testing.assert_close(state.beam_scores[idx], ref.state.beam_scores[0], rtol=0, atol=0)
        torch.testing.assert_close(state.parent_ids[idx], ref.state.parent_ids[0], rtol=0, atol=0)
        assert _completed(state, idx) == _completed(ref.state, 0)
        for layer in range(2):
            torch.testing.assert_close(
                context.pools[layer].unshared_key[idx, :width, :1, :2, :8],
                refs[idx].session.pools[layer].unshared_key[0, :width, :1, :2, :8],
                rtol=0,
                atol=0,
            )
            torch.testing.assert_close(
                context.pools[layer].unshared_value[idx, :width, :1, :2, :8],
                refs[idx].session.pools[layer].unshared_value[0, :width, :1, :2, :8],
                rtol=0,
                atol=0,
            )
    # Also exercise the final_decode batched step (stage_index + 1 == max_new_tokens).
    final_layout = BeamBatchExecutionView(
        session_id="batch-session",
        dispatch_id=3,
        stage_index=steps - 1,
        kind="decode",
        decode_step=steps - 2,
        owner_generation=0,
        request_ids=req_ids,
        num_prompt_tokens_by_request=(8,) * batch,
        beam_width=width,
        produces_output=True,
    )
    f_toks = rng.integers(50, 95, size=(batch * width, width), dtype=np.int32)
    f_scores = rng.integers(-12, 0, size=(batch * width, width)).astype(np.float32) / 8.0
    f_mask = np.ones((batch * width, width), dtype=bool)
    ft, fs, fm = _gpu(f_toks, f_scores, f_mask)
    final_topk_calls: list[int] = []
    orig_topk = beam_search_runner._hierarchical_topk_out

    def _spy_final_topk(*args, **kwargs):
        final_topk_calls.append(args[3])
        return orig_topk(*args, **kwargs)

    with monkeypatch.context() as mp:
        mp.setattr(beam_search_runner, "_hierarchical_topk_out", _spy_final_topk)
        batch_runner.advance(BeamCandidateBatch(final_layout, ft, fs, fm))
    assert final_topk_calls == []
    for idx, ref in enumerate(refs):
        sl = slice(idx * width, (idx + 1) * width)
        ref.advance(ft[sl], fs[sl], fm[sl], final_decode=True)
    for idx, ref in enumerate(refs):
        assert state.error_code[idx].item() == ref.state.error_code[0].item() == 0
        assert state.is_finished[idx].item() == ref.state.is_finished[0].item()
        assert _completed(state, idx) == _completed(ref.state, 0)
    batch_runner.end_session()
    for ref in refs:
        ref.end_session()


@pytest.mark.l2
def test_batched_beam_runner_rejects_shrinking_decode_input_width():
    """Shrinking dynamic input_width in multi-request Decode must fail before kernel launch."""
    from vllm_gr.v1.attention.backends.cuda.context import (
        CudaBeamAttentionContext as BeamAttentionContext,
    )
    from vllm_gr.v1.beam.execution_batch import BeamBatchExecutionView
    from vllm_gr.v1.worker.cuda.beam_search_runner import (
        BeamBatchSearchRunner,
        BeamCandidateBatch,
    )
    from vllm_gr.v1.worker.cuda.beam_state import BeamSearchState
    from vllm_gr.v1.worker.cuda.gpu_postprocess_workspace import (
        BeamPostprocessWorkspace,
    )

    batch, width, shrunk, steps, head_dim = 2, 4, 2, 3, 128
    context = BeamAttentionContext(
        batch, width, 2, steps + 2, head_dim, 1, torch.device("cuda"), torch.bfloat16
    )
    state = BeamSearchState(context.decision, beam_width=width, max_new_tokens=steps)
    workspace = BeamPostprocessWorkspace.allocate(
        max_batch=batch,
        beam_width=width,
        top_k=width,
        max_decode_steps=steps + 2,
        device="cuda",
        logits_dtype=torch.bfloat16,
    )
    runners = []
    for idx in range(batch):
        slot = context.registry.allocate(f"req-{idx}", width, 0)
        session = BeamSearchSession(f"req-{idx}", slot, context)
        session.begin_session(width, 0, decision_index=idx)
        state.reset(idx)
        runners.append(
            BeamSearchRunner(session, state, workspace, state_index=idx, workspace_index=idx)
        )
    req_ids = ("req-0", "req-1")
    dynamic_widths = (shrunk, shrunk, shrunk)
    prefill_layout = BeamBatchExecutionView(
        session_id="shrink-session",
        dispatch_id=0,
        stage_index=0,
        kind="prefill",
        decode_step=None,
        owner_generation=0,
        request_ids=req_ids,
        num_prompt_tokens_by_request=(8, 8),
        beam_width=width,
        dynamic_beam_widths=dynamic_widths,
        produces_output=True,
    )
    shrunk_decode_layout = BeamBatchExecutionView(
        session_id="shrink-session",
        dispatch_id=1,
        stage_index=1,
        kind="decode",
        decode_step=0,
        owner_generation=0,
        request_ids=req_ids,
        num_prompt_tokens_by_request=(8, 8),
        beam_width=width,
        dynamic_beam_widths=dynamic_widths,
        produces_output=True,
    )
    batch_runner = BeamBatchSearchRunner(tuple(runners), prefill_layout)
    t_tok, t_sc, t_mk = _gpu(
        np.arange(batch * width, dtype=np.int32).reshape(batch, width),
        np.zeros((batch, width), dtype=np.float32),
        np.ones((batch, width), dtype=bool),
    )
    batch_runner.initialize_from_prefill(BeamCandidateBatch(prefill_layout, t_tok, t_sc, t_mk))
    dt, ds, dm = _gpu(
        np.arange(batch * shrunk * width, dtype=np.int32).reshape(batch * shrunk, width),
        np.zeros((batch * shrunk, width), dtype=np.float32),
        np.ones((batch * shrunk, width), dtype=bool),
    )
    with pytest.raises(ValueError, match="rows"):
        batch_runner.advance(BeamCandidateBatch(shrunk_decode_layout, dt, ds, dm))
    batch_runner.end_session()


@pytest.mark.l2
def test_batched_beam_runner_preserves_radix_topk_when_enabled(monkeypatch):
    """Enabling radix_scratch must not bypass radix Top-K for multi-request batches."""
    from vllm_gr.v1.attention.backends.cuda.context import (
        CudaBeamAttentionContext as BeamAttentionContext,
    )
    from vllm_gr.v1.beam.execution_batch import BeamBatchExecutionView
    from vllm_gr.v1.worker.cuda import beam_search_runner
    from vllm_gr.v1.worker.cuda.beam_search_runner import (
        BeamBatchSearchRunner,
        BeamCandidateBatch,
    )
    from vllm_gr.v1.worker.cuda.beam_state import BeamSearchState
    from vllm_gr.v1.worker.cuda.gpu_postprocess_workspace import (
        BeamPostprocessWorkspace,
    )

    batch, width, steps, head_dim = 2, 4, 3, 128
    context = BeamAttentionContext(
        batch, width, 2, steps + 2, head_dim, 1, torch.device("cuda"), torch.bfloat16
    )
    state = BeamSearchState(context.decision, beam_width=width, max_new_tokens=steps)
    workspace = BeamPostprocessWorkspace.allocate(
        max_batch=batch,
        beam_width=width,
        top_k=width,
        max_decode_steps=steps + 2,
        device="cuda",
        logits_dtype=torch.bfloat16,
        enable_radix_topk=True,
    )
    assert workspace.radix_scratch is not None
    runners = []
    for idx in range(batch):
        slot = context.registry.allocate(f"radix-{idx}", width, 0)
        session = BeamSearchSession(f"radix-{idx}", slot, context)
        session.begin_session(width, 0, decision_index=idx)
        state.reset(idx)
        runners.append(
            BeamSearchRunner(session, state, workspace, state_index=idx, workspace_index=idx)
        )
    req_ids = ("radix-0", "radix-1")
    prefill_layout = BeamBatchExecutionView(
        session_id="radix-session",
        dispatch_id=0,
        stage_index=0,
        kind="prefill",
        decode_step=None,
        owner_generation=0,
        request_ids=req_ids,
        num_prompt_tokens_by_request=(8, 8),
        beam_width=width,
        produces_output=True,
    )
    decode_layout = BeamBatchExecutionView(
        session_id="radix-session",
        dispatch_id=1,
        stage_index=1,
        kind="decode",
        decode_step=0,
        owner_generation=0,
        request_ids=req_ids,
        num_prompt_tokens_by_request=(8, 8),
        beam_width=width,
        produces_output=True,
    )
    batch_runner = BeamBatchSearchRunner(tuple(runners), prefill_layout)
    refs = [
        _runtime(width=width, steps=steps, dtype=torch.bfloat16, physical_steps=steps + 2)
        for _ in range(batch)
    ]
    rng = np.random.default_rng(7)
    t_tok, t_sc, t_mk = _gpu(
        rng.integers(10, 50, size=(batch, width), dtype=np.int32),
        rng.integers(-10, 0, size=(batch, width)).astype(np.float32) / 8.0,
        np.ones((batch, width), dtype=bool),
    )
    batch_runner.initialize_from_prefill(BeamCandidateBatch(prefill_layout, t_tok, t_sc, t_mk))
    for idx, ref in enumerate(refs):
        ref.initialize_from_prefill(t_tok[idx : idx + 1], t_sc[idx : idx + 1], t_mk[idx : idx + 1])

    dt, ds, dm = _gpu(
        rng.integers(50, 95, size=(batch * width, width), dtype=np.int32),
        rng.integers(-12, 0, size=(batch * width, width)).astype(np.float32) / 8.0,
        np.ones((batch * width, width), dtype=bool),
    )
    radix_calls = 0
    hier_calls = 0
    orig_radix = beam_search_runner.beam_radix_topk_out
    orig_hier = beam_search_runner._hierarchical_topk_out

    def _spy_radix(*args, **kwargs):
        nonlocal radix_calls
        radix_calls += 1
        return orig_radix(*args, **kwargs)

    def _spy_hier(*args, **kwargs):
        nonlocal hier_calls
        hier_calls += 1
        return orig_hier(*args, **kwargs)

    with monkeypatch.context() as mp:
        mp.setattr(beam_search_runner, "beam_radix_topk_out", _spy_radix)
        mp.setattr(beam_search_runner, "_hierarchical_topk_out", _spy_hier)
        batch_runner.advance(BeamCandidateBatch(decode_layout, dt, ds, dm))
    assert radix_calls == batch
    assert hier_calls == 0
    for idx, ref in enumerate(refs):
        sl = slice(idx * width, (idx + 1) * width)
        ref.advance(dt[sl], ds[sl], dm[sl])
    for idx, ref in enumerate(refs):
        torch.testing.assert_close(state.sequence[idx], ref.state.sequence[0], rtol=0, atol=0)
        torch.testing.assert_close(state.beam_scores[idx], ref.state.beam_scores[0], rtol=0, atol=0)
    batch_runner.end_session()
    for ref in refs:
        ref.end_session()


@pytest.mark.l2
def test_batched_beam_runner_rejects_partial_ownership_before_kernel_launch(monkeypatch):
    """A second adapter wrapping (r0, r1) must fail before any kernel launch if owner holds (r0,)."""
    from vllm_gr.v1.attention.backends.cuda.context import (
        CudaBeamAttentionContext as BeamAttentionContext,
    )
    from vllm_gr.v1.beam.execution_batch import BeamBatchExecutionView
    from vllm_gr.v1.worker.cuda import beam_search_runner
    from vllm_gr.v1.worker.cuda.beam_search_runner import (
        BeamBatchSearchRunner,
        BeamCandidateBatch,
    )
    from vllm_gr.v1.worker.cuda.beam_state import BeamSearchState
    from vllm_gr.v1.worker.cuda.gpu_postprocess_workspace import (
        BeamPostprocessWorkspace,
    )

    batch, width, steps, head_dim = 2, 4, 3, 128
    context = BeamAttentionContext(
        batch, width, 2, steps + 2, head_dim, 1, torch.device("cuda"), torch.bfloat16
    )
    state = BeamSearchState(context.decision, beam_width=width, max_new_tokens=steps)
    workspace = BeamPostprocessWorkspace.allocate(
        max_batch=batch,
        beam_width=width,
        top_k=width,
        max_decode_steps=steps + 2,
        device="cuda",
        logits_dtype=torch.bfloat16,
    )
    runners = []
    for idx in range(batch):
        slot = context.registry.allocate(f"own-{idx}", width, 0)
        session = BeamSearchSession(f"own-{idx}", slot, context)
        session.begin_session(width, 0, decision_index=idx)
        state.reset(idx)
        runners.append(
            BeamSearchRunner(session, state, workspace, state_index=idx, workspace_index=idx)
        )
    owner_layout = BeamBatchExecutionView(
        session_id="owner-session",
        dispatch_id=0,
        stage_index=0,
        kind="prefill",
        decode_step=None,
        owner_generation=0,
        request_ids=("own-0",),
        num_prompt_tokens_by_request=(8,),
        beam_width=width,
        produces_output=True,
    )
    owner_beam = BeamBatchSearchRunner((runners[0],), owner_layout)
    owner = SimpleNamespace(beam=owner_beam)

    prefill_layout = BeamBatchExecutionView(
        session_id="overlap-session",
        dispatch_id=0,
        stage_index=0,
        kind="prefill",
        decode_step=None,
        owner_generation=0,
        request_ids=("own-0", "own-1"),
        num_prompt_tokens_by_request=(8, 8),
        beam_width=width,
        produces_output=True,
    )
    decode_layout = BeamBatchExecutionView(
        session_id="overlap-session",
        dispatch_id=1,
        stage_index=1,
        kind="decode",
        decode_step=0,
        owner_generation=0,
        request_ids=("own-0", "own-1"),
        num_prompt_tokens_by_request=(8, 8),
        beam_width=width,
        produces_output=True,
    )
    overlapping = BeamBatchSearchRunner(tuple(runners), prefill_layout)

    t_tok, t_sc, t_mk = _gpu(
        np.arange(batch * width, dtype=np.int32).reshape(batch, width),
        np.zeros((batch, width), dtype=np.float32),
        np.ones((batch, width), dtype=bool),
    )
    dt, ds, dm = _gpu(
        np.arange(batch * width * width, dtype=np.int32).reshape(batch * width, width),
        np.zeros((batch * width, width), dtype=np.float32),
        np.ones((batch * width, width), dtype=bool),
    )

    # First initialize cleanly while unowned so decode can also be tested.
    overlapping.initialize_from_prefill(BeamCandidateBatch(prefill_layout, t_tok, t_sc, t_mk))

    launch_calls = 0

    class _ForbidKernel:
        def __getitem__(self, grid):
            nonlocal launch_calls
            launch_calls += 1
            raise AssertionError("kernel must not launch on ownership conflict")

    def _forbid_reorder(self):
        nonlocal launch_calls
        launch_calls += 1
        raise AssertionError("KV reorder must not run on ownership conflict")

    try:
        for ctx_owner, ws_owner in ((owner, None), (None, owner), (owner, owner)):
            context._gr_execution_owner = ctx_owner
            workspace.execution_owner = ws_owner
            with monkeypatch.context() as mp:
                mp.setattr(beam_search_runner.ops, "_prepare_candidates_kernel", _ForbidKernel())
                mp.setattr(BeamSearchRunner, "_reorder_kv", _forbid_reorder)
                with pytest.raises(RuntimeError, match="another runner owns"):
                    overlapping.initialize_from_prefill(
                        BeamCandidateBatch(prefill_layout, t_tok, t_sc, t_mk)
                    )
                with pytest.raises(RuntimeError, match="another runner owns"):
                    overlapping.advance(BeamCandidateBatch(decode_layout, dt, ds, dm))
        assert launch_calls == 0
    finally:
        context._gr_execution_owner = None
        workspace.execution_owner = None
        overlapping.end_session()


@pytest.mark.l2
def test_batched_beam_runner_mixed_finished_invalid_and_live_requests():
    """Mixed batch (finished, invalid, live) must advance and reorder KV only for the live row."""
    from vllm_gr.v1.attention.backends.cuda.context import (
        CudaBeamAttentionContext as BeamAttentionContext,
    )
    from vllm_gr.v1.beam.execution_batch import BeamBatchExecutionView
    from vllm_gr.v1.worker.cuda.beam_search_runner import (
        BeamBatchSearchRunner,
        BeamCandidateBatch,
    )
    from vllm_gr.v1.worker.cuda.beam_state import BeamSearchState
    from vllm_gr.v1.worker.cuda.gpu_postprocess_workspace import (
        BeamPostprocessWorkspace,
    )

    batch, width, steps, head_dim = 3, 4, 4, 128
    dtype = torch.bfloat16
    context = BeamAttentionContext(
        batch, width, 2, steps + 2, head_dim, 2, torch.device("cuda"), dtype
    )
    state = BeamSearchState(
        context.decision,
        beam_width=width,
        max_new_tokens=steps,
        stop_token_ids=(99,),
    )
    workspace = BeamPostprocessWorkspace.allocate(
        max_batch=batch,
        beam_width=width,
        top_k=width,
        max_decode_steps=steps + 2,
        device="cuda",
        logits_dtype=dtype,
    )
    runners = []
    for idx in range(batch):
        slot = context.registry.allocate(f"mix-{idx}", width, 0)
        session = BeamSearchSession(f"mix-{idx}", slot, context)
        session.begin_session(width, 0, decision_index=idx)
        state.reset(idx)
        runners.append(
            BeamSearchRunner(session, state, workspace, state_index=idx, workspace_index=idx)
        )
    req_ids = tuple(f"mix-{i}" for i in range(batch))
    prefill_layout = BeamBatchExecutionView(
        session_id="mix-session",
        dispatch_id=0,
        stage_index=0,
        kind="prefill",
        decode_step=None,
        owner_generation=0,
        request_ids=req_ids,
        num_prompt_tokens_by_request=(8,) * batch,
        beam_width=width,
        produces_output=True,
    )
    decode_layout = BeamBatchExecutionView(
        session_id="mix-session",
        dispatch_id=1,
        stage_index=1,
        kind="decode",
        decode_step=0,
        owner_generation=0,
        request_ids=req_ids,
        num_prompt_tokens_by_request=(8,) * batch,
        beam_width=width,
        produces_output=True,
    )
    batch_runner = BeamBatchSearchRunner(tuple(runners), prefill_layout)
    refs = [
        _runtime(width=width, steps=steps, dtype=dtype, stops=(99,), physical_steps=steps + 2)
        for _ in range(batch)
    ]

    # Row 0: all stop tokens -> finishes in prefill. Rows 1 & 2: live after prefill.
    init_toks = np.array(
        [
            [99, 99, 99, 99],
            [10, 11, 12, 13],
            [20, 21, 22, 23],
        ],
        dtype=np.int32,
    )
    init_scores = np.array(
        [
            [-0.1, -0.2, -0.3, -0.4],
            [-0.1, -0.2, -0.3, -0.4],
            [-0.4, -0.3, -0.2, -0.1],
        ],
        dtype=np.float32,
    )
    init_mask = np.ones((batch, width), dtype=bool)
    t_tok, t_sc, t_mk = _gpu(init_toks, init_scores, init_mask)
    batch_runner.initialize_from_prefill(BeamCandidateBatch(prefill_layout, t_tok, t_sc, t_mk))
    for idx, ref in enumerate(refs):
        ref.initialize_from_prefill(t_tok[idx : idx + 1], t_sc[idx : idx + 1], t_mk[idx : idx + 1])

    assert state.is_finished[0].item() is True
    assert state.is_finished[1].item() is False
    assert state.is_finished[2].item() is False

    # Decode step 0:
    # - Row 0 is already finished (execute=0, reorder=0).
    # - Row 1 receives an invalid candidate (NaN logprob -> ERROR_INVALID_CANDIDATE, execute=0, reorder=0).
    # - Row 2 is live with scores that select all surviving beams from parent 3 so KV visibly reorders.
    dec_toks = np.arange(30, 30 + batch * width * width, dtype=np.int32).reshape(
        batch * width, width
    )
    dec_scores = np.full((batch * width, width), -5.0, dtype=np.float32)
    dec_scores[width, 0] = np.nan  # invalid candidate for row 1
    dec_scores[2 * width + (width - 1), :] = np.array(
        [-0.01, -0.02, -0.03, -0.04], dtype=np.float32
    )
    dec_mask = np.ones((batch * width, width), dtype=bool)
    dt, ds, dm = _gpu(dec_toks, dec_scores, dec_mask)

    for layer in range(2):
        for idx in range(batch):
            vals = torch.arange(width * 2 * head_dim, device="cuda", dtype=dtype).reshape(
                width, 2, head_dim
            ) + (layer * 1000 + idx * 100)
            context.pools[layer].unshared_key[idx, :width, :, 0, :].copy_(vals)
            context.pools[layer].unshared_value[idx, :width, :, 0, :].copy_(-vals)
            refs[idx].session.pools[layer].unshared_key[0, :width, :, 0, :].copy_(vals[:, :1, :8])
            refs[idx].session.pools[layer].unshared_value[0, :width, :, 0, :].copy_(
                -vals[:, :1, :8]
            )

    seq_before = state.sequence.clone()
    kv_k_before = [
        context.pools[layer].unshared_key[:, :width, :, :1, :].clone() for layer in range(2)
    ]
    kv_v_before = [
        context.pools[layer].unshared_value[:, :width, :, :1, :].clone() for layer in range(2)
    ]

    batch_runner.advance(BeamCandidateBatch(decode_layout, dt, ds, dm))
    for idx, ref in enumerate(refs):
        sl = slice(idx * width, (idx + 1) * width)
        ref.advance(dt[sl], ds[sl], dm[sl])

    # Bit-exact parity with per-request references across all 3 rows.
    for idx, ref in enumerate(refs):
        assert state.error_code[idx].item() == ref.state.error_code[0].item()
        assert state.is_finished[idx].item() == ref.state.is_finished[0].item()
        assert state.num_generated_tokens[idx].item() == ref.state.num_generated_tokens[0].item()
        assert state.num_decode_steps[idx].item() == ref.state.num_decode_steps[0].item()
        assert state.num_active_beams[idx].item() == ref.state.num_active_beams[0].item()
        torch.testing.assert_close(state.active_mask[idx], ref.state.active_mask[0], rtol=0, atol=0)
        torch.testing.assert_close(state.sequence[idx], ref.state.sequence[0], rtol=0, atol=0)
        torch.testing.assert_close(state.beam_scores[idx], ref.state.beam_scores[0], rtol=0, atol=0)
        torch.testing.assert_close(state.parent_ids[idx], ref.state.parent_ids[0], rtol=0, atol=0)
        assert _completed(state, idx) == _completed(ref.state, 0)
        for layer in range(2):
            torch.testing.assert_close(
                context.pools[layer].unshared_key[idx, :width, :1, :1, :8],
                refs[idx].session.pools[layer].unshared_key[0, :width, :1, :1, :8],
                rtol=0,
                atol=0,
            )
            torch.testing.assert_close(
                context.pools[layer].unshared_value[idx, :width, :1, :1, :8],
                refs[idx].session.pools[layer].unshared_value[0, :width, :1, :1, :8],
                rtol=0,
                atol=0,
            )

    # Row 0 (finished) and Row 1 (invalid) must neither advance nor reorder KV.
    assert state.error_code[0].item() == 0
    assert state.error_code[1].item() == ERROR_INVALID_CANDIDATE
    assert state.error_code[2].item() == 0
    assert state.num_generated_tokens.cpu().tolist() == [1, 1, 2]
    assert state.num_decode_steps.cpu().tolist() == [0, 0, 1]
    for untouched in (0, 1):
        torch.testing.assert_close(state.sequence[untouched], seq_before[untouched], rtol=0, atol=0)
        for layer in range(2):
            torch.testing.assert_close(
                context.pools[layer].unshared_key[untouched, :width, :, :1, :],
                kv_k_before[layer][untouched],
                rtol=0,
                atol=0,
            )
            torch.testing.assert_close(
                context.pools[layer].unshared_value[untouched, :width, :, :1, :],
                kv_v_before[layer][untouched],
                rtol=0,
                atol=0,
            )

    # Row 2 (live) must have advanced and reordered KV according to its selected parents.
    assert not torch.equal(state.sequence[2], seq_before[2])
    assert state.parent_ids[2, :width].cpu().tolist() != list(range(width))
    for layer in range(2):
        assert not torch.equal(
            context.pools[layer].unshared_key[2, :width, :, :1, :],
            kv_k_before[layer][2],
        )
        assert not torch.equal(
            context.pools[layer].unshared_value[2, :width, :, :1, :],
            kv_v_before[layer][2],
        )

    batch_runner.end_session()
    for ref in refs:
        ref.end_session()


@pytest.mark.l2
def test_batched_beam_runner_steady_state_has_no_allocation_or_readback():
    """Steady-state batched prefill + decode must perform zero CUDA allocations or readbacks."""
    from vllm_gr.v1.attention.backends.cuda.context import (
        CudaBeamAttentionContext as BeamAttentionContext,
    )
    from vllm_gr.v1.beam.execution_batch import BeamBatchExecutionView
    from vllm_gr.v1.worker.cuda.beam_search_runner import (
        BeamBatchSearchRunner,
        BeamCandidateBatch,
    )
    from vllm_gr.v1.worker.cuda.beam_state import BeamSearchState
    from vllm_gr.v1.worker.cuda.gpu_postprocess_workspace import (
        BeamPostprocessWorkspace,
    )

    batch, width, steps, head_dim = 4, 4, 4, 128
    context = BeamAttentionContext(
        batch, width, 2, steps + 2, head_dim, 2, torch.device("cuda"), torch.bfloat16
    )
    state = BeamSearchState(context.decision, beam_width=width, max_new_tokens=steps)
    workspace = BeamPostprocessWorkspace.allocate(
        max_batch=batch,
        beam_width=width,
        top_k=width,
        max_decode_steps=steps + 2,
        device="cuda",
        logits_dtype=torch.bfloat16,
    )
    runners = []
    for idx in range(batch):
        slot = context.registry.allocate(f"ss-{idx}", width, 0)
        session = BeamSearchSession(f"ss-{idx}", slot, context)
        session.begin_session(width, 0, decision_index=idx)
        state.reset(idx)
        runners.append(
            BeamSearchRunner(session, state, workspace, state_index=idx, workspace_index=idx)
        )
    req_ids = tuple(f"ss-{i}" for i in range(batch))
    prefill_layout = BeamBatchExecutionView(
        session_id="ss-session",
        dispatch_id=0,
        stage_index=0,
        kind="prefill",
        decode_step=None,
        owner_generation=0,
        request_ids=req_ids,
        num_prompt_tokens_by_request=(8,) * batch,
        beam_width=width,
        produces_output=True,
    )
    decode_layouts = [
        BeamBatchExecutionView(
            session_id="ss-session",
            dispatch_id=s,
            stage_index=s,
            kind="decode",
            decode_step=s - 1,
            owner_generation=0,
            request_ids=req_ids,
            num_prompt_tokens_by_request=(8,) * batch,
            beam_width=width,
            produces_output=True,
        )
        for s in range(1, steps)
    ]
    batch_runner = BeamBatchSearchRunner(tuple(runners), prefill_layout)
    pt, ps, pm = _gpu(
        np.arange(batch * width, dtype=np.int32).reshape(batch, width),
        -np.arange(batch * width, dtype=np.float32).reshape(batch, width) / 8.0,
        np.ones((batch, width), dtype=bool),
    )
    dt, ds, dm = _gpu(
        np.arange(batch * width * width, dtype=np.int32).reshape(batch * width, width),
        -np.arange(batch * width * width, dtype=np.float32).reshape(batch * width, width) / 32.0,
        np.ones((batch * width, width), dtype=bool),
    )
    p_cand = BeamCandidateBatch(prefill_layout, pt, ps, pm)
    d_cands = [BeamCandidateBatch(lay, dt, ds, dm) for lay in decode_layouts]

    # Warmup all Triton kernels.
    batch_runner.initialize_from_prefill(p_cand)
    for d_cand in d_cands:
        batch_runner.advance(d_cand)
    torch.accelerator.synchronize()
    for runner in batch_runner.runners:
        runner.reset()
    torch.accelerator.synchronize()

    alloc_before = torch.accelerator.memory_allocated()
    with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA],
        profile_memory=True,
    ) as prof:
        with torch.profiler.record_function("beam_state_batched_steady"):
            batch_runner.initialize_from_prefill(p_cand)
            for d_cand in d_cands:
                batch_runner.advance(d_cand)
    _assert_steady_state_profile_clean(
        prof,
        allocated_before=alloc_before,
        region_name="beam_state_batched_steady",
    )
    assert int(state.error_code.max().item()) == 0
    assert bool(state.is_finished.all().item())
    batch_runner.end_session()
