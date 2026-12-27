# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
# mypy: disable-error-code="no-untyped-def,no-untyped-call,misc"
"""GR rejection through native EngineCore ADD queues, without a model/GPU."""

from collections import deque
from queue import Queue
from typing import Any
from unittest.mock import Mock

import msgspec
import numpy as np
import pytest
from vllm.utils.hashing import sha256
from vllm.v1.core import kv_cache_utils
from vllm.v1.core.kv_cache_utils import get_request_block_hasher
from vllm.v1.engine import EngineCoreOutput, EngineCoreRequestType, FinishReason
from vllm.v1.engine.core import EngineShutdownState
from vllm.v1.outputs import ModelRunnerOutput
from vllm.v1.request import Request, RequestStatus

from tests.helpers.beam_requests import make_batch_request, make_multi_batch_request
from tests.v1.engine.test_async_scheduling_scheduler import (
    packed_request,
    receipt,
    release_receipt,
)
from tests.v1.engine.test_async_scheduling_scheduler import (
    scheduler as _scheduler_fixture,
)
from vllm_gr.v1.beam.batch_contracts import (
    ADMISSION_REJECTED_CODE,
    PREFILL_BUDGET_EXCEEDED_CODE,
    BeamBatchOutput,
    BeamBatchResult,
    BeamOutputSequence,
    BeamRequestOutput,
    GRAdmissionError,
)
from vllm_gr.v1.beam.dispatch import (
    GR_BATCH_RESULT_ATTR,
    GR_RETIRE_OUTPUT_ATTR,
    GR_STAGE_OUTPUT_ATTR,
)
from vllm_gr.v1.core.sched.beam_async_scheduler import (
    consume_gr_retirement,
)
from vllm_gr.v1.core.sched.beam_session import GRResourceStatus, GRSessionStatus
from vllm_gr.v1.engine.core import GREngineCore
from vllm_gr.v1.engine.core_proc import GREngineCoreProc
from vllm_gr.v1.engine.wire import GRRequestType

scheduler = _scheduler_fixture


def batch(name, *, prompt=7, n=3, client=3):
    result = make_batch_request(n)
    request = result.items[0].request
    request.request_id = name
    request.prompt_token_ids = np.full(prompt, 1, dtype=np.int64)
    request.client_index = client
    return msgspec.structs.replace(result, batch_id=name)


def bare_core(scheduler, cls, trie_count=1):
    """Keep the actual preprocessing, dispatch, ADD and ERROR implementations."""
    core = object.__new__(cls)
    if trie_count is not None:
        scheduler.bind_gr_trie_count(trie_count)
    core.scheduler = scheduler
    core.vllm_config = scheduler.vllm_config
    core.batch_queue = deque(maxlen=2)
    core.batch_queue_size = 2
    core.deferred_step = None
    core.num_executed_steps = 0
    core.prefill_schedule_interval = 1
    core._pp_admission = False
    core.mm_receiver_cache = None
    core.prefix_hash_config = None
    core.is_mm_encoder_only = False
    core._weight_version = "test"
    if not hasattr(kv_cache_utils, "NONE_HASH"):
        kv_cache_utils.init_none_hash(sha256)
    core.request_block_hasher = get_request_block_hasher(16, sha256)
    return core


@pytest.fixture
def core(scheduler, request):
    core = bare_core(scheduler, GREngineCoreProc, getattr(request, "param", 2))
    core.input_queue = Queue()
    core.output_queue = Queue()
    core.aborts_queue = Queue()
    core._deferred_inputs = deque()
    core.reject_new_requests = False
    core.engines_running = False
    core.shutdown_state = EngineShutdownState.RUNNING
    core.process_input_queue_block = False
    core._notify_idle_state_callbacks = lambda: None
    return core


def enqueue_gr_batch(core: GREngineCoreProc, request: Any) -> None:
    """Queue the already-decoded batch just as the input socket does."""
    core.input_queue.put_nowait((GRRequestType.SUBMIT_GR_SESSION, request))


def assert_one_error(core, name, client=3, *, session=True):
    target, output = core.output_queue.get_nowait()
    assert target == client
    assert output.finished_requests == [name]
    assert len(output.outputs) == 1
    assert output.outputs[0].request_id == name
    assert output.outputs[0].finish_reason is FinishReason.ERROR
    assert output.outputs[0].new_token_ids == []
    assert core.output_queue.empty()
    if not session:
        error = output.outputs[0].error
        assert error.code == "validation_error" and error.message.strip()
        assert output.outputs[0].kv_transfer_params is None
        return
    rejection = output.outputs[0].kv_transfer_params["gr_batch_result"]
    assert rejection.batch_id == name
    assert rejection.output is None
    assert rejection.failure.code == ADMISSION_REJECTED_CODE
    assert rejection.failure.message.strip()


@pytest.mark.l1
def test_int32_overflow_in_second_member_rejects_whole_batch(core):
    request = make_multi_batch_request()
    request.items[1].request.prompt_token_ids = np.array([2**31], dtype=np.int64)
    enqueue_gr_batch(core, request)
    core._process_input_queue()

    assert_one_error(core, request.batch_id, client=0)
    assert not core.scheduler.requests
    assert not getattr(core.scheduler, "_gr_v1_sessions", {})


@pytest.mark.l1
def test_batch_rejects_active_limit_before_allocating(core):
    scheduler = core.scheduler
    scheduler.max_num_active_reqs = 1
    request = make_multi_batch_request()
    enqueue_gr_batch(core, request)
    core._process_input_queue()

    assert_one_error(core, request.batch_id, client=0)
    assert not scheduler.requests
    assert not getattr(scheduler, "_gr_v1_sessions", {})
    enqueue_gr_batch(core, batch("next"))
    core._process_input_queue()
    assert scheduler.schedule().num_scheduled_tokens == {"next": 7}


@pytest.mark.l1
def test_batch_waits_until_all_kv_blocks_and_watermark_fit(core):
    scheduler = core.scheduler
    manager = scheduler.kv_cache_manager
    request = make_multi_batch_request()
    for index, item in enumerate(request.items):
        item.request.prompt_token_ids = np.full(17, index, dtype=np.int64)
    manager.watermark_blocks = 1
    held = manager.block_pool.get_new_blocks(3)
    enqueue_gr_batch(core, request)
    core._process_input_queue()

    assert scheduler.schedule().num_scheduled_tokens == {}
    assert not scheduler.running
    assert not scheduler._gr_v1_sessions[request.batch_id].worker_resources_allocated

    manager.block_pool.free_blocks(held)
    assert scheduler.schedule().num_scheduled_tokens == {
        item.request.request_id: 17 for item in request.items
    }


@pytest.mark.l1
def test_batch_rejects_watermark_shortage_in_empty_pool(core):
    scheduler = core.scheduler
    request = make_multi_batch_request()
    for index, item in enumerate(request.items):
        item.request.prompt_token_ids = np.full(32, index, dtype=np.int64)
    scheduler.kv_cache_manager.watermark_blocks = 2
    enqueue_gr_batch(core, request)
    core._process_input_queue()

    assert_one_error(core, request.batch_id, client=0)
    assert not scheduler.requests
    assert not getattr(scheduler, "_gr_owner", None)


@pytest.mark.l1
@pytest.mark.parametrize("scheduler", [False, True], indirect=True)
def test_batch_rejects_cold_prefill_over_native_input_budget(core, scheduler):
    scheduler.max_num_scheduled_tokens = 96
    scheduler.scheduler_config.max_num_batched_tokens = 64
    request = make_multi_batch_request()
    for index, item in enumerate(request.items):
        item.request.prompt_token_ids = np.full(40, index, dtype=np.int64)
    free_blocks = scheduler.kv_cache_manager.block_pool.get_num_free_blocks()
    enqueue_gr_batch(core, request)
    core._process_input_queue()

    if scheduler.kv_cache_manager.enable_caching:
        session = scheduler._gr_v1_sessions[request.batch_id]
        scheduled = scheduler.schedule()
        assert not scheduled.num_scheduled_tokens
        assert not session.worker_resources_allocated and session.issued_stages == 0
        result = scheduler.update_from_output(scheduled, ModelRunnerOutput(req_ids=[]))
        (output,) = result[0].outputs
        failure = output.kv_transfer_params["gr_batch_result"].failure
        assert failure.code == PREFILL_BUDGET_EXCEEDED_CODE
        assert "80 tokens with a scheduling budget of 64" in failure.message
    else:
        assert_one_error(core, request.batch_id, client=0)

    assert not scheduler.requests and not scheduler.running
    assert not getattr(scheduler, "_gr_owner", None)
    assert scheduler.kv_cache_manager.block_pool.get_num_free_blocks() == free_blocks


@pytest.mark.l1
@pytest.mark.parametrize("scheduler", [True], indirect=True)
@pytest.mark.parametrize("evict", [False, True])
def test_warm_batch_rechecks_prefill_budget_before_first_stage(core, evict):
    scheduler = core.scheduler
    enqueue_gr_batch(core, batch("warm-cache", prompt=33, n=1))
    core._process_input_queue()
    complete(core, "warm-cache")

    request = make_multi_batch_request()
    for item in request.items:
        item.request.prompt_token_ids = np.full(33, 1, dtype=np.int64)
    enqueue_gr_batch(core, request)
    core._process_input_queue()
    if evict:
        assert scheduler.reset_prefix_cache()
    scheduled = scheduler.schedule()
    if not evict:
        assert scheduled.num_scheduled_tokens == {
            item.request.request_id: 1 for item in request.items
        }
        return

    assert scheduled.num_scheduled_tokens == {}
    result = scheduler.update_from_output(scheduled, ModelRunnerOutput(req_ids=[]))
    assert not scheduler.requests
    assert not scheduler._gr_v1_sessions
    assert scheduler._gr_owner is None
    (output,) = result[0].outputs
    assert output.request_id == request.batch_id
    assert output.kv_transfer_params["gr_batch_result"].failure.code == PREFILL_BUDGET_EXCEEDED_CODE


@pytest.mark.parametrize("core", [1, 2], indirect=True)
@pytest.mark.parametrize("via_socket", [False, True])
def test_invalid_trie_rejected_before_native_add_and_engine_remains_usable(core, via_socket):
    count = core.scheduler.gr_trie_count
    bad = batch("bad-trie")
    bad = msgspec.structs.replace(
        bad, items=(msgspec.structs.replace(bad.items[0], trie_id=count),)
    )
    if via_socket:
        enqueue_gr_batch(core, bad)
        core._process_input_queue()
        assert core.input_queue.empty()
    else:
        core._handle_client_request(GRRequestType.SUBMIT_GR_SESSION, bad)
    assert_one_error(core, "bad-trie")
    assert not core.scheduler.requests
    assert not getattr(core.scheduler, "_gr_v1_sessions", {})
    good = batch("good-trie")
    good = msgspec.structs.replace(
        good, items=(msgspec.structs.replace(good.items[0], trie_id=count - 1),)
    )
    enqueue_gr_batch(core, good)
    core._process_input_queue()
    complete(core, "good-trie")


@pytest.mark.parametrize("via_socket", [False, True])
def test_negative_tokens_rejected_before_preprocessing(core, monkeypatch, via_socket):
    bad = batch("negative-token")
    bad.items[0].request.prompt_token_ids = np.array([-1, 2, 3], dtype=np.int64)
    preprocess = Mock(wraps=core.preprocess_add_request)
    monkeypatch.setattr(core, "preprocess_add_request", preprocess)
    free = core.scheduler.kv_cache_manager.block_pool.get_num_free_blocks()
    if via_socket:
        enqueue_gr_batch(core, bad)
        core._process_input_queue()
    else:
        core._handle_client_request(GRRequestType.SUBMIT_GR_SESSION, bad)
    assert core.input_queue.empty()
    preprocess.assert_not_called()
    assert_one_error(core, "negative-token")
    assert not core.scheduler.requests
    assert not getattr(core.scheduler, "_gr_v1_sessions", {})
    assert core.scheduler.kv_cache_manager.block_pool.get_num_free_blocks() == free

    enqueue_gr_batch(core, batch("valid-after-negative"))
    core._process_input_queue()
    complete(core, "valid-after-negative")


def worker_receipt(scheduler: Any, scheduled: Any) -> ModelRunnerOutput:
    """Build deterministic CPU stage, final-output and fallback retirement receipts."""
    if getattr(scheduled, GR_RETIRE_OUTPUT_ATTR, None) is not None:
        worker_output = release_receipt(scheduled)
    elif getattr(scheduled, GR_STAGE_OUTPUT_ATTR, None):
        worker_output = receipt(scheduled)
        results = {}
        for session_id, metadata in getattr(scheduled, GR_STAGE_OUTPUT_ATTR).items():
            if not metadata.is_last_stage:
                continue
            request = scheduler._gr_v1_sessions[session_id].request
            # CPU fixture for the terminal consumer contract. This tests
            # delivery/release, not model generation or the A5 adapter.
            sequences = tuple(
                BeamOutputSequence(
                    token_ids=(3,) * request.beam_params.max_tokens,
                    cumulative_logprob=-float(i),
                    parent_beam_indices=(0,) * request.beam_params.max_tokens,
                    finish_reason="length",
                    stop_token_id=None,
                )
                for i in range(request.output_options.num_return_sequences)
            )
            results[session_id] = BeamBatchResult(
                protocol_version=request.protocol_version,
                batch_id=session_id,
                output=BeamBatchOutput(
                    tuple(
                        BeamRequestOutput(item.item_index, item.request.request_id, sequences)
                        for item in request.items
                    )
                ),
                failure=None,
            )
        setattr(worker_output, GR_BATCH_RESULT_ATTR, results)
    else:
        ids = list(scheduled.num_scheduled_tokens)
        worker_output = ModelRunnerOutput(
            req_ids=ids,
            sampled_token_ids=[[3] for _ in ids],
        )
    return worker_output


def complete(core, name):
    """Drive the real Scheduler with deterministic Worker terminal receipts."""
    outputs: list[EngineCoreOutput] = []
    for _ in range(20):
        if not core.scheduler.has_requests():
            break
        scheduled = core.scheduler.schedule()
        worker_output = worker_receipt(core.scheduler, scheduled)
        result = core.scheduler.update_from_output(scheduled, worker_output)
        outputs.extend(out for group in result.values() for out in group.outputs)
    assert not core.scheduler.has_requests()
    assert name not in core.scheduler.requests
    assert not getattr(core.scheduler, "_gr_v1_sessions", {})
    assert getattr(core.scheduler, "_gr_owner", None) is None
    terminal = [out for out in outputs if out.request_id == name and out.finish_reason is not None]
    assert len(terminal) == 1
    assert terminal[0].finish_reason is not FinishReason.ERROR


@pytest.mark.parametrize("rejection", ["kv_capacity", "width", "budget"])
def test_rejected_queued_gr_add_returns_error_then_valid_request_completes(core, rejection):
    bad = batch("bad")
    if rejection == "kv_capacity":
        # Keep the model-length limit larger than the total physical KV pool.
        core.scheduler.kv_cache_manager.max_model_len = 256
        bad.items[0].request.prompt_token_ids = np.full(129, 1, dtype=np.int64)
    else:
        params = msgspec.structs.replace(
            bad.beam_params, **({"beam_width": 8} if rejection == "width" else {"max_tokens": 4})
        )
        bad = msgspec.structs.replace(bad, beam_params=params)
    free = core.scheduler.kv_cache_manager.block_pool.get_num_free_blocks()
    enqueue_gr_batch(core, bad)
    # The input thread only queues the batch. All checks run on the Core thread.
    assert core.input_queue.qsize() == 1
    assert core.output_queue.empty()
    assert not getattr(core.scheduler, "_gr_v1_sessions", {})
    core._process_input_queue()
    assert_one_error(core, "bad")
    assert core.is_running()
    assert not core.scheduler.requests
    assert not core.scheduler.waiting
    assert not getattr(core.scheduler, "_gr_v1_sessions", {})
    assert getattr(core.scheduler, "_gr_owner_generation", 0) == 0
    assert getattr(core.scheduler, "_gr_execution_capacity", None) is None
    assert core.scheduler.kv_cache_manager.block_pool.get_num_free_blocks() == free
    enqueue_gr_batch(core, batch("good"))
    core._process_input_queue()
    complete(core, "good")
    assert core.output_queue.empty()
    assert core.scheduler.kv_cache_manager.block_pool.get_num_free_blocks() == free


@pytest.mark.parametrize("rejection", ["ordinary", "duplicate", "oversized_gr"])
def test_queued_rejection_preserves_existing_gr_owner_and_in_flight_work(core, rejection):
    enqueue_gr_batch(core, batch("active"))
    core._process_input_queue()
    scheduler = core.scheduler
    session = scheduler._gr_v1_sessions["active"]
    native = scheduler.requests["active"]
    first = scheduler.schedule()
    free = scheduler.kv_cache_manager.block_pool.get_num_free_blocks()
    generation = scheduler._gr_owner_generation
    pending = set(session._in_flight_dispatches)
    name = "active" if rejection == "duplicate" else "bad"
    rejected = batch(name, client=9, prompt=65 if rejection == "oversized_gr" else 7)
    if rejection == "ordinary":
        core.input_queue.put_nowait(
            (
                EngineCoreRequestType.ADD,
                core.preprocess_add_request(packed_request(rejected.items[0].request)),
            )
        )
    else:
        enqueue_gr_batch(core, rejected)
    core._process_input_queue()
    assert_one_error(core, name, client=9, session=rejection != "ordinary")
    assert scheduler._gr_v1_sessions == {"active": session}
    assert scheduler.requests["active"] is native
    assert scheduler._gr_owner == "active"
    assert scheduler._gr_owner_generation == generation
    assert session._in_flight_dispatches == pending
    assert scheduler.kv_cache_manager.block_pool.get_num_free_blocks() == free
    scheduler.update_from_output(first, receipt(first))
    complete(core, "active")
    assert session.resource_status is GRResourceStatus.CLOSED
    assert core.output_queue.empty()


def test_queued_gr_add_cannot_displace_existing_ordinary_request(core):
    existing = packed_request(batch("ordinary", n=1, client=2).items[0].request)
    core.input_queue.put_nowait((EngineCoreRequestType.ADD, core.preprocess_add_request(existing)))
    core._process_input_queue()
    native = core.scheduler.requests["ordinary"]
    enqueue_gr_batch(core, batch("bad"))
    core._process_input_queue()
    assert_one_error(core, "bad")
    assert core.scheduler.requests == {"ordinary": native}
    assert not getattr(core.scheduler, "_gr_v1_sessions", {})
    complete(core, "ordinary")


def test_input_loop_consumes_valid_add_after_rejection_in_same_queue(core):
    enqueue_gr_batch(core, batch("bad", prompt=65))
    enqueue_gr_batch(core, batch("good"))
    core._process_input_queue()
    assert_one_error(core, "bad")
    assert core.input_queue.empty()
    assert set(core.scheduler.requests) == {"good"}
    complete(core, "good")


def test_public_abort_finishes_all_gr_batch_members(core):
    request = make_multi_batch_request()
    core.scheduler.scheduler_config.max_num_seqs = 2
    core.scheduler.scheduler_config.max_num_batched_tokens = 8
    enqueue_gr_batch(core, request)
    core._process_input_queue()

    assert set(core.scheduler.requests) == {"session-0", "session-0:1"}
    assert not core.is_gr_session_retired(request.batch_id)
    core.abort_requests([request.batch_id])

    assert core.is_gr_session_retired(request.batch_id)
    assert not core.scheduler.requests
    assert not getattr(core.scheduler, "_gr_v1_sessions", {})
    assert not getattr(core.scheduler, "_gr_v1_request_sessions", {})


@pytest.mark.parametrize("selector", ["member", "generator", "all"])
@pytest.mark.parametrize("in_flight", [False, True])
def test_native_finish_returns_entire_gr_batch_and_drains_before_release(core, selector, in_flight):
    request = make_multi_batch_request()
    scheduler = core.scheduler
    pool = scheduler.kv_cache_manager.block_pool
    initial_free = pool.get_num_free_blocks()
    enqueue_gr_batch(core, request)
    core._process_input_queue()
    members = dict(scheduler.requests)
    session = scheduler._gr_v1_sessions[request.batch_id]
    pending = [scheduler.schedule(), scheduler.schedule()] if in_flight else []
    request_ids = {
        "member": "session-0:1",
        "generator": (name for name in ("missing", "session-0:1", "session-0:1")),
        "all": None,
    }[selector]

    finished = scheduler.finish_requests(request_ids, RequestStatus.FINISHED_ABORTED)

    assert {item.request_id for item in finished} == set(members)
    assert len(finished) == 2
    assert all(isinstance(item, Request) and item is members[item.request_id] for item in finished)
    assert all(item.status is RequestStatus.FINISHED_ABORTED for item in finished)
    assert not scheduler.requests
    assert not scheduler.running
    assert not scheduler.waiting
    assert not scheduler.kv_holding_waiting
    assert not scheduler.async_kv_waiting
    assert not scheduler.deferred_waiting
    assert session.status is GRSessionStatus.ABORTED
    assert scheduler.finish_requests(None, RequestStatus.FINISHED_ABORTED) == []

    if in_flight:
        assert session.resource_status is GRResourceStatus.DRAINING
        assert pool.get_num_free_blocks() < initial_free
        for scheduled in pending:
            scheduler.update_from_output(scheduled, receipt(scheduled))
        assert not session._kv_dispatch_leases
        assert session.resource_status is GRResourceStatus.DRAINING
        retirement = scheduler.schedule()
        scheduler.update_from_output(retirement, release_receipt(retirement))
        # Duplicate completion must not free another generation's resources.
        assert consume_gr_retirement(scheduler, retirement, release_receipt(retirement)) is None
    assert session.resource_status is GRResourceStatus.CLOSED
    assert pool.get_num_free_blocks() == initial_free
    assert not scheduler._gr_v1_sessions
    assert not scheduler._gr_v1_request_sessions
    assert getattr(scheduler, "_gr_owner", None) is None


def test_native_abort_all_preserves_none_sentinel(core):
    finished = core.scheduler.finish_requests(None, RequestStatus.FINISHED_ABORTED)

    assert finished == []


@pytest.mark.parametrize("error_type", [ValueError, RuntimeError])
def test_native_add_failure_still_escapes_without_publishing_gr_state(
    core, monkeypatch, error_type
):
    failure = error_type("injected native insertion failure")

    def fail(request):
        raise failure

    # Failure after GR validation, exactly where native queue insertion runs.
    monkeypatch.setattr(core.scheduler, "_enqueue_waiting_request", fail)
    enqueue_gr_batch(core, batch("bad"))
    with pytest.raises(error_type) as raised:
        core._process_input_queue()
    assert raised.value is failure
    assert core.output_queue.empty()
    assert not core.scheduler.requests
    assert not getattr(core.scheduler, "_gr_v1_sessions", {})
    assert getattr(core.scheduler, "_gr_owner_generation", 0) == 0
    assert getattr(core.scheduler, "_gr_execution_capacity", None) is None


def test_inprocess_admission_error_propagates_to_caller(scheduler):
    core = bare_core(scheduler, GREngineCore)
    with pytest.raises(GRAdmissionError, match="total native KV capacity"):
        core.submit_gr_session(batch("bad", prompt=65))
    assert not scheduler.requests
    assert not getattr(scheduler, "_gr_v1_sessions", {})


def test_shutdown_add_keeps_native_abort_semantics(core):
    core.shutdown_state = EngineShutdownState.SHUTTING_DOWN
    enqueue_gr_batch(core, batch("stopping", prompt=65))
    core._process_input_queue()
    client, result = core.output_queue.get_nowait()
    assert client == 3
    assert result.outputs[0].request_id == "stopping"
    assert result.outputs[0].finish_reason is FinishReason.ABORT
    assert core.output_queue.empty()
    assert not core.scheduler.requests
    assert not getattr(core.scheduler, "_gr_v1_sessions", {})


def _four_members():
    request = make_multi_batch_request()
    first, second = request.items
    items = [first, second]
    for index in (2, 3):
        native = msgspec.structs.replace(second.request, request_id=f"{request.batch_id}:{index}")
        items.append(msgspec.structs.replace(second, request=native, item_index=index))
    return msgspec.structs.replace(request, items=tuple(items))


@pytest.mark.l2
@pytest.mark.parametrize("path", ["inproc", "socket", "queued"])
def test_batch_validated_once_and_published_after_last_native_add(core, monkeypatch, path):
    from vllm_gr.v1.core.sched import beam_async_scheduler
    from vllm_gr.v1.engine import beam_admission

    scheduler = core.scheduler
    if path == "inproc":
        core = bare_core(scheduler, GREngineCore, scheduler.gr_trie_count)
    request = make_multi_batch_request()
    validate = Mock(wraps=beam_admission.validate_gr_request)
    monkeypatch.setattr(beam_admission, "validate_gr_request", validate)
    monkeypatch.setattr(beam_async_scheduler, "validate_gr_request", validate)
    platform = Mock()
    core._gr_validate_platform_request = platform
    add = core.add_request
    added = []

    def check_add(*args):
        add(*args)
        added.append(args[0])
        assert scheduler.is_gr_session_retired(request.batch_id)
        assert not scheduler._gr_v1_request_sessions
        with pytest.raises(RuntimeError, match="Cannot schedule"):
            scheduler.schedule()

    monkeypatch.setattr(core, "add_request", check_add)
    if path == "socket":
        from tests.contract.test_engine_core_protocol_contracts import _socket_loop

        with _socket_loop(monkeypatch) as transport:
            transport.send(GRRequestType.SUBMIT_GR_SESSION, request)
            kind, request = transport.engine.input_queue.get(timeout=5)
            assert transport.engine.input_queue.empty()
            validate.assert_not_called()
            core._handle_client_request(kind, request)
    elif path == "queued":
        enqueue_gr_batch(core, request)
        validate.assert_not_called()
        core._process_input_queue()
    else:
        core.submit_gr_session(request)
    validate.assert_called_once_with(
        request, config=core.vllm_config, trie_count=scheduler.gr_trie_count
    )
    platform.assert_called_once_with(request)
    session = scheduler._gr_v1_sessions[request.batch_id]
    assert session.request is request
    assert list(scheduler.waiting) == added
    assert len(added) == 2
    assert scheduler._gr_v1_request_sessions == dict.fromkeys(session.request_ids, request.batch_id)


@pytest.mark.l2
def test_direct_scheduler_does_not_trust_a_gr_member(scheduler):
    request = make_multi_batch_request()
    scheduler.bind_gr_trie_count(1)
    bad = msgspec.structs.replace(
        request, items=(request.items[0], msgspec.structs.replace(request.items[1], trie_id=1))
    )
    native = Request.from_engine_core_request(
        packed_request(bad.items[0].request), block_hasher=None
    )
    native.gr_batch_request = bad
    native.gr_batch_member_index = 0
    with pytest.raises(GRAdmissionError, match="trie_id"):
        scheduler.add_request(native)
    assert not scheduler.requests and not scheduler.waiting


@pytest.mark.l2
@pytest.mark.parametrize("position", [0, 1, 3])
@pytest.mark.parametrize("fault", ["enqueue", "registered", "deferred", "immediate"])
def test_failed_batch_undoes_only_its_members(core, monkeypatch, position, fault):
    from collections import defaultdict

    scheduler = core.scheduler
    enqueue_gr_batch(core, batch("existing"))
    core._process_input_queue()
    existing = scheduler.requests["existing"]
    owner = scheduler._gr_v1_sessions["existing"]
    capacity = scheduler._gr_execution_capacity
    free = scheduler.kv_cache_manager.block_pool.get_num_free_blocks()
    request = _four_members()
    key = request.items[0].request.request_id
    scheduler.finished_req_ids.add(key)
    scheduler.finished_req_ids_dict = defaultdict(set, {0: {key}})
    added = []
    enqueue = scheduler._enqueue_waiting_request
    add = core.add_request
    error = RuntimeError("native registration failed")

    def fail_after_enqueue(member):
        enqueue(member)
        if member.gr_batch_member_index == position and fault in ("enqueue", "deferred"):
            raise error

    def fail_after_registration(member, *args):
        added.append(member)
        add(member, *args)
        if member.gr_batch_member_index == position and fault == "registered":
            raise error

    if fault == "deferred":
        scheduler._gr_pending_enqueues = [existing]
    elif fault == "immediate":
        request.items[position].request.abort_immediately = True
    with monkeypatch.context() as scoped:
        scoped.setattr(scheduler, "_enqueue_waiting_request", fail_after_enqueue)
        scoped.setattr(core, "add_request", fail_after_registration)
        enqueue_gr_batch(core, request)
        if fault == "immediate":
            core._process_input_queue()
            assert_one_error(core, request.batch_id, client=0)
        else:
            with pytest.raises(RuntimeError) as raised:
                core._process_input_queue()
            assert raised.value is error
    assert len(added) == position + 1
    assert all(
        r.is_finished() for r in added if r is not added[-1] or fault not in ("enqueue", "deferred")
    )
    assert scheduler._gr_adding is None
    assert scheduler.requests == {"existing": existing}
    assert list(scheduler.waiting) == [existing]
    assert not scheduler.kv_holding_waiting and not scheduler.async_kv_waiting
    assert not scheduler.deferred_waiting
    if fault == "deferred":
        assert scheduler._gr_pending_enqueues == [existing]
        scheduler._gr_pending_enqueues = None
    assert scheduler._gr_v1_sessions == {"existing": owner}
    assert scheduler._gr_v1_request_sessions == {"existing": "existing"}
    assert scheduler._gr_execution_capacity is capacity
    assert scheduler.finished_req_ids == {key}
    assert scheduler.finished_req_ids_dict == {0: {key}}
    assert scheduler.kv_cache_manager.block_pool.get_num_free_blocks() == free
    assert core.output_queue.empty()


@pytest.mark.l2
def test_partial_publication_is_undone_before_id_reuse(core):
    class BrokenMap(dict[str, str]):
        def update(self, *args, **kwargs):
            key, value = next(iter(args[0]))
            self[key] = value
            raise RuntimeError("publication failed")

    scheduler = core.scheduler
    scheduler._gr_v1_request_sessions = BrokenMap()
    request = make_multi_batch_request()
    enqueue_gr_batch(core, request)
    with pytest.raises(RuntimeError, match="publication failed"):
        core._process_input_queue()
    assert not scheduler.requests and not scheduler.waiting
    assert not scheduler._gr_v1_sessions and not scheduler._gr_v1_request_sessions
    assert not scheduler.finished_req_ids
    assert scheduler._gr_execution_capacity is None
    assert scheduler.is_gr_session_retired(request.batch_id)
    # A caller may still have queued cancellation before learning of the failure.
    core.abort_requests([request.batch_id])
    core.abort_requests([request.batch_id])
    assert not scheduler.finished_req_ids
    scheduler._gr_v1_request_sessions = {}
    enqueue_gr_batch(core, request)
    core._process_input_queue()
    complete(core, request.batch_id)


@pytest.mark.l2
@pytest.mark.parametrize("fault", ["nested", "replaced", "missing", "out_of_order"])
def test_batch_scope_rejects_reentry_or_wrong_member(core, monkeypatch, fault):
    from copy import copy

    scheduler = core.scheduler
    request = make_multi_batch_request()
    add = core.add_request

    def inject(member, *args):
        if member.gr_batch_member_index == 0:
            add(member, *args)
        elif fault == "nested":
            core._handle_client_request(GRRequestType.SUBMIT_GR_SESSION, batch("other"))
        elif fault == "replaced":
            add(copy(member), *args)
        elif fault == "out_of_order":
            add(scheduler.requests[request.batch_id], *args)

    monkeypatch.setattr(core, "add_request", inject)
    enqueue_gr_batch(core, request)
    with pytest.raises(RuntimeError, match="Nested|Unexpected|Incomplete"):
        core._process_input_queue()
    assert not scheduler.requests and not scheduler.waiting
    assert not scheduler._gr_v1_sessions and not scheduler._gr_v1_request_sessions
    assert not scheduler.finished_req_ids


@pytest.mark.l2
@pytest.mark.parametrize("inproc,paused", [(True, False), (False, False), (False, True)])
def test_disabled_beam_rejects_session_and_preserves_ordinary_add(core, tmp_path, inproc, paused):
    import asyncio
    from types import SimpleNamespace
    from unittest.mock import AsyncMock

    from tests.v1.engine.test_async_scheduling_scheduler import _make_scheduler
    from vllm_gr.config import GRAttentionBackend, GRConfig
    from vllm_gr.v1.engine.beam_session_client import (
        abort_gr_session_async,
        abort_gr_session_sync,
    )

    scheduler = _make_scheduler(tmp_path, beam=False)
    GRConfig(attention_backend=GRAttentionBackend.CUSTOM).write_to_vllm_config(
        scheduler.vllm_config
    )
    if inproc:
        core = bare_core(scheduler, GREngineCore, trie_count=None)
    else:
        core.scheduler = scheduler
        core.vllm_config = scheduler.vllm_config
        core.reject_new_requests = paused
    request = batch("disabled")
    if inproc:
        with pytest.raises(GRAdmissionError, match="beam_width"):
            core.submit_gr_session(request)
    else:
        core._handle_client_request(GRRequestType.SUBMIT_GR_SESSION, request)
        if paused:
            _, outputs = core.output_queue.get_nowait()
            assert outputs.outputs[0].error.code == "engine_paused"
        else:
            assert_one_error(core, "disabled")
    assert not scheduler.requests

    # Cancellation may reach the Core before the frontend sees the rejection.
    engine = SimpleNamespace(output_processor=Mock())
    if inproc:
        engine.engine_core = SimpleNamespace(engine_core=core, abort_requests=core.abort_requests)
        engine.step = Mock(side_effect=AssertionError("a rejected session cannot need a step"))
        abort_gr_session_sync(engine, request.batch_id)
        engine.step.assert_not_called()
    else:
        abort = AsyncMock(side_effect=core.abort_requests)
        utility = AsyncMock(side_effect=lambda method, sid: getattr(core, method)(sid))
        engine.engine_core = SimpleNamespace(abort_requests_async=abort, call_utility_async=utility)
        asyncio.run(asyncio.wait_for(abort_gr_session_async(engine, request.batch_id), timeout=1))
        abort.assert_awaited_once_with([request.batch_id])
        utility.assert_awaited_once_with("is_gr_session_retired", request.batch_id)
        assert core.output_queue.empty()

    ordinary = packed_request(batch("ordinary", n=1).items[0].request)
    prepared = core.preprocess_add_request(ordinary)
    if inproc:
        core.add_request(*prepared)
    else:
        core.reject_new_requests = False
        core._handle_client_request(EngineCoreRequestType.ADD, prepared)
    assert scheduler.schedule().num_scheduled_tokens == {"ordinary": 7}


@pytest.mark.l2
@pytest.mark.parametrize("session", [True, False])
def test_mp_rejection_logs_owner_and_reason_once(core, monkeypatch, session):
    from vllm_gr.v1.engine import core_proc

    warning = Mock()
    monkeypatch.setattr(core_proc.logger, "warning", warning)
    request = batch("refused")
    rejection = GRAdmissionError("capacity exhausted")
    if session:
        monkeypatch.setattr(core.scheduler, "gr_batch_admission", Mock(side_effect=rejection))
        core._handle_client_request(GRRequestType.SUBMIT_GR_SESSION, request)
    else:
        prepared = core.preprocess_add_request(packed_request(request.items[0].request))
        monkeypatch.setattr(core, "add_request", Mock(side_effect=rejection))
        core._handle_client_request(EngineCoreRequestType.ADD, prepared)
    assert_one_error(core, request.batch_id, session=session)
    warning.assert_called_once_with("Rejected GR request %s: %s", request.batch_id, str(rejection))


@pytest.mark.l2
def test_missing_trie_capacity_is_an_engine_failure(core):
    core.scheduler._gr_trie_count = None
    local = bare_core(core.scheduler, GREngineCore, trie_count=None)
    with pytest.raises(RuntimeError, match="Trie count is not initialized"):
        local.submit_gr_session(batch("not-ready"))
    core._handle_client_request(GRRequestType.SUBMIT_GR_SESSION, batch("not-ready"))
    _, outputs = core.output_queue.get_nowait()
    assert outputs.outputs[0].finish_reason is FinishReason.ERROR
    assert not outputs.outputs[0].kv_transfer_params
    assert not core.scheduler.requests


@pytest.mark.l2
def test_invalid_batch_raises_inproc_and_returns_retryable_error_during_mp_pause(core):
    request = make_multi_batch_request()
    request.items[1].request.prompt_token_ids = np.array([-1], dtype=np.int64)
    local = bare_core(core.scheduler, GREngineCore, core.scheduler.gr_trie_count)
    core.reject_new_requests = True
    with pytest.raises(GRAdmissionError, match="negative|non-negative|nonnegative"):
        local.submit_gr_session(request)
    core._handle_client_request(GRRequestType.SUBMIT_GR_SESSION, request)
    _, outputs = core.output_queue.get_nowait()
    assert len(outputs.outputs) == 1 and outputs.outputs[0].error.code == "engine_paused"
    assert outputs.outputs[0].error.retryable
    assert core.output_queue.empty() and not core.scheduler.requests


@pytest.mark.l2
def test_plain_inproc_client_rejects_beam_before_registration():
    from types import SimpleNamespace

    from vllm.exceptions import VLLMValidationError
    from vllm.v1.engine.core_client import InprocClient

    from vllm_gr.entrypoints.beam_search.client import BeamSearchClient
    from vllm_gr.v1.engine.beam_session_client import submit_gr_session_sync

    engine = SimpleNamespace(
        vllm_config=SimpleNamespace(additional_config={}),
        engine_core=object.__new__(InprocClient),
        output_processor=SimpleNamespace(
            request_states={}, add_request=Mock(), abort_requests=Mock()
        ),
        abort_gr_session=Mock(),
        release_gr_session=Mock(),
    )
    engine.submit_gr_session = lambda request: submit_gr_session_sync(engine, request)
    client = BeamSearchClient(SimpleNamespace(llm_engine=engine))
    with pytest.raises(VLLMValidationError, match="gr.beam_width"):
        client.submit_once(make_batch_request())
    engine.output_processor.add_request.assert_not_called()
    engine.output_processor.abort_requests.assert_not_called()
    engine.abort_gr_session.assert_not_called()
    engine.release_gr_session.assert_not_called()


@pytest.mark.l2
def test_async_client_rejects_beam_before_registration():
    import asyncio
    from types import SimpleNamespace
    from unittest.mock import AsyncMock

    from vllm.exceptions import VLLMValidationError

    from tests.helpers.beam_requests import make_mp_client
    from tests.v1.engine.test_inproc_engine_client import _frontend_engine
    from vllm_gr.entrypoints.beam_search.client import AsyncBeamSearchClient
    from vllm_gr.v1.engine.beam_session_client import submit_gr_session_async

    engine, routes = _frontend_engine(make_mp_client(online=True))
    engine.vllm_config = SimpleNamespace(additional_config={})
    engine.submit_gr_session = lambda request: submit_gr_session_async(engine, request)
    engine.abort_gr_session = AsyncMock()
    engine.release_gr_session = AsyncMock()
    client = AsyncBeamSearchClient(engine_client=engine)
    with pytest.raises(VLLMValidationError, match="gr.beam_width"):
        asyncio.run(client.submit_once(make_batch_request()))
    assert not routes
    engine.engine_core._send_input.assert_not_called()
    engine.abort_gr_session.assert_not_called()
    engine.release_gr_session.assert_not_called()


@pytest.mark.l2
@pytest.mark.parametrize("collision", ["both", "batch", "leader", "member"])
def test_sync_mp_duplicate_preserves_original_route(collision):
    from types import SimpleNamespace

    from vllm.exceptions import VLLMValidationError

    from tests.helpers.beam_requests import make_mp_client
    from tests.v1.engine.test_inproc_engine_client import _frontend_engine
    from vllm_gr.entrypoints.beam_search.client import BeamSearchClient
    from vllm_gr.v1.engine.beam_session_client import submit_gr_session_sync

    engine, routes = _frontend_engine(make_mp_client(online=False))
    engine.submit_gr_session = lambda request: submit_gr_session_sync(engine, request)
    engine.abort_gr_session = Mock()
    engine.release_gr_session = Mock()
    frontend = BeamSearchClient(SimpleNamespace(llm_engine=engine))
    request = make_multi_batch_request()
    frontend.submit_once(request)
    owner = routes[request.batch_id]
    duplicate = make_multi_batch_request()
    if collision == "batch":
        duplicate.items[0].request.request_id = "other"
    elif collision == "leader":
        duplicate = msgspec.structs.replace(duplicate, batch_id="other")
    elif collision == "member":
        duplicate = make_batch_request(request_id=request.items[1].request.request_id)
    with pytest.raises(VLLMValidationError, match="already exists"):
        frontend.submit_once(duplicate)
    assert routes[request.batch_id] is owner
    engine.engine_core._send_input.assert_called_once()
    assert engine.engine_core._send_input.call_args.args[1] is request
    engine.abort_gr_session.assert_not_called()


@pytest.mark.l2
@pytest.mark.parametrize("cancel", [False, True])
@pytest.mark.parametrize("member", [0, 1])
def test_async_mp_duplicate_preserves_original_route(core, cancel, member):
    import asyncio
    from unittest.mock import AsyncMock

    from vllm.exceptions import VLLMValidationError

    from tests.helpers.beam_requests import make_mp_client
    from tests.v1.engine.test_inproc_engine_client import _frontend_engine
    from vllm_gr.entrypoints.beam_search.client import AsyncBeamSearchClient
    from vllm_gr.v1.engine.beam_session_client import submit_gr_session_async

    async def run():
        engine, routes = _frontend_engine(make_mp_client(online=True))
        engine.vllm_config = core.vllm_config
        engine.engine_core._send_input.side_effect = lambda kind, batch: core.submit_gr_session(
            batch
        )
        engine.submit_gr_session = lambda request: submit_gr_session_async(engine, request)
        engine.abort_gr_session = AsyncMock(side_effect=lambda sid: core.abort_requests([sid]))
        engine.release_gr_session = AsyncMock()
        frontend = AsyncBeamSearchClient(engine_client=engine)
        request = make_multi_batch_request()
        await frontend.submit_once(request)
        duplicate = make_batch_request(request_id=request.items[member].request.request_id)
        owner = routes[request.batch_id]
        if cancel:
            started, release = asyncio.Event(), asyncio.Event()

            async def submit(duplicate):
                started.set()
                await release.wait()
                return await submit_gr_session_async(engine, duplicate)

            engine.submit_gr_session = submit
            task = asyncio.create_task(frontend.submit_once(duplicate))
            await started.wait()
            task.cancel()
            release.set()
            with pytest.raises(asyncio.CancelledError):
                await task
        else:
            with pytest.raises(VLLMValidationError, match="already exists"):
                await frontend.submit_once(duplicate)
        assert routes[request.batch_id] is owner
        engine.engine_core._send_input.assert_awaited_once()
        assert engine.engine_core._send_input.await_args.args[1] is request
        engine.abort_gr_session.assert_not_called()
        assert set(core.scheduler.requests) == {item.request.request_id for item in request.items}
        complete(core, request.batch_id)

    asyncio.run(run())


@pytest.mark.l2
def test_sync_client_failure_leaves_no_route_and_does_not_abort_reused_id(scheduler, monkeypatch):
    from types import SimpleNamespace

    from vllm.exceptions import VLLMValidationError

    from tests.v1.engine.test_inproc_engine_client import _frontend_engine
    from vllm_gr.entrypoints.beam_search.client import BeamSearchClient
    from vllm_gr.entrypoints.beam_search.exceptions import BeamSearchEngineError
    from vllm_gr.v1.engine.beam_session_client import submit_gr_session_sync
    from vllm_gr.v1.engine.core_client import GRInprocClient

    core = bare_core(scheduler, GREngineCore)
    client = object.__new__(GRInprocClient)
    client.engine_core = core
    engine, routes = _frontend_engine(client)
    engine.submit_gr_session = lambda request: submit_gr_session_sync(engine, request)
    engine.abort_gr_session = Mock()
    engine.release_gr_session = Mock()
    frontend = BeamSearchClient(SimpleNamespace(llm_engine=engine))
    request = make_multi_batch_request()
    add = core.add_request

    def fail_on_second(member, *args):
        add(member, *args)
        if member.gr_batch_member_index == 1:
            raise RuntimeError("failed after insert")

    with monkeypatch.context() as scoped:
        scoped.setattr(core, "add_request", fail_on_second)
        with pytest.raises(BeamSearchEngineError, match="failed after insert"):
            frontend.submit_once(request)
    assert not routes and not scheduler.requests and not scheduler.waiting
    assert scheduler.is_gr_session_retired(request.batch_id)

    frontend.submit_once(request)
    previous = scheduler.requests.copy()
    route = routes[request.batch_id]
    with pytest.raises(VLLMValidationError, match="already exists"):
        frontend.submit_once(make_multi_batch_request())
    assert routes[request.batch_id] is route
    assert scheduler.requests == previous
    engine.abort_gr_session.assert_not_called()


@pytest.mark.l2
@pytest.mark.parametrize("multiprocess", [False, True], ids=["inproc", "sync-mp"])
@pytest.mark.parametrize(
    ("options", "field", "keep_existing"),
    [
        ({"n": 2, "seed": 2**64 - 1}, "seed", False),
        ({"n": 3, "seed": 2**64 - 2}, "seed", True),
        ({"seed": 2**64}, "seed", False),
        ({"seed": -(2**63) - 1}, "seed", False),
        ({"seed": True}, "seed", False),
        ({"seed": 1.2}, "seed", False),
        ({"top_k": True}, "top_k", False),
    ],
)
def test_rejected_sampling_leaves_engine_reusable(
    scheduler, multiprocess, options, field, keep_existing
):
    from vllm import SamplingParams
    from vllm.v1.engine.core_client import SyncMPClient
    from vllm.v1.engine.llm_engine import LLMEngine
    from vllm.v1.serial_utils import MsgpackEncoder

    from tests.v1.engine.test_inproc_engine_client import (
        _frontend_state,
        _input_processor,
        _ordinary_request,
        _output_processor,
    )
    from vllm_gr.platforms.npu.gr.admission import validate_ordinary_request
    from vllm_gr.v1.engine.core_client import GRInprocClient
    from vllm_gr.v1.engine.core_client_patch import apply_async_llm_patches

    apply_async_llm_patches()
    engine = object.__new__(LLMEngine)
    engine.dp_group = None
    engine.output_processor = _output_processor()
    engine.input_processor = _input_processor()
    engine.vllm_config = scheduler.vllm_config
    socket = Mock()
    if multiprocess:
        # Exercise the native ADD packing and MessagePack encoder up to the socket.
        client = object.__new__(SyncMPClient)
        client.is_dp = client.engines_running = False
        client.resources = Mock(engine_dead=False)
        client.core_engine = b"0"
        client.encoder = MsgpackEncoder()
        client.input_socket = socket
        engine.engine_core = client
    else:
        core = bare_core(scheduler, GREngineCore)
        core._gr_validate_ordinary = validate_ordinary_request
        engine.engine_core = object.__new__(GRInprocClient)
        engine.engine_core.engine_core = core
    if keep_existing:
        other = _ordinary_request()
        other.request_id = "other"
        engine.add_request(other.request_id, other, other.sampling_params)
    before = scheduler.requests.copy()
    socket.reset_mock()

    # The preprocessed prompt owns its params, even if a different argument is passed.
    request = _ordinary_request()
    request.sampling_params = SamplingParams(temperature=0.6, max_tokens=1, **options)
    with pytest.raises(GRAdmissionError, match=field):
        engine.add_request(request.request_id, request, SamplingParams())
    socket.send_multipart.assert_not_called()
    assert scheduler.requests == before
    if keep_existing:
        assert _frontend_state(engine.output_processor) == (1, 1, 0)
        engine.abort_request(["other"])
        if multiprocess:
            socket.send_multipart.assert_called_once()
            assert socket.send_multipart.call_args.args[0][1] == EngineCoreRequestType.ABORT.value
            socket.reset_mock()

    assert _frontend_state(engine.output_processor) == (0, 0, 0)
    assert not engine.has_unfinished_requests()
    assert not scheduler.waiting and not scheduler.requests

    # The upper inclusive seed is valid for the final child.
    valid = _ordinary_request()
    valid.sampling_params = SamplingParams(
        n=2, temperature=0.6, seed=2**64 - 2, max_tokens=1, detokenize=False
    )
    engine.add_request(request_id=valid.request_id, prompt=valid, params=valid.sampling_params)
    children = list(engine.output_processor.request_states)
    assert len(children) == 2 and engine.has_unfinished_requests()
    if multiprocess:
        assert [call.args[0][1] for call in socket.send_multipart.call_args_list] == [
            EngineCoreRequestType.ADD.value,
            EngineCoreRequestType.ADD.value,
        ]
    else:
        assert set(scheduler.requests) == set(children)
        engine.engine_core.abort_requests(children)
    for child in children:
        engine.output_processor.process_outputs(
            [
                EngineCoreOutput(
                    request_id=child, new_token_ids=[1], finish_reason=FinishReason.LENGTH
                )
            ]
        )
    assert _frontend_state(engine.output_processor) == (0, 0, 0)
    assert not engine.has_unfinished_requests()
    if not multiprocess:
        engine.engine_core.submit_gr_session(batch("next"))
        assert set(scheduler.requests) == {"next"}


@pytest.mark.l2
def test_rollback_failure_stops_inproc_client_and_preserves_cause(scheduler, monkeypatch):
    from vllm.v1.engine.exceptions import EngineDeadError

    from vllm_gr.v1.core.sched.gr_scheduler import GRBatchRollbackError
    from vllm_gr.v1.engine.core_client import GRInprocClient

    core = bare_core(scheduler, GREngineCore)
    client = object.__new__(GRInprocClient)
    client.engine_core = core
    add = core.add_request
    failure = GRAdmissionError("insertion failed")

    def fail(*args):
        add(*args)
        raise failure

    monkeypatch.setattr(core, "add_request", fail)
    monkeypatch.setattr(scheduler, "_free_request", Mock(side_effect=RuntimeError("free failed")))
    with pytest.raises(EngineDeadError) as error:
        client.submit_gr_session(make_multi_batch_request())
    cause = error.value.__cause__
    assert isinstance(cause, GRBatchRollbackError)
    assert cause.__cause__ is failure
    assert "free failed" in str(cause)
    assert scheduler._gr_adding is None
    with pytest.raises(EngineDeadError):
        client.submit_gr_session(batch("next"))


@pytest.mark.l2
def test_mp_rollback_failure_escapes_without_preprocessing_reply(core, monkeypatch):
    from vllm_gr.v1.core.sched.gr_scheduler import GRBatchRollbackError

    failure = GRAdmissionError("second member refused")
    add = core.add_request

    def fail_second(member, wave):
        if member.gr_batch_member_index == 1:
            raise failure
        add(member, wave)

    monkeypatch.setattr(core, "add_request", fail_second)
    monkeypatch.setattr(
        core.scheduler, "_free_request", Mock(side_effect=RuntimeError("free failed"))
    )
    enqueue_gr_batch(core, make_multi_batch_request())
    with pytest.raises(GRBatchRollbackError, match="free failed") as raised:
        core._process_input_queue()
    assert raised.value.__cause__ is failure
    assert core.output_queue.empty()


@pytest.mark.l2
def test_rejected_late_member_returns_one_error_and_leaves_inflight_owner(core, monkeypatch):
    scheduler = core.scheduler
    enqueue_gr_batch(core, batch("active"))
    core._process_input_queue()
    first = scheduler.schedule()
    session = scheduler._gr_v1_sessions["active"]
    pending = set(session._in_flight_dispatches)
    native = scheduler.requests["active"]
    generation = scheduler._gr_owner_generation
    free = scheduler.kv_cache_manager.block_pool.get_num_free_blocks()
    add = core.add_request

    def reject(member, *args):
        add(member, *args)
        if member.gr_batch_member_index == 1:
            raise GRAdmissionError("later member refused")

    request = make_multi_batch_request()
    monkeypatch.setattr(core, "add_request", reject)
    core._handle_client_request(GRRequestType.SUBMIT_GR_SESSION, request)
    assert_one_error(core, request.batch_id, client=0)
    assert core.output_queue.empty()
    assert scheduler.requests == {"active": native}
    assert scheduler._gr_owner == "active" and scheduler._gr_owner_generation == generation
    assert scheduler._gr_v1_sessions == {"active": session}
    assert scheduler._gr_v1_request_sessions == {"active": "active"}
    assert session._in_flight_dispatches == pending
    assert scheduler.kv_cache_manager.block_pool.get_num_free_blocks() == free
    scheduler.update_from_output(first, receipt(first))
    complete(core, "active")


pytestmark = pytest.mark.cpu_test


@pytest.mark.l2
@pytest.mark.parametrize("inproc", [True, False])
def test_second_member_preprocessing_fault_precedes_all_adds(core, monkeypatch, inproc):
    request = make_multi_batch_request()
    if inproc:
        core = bare_core(core.scheduler, GREngineCore, trie_count=None)
    native = core.preprocess_add_request
    failure = RuntimeError("second member failed")

    def preprocess(member):
        if member.request_id == request.items[1].request.request_id:
            raise failure
        return native(member)

    monkeypatch.setattr(core, "preprocess_add_request", preprocess)
    add = Mock(wraps=core.add_request)
    monkeypatch.setattr(core, "add_request", add)
    if inproc:
        with pytest.raises(RuntimeError) as caught:
            core.submit_gr_session(request)
        assert caught.value is failure
    else:
        enqueue_gr_batch(core, request)
        core._process_input_queue()
        client, response = core.output_queue.get_nowait()
        assert client == request.items[0].request.client_index
        (output,) = response.outputs
        assert output.request_id == request.batch_id
        assert output.finish_reason is FinishReason.ERROR
        assert output.kv_transfer_params is None and output.error is None
        assert core.output_queue.empty()
    add.assert_not_called()
    assert not core.scheduler.requests
    assert not core.scheduler._gr_v1_sessions
    monkeypatch.setattr(core, "preprocess_add_request", native)
    core.submit_gr_session(request)
    assert len(core.scheduler.requests) == 2
