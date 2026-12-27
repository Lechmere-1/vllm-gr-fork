# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
# pytest decorators are untyped in the mypy-only pre-commit environments.
# mypy: disable-error-code="misc,no-untyped-def,var-annotated,no-untyped-call"
import asyncio
from collections import deque
from contextlib import nullcontext
from functools import partial
from queue import Queue
from types import MethodType, SimpleNamespace
from typing import Any, cast
from unittest.mock import Mock, call

import msgspec
import pytest
from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.kv_cache_manager import KVCacheBlocks
from vllm.v1.core.kv_cache_utils import BlockHash, make_block_hash_with_group_id
from vllm.v1.core.sched.interface import PauseState
from vllm.v1.core.sched.request_queue import FCFSRequestQueue, SchedulingPolicy
from vllm.v1.core.single_type_kv_cache_manager import SingleTypeKVCacheManager
from vllm.v1.engine import (
    EngineCoreOutput,
    EngineCoreOutputs,
    EngineCoreRequest,
    FinishReason,
)

from tests.helpers.beam_requests import make_batch_request, make_multi_batch_request
from tests.helpers.gr_config import publish_test_limits
from vllm_gr.config.models import UserKVConfig
from vllm_gr.platforms.npu.gr.user_kv import AscendUserKVGraphPolicy
from vllm_gr.user_kv import USER_KV_EXTRA_ARG, UserKVRef, history_token_digest
from vllm_gr.v1.beam.batch_contracts import (
    BEAM_BATCH_PROTOCOL_VERSION,
    PREFILL_BUDGET_EXCEEDED_CODE,
    BeamBatchFailure,
    BeamBatchRequest,
    BeamBatchResult,
    GRAdmissionError,
)
from vllm_gr.v1.beam.dispatch import (
    GR_RETIRE_OUTPUT_ATTR,
    GR_RETIRE_RESULT_ATTR,
    GR_STAGE_OUTPUT_ATTR,
    GR_WORKER_RESULT_ATTR,
    GRDeviceStateRef,
    GRRetireResult,
    GRStageKind,
    GRWorkerResult,
)
from vllm_gr.v1.core.sched.beam_async_scheduler import (
    _admit_owner,
    _first_prefill_cache_pins,
    _gr_session_ready_to_finalize,
    _release_owner,
    abort_gr_session,
    add_gr_session,
    attach_gr_retirement,
    attach_gr_stage_metadata,
    can_issue_gr_stage,
    consume_gr_retirement,
    gr_admission,
    reset_gr_prefix_cache,
    update_gr_from_output,
)
from vllm_gr.v1.core.sched.beam_session import (
    GRResourceStatus,
    GRSessionState,
    GRSessionStatus,
)
from vllm_gr.v1.core.sched.gr_scheduler import (
    _GR_FINALIZING_IDS_ATTR,
    GRSchedulerMixin,
    _expand_gr_abort_request_ids,
    _finalize_ready_gr_session,
    _sync_gr_sessions_after_native_finish,
)
from vllm_gr.v1.core.user_kv_cache import UserKVCache
from vllm_gr.v1.engine.beam_session_client import (
    SyncGRSessionHandle,
    _terminal_result,
    abort_gr_session_async,
    abort_gr_session_sync,
    submit_gr_session_async,
    submit_gr_session_sync,
    wait_gr_session_sync,
)
from vllm_gr.v1.engine.core import GREngineCore
from vllm_gr.v1.engine.wire import GRRequestType


class _RequestStub:
    """Match native Request identity semantics used by the real queues."""

    request_id: str

    def __init__(self, **attributes: Any) -> None:
        self.__dict__.update(attributes)


def _scheduler() -> SimpleNamespace:
    native_request = _RequestStub(
        request_id="session-0",
        is_prefill_chunk=False,
        num_output_placeholders=0,
        num_prompt_tokens=3,
        num_computed_tokens=3,
    )
    return SimpleNamespace(
        block_size=16,
        cache_config=SimpleNamespace(block_size=16),
        scheduler_config=SimpleNamespace(async_scheduling=True, max_num_batched_tokens=4096),
        requests={"session-0": native_request},
        policy=SchedulingPolicy.FCFS,
        waiting=FCFSRequestQueue(),
        kv_holding_waiting=FCFSRequestQueue(),
        async_kv_waiting=FCFSRequestQueue(),
        running=[],
        pause_state=PauseState.UNPAUSED,
    )


def _scheduler_output() -> SimpleNamespace:
    return SimpleNamespace(num_scheduled_tokens={"session-0": 1})


def _add_scheduled_session(scheduler, request):
    session = add_gr_session(scheduler, request)
    assert _admit_owner(scheduler) is session
    return session


@pytest.mark.l1
def test_single_request_waits_for_transient_watermark_capacity() -> None:
    scheduler = _scheduler()
    owner = _add_scheduled_session(scheduler, make_batch_request())
    scheduler.requests["session-0"].num_prompt_tokens = 32 - owner.max_decode_steps
    scheduler.max_num_active_reqs = 2
    scheduler.running = [SimpleNamespace(request_id="ordinary")]
    scheduler.kv_cache_manager = SimpleNamespace(
        num_kv_cache_groups=1,
        block_pool=SimpleNamespace(num_gpu_blocks=3, get_num_free_blocks=lambda: 2),
        watermark_blocks=1,
        prefix_cache_lookup_enabled=lambda _: False,
    )
    assert _first_prefill_cache_pins(scheduler, owner, None) is None
    scheduler.running.clear()
    assert _first_prefill_cache_pins(scheduler, owner, None) == ()


@pytest.mark.l1
@pytest.mark.parametrize(
    ("queue", "free_blocks", "max_active", "watermark"),
    [("kv_holding_waiting", 1, 2, 1), ("running", 2, 1, 0), ("running", 1, 2, 1)],
)
def test_paused_new_drains_unissued_owner_with_native_kv(
    queue: str, free_blocks: int, max_active: int, watermark: int
) -> None:
    scheduler = _scheduler()
    owner = _add_scheduled_session(scheduler, make_batch_request())
    scheduler.pause_state = PauseState.PAUSED_NEW
    native = scheduler.requests["session-0"]
    native.num_prompt_tokens = 32 - owner.max_decode_steps
    native.num_computed_tokens = 16
    getattr(scheduler, queue).append(native)
    scheduler.max_num_active_reqs = max_active
    scheduler.max_num_scheduled_tokens = 32
    pool = BlockPool(num_gpu_blocks=free_blocks + 2, enable_caching=False, hash_block_size=16)
    held = pool.get_new_blocks(1)
    scheduler.kv_cache_manager = SimpleNamespace(
        num_kv_cache_groups=1,
        block_pool=pool,
        get_blocks=lambda _: KVCacheBlocks((held,)),
        watermark_blocks=watermark,
        prefix_cache_lookup_enabled=lambda _: False,
        allocate_slots=Mock(),
    )
    assert owner.issued_stages == 0
    reset_native = Mock(return_value=True)
    assert not reset_gr_prefix_cache(scheduler, reset_native, reset_running_requests=True)
    reset_native.assert_not_called()

    with gr_admission(scheduler):
        assert scheduler.max_num_scheduled_tokens == 32


@pytest.mark.l1
def test_admission_restores_native_queues_and_prefix_cache_after_failure() -> None:
    scheduler = _scheduler()
    scheduler.max_num_active_reqs = 1
    scheduler.max_num_scheduled_tokens = 32
    scheduler.cache_config.block_size = scheduler.block_size = 8
    native = scheduler.requests["session-0"]
    native.num_prompt_tokens = native.num_tokens = 32
    native.num_computed_tokens = 0
    native.block_hashes = [b"known-block"]
    queues = {
        "waiting": scheduler.waiting,
        "kv_holding_waiting": scheduler.kv_holding_waiting,
        "async_kv_waiting": scheduler.async_kv_waiting,
    }
    scheduler.waiting.add_request(native)
    for name, queue in queues.items():
        ordinary = _RequestStub(request_id=name, is_finished=lambda: False)
        scheduler.requests[name] = ordinary
        queue.add_request(ordinary)
    initial_items = {name: list(queue) for name, queue in queues.items()}
    native.get_max_cache_hit_length = Mock(return_value=8)

    pool = BlockPool(num_gpu_blocks=8, enable_caching=True, hash_block_size=8)
    (hit,) = pool.get_new_blocks(1)
    pool.free_blocks((hit,))
    lookup = Mock(return_value=(([hit],), 8, 0))
    allocate = Mock()
    manager = SimpleNamespace(
        allocate_slots=allocate,
        block_pool=pool,
        coordinator=SimpleNamespace(find_longest_cache_hit=lookup),
        enable_caching=True,
        max_model_len=64,
        num_kv_cache_groups=1,
        prefix_cache_lookup_enabled=lambda _request: True,
        watermark_blocks=0,
    )
    scheduler.kv_cache_manager = manager
    add_gr_session(scheduler, make_batch_request())

    with pytest.raises(RuntimeError, match="native scheduling failed"), gr_admission(scheduler):
        assert list(scheduler.waiting) == [native]
        assert not scheduler.kv_holding_waiting
        assert not scheduler.async_kv_waiting
        assert all(getattr(scheduler, name) is queue for name, queue in queues.items())
        assert manager.allocate_slots is not allocate
        assert hit.ref_cnt == 1
        scheduler.max_num_scheduled_tokens = 0
        raise RuntimeError("native scheduling failed")

    lookup.assert_called_once_with(native.block_hashes, 8)
    assert all(getattr(scheduler, name) is queue for name, queue in queues.items())
    assert {name: list(queue) for name, queue in queues.items()} == initial_items
    assert scheduler.max_num_scheduled_tokens == 32
    assert manager.allocate_slots is allocate
    assert hit.ref_cnt == 0


@pytest.mark.parametrize(
    "call_style", ["default", "positional_false", "positional_true", "keyword_true"]
)
@pytest.mark.parametrize("raise_error", [False, True])
@pytest.mark.parametrize("delegates", [False, True])
def test_scheduler_mixin_processes_subclass_super_chain_once(
    monkeypatch, call_style, raise_error, delegates
) -> None:
    """The static GR mixin delegates once without changing native classes."""

    from vllm_gr.v1.core.sched import beam_async_scheduler as gr_async_scheduler

    native_calls: list[tuple[str, bool]] = []
    retirement_calls: list[object] = []

    class BaseScheduler:
        def __init__(self) -> None:
            coordinator = SimpleNamespace(cache_blocks=lambda *_args, **_kwargs: None)
            self.kv_cache_manager = SimpleNamespace(
                coordinator=coordinator,
                get_computed_blocks=lambda _request: (SimpleNamespace(blocks=()), 0),
                create_kv_cache_blocks=lambda blocks: SimpleNamespace(blocks=blocks),
            )
            self.cache_config = SimpleNamespace(block_size=16)
            self.requests = {}
            self.pause_state = PauseState.UNPAUSED

        def has_requests(self):
            return False

        def add_request(self, request):
            self.requests[request.request_id] = request

        def finish_requests(self, request_ids, finished_status):
            return None

        def reset_prefix_cache(self, *args, **kwargs):
            return True

        def update_from_output(self, *args, **kwargs):
            return {}

        def schedule(self, throttle_prefills=False):
            native_calls.append(("base", throttle_prefills))
            if raise_error:
                raise RuntimeError("native schedule failure")
            return SimpleNamespace(
                num_scheduled_tokens={},
                total_num_scheduled_tokens=0,
                finished_req_ids=set(),
            )

    monkeypatch.setattr(
        gr_async_scheduler,
        "attach_gr_retirement",
        lambda _scheduler, output: retirement_calls.append(output),
    )

    class BalanceScheduler(BaseScheduler):
        def schedule(self, throttle_prefills=False):
            native_calls.append(("balance", throttle_prefills))
            if delegates:
                return super().schedule(throttle_prefills)
            if raise_error:
                raise RuntimeError("native schedule failure")
            return SimpleNamespace(num_scheduled_tokens={})

    class GRBalanceScheduler(GRSchedulerMixin, BalanceScheduler):
        pass

    native_schedule = BaseScheduler.schedule
    platform_schedule = BalanceScheduler.schedule
    scheduler = GRBalanceScheduler()
    assert BaseScheduler.schedule is native_schedule
    assert BalanceScheduler.schedule is platform_schedule
    original_get_computed_blocks = scheduler.kv_cache_manager.get_computed_blocks
    original_cache_blocks = scheduler.kv_cache_manager.coordinator.cache_blocks
    expected_throttle = call_style in ("positional_true", "keyword_true")
    with (
        pytest.raises(RuntimeError, match="native schedule failure")
        if raise_error
        else nullcontext()
    ):
        if call_style == "default":
            output = scheduler.schedule()
        elif call_style == "keyword_true":
            output = scheduler.schedule(throttle_prefills=True)
        else:
            output = scheduler.schedule(expected_throttle)

    expected = [("balance", expected_throttle)]
    if delegates:
        expected.append(("base", expected_throttle))
    assert native_calls == expected
    if raise_error:
        assert retirement_calls == []
    else:
        assert retirement_calls == [output]
        assert output.gr_stage_metadata == {}
    assert not hasattr(scheduler, "_vllm_gr_schedule_patch_depth")
    assert scheduler.kv_cache_manager.get_computed_blocks is original_get_computed_blocks
    assert scheduler.kv_cache_manager.coordinator.cache_blocks is original_cache_blocks


def test_caller_formed_batch_is_one_ordered_scheduler_session() -> None:
    request = make_multi_batch_request()
    scheduler = _scheduler()
    scheduler.scheduler_config.max_num_seqs = 2
    scheduler.scheduler_config.max_num_batched_tokens = 8
    scheduler.requests["session-0:1"] = SimpleNamespace(
        request_id="session-0:1",
        is_prefill_chunk=False,
        num_prompt_tokens=2,
        num_computed_tokens=2,
    )

    session = _add_scheduled_session(scheduler, request)
    output = SimpleNamespace(num_scheduled_tokens={"session-0": 3, "session-0:1": 2})
    metadata = attach_gr_stage_metadata(scheduler, output, session)

    assert session.session_id == "session-0"
    assert session.request_ids == ("session-0", "session-0:1")
    assert session.batch_size == 2
    assert metadata is not None
    assert metadata.request_ids == session.request_ids
    assert metadata.num_prompt_tokens == 5
    assert metadata.num_prompt_tokens_by_request == (3, 2)


@pytest.mark.l1
@pytest.mark.parametrize(
    ("policy", "expected_order"),
    [
        ("fcfs", ["older-low", "later-high", "earlier-high"]),
        ("priority", ["earlier-high", "later-high", "older-low"]),
    ],
)
def test_waiting_sessions_follow_scheduler_policy(policy: str, expected_order: list[str]) -> None:
    scheduler = _scheduler()
    scheduler.scheduler_config.policy = policy

    def enqueue(batch_id: str, priority: int, arrival_time: float):
        batch = make_batch_request()
        item = batch.items[0]
        native = msgspec.structs.replace(
            item.request,
            request_id=batch_id,
            external_req_id=batch_id,
            priority=priority,
            arrival_time=arrival_time,
        )
        new_batch = msgspec.structs.replace(
            batch, batch_id=batch_id, items=(msgspec.structs.replace(item, request=native),)
        )
        return add_gr_session(scheduler, new_batch)

    active = enqueue("active", 0, 1.0)
    native = scheduler.requests.pop("session-0")
    native.request_id = "active"
    scheduler.requests["active"] = native
    assert _admit_owner(scheduler) is active
    assert attach_gr_stage_metadata(
        scheduler, SimpleNamespace(num_scheduled_tokens={"active": 3}), active
    )
    waiting = (
        enqueue("older-low", 10, 2.0),
        enqueue("later-high", -10, 4.0),
        enqueue("earlier-high", -10, 3.0),
    )
    assert _admit_owner(scheduler) is active
    assert all(session.resource_status is GRResourceStatus.WAITING for session in waiting)
    _release_owner(scheduler, active)

    for expected in expected_order:
        owner = _admit_owner(scheduler)
        assert owner is not None
        assert owner.session_id == expected
        _release_owner(scheduler, owner)
    assert _admit_owner(scheduler) is None


@pytest.mark.parametrize("native_block_ids", [False, True])
def test_caller_formed_batch_publishes_kv_blocks_in_member_order(
    native_block_ids: bool,
) -> None:
    scheduler = _scheduler()
    scheduler.scheduler_config.max_num_seqs = 2
    scheduler.scheduler_config.max_num_batched_tokens = 8
    scheduler.requests["session-0:1"] = SimpleNamespace(
        request_id="session-0:1",
        is_prefill_chunk=False,
        num_prompt_tokens=2,
        num_computed_tokens=2,
    )
    blocks = {
        "session-0": (SimpleNamespace(block_id=11), SimpleNamespace(block_id=12)),
        "session-0:1": (SimpleNamespace(block_id=21),),
    }
    touched: list[Any] = []

    def get_blocks(request_id: str) -> Any:
        groups = (blocks[request_id],)
        return KVCacheBlocks(groups) if native_block_ids else SimpleNamespace(blocks=groups)

    scheduler.kv_cache_manager = SimpleNamespace(
        get_blocks=get_blocks,
        block_pool=SimpleNamespace(touch=touched.extend, num_gpu_blocks=8),
        max_model_len=4096,
        enable_caching=False,
        watermark_blocks=0,
    )
    session = _add_scheduled_session(scheduler, make_multi_batch_request())
    output = SimpleNamespace(num_scheduled_tokens={"session-0": 3, "session-0:1": 2})

    metadata = attach_gr_stage_metadata(scheduler, output, session)

    assert metadata is not None
    assert metadata.request_ids == ("session-0", "session-0:1")
    assert metadata.kv_blocks == ((11, 12), (21,))
    assert [block.block_id for block in touched] == [11, 12, 21]
    assert [[block.block_id for block in group] for group in session._kv_dispatch_leases[0]] == [
        [12, 11],
        [21],
    ]


def test_caller_formed_batch_rejects_effective_scheduling_budget() -> None:
    request = make_multi_batch_request()
    scheduler = _scheduler()
    scheduler.scheduler_config.max_num_seqs = 2
    scheduler.scheduler_config.max_num_batched_tokens = 64
    scheduler.max_num_scheduled_tokens = 4

    with pytest.raises(GRAdmissionError, match="effective native scheduling token budget"):
        add_gr_session(scheduler, request)

    assert not getattr(scheduler, "_gr_v1_sessions", {})


def test_caller_formed_batch_rejects_partial_native_schedule() -> None:
    request = make_multi_batch_request()
    scheduler = _scheduler()
    scheduler.scheduler_config.max_num_seqs = 2
    scheduler.scheduler_config.max_num_batched_tokens = 8
    scheduler.requests["session-0:1"] = SimpleNamespace(
        request_id="session-0:1",
        is_prefill_chunk=False,
        num_prompt_tokens=2,
        num_computed_tokens=2,
    )
    session = _add_scheduled_session(scheduler, request)

    with pytest.raises(RuntimeError, match="split an atomic GR batch stage"):
        attach_gr_stage_metadata(scheduler, _scheduler_output(), session)


def test_session_rejects_native_chunked_prefill() -> None:
    scheduler = _scheduler()
    session = _add_scheduled_session(scheduler, make_batch_request())
    scheduler.requests[session.session_id].is_prefill_chunk = True

    with pytest.raises(RuntimeError, match="cannot schedule partial Prefill"):
        attach_gr_stage_metadata(scheduler, _scheduler_output(), session)


def _failure_result(batch_id: str = "session-0") -> BeamBatchResult:
    return BeamBatchResult(
        protocol_version=BEAM_BATCH_PROTOCOL_VERSION,
        batch_id=batch_id,
        output=None,
        failure=BeamBatchFailure("test_failure", "expected", None),
    )


def test_prefill_decode_lookahead_uses_device_dependency_without_cpu_update() -> None:
    scheduler = _scheduler()
    session = _add_scheduled_session(scheduler, make_batch_request())
    native_request = scheduler.requests[session.session_id]

    native_request.num_output_placeholders = 1
    prefill_output = _scheduler_output()
    prefill = attach_gr_stage_metadata(scheduler, prefill_output, session)
    setattr(prefill_output, GR_STAGE_OUTPUT_ATTR, {session.session_id: prefill})

    assert prefill is not None
    assert prefill.kind == GRStageKind.PREFILL
    assert prefill.session_init is session.request
    assert prefill.input_device_state is None
    assert can_issue_gr_stage(scheduler, session)

    # Decode1 is issued before Prefill's Future is consumed by the CPU.
    native_request.num_output_placeholders = 2
    native_request.num_computed_tokens = 4
    decode_output = _scheduler_output()
    decode = attach_gr_stage_metadata(scheduler, decode_output, session)
    setattr(decode_output, GR_STAGE_OUTPUT_ATTR, {session.session_id: decode})

    assert decode is not None
    assert decode.kind == GRStageKind.DECODE
    assert decode.session_init is None
    assert decode.input_device_state == prefill.output_device_state
    assert session.in_flight_stages == 2
    assert not can_issue_gr_stage(scheduler, session)

    # Reaping old Prefill output opens one queue slot while Decode1 remains live.
    native_request.num_output_placeholders = 1
    worker_result = GRWorkerResult(
        session_id=session.session_id,
        dispatch_id=prefill.dispatch_id,
        stage_index=0,
        produced_token_count=1,
        device_state=GRDeviceStateRef(session.session_id, 0),
        finished=False,
        owner_generation=session.owner_generation,
    )
    model_output = SimpleNamespace(**{GR_WORKER_RESULT_ATTR: {session.session_id: worker_result}})
    update_gr_from_output(scheduler, session, prefill_output, model_output)

    assert session.completed_stages == 1
    assert session.in_flight_stages == 1
    assert can_issue_gr_stage(scheduler, session)


def test_early_finish_stops_issue_and_drains_already_queued_stage() -> None:
    scheduler = _scheduler()
    session = _add_scheduled_session(scheduler, make_batch_request())
    native_request = scheduler.requests[session.session_id]
    outputs = []
    for placeholders in (1, 2):
        native_request.num_output_placeholders = placeholders
        native_request.num_computed_tokens = native_request.num_prompt_tokens + placeholders - 1
        output = _scheduler_output()
        metadata = attach_gr_stage_metadata(scheduler, output, session)
        assert metadata is not None
        setattr(output, GR_STAGE_OUTPUT_ATTR, {session.session_id: metadata})
        outputs.append((output, metadata))

    terminal_result = _failure_result()
    first_result = GRWorkerResult(
        session_id=session.session_id,
        dispatch_id=outputs[0][1].dispatch_id,
        stage_index=0,
        produced_token_count=1,
        device_state=GRDeviceStateRef(session.session_id, 0),
        finished=True,
        terminal_result=terminal_result,
        owner_generation=session.owner_generation,
    )
    native_request.num_output_placeholders = 1
    update_gr_from_output(
        scheduler,
        session,
        outputs[0][0],
        SimpleNamespace(**{GR_WORKER_RESULT_ATTR: {session.session_id: first_result}}),
    )

    assert session.status == GRSessionStatus.FINISHING
    assert not can_issue_gr_stage(scheduler, session)

    premature_output = EngineCoreOutput(
        request_id=session.session_id,
        new_token_ids=[],
        finish_reason=FinishReason.STOP,
    )
    premature_result = {
        0: EngineCoreOutputs(
            outputs=[premature_output],
            finished_requests={session.session_id},
        )
    }
    _finalize_ready_gr_session(scheduler, premature_result, session)

    assert not premature_output.finished
    assert premature_result[0].finished_requests is not None
    assert session.session_id not in premature_result[0].finished_requests

    queued_result = GRWorkerResult(
        session_id=session.session_id,
        dispatch_id=outputs[1][1].dispatch_id,
        stage_index=1,
        produced_token_count=0,
        device_state=GRDeviceStateRef(session.session_id, 1),
        finished=True,
        resources_released=True,
        owner_generation=session.owner_generation,
    )
    update_gr_from_output(
        scheduler,
        session,
        outputs[1][0],
        SimpleNamespace(**{GR_WORKER_RESULT_ATTR: {session.session_id: queued_result}}),
    )

    assert session.status == GRSessionStatus.FINISHING
    assert session.completed_stages == 2
    assert session._pending_terminal_result == terminal_result
    assert _gr_session_ready_to_finalize(session)
    assert session.session_id in scheduler._gr_v1_sessions

    native_request = scheduler.requests[session.session_id]
    native_request.client_index = 0
    native_request.is_finished = lambda: False
    finished: list[tuple[str, object]] = []

    def finish_requests(request_id: str, status: object) -> list[Any]:
        finished.append((request_id, status))
        return [native_request]

    scheduler.finish_requests = finish_requests
    result: dict[int, Any] = {}
    _finalize_ready_gr_session(scheduler, result, session)

    assert finished
    assert native_request.num_output_placeholders == 0
    assert session.status == GRSessionStatus.FINISHED
    assert session.resource_status is GRResourceStatus.CLOSED
    assert session.session_id not in scheduler._gr_v1_sessions
    output = result[0].outputs[0]
    assert output.finished
    assert output.kv_transfer_params is not None
    assert output.kv_transfer_params["gr_batch_result"] == terminal_result


def test_unexpected_native_termination_drains_before_delivering_failure() -> None:
    class NativeScheduler:
        def __init__(self) -> None:
            native_request = _scheduler().requests["session-0"]
            native_request.client_index = 0
            self.scheduler_config = SimpleNamespace(
                async_scheduling=True, max_num_batched_tokens=4096
            )
            self.requests = {"session-0": native_request}
            self._gr_v1_sessions: dict[str, Any] = {}

        def update_gr_from_output(
            self, session: Any, scheduler_output: Any, model_output: Any
        ) -> Any:
            return update_gr_from_output(self, session, scheduler_output, model_output)

        def update_from_output(
            self,
            scheduler_output: Any,
            model_output: Any,
            *args: Any,
            **kwargs: Any,
        ) -> dict[int, EngineCoreOutputs]:
            metadata = getattr(scheduler_output, GR_STAGE_OUTPUT_ATTR)["session-0"]
            if metadata.stage_index != 0:
                return {0: EngineCoreOutputs(outputs=[])}

            finished_request = self.requests.pop("session-0")
            _sync_gr_sessions_after_native_finish(
                self,
                [finished_request],
                SimpleNamespace(name="FINISHED_STOPPED"),
            )
            return {
                0: EngineCoreOutputs(
                    outputs=[
                        EngineCoreOutput(
                            request_id="session-0",
                            new_token_ids=[2],
                            finish_reason=FinishReason.STOP,
                        )
                    ],
                    finished_requests={"session-0"},
                )
            }

    class GRNativeScheduler(GRSchedulerMixin, NativeScheduler):
        __init__ = NativeScheduler.__init__

    scheduler = GRNativeScheduler()
    request = make_batch_request()
    request.items[0].request.client_index = 0
    session = _add_scheduled_session(scheduler, request)
    outputs = []
    for placeholders in (1, 2):
        scheduler.requests[session.session_id].num_output_placeholders = placeholders
        scheduler.requests[session.session_id].num_computed_tokens = 3 + placeholders - 1
        scheduler_output = _scheduler_output()
        metadata = attach_gr_stage_metadata(scheduler, scheduler_output, session)
        assert metadata is not None
        setattr(scheduler_output, GR_STAGE_OUTPUT_ATTR, {session.session_id: metadata})
        outputs.append(scheduler_output)

    prefill = getattr(outputs[0], GR_STAGE_OUTPUT_ATTR)[session.session_id]
    worker_result = GRWorkerResult(
        session.session_id,
        prefill.dispatch_id,
        prefill.stage_index,
        1,
        prefill.output_device_state,
        False,
        owner_generation=session.owner_generation,
    )
    premature_result = scheduler.update_from_output(
        outputs[0],
        SimpleNamespace(**{GR_WORKER_RESULT_ATTR: {session.session_id: worker_result}}),
    )

    assert session.status == GRSessionStatus.FINISHING
    assert session.terminal_result_pending
    assert session.session_id in scheduler._gr_v1_sessions
    assert len(session._in_flight_dispatches) == 1
    assert not premature_result[0].outputs[0].finished
    assert premature_result[0].finished_requests is not None
    assert session.session_id not in premature_result[0].finished_requests

    successor = getattr(outputs[1], GR_STAGE_OUTPUT_ATTR)[session.session_id]
    drained = GRWorkerResult(
        session.session_id,
        successor.dispatch_id,
        successor.stage_index,
        0,
        successor.output_device_state,
        True,
        resources_released=True,
        owner_generation=session.owner_generation,
    )
    terminal_result = scheduler.update_from_output(
        outputs[1], SimpleNamespace(**{GR_WORKER_RESULT_ATTR: {session.session_id: drained}})
    )

    assert session.resource_status is GRResourceStatus.CLOSED
    assert session.session_id not in scheduler._gr_v1_sessions
    final_output = terminal_result[0].outputs[0]
    assert final_output.finished
    failure = final_output.kv_transfer_params["gr_batch_result"].failure
    assert failure is not None
    assert failure.code == "native_termination_without_gr_result"
    assert f"Native batch member {session.session_id} terminated" in failure.message


def test_partial_prefill_rejected_before_dispatch_or_worker_allocation() -> None:
    scheduler = _scheduler()
    session = _add_scheduled_session(scheduler, make_batch_request())
    scheduler.requests[session.session_id].is_prefill_chunk = True
    with pytest.raises(RuntimeError, match="partial Prefill"):
        attach_gr_stage_metadata(scheduler, _scheduler_output(), session)
    assert not session._in_flight_dispatches
    assert not session.worker_resources_allocated
    assert session.issued_stages == 0


def test_recompute_is_rejected_after_beam_initialization() -> None:
    scheduler = _scheduler()
    session = _add_scheduled_session(scheduler, make_batch_request())
    native_request = scheduler.requests[session.session_id]

    native_request.num_output_placeholders = 1
    prefill_output = _scheduler_output()
    prefill = attach_gr_stage_metadata(scheduler, prefill_output, session)
    assert prefill is not None
    setattr(prefill_output, GR_STAGE_OUTPUT_ATTR, {session.session_id: prefill})
    native_request.num_output_placeholders = 0
    update_gr_from_output(
        scheduler,
        session,
        prefill_output,
        SimpleNamespace(
            **{
                GR_WORKER_RESULT_ATTR: {
                    session.session_id: GRWorkerResult(
                        session_id=session.session_id,
                        dispatch_id=prefill.dispatch_id,
                        stage_index=prefill.stage_index,
                        produced_token_count=1,
                        device_state=prefill.output_device_state,
                        finished=False,
                        owner_generation=session.owner_generation,
                    )
                }
            }
        ),
    )

    latest_device_state = session.latest_device_state
    native_request.is_prefill_chunk = True
    recompute_output = _scheduler_output()
    with pytest.raises(RuntimeError, match="recompute"):
        attach_gr_stage_metadata(scheduler, recompute_output, session)
    assert session.issued_stages == 1
    assert session.latest_device_state == latest_device_state
    assert session.completed_stages == 1
    assert not session._in_flight_dispatches


def test_backend_configuration_error_uses_request_error_channel() -> None:
    from vllm_gr.v1.engine.core_proc import GREngineCoreProc

    request = make_batch_request()
    errors: list[object] = []
    engine = SimpleNamespace(
        scheduler=SimpleNamespace(gr_trie_count=1),
        vllm_config=SimpleNamespace(
            additional_config={
                "vllm_gr": {"gr": {"beam_width": [128] * 3, "candidate_width": [128] * 3}}
            },
            scheduler_config=SimpleNamespace(async_scheduling=False),
        ),
        batch_queue=deque(maxlen=2),
        batch_queue_size=2,
        _handle_request_preproc_error=lambda native_request: errors.append(native_request),
    )

    core = object.__new__(GREngineCoreProc)
    core.reject_new_requests = False
    core.__dict__.update(vars(engine))
    core.submit_gr_session(request)

    assert errors == [request.items[0].request]


def test_gr_submission_disables_native_stop_ownership() -> None:
    from vllm.v1.request import Request

    request = make_batch_request()
    source = request.items[0].request
    assert source.sampling_params is not None
    source.sampling_params.stop_token_ids = [2]
    added: list[Any] = []

    def preprocess(owned: EngineCoreRequest) -> tuple[Request, int]:
        assert owned is not source
        assert owned.sampling_params is not source.sampling_params
        return (Request.from_engine_core_request(owned, block_hasher=None), 7)

    engine = SimpleNamespace(
        scheduler=SimpleNamespace(gr_trie_count=1, gr_batch_admission=lambda *_: nullcontext()),
        vllm_config=SimpleNamespace(
            additional_config={
                "vllm_gr": {"gr": {"beam_width": [128] * 3, "candidate_width": [128] * 3}}
            },
            scheduler_config=SimpleNamespace(async_scheduling=True),
        ),
        batch_queue=deque(maxlen=2),
        batch_queue_size=2,
        preprocess_add_request=preprocess,
        add_request=lambda processed, wave: added.append((processed, wave)),
    )
    publish_test_limits(engine.vllm_config, "cuda")

    core = object.__new__(GREngineCore)
    core.__dict__.update(vars(engine))
    core.submit_gr_session(request)

    assert len(added) == 1
    assert added[0][1] == 7
    assert added[0][0].sampling_params.ignore_eos
    assert added[0][0].sampling_params.stop_token_ids == []
    assert source.sampling_params.stop_token_ids == [2]


def test_forced_prefix_reset_is_rejected_while_gr_session_is_active() -> None:
    class ResetScheduler:
        def __init__(self) -> None:
            self._gr_v1_sessions = {
                "session-0": SimpleNamespace(
                    status=GRSessionStatus.RUNNING,
                    resource_status=GRResourceStatus.RUNNING,
                    in_flight_stages=1,
                )
            }
            self.calls: list[bool] = []

        def reset_prefix_cache(
            self, reset_running_requests: bool = False, reset_connector: bool = False
        ) -> bool:
            self.calls.append(reset_running_requests)
            return True

    class GRResetScheduler(GRSchedulerMixin, ResetScheduler):
        __init__ = ResetScheduler.__init__

    scheduler = GRResetScheduler()

    assert not scheduler.reset_prefix_cache(reset_running_requests=True)
    assert scheduler.calls == []
    assert scheduler.reset_prefix_cache(reset_running_requests=False)
    assert scheduler.calls == [False]


@pytest.mark.l1
def test_prefix_reset_after_drain_preserves_waiting_gr_sessions() -> None:
    request = make_batch_request(max_tokens=3)
    queued = GRSessionState(request.batch_id, request, max_decode_steps=2)

    class ResetScheduler:
        def __init__(self) -> None:
            self._gr_v1_sessions = {queued.session_id: queued}
            self.calls: list[bool] = []

        def reset_prefix_cache(
            self, reset_running_requests: bool = False, reset_connector: bool = False
        ) -> bool:
            self.calls.append(reset_running_requests)
            return True

    class GRResetScheduler(GRSchedulerMixin, ResetScheduler):
        __init__ = ResetScheduler.__init__

    scheduler = GRResetScheduler()
    assert scheduler.reset_prefix_cache(reset_running_requests=True)
    assert scheduler.calls == [True]
    assert scheduler._gr_v1_sessions[queued.session_id] is queued


def test_native_abort_all_result_cleans_unscheduled_gr_session() -> None:
    scheduler = _scheduler()
    session = add_gr_session(scheduler, make_batch_request())

    _sync_gr_sessions_after_native_finish(
        scheduler,
        [scheduler.requests[session.session_id]],
        SimpleNamespace(name="FINISHED_ABORTED"),
    )

    assert session.status == GRSessionStatus.ABORTED
    assert session.resource_status is GRResourceStatus.CLOSED
    assert session.session_id not in scheduler._gr_v1_sessions


def test_native_shutdown_preserves_none_abort_selector() -> None:
    scheduler = _scheduler()

    request_ids = _expand_gr_abort_request_ids(
        scheduler,
        None,
        SimpleNamespace(name="FINISHED_ABORTED"),
    )

    assert request_ids is None


def test_native_abort_overrides_a_pending_gr_terminal_result() -> None:
    scheduler = _scheduler()
    session = add_gr_session(scheduler, make_batch_request())
    session.status = GRSessionStatus.FINISHING
    session.terminal_result_pending = True
    session._pending_terminal_result = _failure_result()

    _sync_gr_sessions_after_native_finish(
        scheduler,
        [scheduler.requests[session.session_id]],
        SimpleNamespace(name="FINISHED_ABORTED"),
    )

    assert session.status == GRSessionStatus.ABORTED
    assert not session.terminal_result_pending
    assert session.resource_status is GRResourceStatus.CLOSED
    assert session.session_id not in scheduler._gr_v1_sessions


def test_internal_gr_finalization_preserves_the_pending_terminal_result() -> None:
    scheduler = _scheduler()
    session = add_gr_session(scheduler, make_batch_request())
    session.status = GRSessionStatus.FINISHING
    session.terminal_result_pending = True
    session._pending_terminal_result = _failure_result()
    setattr(scheduler, _GR_FINALIZING_IDS_ATTR, {session.session_id})

    _sync_gr_sessions_after_native_finish(
        scheduler,
        [scheduler.requests[session.session_id]],
        SimpleNamespace(name="FINISHED_ERROR"),
    )

    assert session.status == GRSessionStatus.FINISHING
    assert session.terminal_result_pending
    assert session.session_id in scheduler._gr_v1_sessions


def test_abort_adapters_retry_internal_id_after_frontend_routing_disappears() -> None:
    internal_id = "internal-randomized-id"
    sync_calls = []
    async_calls = []
    frontend = SimpleNamespace(abort_requests=lambda ids, internal: [])
    core = SimpleNamespace(
        abort_requests=lambda ids: sync_calls.append(ids),
        call_utility=lambda method, sid: True,
    )

    async def abort(ids: list[str]) -> None:
        async_calls.append(ids)

    async def retired(method: str, sid: str) -> bool:
        return True

    async_core = SimpleNamespace(abort_requests_async=abort, call_utility_async=retired)
    for _ in range(2):
        abort_gr_session_sync(
            SimpleNamespace(output_processor=frontend, engine_core=core), internal_id
        )
        asyncio.run(
            abort_gr_session_async(
                SimpleNamespace(output_processor=frontend, engine_core=async_core), internal_id
            )
        )
    assert sync_calls == async_calls == [[internal_id], [internal_id]]


def test_terminal_result_restores_untyped_multiprocess_payload() -> None:
    request = make_batch_request()
    expected = _failure_result()
    wire_value = msgspec.to_builtins(expected)
    assert isinstance(wire_value, list)

    output = SimpleNamespace(kv_transfer_params={"gr_batch_result": wire_value})

    assert _terminal_result(request, output) == expected


def test_sync_wait_uses_the_native_external_output_id() -> None:
    request = make_batch_request()
    request.items[0].request.external_req_id = "external-request"
    expected = _failure_result()
    calls = 0

    def step() -> list[SimpleNamespace]:
        nonlocal calls
        calls += 1
        if calls > 1:
            raise AssertionError("wait did not accept the external request ID")
        return [
            SimpleNamespace(
                request_id="external-request",
                finished=True,
                kv_transfer_params={"gr_batch_result": expected},
            )
        ]

    result = wait_gr_session_sync(
        SimpleNamespace(step=step),
        request.batch_id,
        SyncGRSessionHandle(request),
    )

    assert result == expected
    assert calls == 1


@pytest.mark.l1
@pytest.mark.parametrize("online", [True, False])
@pytest.mark.parametrize("fault", ["disabled", "dp", "ray", "multiple", "unsupported"])
def test_mp_submit_rejects_invalid_route_before_registration(online, fault):
    from tests.helpers.beam_requests import make_mp_client
    from tests.v1.engine.test_inproc_engine_client import _frontend_engine

    core = make_mp_client(online=online)
    if fault == "unsupported":
        # A similarly named method does not provide the native client contract.
        core = Mock()
    elif fault == "multiple":
        core.core_engines = [b"0", b"1"]
    engine, states = _frontend_engine(core)
    engine.vllm_config = SimpleNamespace(
        additional_config={} if fault == "disabled" else engine.vllm_config.additional_config,
        parallel_config=SimpleNamespace(
            data_parallel_size=2 if fault == "dp" else 1,
            data_parallel_backend="ray" if fault == "ray" else "mp",
        ),
    )
    engine.output_processor.add_request = Mock()
    engine._run_output_handler = Mock()
    with pytest.raises(GRAdmissionError):
        if online:
            asyncio.run(submit_gr_session_async(engine, make_batch_request()))
        else:
            submit_gr_session_sync(engine, make_batch_request())
    engine.output_processor.add_request.assert_not_called()
    engine._run_output_handler.assert_not_called()
    core._send_input.assert_not_called()
    if fault == "unsupported":
        core.submit_gr_session.assert_not_called()
        core.submit_gr_session_async.assert_not_called()
    assert not states


@pytest.mark.l1
@pytest.mark.parametrize("online", [True, False])
def test_native_mp_sends_one_batch_to_the_only_core(online):
    from tests.helpers.beam_requests import make_mp_client
    from tests.v1.engine.test_inproc_engine_client import _frontend_engine

    core = make_mp_client(online=online, client_index=2)
    engine, states = _frontend_engine(core)
    request = make_multi_batch_request()
    request.items[0].request.client_index = 7
    request.items[1].request.client_index = 8

    def check_send(kind: GRRequestType, batch: BeamBatchRequest) -> None:
        assert kind is GRRequestType.SUBMIT_GR_SESSION
        assert kind.value == b"\x0a"
        assert batch is request
        indices = tuple(item.request.client_index for item in batch.items)
        assert indices == ((2, 2) if online else (0, 0))

    core._send_input.side_effect = check_send
    if online:
        asyncio.run(submit_gr_session_async(engine, request))
        core._send_input.assert_awaited_once()
        core._ensure_output_queue_task.assert_called_once_with()
    else:
        submit_gr_session_sync(engine, request)
    core._send_input.assert_called_once()
    assert list(states) == [request.items[0].request.request_id]


def _ranked_batch(first: int | None, second: int) -> BeamBatchRequest:
    batch = make_batch_request()
    item = make_batch_request(request_id="member-1").items[0]
    batch.items[0].request.data_parallel_rank = first
    item.request.data_parallel_rank = second
    return msgspec.structs.replace(
        batch, items=(batch.items[0], msgspec.structs.replace(item, item_index=1))
    )


@pytest.mark.l1
@pytest.mark.parametrize("first", [None, 1])
def test_dp_submit_rejects_mixed_ranks_before_routing(first: int | None) -> None:
    from vllm_gr.v1.engine.beam_admission import validate_gr_request

    batch = _ranked_batch(first, 0)
    with pytest.raises(ValueError, match="data_parallel_rank"):
        submit_gr_session_sync(SimpleNamespace(), batch)
    with pytest.raises(ValueError, match="data_parallel_rank"):
        validate_gr_request(batch)
    with pytest.raises(ValueError, match="data_parallel_rank"):
        asyncio.run(submit_gr_session_async(SimpleNamespace(), batch))


@pytest.mark.l1
def test_empty_batch_rejected_before_registration() -> None:
    batch = msgspec.structs.replace(make_batch_request(), items=())
    with pytest.raises(ValueError, match="must not be empty"):
        submit_gr_session_sync(SimpleNamespace(), batch)
    with pytest.raises(ValueError, match="must not be empty"):
        asyncio.run(submit_gr_session_async(SimpleNamespace(), batch))


def test_active_prefill_validates_worker_receipt_identity() -> None:
    scheduler = _scheduler()
    session = _add_scheduled_session(scheduler, make_batch_request())
    scheduled = _scheduler_output()
    metadata = attach_gr_stage_metadata(scheduler, scheduled, session)
    assert metadata is not None
    setattr(scheduled, GR_STAGE_OUTPUT_ATTR, {session.session_id: metadata})
    result = GRWorkerResult(
        session.session_id,
        metadata.dispatch_id + 1,
        metadata.stage_index,
        0,
        metadata.output_device_state,
        False,
        owner_generation=session.owner_generation,
    )
    output = SimpleNamespace()
    setattr(output, GR_WORKER_RESULT_ATTR, {session.session_id: result})
    completion = update_gr_from_output(scheduler, session, scheduled, output)
    assert completion.finished
    assert "different dispatch" in completion.error
    assert session.completed_stages == 1
    assert session.worker_resources_allocated


@pytest.mark.parametrize("has_mapping", [False, True])
def test_missing_worker_receipt_fails_without_confirming_tokens(has_mapping: bool) -> None:
    scheduler = _scheduler()
    session = _add_scheduled_session(scheduler, make_batch_request())
    scheduled = _scheduler_output()
    metadata = attach_gr_stage_metadata(scheduler, scheduled, session)
    assert metadata is not None
    setattr(scheduled, GR_STAGE_OUTPUT_ATTR, {session.session_id: metadata})
    output = SimpleNamespace(**({GR_WORKER_RESULT_ATTR: {}} if has_mapping else {}))

    completion = update_gr_from_output(scheduler, session, scheduled, output)

    assert completion.finished and "omitted GRWorkerResult" in (completion.error or "")
    assert not _gr_session_ready_to_finalize(session)
    assert not session._in_flight_dispatches
    assert session.resource_status is GRResourceStatus.DRAINING
    assert session._pending_terminal_result is not None
    assert session._pending_terminal_result.failure is not None
    assert session._pending_terminal_result.failure.code == "worker_protocol_error"


def test_active_prefill_rejects_missing_token_without_terminal() -> None:
    scheduler = _scheduler()
    session = _add_scheduled_session(scheduler, make_batch_request())
    scheduled = _scheduler_output()
    metadata = attach_gr_stage_metadata(scheduler, scheduled, session)
    assert metadata is not None
    setattr(scheduled, GR_STAGE_OUTPUT_ATTR, {session.session_id: metadata})
    output = SimpleNamespace()
    setattr(
        output,
        GR_WORKER_RESULT_ATTR,
        {
            session.session_id: GRWorkerResult(
                session.session_id,
                metadata.dispatch_id,
                metadata.stage_index,
                0,
                metadata.output_device_state,
                False,
                owner_generation=session.owner_generation,
            )
        },
    )
    completion = update_gr_from_output(scheduler, session, scheduled, output)
    assert completion.finished and "no token" in completion.error
    assert session.completed_stages == 1
    assert session.worker_resources_allocated
    assert not session._in_flight_dispatches


def test_native_kv_dispatch_lease_survives_abort_until_receipt() -> None:
    scheduler = _scheduler()
    block = SimpleNamespace(ref_cnt=1)

    def touch(blocks: Any) -> None:
        for value in blocks:
            value.ref_cnt += 1

    def free(blocks: Any) -> None:
        for value in blocks:
            value.ref_cnt -= 1

    scheduler.kv_cache_manager = SimpleNamespace(
        get_blocks=lambda req_id: SimpleNamespace(blocks=((block,),)),
        block_pool=SimpleNamespace(touch=touch, free_blocks=free, num_gpu_blocks=8),
        max_model_len=4096,
        enable_caching=False,
        watermark_blocks=0,
    )
    session = _add_scheduled_session(scheduler, make_batch_request())
    scheduled = _scheduler_output()
    metadata = attach_gr_stage_metadata(scheduler, scheduled, session)
    assert block.ref_cnt == 2
    free((block,))  # Native abort/preemption drops its request reference.
    session.status = GRSessionStatus.ABORTED
    assert block.ref_cnt == 1
    setattr(scheduled, GR_STAGE_OUTPUT_ATTR, {session.session_id: metadata})
    update_gr_from_output(scheduler, session, scheduled, SimpleNamespace())
    assert block.ref_cnt == 0
    update_gr_from_output(scheduler, session, scheduled, SimpleNamespace())
    assert block.ref_cnt == 0


@pytest.mark.l1
def test_user_kv_native_prefill_admission_restores_methods_on_failure() -> None:
    pool = BlockPool(num_gpu_blocks=8, enable_caching=True, hash_block_size=2)
    history, tail = pool.get_new_blocks(2)
    empty = KVCacheBlocks(([],))
    allocations = []

    def allocate_slots(*_args, **kwargs):
        allocations.append(kwargs)
        return kwargs["new_computed_blocks"]

    manager = SimpleNamespace(
        block_pool=pool,
        empty_kv_cache_blocks=empty,
        create_kv_cache_blocks=KVCacheBlocks,
        get_blocks=lambda _: KVCacheBlocks(([history, tail],)),
        get_computed_blocks=Mock(return_value=(empty, 0, 0)),
        allocate_slots=allocate_slots,
        max_model_len=32,
        enable_caching=True,
        num_kv_cache_groups=1,
        watermark_blocks=0,
        prefix_cache_lookup_enabled=Mock(return_value=False),
    )
    prefill_bounds = {1: 3, 3: 3}
    policy = AscendUserKVGraphPolicy(prefill_bounds, frozenset({4}))
    cache = UserKVCache(manager, UserKVConfig(True, "test", 1, 1), 2, policy)
    digest = history_token_digest([1, 2, 3])
    populate = UserKVRef("a", "v1", 3, digest, "populate")
    batch = make_batch_request()
    request = batch.items[0].request
    request.sampling_params.extra_args = {USER_KV_EXTRA_ARG: populate.to_wire()}
    scheduler = _scheduler()
    scheduler.block_size = scheduler.cache_config.block_size = 2
    scheduler.max_num_active_reqs = 1
    scheduler.kv_cache_manager = manager
    scheduler.max_num_scheduled_tokens = 1
    with pytest.raises(GRAdmissionError, match="requires opt-in"):
        add_gr_session(scheduler, batch)
    scheduler._gr_user_kv_cache = cache
    state = cache.admit(request, populate.to_wire(), 4)
    cache.plan_prefill(state, 3)
    cache.stage(state, request.request_id, (history.block_id, tail.block_id))
    pool.free_blocks((history, tail))
    assert cache.publish(state)
    cache.release(state)

    ordinary = scheduler.requests[request.request_id]
    with gr_admission(scheduler):
        assert manager.allocate_slots(ordinary, 1, new_computed_blocks=empty) is empty
    assert "delay_cache_blocks" not in allocations[-1]

    reuse = UserKVRef("a", "v1", 3, digest, "reuse")
    request.sampling_params.extra_args = {USER_KV_EXTRA_ARG: reuse.to_wire()}
    session = add_gr_session(scheduler, batch)
    native = scheduler.requests[request.request_id]
    native.num_computed_tokens = 0
    lookup = manager.get_computed_blocks
    queues = scheduler.waiting, scheduler.kv_holding_waiting, scheduler.async_kv_waiting
    budget = scheduler.max_num_scheduled_tokens
    scheduler.pause_state = PauseState.PAUSED_ALL
    with gr_admission(scheduler):
        assert manager.get_computed_blocks is lookup
        assert getattr(scheduler, "_gr_owner", None) is None
    scheduler.pause_state = PauseState.UNPAUSED
    with pytest.raises(RuntimeError, match="native schedule failed"), gr_admission(scheduler):
        assert scheduler.max_num_scheduled_tokens == 1
        blocks, computed, boundary = manager.get_computed_blocks(native, None)
        assert (blocks.blocks, computed, boundary) == (([history],), 2, 0)
        unrelated = SimpleNamespace(request_id="other")
        assert manager.get_computed_blocks(unrelated, 2) == (empty, 0, 0)
        lookup.assert_called_once_with(unrelated, 2)
        manager.prefix_cache_lookup_enabled.assert_not_called()
        assert (
            manager.allocate_slots(
                native, 1, new_computed_blocks=blocks, num_new_computed_tokens=computed
            )
            is blocks
        )
        assert allocations[-1]["delay_cache_blocks"] is True
        assert not cache.evict_idle(session.user_kv.source)
        raise RuntimeError("native schedule failed")
    assert manager.allocate_slots is allocate_slots
    assert manager.get_computed_blocks is lookup
    for restored, original in zip(
        (scheduler.waiting, scheduler.kv_holding_waiting, scheduler.async_kv_waiting),
        queues,
        strict=True,
    ):
        assert restored is original
    assert scheduler.max_num_scheduled_tokens == budget
    assert manager.get_computed_blocks(native) == (empty, 0, 0)
    cache.release(session.user_kv)
    assert cache.reset(pool.reset_prefix_cache)
    prefill_bounds.clear()
    with gr_admission(scheduler):
        assert scheduler.max_num_scheduled_tokens == 0

    class NativeUpdate:
        def update_from_output(self, *_args):
            return {}

    native.client_index = 0
    native.is_finished = lambda: False
    scheduler.finish_requests = lambda request_id, _: scheduler.requests.pop(request_id)

    class GRNativeUpdate(GRSchedulerMixin, NativeUpdate):
        pass

    migrated: Any = object.__new__(GRNativeUpdate)
    migrated.__dict__.update(vars(scheduler))
    scheduler = migrated
    result = GRNativeUpdate.update_from_output(
        cast(NativeUpdate, scheduler), SimpleNamespace(), SimpleNamespace()
    )
    terminal = result[0].outputs[0].kv_transfer_params["gr_batch_result"]
    assert terminal.failure.code == "user_kv_admission"
    assert not scheduler._gr_v1_sessions


@pytest.mark.l1
def test_user_kv_idle_eviction_retries_native_allocation_without_owner() -> None:
    scheduler = _scheduler()
    scheduler.max_num_scheduled_tokens = 8
    request = scheduler.requests["session-0"]
    blocks = object()
    allocate = Mock(side_effect=[None, blocks])
    evict_idle = Mock(return_value=True)
    scheduler.kv_cache_manager = SimpleNamespace(allocate_slots=allocate)
    scheduler._gr_user_kv_cache = SimpleNamespace(evict_idle=evict_idle)

    with gr_admission(scheduler):
        assert scheduler.kv_cache_manager.allocate_slots(request, 1) is blocks

    assert allocate.call_args_list == [call(request, 1), call(request, 1)]
    evict_idle.assert_called_once_with(None)
    assert scheduler.kv_cache_manager.allocate_slots is allocate
    assert not scheduler._gr_v1_sessions


@pytest.mark.l1
@pytest.mark.parametrize(
    ("scenario", "failure_message"),
    [
        pytest.param("cold-fits", None, id="cold-fits"),
        pytest.param("no-cold-graph", "exact TND Prefill capture for Q=4", id="no-cold-graph"),
        pytest.param("borrowed-source", "cannot safely reclaim", id="borrowed-source"),
        pytest.param("cold-no-capacity", "capacity on the cold Prefill retry", id="no-capacity"),
        pytest.param("missing-warm-fits", None, id="missing-warm-fits"),
        pytest.param(
            "missing-warm-and-cold",
            "exact TND Prefill capture for Q=4",
            id="missing-warm-and-cold",
        ),
        pytest.param("missing-warm-no-capacity", "while retaining user history"),
        pytest.param("missing-warm-native-failure", "while retaining user history"),
        pytest.param("missing-warm-token-budget", "with a scheduling budget of 3"),
    ],
)
def test_user_kv_full_history_pressure_retries_once_or_releases_owner(
    scenario: str, failure_message: str | None
) -> None:
    batch = make_batch_request(max_tokens=3, prompt_token_ids=[1, 2, 3, 4])
    following_batch = make_batch_request(max_tokens=1, request_id="session-1", prompt_token_ids=[5])
    request = batch.items[0].request
    graph_fallback = scenario.startswith("missing-warm")
    native_failure = scenario == "missing-warm-native-failure"
    budget_failure = scenario == "missing-warm-token-budget"
    cold_fits = scenario in ("cold-fits", "missing-warm-fits")
    num_blocks = 6 if graph_fallback and scenario != "missing-warm-no-capacity" else 4
    pool = BlockPool(num_gpu_blocks=num_blocks, enable_caching=True, hash_block_size=2)
    history = pool.get_new_blocks(2)
    empty = KVCacheBlocks(([],))
    tables = {request.request_id: history}
    attempts = []

    def allocate_slots(
        native, query, *, new_computed_blocks, num_new_computed_tokens, num_lookahead_tokens, **_
    ):
        adopted = new_computed_blocks.blocks[0]
        # Model native capacity for the single dense group in this test.
        extent = native.num_computed_tokens + num_new_computed_tokens + query + num_lookahead_tokens
        needed = (extent + 1) // 2 - len(adopted)
        free = pool.get_num_free_blocks()
        attempts.append((native.request_id, num_new_computed_tokens, needed, free))
        if needed > free or (native_failure and native.request_id == request.request_id):
            return None
        pool.touch(adopted)
        blocks = pool.get_new_blocks(needed)
        tables[native.request_id] = [*adopted, *blocks]
        return KVCacheBlocks((blocks,))

    manager = SimpleNamespace(
        block_pool=pool,
        empty_kv_cache_blocks=empty,
        create_kv_cache_blocks=KVCacheBlocks,
        get_computed_blocks=lambda _request, _max_hit_length=None: (empty, 0, 0),
        get_blocks=lambda request_id: KVCacheBlocks((tables[request_id],)),
        allocate_slots=allocate_slots,
        max_model_len=32,
        enable_caching=True,
        num_kv_cache_groups=1,
        watermark_blocks=0,
        prefix_cache_lookup_enabled=lambda _: False,
    )
    bounds = {2: 4, 4: 4}
    policy = AscendUserKVGraphPolicy(bounds, frozenset({4}))
    cache = UserKVCache(manager, UserKVConfig(True, "test", 1, 2), 2, policy)
    digest = history_token_digest([1, 2, 3, 4])
    populate = UserKVRef("a", "v1", 4, digest, "populate")
    published = cache.admit(request, populate.to_wire(), 4)
    cache.plan_prefill(published, 4)
    cache.stage(published, request.request_id, tuple(block.block_id for block in history))
    pool.free_blocks(tables.pop(request.request_id))
    assert cache.publish(published)

    if graph_fallback:
        del bounds[2]
    if scenario in ("no-cold-graph", "missing-warm-and-cold"):
        del bounds[4]
    elif scenario == "borrowed-source":
        pool.touch(history[-1:])
    elif scenario == "cold-no-capacity":
        pool.get_new_blocks(1)
    original_refs = [block.ref_cnt for block in history]

    reuse = UserKVRef("a", "v1", 4, digest, "reuse")
    request.sampling_params.extra_args = {USER_KV_EXTRA_ARG: reuse.to_wire()}
    scheduler = _scheduler()
    scheduler.block_size = scheduler.cache_config.block_size = 2
    scheduler.max_num_active_reqs = 1
    scheduler.kv_cache_manager = manager
    scheduler._gr_user_kv_cache = cache
    scheduler.max_num_scheduled_tokens = 3 if budget_failure else 8
    native = scheduler.requests[request.request_id]
    native.num_prompt_tokens = 4
    native.num_computed_tokens = 0
    native.client_index = 0
    native.is_finished = lambda: False
    successor = _RequestStub(
        **{**vars(native), "request_id": following_batch.batch_id, "num_prompt_tokens": 1}
    )
    scheduler.requests[successor.request_id] = successor
    scheduler.waiting = FCFSRequestQueue([native, successor])
    owner = add_gr_session(scheduler, batch)
    waiting = add_gr_session(scheduler, following_batch)
    state = owner.user_kv
    assert state is not None

    def finish_requests(request_ids: str | list[str], _status: object) -> None:
        for request_id in [request_ids] if isinstance(request_ids, str) else request_ids:
            scheduler.waiting.remove(scheduler.requests.pop(request_id))
            pool.free_blocks(tables.pop(request_id, ()))

    scheduler.finish_requests = finish_requests

    def schedule_once() -> SimpleNamespace:
        output = SimpleNamespace(
            num_scheduled_tokens={}, total_num_scheduled_tokens=0, finished_req_ids=set()
        )
        with gr_admission(scheduler):
            if scheduler.max_num_scheduled_tokens:
                selected = next(iter(scheduler.waiting))
                hits, computed, _ = manager.get_computed_blocks(selected, None)
                query = selected.num_prompt_tokens - computed
                allocated = manager.allocate_slots(
                    selected, query, new_computed_blocks=hits, num_new_computed_tokens=computed
                )
                if allocated is not None:
                    selected.num_computed_tokens = selected.num_prompt_tokens
                    output.num_scheduled_tokens[selected.request_id] = query
                    output.total_num_scheduled_tokens = query
        stages = {}
        for request_id in output.num_scheduled_tokens:
            session = scheduler._gr_v1_sessions[request_id]
            stages[request_id] = attach_gr_stage_metadata(scheduler, output, session)
        setattr(output, GR_STAGE_OUTPUT_ATTR, stages)
        attach_gr_retirement(scheduler, output)
        return output

    class NativeUpdate:
        def update_from_output(self, *_args):
            return {}

    class GRNativeUpdate(GRSchedulerMixin, NativeUpdate):
        pass

    migrated = object.__new__(GRNativeUpdate)
    migrated_attributes: Any = vars(migrated)
    migrated_attributes.update(vars(scheduler))
    scheduler = migrated
    failed = schedule_once()
    assert scheduler._gr_owner == owner.session_id
    assert waiting.resource_status is GRResourceStatus.WAITING

    if scenario != "missing-warm-fits":
        assert not failed.num_scheduled_tokens
        assert not owner.worker_resources_allocated
    if scenario not in ("missing-warm-fits", "missing-warm-native-failure"):
        assert not attempts

    if scenario in ("cold-fits", "cold-no-capacity"):
        assert state.retry_cold_prefill and not owner.terminal_result_pending
        assert [block.ref_cnt for block in history] == [0, 0]
        failed = schedule_once()
        assert attempts == ([(owner.session_id, 0, 3, 3)] if scenario == "cold-fits" else [])
    else:
        assert not state.retry_cold_prefill
        assert [block.ref_cnt for block in history] == original_refs

    if failure_message is None:
        assert failed.num_scheduled_tokens == {owner.session_id: 4}
        stage = getattr(failed, GR_STAGE_OUTPUT_ATTR)[owner.session_id]
        assert stage.user_kv_plan is not None and stage.user_kv_plan.cached_tokens == 0
        if graph_fallback:
            assert stage.kv_blocks is not None
            assert set(stage.kv_blocks[0]).isdisjoint(block.block_id for block in history)
        receipt = GRWorkerResult(
            session_id=owner.session_id,
            dispatch_id=stage.dispatch_id,
            stage_index=stage.stage_index,
            produced_token_count=1,
            device_state=stage.output_device_state,
            finished=False,
            owner_generation=owner.owner_generation,
        )
        completion = update_gr_from_output(
            scheduler,
            owner,
            failed,
            SimpleNamespace(**{GR_WORKER_RESULT_ATTR: {owner.session_id: receipt}}),
        )
        assert completion.error is None
        abort_gr_session(scheduler, owner.session_id)
        retirement = schedule_once()
        assert not retirement.num_scheduled_tokens and scheduler._gr_owner == owner.session_id
        assert waiting.resource_status is GRResourceStatus.WAITING
        notice = getattr(retirement, GR_RETIRE_OUTPUT_ATTR)
        ack = GRRetireResult(notice.session_id, notice.owner_generation, notice.retire_id, True)
        GRNativeUpdate.update_from_output(
            cast(NativeUpdate, scheduler),
            retirement,
            SimpleNamespace(**{GR_RETIRE_RESULT_ATTR: ack}),
        )
    else:
        assert not failed.num_scheduled_tokens
        assert getattr(failed, GR_RETIRE_OUTPUT_ATTR, None) is None
        assert owner.terminal_result_pending and not owner.issued_stages
        attempt_count = len(attempts)
        assert not schedule_once().num_scheduled_tokens
        assert len(attempts) == attempt_count
        result = GRNativeUpdate.update_from_output(
            cast(NativeUpdate, scheduler), failed, SimpleNamespace()
        )
        (output,) = result[0].outputs
        failure = output.kv_transfer_params["gr_batch_result"].failure
        expected_code = PREFILL_BUDGET_EXCEEDED_CODE if budget_failure else "user_kv_admission"
        assert failure.code == expected_code and failure_message in failure.message
        if scenario == "missing-warm-and-cold":
            warm, separator, cold = failure.message.partition(
                ". Cold Prefill fallback unavailable: "
            )
            assert separator and warm.startswith("Warm Prefill unavailable: ")
            assert "Q=2, KV=4" in warm
            assert "Q=4, KV=4" in cold
        assert (
            GRNativeUpdate.update_from_output(
                cast(NativeUpdate, scheduler), failed, SimpleNamespace()
            )
            == {}
        )

    assert owner.session_id not in scheduler.requests
    assert owner.session_id not in scheduler._gr_v1_sessions
    assert scheduler._gr_owner is None and state.pending is None
    if graph_fallback:
        assert [block.ref_cnt for block in history] == [1, 1]
        warm_request = make_batch_request(prompt_token_ids=[1, 2, 3, 4, 5]).items[0].request
        bounds[1] = 5
        warm = cache.admit(warm_request, reuse.to_wire(), 4)
        cache.plan_prefill(warm, 5)
        blocks, cached, _ = cache.computed_blocks(warm)
        assert cached == 4 and blocks.blocks == (history,)
    following = schedule_once()
    assert following.num_scheduled_tokens == {waiting.session_id: 1}
    assert tables[waiting.session_id]
    assert waiting.owner_generation > owner.owner_generation
    assert scheduler._gr_owner == waiting.session_id
    assert len([attempt for attempt in attempts if attempt[0] == owner.session_id]) == (
        1 if cold_fits or native_failure else 0
    )


@pytest.mark.l1
@pytest.mark.parametrize(
    ("pool_blocks", "fail_first_allocation", "expected_free"),
    [
        pytest.param(6, False, (3,), id="admission-pressure"),
        pytest.param(8, True, (3, 5), id="allocation-retry"),
    ],
)
def test_user_kv_cold_fallback_evicts_only_the_other_idle_history(
    pool_blocks: int, fail_first_allocation: bool, expected_free: tuple[int, ...]
) -> None:
    pool = BlockPool(num_gpu_blocks=pool_blocks, enable_caching=True, hash_block_size=2)
    empty = KVCacheBlocks(([],))
    attempts = []

    def allocate_slots(_request, query, *, num_lookahead_tokens, **_):
        attempts.append(pool.get_num_free_blocks())
        if fail_first_allocation and len(attempts) == 1:
            return None
        needed = (query + num_lookahead_tokens + 1) // 2
        return KVCacheBlocks((pool.get_new_blocks(needed),))

    manager = SimpleNamespace(
        block_pool=pool,
        empty_kv_cache_blocks=empty,
        create_kv_cache_blocks=KVCacheBlocks,
        get_computed_blocks=lambda _request, _limit=None: (empty, 0, 0),
        allocate_slots=allocate_slots,
        max_model_len=32,
        enable_caching=True,
        num_kv_cache_groups=1,
        watermark_blocks=0,
    )
    manager.get_blocks = lambda _: manager.live_blocks
    policy = AscendUserKVGraphPolicy({4: 4, 5: 5, 1: 5}, frozenset({4}))
    cache = UserKVCache(manager, UserKVConfig(True, "test", 2, 4), 2, policy)
    batch = make_batch_request(prompt_token_ids=[1, 2, 3, 4])
    request = batch.items[0].request
    digest = history_token_digest([1, 2, 3, 4])
    histories = {}
    # Publish A first so it is the first idle history the eviction scan visits.
    for uid in ("a", "b"):
        history = histories[uid] = pool.get_new_blocks(2)
        manager.live_blocks = KVCacheBlocks((history,))
        populate = UserKVRef(uid, "v1", 4, digest, "populate")
        state = cache.admit(request, populate.to_wire(), 4)
        cache.plan_prefill(state, 4)
        cache.stage(state, request.request_id, tuple(block.block_id for block in history))
        pool.free_blocks(history)
        assert cache.publish(state)

    reuse_a = UserKVRef("a", "v1", 4, digest, "reuse").to_wire()
    request.sampling_params.extra_args = {USER_KV_EXTRA_ARG: reuse_a}
    scheduler = _scheduler()
    scheduler.block_size = scheduler.cache_config.block_size = 2
    scheduler.max_num_active_reqs = 1
    scheduler.max_num_scheduled_tokens = 8
    scheduler.kv_cache_manager = manager
    scheduler._gr_user_kv_cache = cache
    native = scheduler.requests[request.request_id]
    native.num_prompt_tokens = 4
    native.num_computed_tokens = 0
    scheduler.waiting = FCFSRequestQueue([native])
    owner = add_gr_session(scheduler, batch)
    with gr_admission(scheduler):
        assert scheduler.max_num_scheduled_tokens == 8
        assert manager.get_computed_blocks(native) == (empty, 0, 0)
        allocated = manager.allocate_slots(native, 4)
    assert allocated is not None
    assert tuple(attempts) == expected_free
    cold_blocks = allocated.blocks[0]
    original_ids = [block.block_id for block in histories["a"]]
    assert len(cold_blocks) == 3 and set(original_ids).isdisjoint(b.block_id for b in cold_blocks)
    pool.free_blocks(cold_blocks)
    _release_owner(scheduler, owner)

    following = make_batch_request(prompt_token_ids=[1, 2, 3, 4, 5])
    following_request = following.items[0].request
    reuse_b = UserKVRef("b", "v1", 4, digest, "reuse")
    evicted = cache.admit(following_request, reuse_b.to_wire(), 4)
    cache.plan_prefill(evicted, 5)
    assert cache.computed_blocks(evicted) == (empty, 0, 0)
    assert evicted.protected_history is None

    following_request.sampling_params.extra_args = {USER_KV_EXTRA_ARG: reuse_a}
    native.num_prompt_tokens = 5
    add_gr_session(scheduler, following)
    with gr_admission(scheduler):
        warm_blocks, cached_tokens, _ = manager.get_computed_blocks(native)
        assert cached_tokens == 4
        assert [block.block_id for block in warm_blocks.blocks[0]] == original_ids


@pytest.mark.l1
@pytest.mark.parametrize(
    "outcome", ["success", "abort", "publish_failed", "rpc_failed", "over_budget"]
)
def test_user_kv_correction_waits_for_scheduler_acceptance(
    outcome: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    from vllm.model_executor.model_loader.reload import inplace

    from vllm_ascend_native.worker.model_runner import AscendModelRunner
    from vllm_gr.platforms.npu.gr import output as gr_output
    from vllm_gr.platforms.npu.gr.beam.runner import AscendBeamExecution
    from vllm_gr.platforms.npu.repeat_delta import RepeatDeltas
    from vllm_gr.v1.beam.batch_contracts import (
        BeamBatchOutput,
        BeamOutputSequence,
        BeamRequestOutput,
    )

    # A 4-token populate followed by a 3-token populate crosses graph groups.
    pool = BlockPool(num_gpu_blocks=8, enable_caching=True, hash_block_size=2)
    history, tail = pool.get_new_blocks(2)
    owned_blocks = (history, tail)
    manager = SimpleNamespace(
        block_pool=pool,
        get_blocks=lambda _: KVCacheBlocks((owned_blocks,)),
        max_model_len=32,
        enable_caching=True,
    )
    groups = {(4, 2): 4, (3, 1): 3}
    policy = AscendUserKVGraphPolicy(
        {1: 3, 2: 4, 3: 3, 4: 4}, frozenset({4}), frozenset(groups), groups, delta_enabled=True
    )
    cache = UserKVCache(manager, UserKVConfig(True, "test", 1, 1), 2, policy)
    ref = UserKVRef("a", "v1", 2, history_token_digest([1, 2]), "populate").to_wire()
    original = make_batch_request(prompt_token_ids=[1, 2, 3, 4]).items[0].request
    cold = cache.admit(original, ref, 4)
    cache.plan_prefill(cold, 4)
    cache.stage(cold, original.request_id, (history.block_id, tail.block_id))
    assert cache.publish(cold)
    cache.release(cold)

    scheduler = _scheduler()
    scheduler.block_size = scheduler.cache_config.block_size = 2
    scheduler.kv_cache_manager = manager
    scheduler._gr_user_kv_cache = cache
    # Keep a real LRU entry that the proposed fill would have to evict.
    store = RepeatDeltas(200, 0, 1)
    resident = SimpleNamespace(nbytes=80, shared=0)
    replacement = SimpleNamespace(nbytes=160, shared=0)
    store.publish("resident", resident)
    expected = store.status()
    execution = AscendBeamExecution(
        SimpleNamespace(), SimpleNamespace(beam_sid_stage_vocab=False), {}, output_handler=gr_output
    )
    scheduler._gr_settle_correction = Mock(side_effect=execution.settle_correction)
    batch = make_batch_request(max_tokens=2)
    batch.items[0].request.sampling_params.extra_args = {USER_KV_EXTRA_ARG: ref}
    session = _add_scheduled_session(scheduler, batch)
    sid = session.session_id
    cache.plan_prefill(session.user_kv, 3)

    def finish_requests(_ids, status):
        finished = scheduler.requests.pop(sid)
        pool.free_blocks(owned_blocks)
        _sync_gr_sessions_after_native_finish(scheduler, [finished], status)

    scheduler.finish_requests = finish_requests
    sequence = BeamOutputSequence((1, 2), -1.0, (0, 0), "length", None)
    terminal = BeamBatchResult(
        batch.protocol_version,
        sid,
        BeamBatchOutput((BeamRequestOutput(0, sid, (sequence,)),)),
        None,
    )

    def run_stages(owner):
        request = scheduler.requests[sid]
        request.client_index = 0
        request.is_finished = lambda: False
        for stage in range(2):
            request.num_computed_tokens = request.num_prompt_tokens + stage
            frame = _scheduler_output()
            sent = attach_gr_stage_metadata(scheduler, frame, owner)
            assert sent is not None
            if owner is session:
                assert sent.user_kv_plan is not None
                assert sent.user_kv_plan.repeat_source == (1, 4, 0)
            setattr(frame, GR_STAGE_OUTPUT_ATTR, {sid: sent})
            pending = False
            if owner is session and sent.is_last_stage:
                entry = None if outcome == "over_budget" else replacement
                execution.pending_fill = SimpleNamespace(store=store, key="new", entry=entry)
                execution._terminal_pending = SimpleNamespace(metadata=sent, terminal_success=True)
                pending = execution._complete_terminal(execution._terminal_pending)
                if outcome == "over_budget":
                    assert not pending
                    execution.assert_drained()
                    expected["bypasses"] += 1
                else:
                    assert pending
                assert store.status() == expected
            receipt = GRWorkerResult(
                session_id=sid,
                dispatch_id=sent.dispatch_id,
                stage_index=stage,
                produced_token_count=1,
                device_state=sent.output_device_state,
                finished=sent.is_last_stage,
                terminal_result=terminal if sent.is_last_stage else None,
                resources_released=sent.is_last_stage,
                owner_generation=owner.owner_generation,
                correction_pending=pending,
            )
            output = SimpleNamespace(**{GR_WORKER_RESULT_ATTR: {sid: receipt}})
            if sent.is_last_stage and outcome == "abort":
                # The Worker has completed its copy, but the receipt is still in flight.
                abort_gr_session(scheduler, sid)
                assert session.status is GRSessionStatus.ABORTED and history.ref_cnt == 2
            if owner is session:
                scheduler._gr_settle_correction.assert_not_called()
            update_gr_from_output(scheduler, owner, frame, output)
        return frame, sent, output

    frame, sent, output = run_stages(session)
    if outcome != "abort":
        scheduler._gr_settle_correction.assert_not_called()
        if outcome == "publish_failed":
            cache.epoch += 1
        result: dict[int, Any] = {}
        if outcome == "rpc_failed":
            from vllm_gr.v1.engine.core_proc import GREngineCoreProc
            from vllm_gr.v1.engine.user_kv_init import _settle_correction

            executor = SimpleNamespace(
                collective_rpc=Mock(side_effect=RuntimeError("control RPC failed")),
                check_health=Mock(),
            )
            scheduler._gr_settle_correction.side_effect = partial(_settle_correction, executor)

            def step(owner, outputs):
                _finalize_ready_gr_session(scheduler, outputs, owner)
                return outputs, True

            proc = object.__new__(GREngineCoreProc)
            proc.scheduler = scheduler
            proc.output_queue = Queue()
            proc.post_step = Mock()

            def deliver(owner, outputs):
                proc.step_fn = partial(step, owner, outputs)
                assert proc._process_engine_step()
                client, delivered = proc.output_queue.get_nowait()
                assert client == 0 and proc.output_queue.empty()
                (response,) = delivered.outputs
                assert response.kv_transfer_params["gr_batch_result"] == terminal

            deliver(session, result)
            executor.check_health.assert_called_once_with()
            assert scheduler._gr_owner is None and sid not in scheduler._gr_v1_sessions
            # No intervening Beam request to discard the undelivered acknowledgement.
            native_reload = Mock()
            monkeypatch.setattr(inplace, "reload_weights", native_reload)
            runner = SimpleNamespace(
                _weights_valid=True,
                _startup_repeat_routes=None,
                beam_execution=execution,
                graph_manager=None,
                model=object(),
                vllm_config=object(),
                requests={},
                synchronize=Mock(),
                capture_startup_graphs=Mock(),
            )
            assert execution._unconfirmed is not None
            AscendModelRunner.reload_weights(cast(Any, runner))
            native_reload.assert_called_once()
            assert runner._weights_valid and execution._unconfirmed is None
            # Even a late success for this exact dispatch cannot publish stale data.
            execution.settle_correction(sid, session.owner_generation, sent.dispatch_id, True)
            execution.assert_drained()
            assert (history.ref_cnt, tail.ref_cnt) == (1, 0)

            # Reuse the same request ID with a new owner and fresh native blocks.
            owned_blocks = tuple(pool.get_new_blocks(2))
            scheduler.requests[sid] = _scheduler().requests[sid]
            following = _add_scheduled_session(scheduler, make_batch_request(max_tokens=2))
            assert following.owner_generation > session.owner_generation
            run_stages(following)
            deliver(following, {})
            assert following.resource_status is GRResourceStatus.CLOSED
            assert all(block.ref_cnt == 0 for block in owned_blocks)
        else:
            _finalize_ready_gr_session(scheduler, result, session)
        failure = result[0].outputs[0].kv_transfer_params["gr_batch_result"].failure
        assert (failure is not None) == (outcome == "publish_failed")

    # Replaying a late receipt must never commit twice or undo an abort.
    update_gr_from_output(scheduler, session, frame, output)
    if outcome == "over_budget":
        scheduler._gr_settle_correction.assert_not_called()
    else:
        scheduler._gr_settle_correction.assert_called_once_with(
            sid, session.owner_generation, sent.dispatch_id, outcome in ("success", "rpc_failed")
        )
    if outcome == "success":
        assert store.entries == {"new": replacement}
        assert (store.fills, store.evictions, store.nbytes) == (2, 1, 160)
    else:
        assert store.status() == expected and store.entries == {"resident": resident}
    assert session.resource_status is GRResourceStatus.CLOSED
    assert (history.ref_cnt, tail.ref_cnt) == (1, 0)


@pytest.mark.l1
def test_user_kv_decode_rejection_releases_staged_history() -> None:
    pool = BlockPool(num_gpu_blocks=8, enable_caching=True, hash_block_size=2)
    previous, staged, tail = pool.get_new_blocks(3)
    empty = KVCacheBlocks(([],))
    manager = SimpleNamespace(
        block_pool=pool,
        get_blocks=lambda _: KVCacheBlocks(([previous],)),
        create_kv_cache_blocks=KVCacheBlocks,
        empty_kv_cache_blocks=empty,
        get_computed_blocks=lambda _request, _max_hit_length=None: (empty, 0, 0),
        allocate_slots=lambda *_a, **_kw: empty,
        max_model_len=32,
        enable_caching=True,
        num_kv_cache_groups=1,
        watermark_blocks=0,
        prefix_cache_lookup_enabled=lambda _: False,
    )
    policy = AscendUserKVGraphPolicy({1: 3, 3: 3}, frozenset({4}))
    cache = UserKVCache(manager, UserKVConfig(True, "test", 1, 2), 2, policy)
    batch = make_batch_request()
    request = batch.items[0].request
    digest = history_token_digest([1, 2])
    old_ref = UserKVRef("a", "v1", 2, digest, "populate")
    old = cache.admit(request, old_ref.to_wire(), 4)
    cache.plan_prefill(old, 3)
    cache.stage(old, request.request_id, (previous.block_id,))
    pool.free_blocks((previous,))
    assert cache.publish(old)

    scheduler = _scheduler()
    scheduler.block_size = scheduler.cache_config.block_size = 2
    scheduler.max_num_active_reqs = 1
    scheduler.kv_cache_manager = manager
    scheduler._gr_user_kv_cache = cache
    scheduler.max_num_scheduled_tokens = 8
    manager.get_blocks = lambda _: KVCacheBlocks(([staged, tail],))
    new_ref = UserKVRef("a", "v2", 2, digest, "populate")
    request.sampling_params.extra_args = {USER_KV_EXTRA_ARG: new_ref.to_wire()}
    session = add_gr_session(scheduler, batch)
    state = session.user_kv
    assert state is not None
    native = scheduler.requests[session.session_id]

    def dispatch(tokens: int):
        scheduled = SimpleNamespace(num_scheduled_tokens={session.session_id: tokens})
        metadata = attach_gr_stage_metadata(scheduler, scheduled, session)
        assert metadata is not None
        setattr(scheduled, GR_STAGE_OUTPUT_ATTR, {session.session_id: metadata})
        return scheduled, metadata

    with gr_admission(scheduler):
        prefill, sent_prefill = dispatch(3)
    receipt = GRWorkerResult(
        session_id=session.session_id,
        dispatch_id=sent_prefill.dispatch_id,
        stage_index=sent_prefill.stage_index,
        produced_token_count=1,
        device_state=sent_prefill.output_device_state,
        finished=False,
        owner_generation=session.owner_generation,
    )
    update_gr_from_output(
        scheduler,
        session,
        prefill,
        SimpleNamespace(**{GR_WORKER_RESULT_ATTR: {session.session_id: receipt}}),
    )
    assert state.pending is not None and state.pending.blocks == (staged,)
    assert (previous.ref_cnt, staged.ref_cnt, tail.ref_cnt) == (1, 2, 1)

    native.num_computed_tokens += 1
    decode, sent_decode = dispatch(1)
    terminal = BeamBatchResult(
        BEAM_BATCH_PROTOCOL_VERSION,
        session.session_id,
        output=None,
        failure=BeamBatchFailure("user_kv_replay_rejected", "live Decode graph unavailable", None),
    )
    rejected = GRWorkerResult(
        session_id=session.session_id,
        dispatch_id=sent_decode.dispatch_id,
        stage_index=sent_decode.stage_index,
        produced_token_count=0,
        device_state=None,
        finished=True,
        terminal_result=terminal,
        owner_generation=session.owner_generation,
    )
    update_gr_from_output(
        scheduler,
        session,
        decode,
        SimpleNamespace(**{GR_WORKER_RESULT_ATTR: {session.session_id: rejected}}),
    )
    assert not session._in_flight_dispatches
    assert not _gr_session_ready_to_finalize(session)
    assert state.pending is not None and staged.ref_cnt == 2
    retire = SimpleNamespace(total_num_scheduled_tokens=0, finished_req_ids=set())
    attach_gr_retirement(scheduler, retire)
    metadata = getattr(retire, GR_RETIRE_OUTPUT_ATTR)
    ack = GRRetireResult(metadata.session_id, metadata.owner_generation, metadata.retire_id, True)
    assert (
        consume_gr_retirement(scheduler, retire, SimpleNamespace(**{GR_RETIRE_RESULT_ATTR: ack}))
        is session
    )
    assert _gr_session_ready_to_finalize(session)

    def finish_requests(request_id: str, _status: object) -> None:
        scheduler.requests.pop(request_id)
        pool.free_blocks((tail, staged))

    native.client_index = 0
    native.is_finished = lambda: False
    scheduler.finish_requests = finish_requests
    result: dict[int, Any] = {}
    _finalize_ready_gr_session(scheduler, result, session)
    assert result[0].outputs[0].kv_transfer_params["gr_batch_result"] == terminal
    assert state.pending is None
    assert (previous.ref_cnt, staged.ref_cnt, tail.ref_cnt) == (1, 0, 0)
    for version, expected in (("v1", [previous]), ("v2", [])):
        reuse = UserKVRef("a", version, 2, digest, "reuse")
        query = cache.admit(request, reuse.to_wire(), 4)
        cache.plan_prefill(query, 3)
        assert cache.computed_blocks(query)[0].blocks == (expected,)

    next_batch = make_batch_request()
    scheduler.requests.update(_scheduler().requests)
    next_session = _add_scheduled_session(scheduler, next_batch)
    assert next_session.resource_status is GRResourceStatus.RUNNING
    assert next_session.owner_generation > session.owner_generation


@pytest.mark.l1
def test_user_kv_reset_waits_for_managed_session_retirement() -> None:
    native_reset = Mock(return_value=False)
    reset_history = Mock(side_effect=lambda callback: callback())

    class ResetScheduler:
        def __init__(self) -> None:
            self._gr_user_kv_cache = SimpleNamespace(reset=reset_history)
            self._gr_v1_sessions = {
                "managed": SimpleNamespace(user_kv=object(), issued_stages=(0,)),
            }

        def reset_prefix_cache(
            self, reset_running_requests: bool = False, reset_connector: bool = False
        ) -> bool:
            return bool(native_reset(reset_running_requests))

    class GRResetScheduler(GRSchedulerMixin, ResetScheduler):
        __init__ = ResetScheduler.__init__

    scheduler = GRResetScheduler()
    assert not scheduler.reset_prefix_cache()
    reset_history.assert_not_called()
    native_reset.assert_not_called()

    scheduler._gr_v1_sessions.clear()
    assert not scheduler.reset_prefix_cache(reset_running_requests=True)
    reset_history.assert_called_once()
    native_reset.assert_called_once_with(True)


@pytest.mark.parametrize("num_groups", [1, 2])
@pytest.mark.parametrize("num_leases", [1, 2])
@pytest.mark.parametrize("native_first", [False, True])
@pytest.mark.parametrize("shared_prefix", [False, True])
@pytest.mark.parametrize("status", [GRSessionStatus.ABORTED, GRSessionStatus.FINISHING])
@pytest.mark.parametrize("native_block_ids", [False, True])
@pytest.mark.parametrize("cache_pattern", ["uncached", "cached", "mixed"])
def test_dispatch_lease_preserves_native_eviction_order(
    num_groups: int,
    num_leases: int,
    native_first: bool,
    shared_prefix: bool,
    status: GRSessionStatus,
    native_block_ids: bool,
    cache_pattern: str,
) -> None:
    def resources() -> tuple[BlockPool, list[Any], list[Any]]:
        pool = BlockPool(num_gpu_blocks=3 * num_groups + 2, enable_caching=True, hash_block_size=16)
        blocks = pool.get_new_blocks(3 * num_groups)
        # Physical block IDs deliberately differ from prompt order.
        groups = [
            [blocks[start + 2], blocks[start], blocks[start + 1]]
            for start in range(0, len(blocks), 3)
        ]
        for group_id, group in enumerate(groups):
            for index, block in enumerate(group):
                if cache_pattern == "cached" or (cache_pattern == "mixed" and index == 0):
                    block_hash = make_block_hash_with_group_id(
                        BlockHash(block.block_id.to_bytes(32, "big")), group_id
                    )
                    block.set_block_hash(block_hash)
                    pool.cached_block_hash_to_block.insert(block_hash, block)
        if shared_prefix:
            pool.touch([groups[0][0]])
        managers = [
            SimpleNamespace(
                req_to_blocks={"session-0": group},
                num_cached_block={},
                _partial_hit_reqs={},
                block_pool=pool,
            )
            for group in groups
        ]
        return pool, groups, managers

    def native_free(managers: list[Any]) -> None:
        for manager in managers:
            manager.pop_blocks_for_free = MethodType(
                SingleTypeKVCacheManager.pop_blocks_for_free, manager
            )
            SingleTypeKVCacheManager.free(manager, "session-0")

    reference, _, reference_managers = resources()
    native_free(reference_managers)
    expected = [block.block_id for block in reference.free_block_queue.get_all_free_blocks()]
    pool, groups, managers = resources()
    scheduler = _scheduler()
    kv = KVCacheBlocks(tuple(groups)) if native_block_ids else SimpleNamespace(blocks=groups)
    scheduler.kv_cache_manager = SimpleNamespace(
        get_blocks=lambda _: kv,
        block_pool=pool,
        max_model_len=4096,
        enable_caching=False,
        watermark_blocks=0,
    )
    session = _add_scheduled_session(scheduler, make_batch_request())
    scheduled = []
    for _ in range(num_leases):
        output = _scheduler_output()
        refs_before = [block.ref_cnt for group in groups for block in group]
        m = attach_gr_stage_metadata(scheduler, output, session)
        assert m is not None
        expected_blocks = (
            tuple(tuple(block.block_id for block in group) for group in groups)
            if num_groups == 1
            else None
        )
        assert m.kv_blocks == expected_blocks
        assert [block.ref_cnt for group in groups for block in group] == [
            count + 1 for count in refs_before
        ]
        setattr(output, GR_STAGE_OUTPUT_ATTR, {session.session_id: m})
        scheduled.append(output)
        scheduler.requests[session.session_id].num_computed_tokens += 1
    session.status = status
    if native_first:
        native_free(managers)
    for output in reversed(scheduled):
        update_gr_from_output(scheduler, session, output, SimpleNamespace())
    if not native_first:
        native_free(managers)
    assert [block.block_id for block in pool.free_block_queue.get_all_free_blocks()] == expected
    assert not session._kv_dispatch_leases
    before = [block.ref_cnt for block in pool.blocks]
    for output in scheduled:
        update_gr_from_output(scheduler, session, output, SimpleNamespace())
    assert [block.ref_cnt for block in pool.blocks] == before
    assert all(block.ref_cnt == 0 for block in pool.blocks if block.block_id in expected)
    if shared_prefix:
        assert groups[0][0].ref_cnt == 1
    assert [block.block_id for block in pool.get_new_blocks(len(expected))] == expected


def test_async_output_cache_never_hashes_generated_placeholders() -> None:
    from vllm_gr.v1.core.sched.beam_async_scheduler import (
        _install_gr_prompt_cache_guard,
    )

    calls: list[int] = []
    scheduler = SimpleNamespace(
        kv_cache_manager=SimpleNamespace(cache_blocks=lambda request, count: calls.append(count))
    )
    _install_gr_prompt_cache_guard(scheduler)
    _install_gr_prompt_cache_guard(scheduler)
    cache = scheduler.kv_cache_manager.cache_blocks
    gr = SimpleNamespace(gr_batch_request=object(), num_prompt_tokens=31)
    cache(gr, 30)
    cache(gr, 32)
    cache(SimpleNamespace(), 32)
    assert calls == [30, 31, 32]


@pytest.mark.parametrize("wire", [False, True])
@pytest.mark.parametrize(
    "fault",
    [
        "type",
        "identity",
        "score",
        "positive_infinity",
        "negative_infinity",
        "missing_score",
        "unexpected_score",
        "unrequested_parent",
        "finish_reason",
        "length",
        "both",
        "negative_token",
        "negative_parent",
        "parent_width",
        "parent_length",
        "stop",
        "protocol",
        "empty_failure",
        "neither",
    ],
)
def test_terminal_transport_validates_inproc_and_wire_equally(wire: bool, fault: str) -> None:
    from vllm_gr.v1.beam.batch_contracts import (
        BeamBatchOutput,
        BeamOutputSequence,
        BeamRequestOutput,
    )

    request = make_batch_request()
    seq = BeamOutputSequence((1, 2, 3), -1.0, (0, 0, 0), "length", None)
    valid_sequence = seq
    if fault == "type":
        seq = msgspec.structs.replace(seq, token_ids=(True, 2, 3))
    elif fault == "score":
        seq = msgspec.structs.replace(seq, cumulative_logprob=float("nan"))
    elif fault in ("positive_infinity", "negative_infinity"):
        score = float("inf") if fault == "positive_infinity" else -float("inf")
        seq = msgspec.structs.replace(seq, cumulative_logprob=score)
    elif fault == "missing_score":
        seq = msgspec.structs.replace(seq, cumulative_logprob=None)
    elif fault == "unexpected_score":
        request = msgspec.structs.replace(
            request,
            output_options=msgspec.structs.replace(
                request.output_options, include_cumulative_logprob=False
            ),
        )
        valid_sequence = msgspec.structs.replace(seq, cumulative_logprob=None)
    elif fault == "unrequested_parent":
        request = msgspec.structs.replace(
            request,
            output_options=msgspec.structs.replace(
                request.output_options, include_parent_beam_indices=False
            ),
        )
        valid_sequence = msgspec.structs.replace(seq, parent_beam_indices=())
    elif fault == "finish_reason":
        seq = msgspec.structs.replace(seq, finish_reason="stop")
    elif fault == "length":
        seq = msgspec.structs.replace(seq, token_ids=(1, 2))
    elif fault == "negative_token":
        seq = msgspec.structs.replace(seq, token_ids=(-1, 2, 3))
    elif fault in ("negative_parent", "parent_width", "parent_length"):
        parents = {"negative_parent": (-1, 0, 0), "parent_width": (4, 0, 0), "parent_length": (0,)}
        seq = msgspec.structs.replace(seq, parent_beam_indices=parents[fault])
    elif fault == "stop":
        seq = msgspec.structs.replace(seq, stop_token_id=2)
    item = BeamRequestOutput(
        0,
        "other" if fault == "identity" else request.batch_id,
        (valid_sequence, seq),
    )
    result = BeamBatchResult(
        BEAM_BATCH_PROTOCOL_VERSION,
        request.batch_id,
        BeamBatchOutput((item,)),
        _failure_result().failure if fault == "both" else None,
    )
    if fault == "protocol":
        result = msgspec.structs.replace(result, protocol_version=BEAM_BATCH_PROTOCOL_VERSION + 1)
    elif fault == "empty_failure":
        result = msgspec.structs.replace(
            result,
            output=None,
            failure=msgspec.structs.replace(_failure_result().failure, code=" "),
        )
    elif fault == "neither":
        result = msgspec.structs.replace(result, output=None)
    payload = msgspec.to_builtins(result) if wire else result
    with pytest.raises((ValueError, TypeError)):
        _terminal_result(request, SimpleNamespace(kv_transfer_params={"gr_batch_result": payload}))


@pytest.mark.parametrize("wire", [False, True])
@pytest.mark.parametrize("budget", [1, 2, 3])
@pytest.mark.parametrize(
    "scores,parents", [(False, False), (False, True), (True, False), (True, True)]
)
def test_terminal_transport_accepts_requested_optional_fields(
    wire: bool, budget: int, scores: bool, parents: bool
) -> None:
    from vllm_gr.v1.beam.batch_contracts import (
        BeamBatchOutput,
        BeamOutputSequence,
        BeamRequestOutput,
    )

    request = make_batch_request(max_tokens=budget)
    request = msgspec.structs.replace(
        request,
        output_options=msgspec.structs.replace(
            request.output_options,
            include_cumulative_logprob=scores,
            include_parent_beam_indices=parents,
        ),
    )
    sequence = BeamOutputSequence(
        tuple(range(budget)),
        -1.0 if scores else None,
        (0,) * budget if parents else (),
        "length",
        None,
    )
    result = BeamBatchResult(
        request.protocol_version,
        request.batch_id,
        BeamBatchOutput((BeamRequestOutput(0, request.batch_id, (sequence,)),)),
        None,
    )
    payload = msgspec.to_builtins(result) if wire else result
    assert (
        _terminal_result(request, SimpleNamespace(kv_transfer_params={"gr_batch_result": payload}))
        == result
    )


pytestmark = pytest.mark.cpu_test
