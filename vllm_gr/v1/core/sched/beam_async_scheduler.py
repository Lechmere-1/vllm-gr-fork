# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Beam Search V1 state layered on vLLM's native asynchronous scheduler."""

from __future__ import annotations

from collections.abc import Callable, Collection, Iterator, Mapping, Sequence
from contextlib import contextmanager
from typing import TYPE_CHECKING, Any

from vllm.logger import init_logger
from vllm.utils.math_utils import cdiv
from vllm.v1.core.kv_cache_utils import KVCacheBlock
from vllm.v1.core.sched.interface import PauseState
from vllm.v1.core.sched.request_queue import (
    FCFSRequestQueue,
    RequestQueue,
    SchedulingPolicy,
)
from vllm.v1.request import Request

from vllm_gr.config.beam_widths import stage_candidate_width
from vllm_gr.config.execution import validate_gr_execution_config
from vllm_gr.user_kv import USER_KV_EXTRA_ARG, UserKVRef, history_token_digest
from vllm_gr.v1.beam.admission import validate_gr_device_config
from vllm_gr.v1.beam.batch_contracts import (
    ADMISSION_REJECTED_CODE,
    PREFILL_BUDGET_EXCEEDED_CODE,
    BeamBatchFailure,
    BeamBatchRequest,
    BeamBatchResult,
    GRAdmissionError,
    admission_rejected,
)
from vllm_gr.v1.beam.capabilities import beam_capabilities
from vllm_gr.v1.beam.dispatch import (
    GR_BATCH_RESULT_ATTR,
    GR_RETIRE_OUTPUT_ATTR,
    GR_RETIRE_RESULT_ATTR,
    GR_STAGE_OUTPUT_ATTR,
    GR_WORKER_RESULT_ATTR,
    GRDeviceStateRef,
    GRExecutionCapacity,
    GRRetireMetadata,
    GRRetireResult,
    GRStageKind,
    GRStageMetadata,
    GRWorkerResult,
)
from vllm_gr.v1.core.sched.beam_session import (
    GRResourceStatus,
    GRSessionState,
    GRSessionStatus,
    GRStageCompletion,
)
from vllm_gr.v1.core.user_kv_cache import get_user_kv_cache
from vllm_gr.v1.engine.beam_admission import validate_gr_request

if TYPE_CHECKING:
    from vllm_gr.v1.core.user_kv_cache import UserKVCache

logger = init_logger(__name__)
GR_LOOKAHEAD_DEPTH = 2
_FALLBACK_CAPACITY_ERROR = "user_kv could not reserve KV capacity while retaining user history"
_DRAINING_STATUSES = frozenset(
    {
        GRSessionStatus.FINISHING,
        GRSessionStatus.ABORTED,
        GRSessionStatus.FAILED,
    }
)


class _GRWorkerProtocolError(ValueError):
    """A malformed per-request Worker result; never escapes EngineCore."""


class _PrefillBudgetExceeded(GRAdmissionError):
    """The first Prefill could not fit in a single native step."""


def _sessions(scheduler: Any) -> dict[str, GRSessionState]:
    sessions = getattr(scheduler, "_gr_v1_sessions", None)
    if sessions is None:
        sessions = {}
        scheduler._gr_v1_sessions = sessions
    return sessions


def _request_sessions(scheduler: Any) -> dict[str, str]:
    mapping = getattr(scheduler, "_gr_v1_request_sessions", None)
    if mapping is None:
        mapping = {}
        scheduler._gr_v1_request_sessions = mapping
    return mapping


def has_gr_cleanup_work(scheduler: Any) -> bool:
    """Keep terminal delivery and Worker retirement live under native pause."""
    # Retained sessions are not necessarily runnable: native pause policy
    # decides that, and EngineCore's batch queue drains ordinary in-flight
    # dispatches. Only GR cleanup adds work beyond those native checks.
    return any(
        session.terminal_result_pending
        or session.resource_status in (GRResourceStatus.DRAINING, GRResourceStatus.RETIRING)
        for session in getattr(scheduler, "_gr_v1_sessions", {}).values()
    )


def _progress(scheduler: Any) -> None:
    scheduler._gr_progress = getattr(scheduler, "_gr_progress", 0) + 1


def _session_priority_key(session: GRSessionState) -> tuple[int, float, str]:
    # The first member is the batch's anchor. Use native Request ordering.
    request = session.request.items[0].request
    return request.priority, request.arrival_time, request.request_id


def _owner_holds_native_kv(scheduler: Any, owner: GRSessionState) -> bool:
    # Native async_kv_waiting only holds requests that have yet to allocate KV.
    members = owner.request_ids
    return any(
        request.request_id in members
        for queue in (scheduler.running, scheduler.kv_holding_waiting)
        for request in queue
    )


def _admit_owner(scheduler: Any) -> GRSessionState | None:
    sessions = _sessions(scheduler)
    owner_id = getattr(scheduler, "_gr_owner", None)
    owner = None if owner_id is None else sessions.get(owner_id)
    if owner is not None and (
        owner.issued_stages
        or owner.resource_status is not GRResourceStatus.RUNNING
        or _owner_holds_native_kv(scheduler, owner)
    ):
        return owner
    waiting = (
        session
        for session in sessions.values()
        if session is owner or session.resource_status is GRResourceStatus.WAITING
    )
    config = getattr(scheduler, "scheduler_config", None)
    if getattr(config, "policy", "fcfs") == "priority":
        session = min(waiting, key=_session_priority_key, default=None)
    else:
        session = next(waiting, None)
    if session is None or session is owner:
        return session
    if owner is not None:
        owner.resource_status = GRResourceStatus.WAITING
        owner.owner_generation = 0
    generation = getattr(scheduler, "_gr_owner_generation", 0) + 1
    scheduler._gr_owner_generation = generation
    scheduler._gr_owner = session.session_id
    session.owner_generation = generation
    session.resource_status = GRResourceStatus.RUNNING
    return session


@contextmanager
def _isolate_waiting_requests(
    queues: Sequence[RequestQueue],
    owner_ids: Collection[str],
    requests: Mapping[str, Request],
    *,
    policy: SchedulingPolicy,
) -> Iterator[None]:
    """Suspend only queues containing other batches, keeping the native objects."""

    def can_restore(request: Request) -> bool:
        # IDs can be reused, and an in-flight KV load can delay removal after abort.
        return requests.get(request.request_id) is request and not request.is_finished()

    suspended = []
    try:
        for queue in queues:
            if not queue or (len(queue) == 1 and queue.peek_request().request_id in owner_ids):
                continue
            original = list(queue)
            hidden = [r for r in original if r.request_id not in owner_ids]
            if hidden:
                if type(queue) is FCFSRequestQueue:
                    # remove_requests builds a set and filters the entire deque.
                    # During Decode there are normally no owner slots to keep.
                    queue.clear()
                    if len(hidden) != len(original):
                        queue.extend(r for r in original if r.request_id in owner_ids)
                else:
                    queue.remove_requests(hidden)
                suspended.append((queue, original, hidden))
        yield
    finally:
        for queue, original, hidden in reversed(suspended):
            _restore_waiting_queue(queue, original, hidden, owner_ids, can_restore, policy)


def _restore_waiting_queue(
    queue: RequestQueue,
    original: list[Request],
    hidden: list[Request],
    owner_ids: Collection[str],
    can_restore: Callable[[Request], bool],
    policy: SchedulingPolicy,
) -> None:
    if type(queue) is FCFSRequestQueue and not queue:
        queue.extend(filter(can_restore, hidden))
        return

    # A tally can wrap the heap without changing its ordering policy.
    if policy == SchedulingPolicy.PRIORITY or not queue:
        for request in hidden:
            if can_restore(request):
                queue.add_request(request)
        return

    # Keep preemptions at the front and native cached-prefix order
    # in the surviving owner slots. Do not resurrect consumed owners.
    current = list(queue)
    remaining = set(current)
    initial = set(original)
    survivors = (r for r in current if r in initial)
    added = [r for r in current if r not in initial]
    # Tallied queues must see every removal and insertion.
    queue.remove_requests(remaining)
    for request in added:
        if request.request_id in owner_ids:
            queue.add_request(request)
    for request in original:
        if request.request_id in owner_ids:
            if request in remaining:
                queue.add_request(next(survivors))
        elif can_restore(request):
            queue.add_request(request)
    for request in added:
        if request.request_id not in owner_ids:
            queue.add_request(request)


def _prefill_token_budget(scheduler: Any) -> int:
    input_budget = scheduler.scheduler_config.max_num_batched_tokens
    scheduled_budget = getattr(scheduler, "max_num_scheduled_tokens", None)
    return input_budget if scheduled_budget is None else min(input_budget, scheduled_budget)


def _hybrid_prefill_cache_pins(scheduler, owner):
    """Reserve capacity for a single cold prompt across all native cache groups."""
    manager = scheduler.kv_cache_manager
    req = scheduler.requests[owner.request_ids[0]]
    if req.num_prompt_tokens > _prefill_token_budget(scheduler):
        raise _PrefillBudgetExceeded("Hybrid Beam prompt exceeds budget")
    if manager.num_kv_cache_groups == 0:
        # The native hybrid adapter owns its history outside paged KV.
        return None if scheduler.running else ()
    need = manager.num_kv_cache_groups * cdiv(
        req.num_prompt_tokens + owner.max_decode_steps, scheduler.cache_config.block_size
    )
    if need > manager.block_pool.num_gpu_blocks - 1:
        raise GRAdmissionError("Hybrid cache capacity exceeded")
    if scheduler.running or need > manager.block_pool.get_num_free_blocks():
        return None
    return ()


def _first_prefill_cache_pins(
    scheduler: Any, owner: GRSessionState, cache: UserKVCache | None
) -> tuple[KVCacheBlock, ...] | None:
    """Reject a batch that cannot fit, or return None while resources are busy."""
    manager = scheduler.kv_cache_manager
    if manager.num_kv_cache_groups != 1:
        if (
            beam_capabilities(getattr(scheduler, "vllm_config", None)).supports_hybrid_cache
            and len(owner.request_ids) == 1
            and owner.user_kv is None
            and not manager.enable_caching
        ):
            return _hybrid_prefill_cache_pins(scheduler, owner)
        raise GRAdmissionError("Beam scheduling requires exactly one native KV cache group")
    pool = manager.block_pool
    block_size = scheduler.block_size
    running_ids = {request.request_id for request in scheduler.running}
    holding_ids = running_ids | {request.request_id for request in scheduler.kv_holding_waiting}
    pin_blocks: dict[int, KVCacheBlock] = {}
    held_block_ids: set[int] = set()
    new_blocks = 0
    prefill_tokens = 0
    for request_id in owner.request_ids:
        request = scheduler.requests[request_id]
        extent = cdiv(request.num_prompt_tokens + owner.max_decode_steps, block_size)
        if request_id in holding_ids:
            blocks = manager.get_blocks(request_id).blocks[0]
            held = [block.block_id for block in blocks[:extent] if not block.is_null]
            held_block_ids.update(held)
            new_blocks += extent - len(held)
            prefill_tokens += max(0, request.num_prompt_tokens - request.num_computed_tokens)
            continue
        hit_tokens = 0
        hit_blocks: Sequence[KVCacheBlock] = ()
        if owner.user_kv is not None:
            assert cache is not None
            blocks, hit_tokens, _ = cache.computed_blocks(owner.user_kv)
            hit_blocks = blocks.blocks[0]
        elif manager.prefix_cache_lookup_enabled(request):
            # The native scheduling pass owns cache-hit statistics and events.
            cached, hit_tokens, _ = manager.coordinator.find_longest_cache_hit(
                request.block_hashes, request.get_max_cache_hit_length()
            )
            hit_blocks = cached[0]
        for block in hit_blocks:
            pin_blocks[block.block_id] = block
        new_blocks += extent - hit_tokens // block_size
        prefill_tokens += request.num_prompt_tokens - hit_tokens

    budget = _prefill_token_budget(scheduler)
    if prefill_tokens > budget:
        raise _PrefillBudgetExceeded(
            f"Beam batch Prefill needs {prefill_tokens} tokens with a scheduling budget of {budget}"
        )
    static_watermark = manager.watermark_blocks if len(owner.request_ids) > 1 else 0
    required_blocks = new_blocks + len(held_block_ids | pin_blocks.keys()) + static_watermark
    usable_blocks = pool.num_gpu_blocks - 1
    if required_blocks > usable_blocks:
        raise GRAdmissionError("Asynchronous scheduling batch exceeds the total native KV capacity")
    user_kv = owner.user_kv
    fallback = user_kv.fallback_history if user_kv is not None else None
    # A fresh cold plan has no adopted pages, so its extent is disjoint from the history.
    if fallback is not None and required_blocks + len(fallback.blocks) > usable_blocks:
        raise ValueError(_FALLBACK_CAPACITY_ERROR)
    waiting_count = sum(request_id not in running_ids for request_id in owner.request_ids)
    if waiting_count + len(running_ids) > scheduler.max_num_active_reqs:
        return None
    watermark = 0
    if waiting_count:
        watermark = manager.watermark_blocks if running_ids else static_watermark
    protected = user_kv.protected_history if user_kv is not None else None
    while (
        new_blocks + watermark + sum(block.ref_cnt == 0 for block in pin_blocks.values())
        > pool.get_num_free_blocks()
    ):
        if cache is None or not cache.evict_idle(protected):
            return None
    return tuple(pin_blocks.values())


def _retry_user_kv_prefill(scheduler: Any, owner: GRSessionState, cache: UserKVCache) -> None:
    user_kv = owner.user_kv
    assert user_kv is not None
    if (
        not can_issue_gr_stage(scheduler, owner)
        or owner.issued_stages
        or owner.worker_resources_allocated
    ):
        return
    prompt_length = scheduler.requests[owner.request_ids[0]].num_prompt_tokens
    try:
        if not cache.prepare_cold_prefill_retry(user_kv, prompt_length):
            return
    except ValueError as error:
        _begin_terminal_drain(owner, _make_failure_result(owner, "user_kv_admission", str(error)))
    _progress(scheduler)


@contextmanager
def _user_kv_allocation(
    scheduler: Any,
    owner: GRSessionState | None,
    cache: UserKVCache | None,
    *,
    planned_prefill: bool = False,
) -> Iterator[None]:
    """Supply cached blocks and reclaim idle history only during native scheduling."""
    user_kv = owner.user_kv if owner is not None else None
    if cache is None:
        assert user_kv is None
        yield
        return
    manager = scheduler.kv_cache_manager
    allocate = manager.allocate_slots

    managed_request_id = owner.request_ids[0] if owner is not None and user_kv is not None else None
    lookup = manager.get_computed_blocks if planned_prefill else None
    failed_prefill = False

    def computed_blocks(request, max_cache_hit_length=None):
        assert user_kv is not None and lookup is not None
        if request.request_id == managed_request_id:
            return cache.computed_blocks(user_kv)
        return lookup(request, max_cache_hit_length)

    def allocate_with_history(request, num_new_tokens, *args, **kwargs):
        nonlocal failed_prefill
        managed = managed_request_id is not None and request.request_id == managed_request_id
        if managed:
            # The async output path caches the prompt after successful sampling.
            # A pre-replay rejection produces no tokens and must leave no new APC entries.
            kwargs["delay_cache_blocks"] = True
        result = allocate(request, num_new_tokens, *args, **kwargs)
        protected = user_kv.protected_history if user_kv is not None else None
        while result is None and cache.evict_idle(protected):
            result = allocate(request, num_new_tokens, *args, **kwargs)
        if managed and lookup is not None:
            failed_prefill = result is None
        return result

    try:
        if lookup is not None:
            manager.get_computed_blocks = computed_blocks
        manager.allocate_slots = allocate_with_history
        yield
    finally:
        manager.allocate_slots = allocate
        if lookup is not None:
            manager.get_computed_blocks = lookup

    if failed_prefill:
        assert owner is not None and user_kv is not None
        if user_kv.fallback_history is not None:
            _begin_terminal_drain(
                owner, _make_failure_result(owner, "user_kv_admission", _FALLBACK_CAPACITY_ERROR)
            )
            _progress(scheduler)
        else:
            # Native scheduling has already counted tokens using the previous hit.
            _retry_user_kv_prefill(scheduler, owner, cache)


@contextmanager
def gr_admission(scheduler: Any) -> Iterator[None]:
    """Gate native selection and reserve the full logical KV extent on first allocation."""
    # A paused step can drain an owner, but only an unpaused step admits one.
    if scheduler.pause_state == PauseState.UNPAUSED:
        owner = _admit_owner(scheduler)
    else:
        owner_id = getattr(scheduler, "_gr_owner", None)
        owner = None if owner_id is None else _sessions(scheduler).get(owner_id)
    cache = get_user_kv_cache(scheduler)
    if owner is None:
        with _user_kv_allocation(scheduler, None, cache):
            yield
        return
    budget = scheduler.max_num_scheduled_tokens
    manager = scheduler.kv_cache_manager
    pins: tuple[KVCacheBlock, ...] = ()
    issue = can_issue_gr_stage(scheduler, owner)
    first_prefill = issue and not owner.issued_stages
    holds_native_kv = first_prefill and _owner_holds_native_kv(scheduler, owner)
    planned_user_kv = False
    if first_prefill and (
        scheduler.pause_state == PauseState.PAUSED_ALL
        or (scheduler.pause_state == PauseState.PAUSED_NEW and not holds_native_kv)
    ):
        issue = False
    elif first_prefill:
        try:
            if owner.user_kv is not None and not holds_native_kv:
                assert cache is not None
                prompt_length = scheduler.requests[owner.request_ids[0]].num_prompt_tokens
                cache.plan_prefill(owner.user_kv, prompt_length)
                planned_user_kv = True
            planned_pins = _first_prefill_cache_pins(scheduler, owner, cache)
        except GRAdmissionError as error:
            failure_code = (
                PREFILL_BUDGET_EXCEEDED_CODE
                if isinstance(error, _PrefillBudgetExceeded)
                else ADMISSION_REJECTED_CODE
            )
            _begin_terminal_drain(
                owner, admission_rejected(owner.session_id, str(error), code=failure_code)
            )
            issue = False
        except ValueError as error:
            if owner.user_kv is None:
                raise
            _begin_terminal_drain(
                owner, _make_failure_result(owner, "user_kv_admission", str(error))
            )
            issue = False
        else:
            issue = planned_pins is not None
            pins = planned_pins or ()
            if (
                planned_pins is None
                and cache is not None
                and planned_user_kv
                and len(owner.request_ids) + len(scheduler.running) <= scheduler.max_num_active_reqs
            ):
                _retry_user_kv_prefill(scheduler, owner, cache)

    owner_ids = owner.request_ids
    owner_id_set = frozenset(owner_ids)
    with _user_kv_allocation(scheduler, owner, cache, planned_prefill=issue and planned_user_kv):
        allocate = manager.allocate_slots

        def reserve(request, num_new_tokens, *args, **kwargs):
            if request.request_id not in owner_id_set:
                raise RuntimeError("Asynchronous scheduling allocation escaped the execution owner")
            computed = request.num_computed_tokens + kwargs.get("num_new_computed_tokens", 0)
            extent = request.num_prompt_tokens + owner.max_decode_steps
            kwargs["num_lookahead_tokens"] = max(0, extent - computed - num_new_tokens)
            result = allocate(request, num_new_tokens, *args, **kwargs)
            if result is None and owner.issued_stages:
                raise RuntimeError(
                    "Asynchronous scheduling lost reserved KV capacity after Beam generation"
                )
            return result

        pool = manager.block_pool
        pool.touch(pins)
        try:
            manager.allocate_slots = reserve
            if not issue:
                scheduler.max_num_scheduled_tokens = 0
            waiting = scheduler.waiting
            holding = scheduler.kv_holding_waiting
            loading = scheduler.async_kv_waiting
            if (
                not holding
                and not loading
                and (
                    not waiting
                    or (len(waiting) == 1 and waiting.peek_request().request_id in owner_id_set)
                )
            ):
                yield
            else:
                with _isolate_waiting_requests(
                    (waiting, holding, loading),
                    owner_id_set,
                    scheduler.requests,
                    policy=scheduler.policy,
                ):
                    yield
        finally:
            scheduler.max_num_scheduled_tokens = budget
            manager.allocate_slots = allocate
            pool.free_blocks(reversed(pins))


def has_active_gr_sessions(scheduler: Any) -> bool:
    return any(
        session.status is not GRSessionStatus.WAITING
        or session.resource_status not in (GRResourceStatus.WAITING, GRResourceStatus.RUNNING)
        or session.issued_stages
        or session.worker_resources_allocated
        or session.terminal_result_pending
        or (
            session.resource_status is GRResourceStatus.RUNNING
            and _owner_holds_native_kv(scheduler, session)
        )
        for session in getattr(scheduler, "_gr_v1_sessions", {}).values()
    )


def reset_gr_prefix_cache(
    scheduler: Any, reset_native: Callable[[], bool], *, reset_running_requests: bool
) -> bool:
    """Reset native prefixes when GR and the user-history directory are idle."""
    # Weight updates may leave unstarted sessions queued after pause/drain.
    if reset_running_requests and has_active_gr_sessions(scheduler):
        logger.warning(
            "Rejecting reset_prefix_cache(reset_running_requests=True) while GR sessions are active"
        )
        return False
    cache = get_user_kv_cache(scheduler)
    if cache is None:
        rpc = getattr(scheduler, "_gr_hybrid_kv_rpc", None)
        if rpc is None:
            return reset_native()
        if has_active_gr_sessions(scheduler) or not reset_native():
            return False
        return _hybrid_ack(rpc("reset_gr_hybrid_user_kv"))
    sessions = getattr(scheduler, "_gr_v1_sessions", {}).values()
    if any(session.user_kv is not None and session.issued_stages for session in sessions):
        return False
    return cache.reset(reset_native)


def _drain_resources(scheduler: Any, session: GRSessionState) -> None:
    session.resource_status = GRResourceStatus.DRAINING
    if (
        not session.worker_resources_allocated
        and not session._in_flight_dispatches
        and not session.terminal_result_pending
    ):
        _release_owner(scheduler, session)


def _hybrid_ack(replies: Any) -> bool:
    return isinstance(replies, (list, tuple)) and len(replies) == 1 and replies[0] is True


def _resolve_hybrid_history(scheduler: Any, session: GRSessionState, publish: bool) -> bool:
    replies = scheduler._gr_hybrid_kv_rpc(
        "finish_gr_hybrid_user_kv", args=(session.session_id, session.owner_generation, publish)
    )
    return _hybrid_ack(replies)


def _release_owner(scheduler: Any, session: GRSessionState) -> None:
    if (
        session.hybrid_user_kv is not None
        and session.hybrid_user_kv.operation == "populate"
        and session.issued_stages
        and not session._hybrid_published
    ):
        _resolve_hybrid_history(scheduler, session, False)
    if session.user_kv is not None:
        cache = get_user_kv_cache(scheduler)
        assert cache is not None
        cache.release(session.user_kv)
    session.resource_status = GRResourceStatus.CLOSED
    _sessions(scheduler).pop(session.session_id, None)
    request_sessions = _request_sessions(scheduler)
    for request_id in session.request_ids:
        if request_sessions.get(request_id) == session.session_id:
            request_sessions.pop(request_id, None)
    if getattr(scheduler, "_gr_owner", None) == session.session_id:
        scheduler._gr_owner = None
    _progress(scheduler)


def attach_gr_retirement(scheduler: Any, output: Any) -> None:
    owner_id = getattr(scheduler, "_gr_owner", None)
    owner = None if owner_id is None else _sessions(scheduler).get(owner_id)
    if (
        owner is None
        or owner.resource_status is not GRResourceStatus.DRAINING
        or owner._in_flight_dispatches
        or not owner.worker_resources_allocated
    ):
        return
    if output.total_num_scheduled_tokens:
        raise RuntimeError("Asynchronous scheduling retirement must be a zero-token control frame")
    retire_id = getattr(scheduler, "_gr_retire_id", 0) + 1
    scheduler._gr_retire_id = retire_id
    owner.retirement = GRRetireMetadata(owner.session_id, owner.owner_generation, retire_id)
    owner.resource_status = GRResourceStatus.RETIRING
    setattr(output, GR_RETIRE_OUTPUT_ATTR, owner.retirement)
    output.finished_req_ids.add(owner.session_id)
    _progress(scheduler)


def consume_gr_retirement(scheduler: Any, output: Any, model_output: Any) -> GRSessionState | None:
    metadata = getattr(output, GR_RETIRE_OUTPUT_ATTR, None)
    if metadata is None:
        return None
    session = _sessions(scheduler).get(metadata.session_id)
    if session is None or session.retirement != metadata:
        return None  # A duplicate/stale receipt cannot release the current owner.
    result = getattr(model_output, GR_RETIRE_RESULT_ATTR, None)
    expected = GRRetireResult(
        metadata.session_id, metadata.owner_generation, metadata.retire_id, True
    )
    if (
        not isinstance(result, GRRetireResult)
        or type(result.owner_generation) is not int
        or type(result.retire_id) is not int
        or result.released is not True
        or result != expected
    ):
        # A missing/mismatched release proof is a Worker protocol failure.
        # Never continue service by guessing that the shared buffers are free.
        raise RuntimeError(
            "Asynchronous scheduling Worker did not prove release of the matching execution owner"
        )
    session.worker_resources_allocated = False
    session.resource_status = GRResourceStatus.CLOSED
    if not session.terminal_result_pending:
        _release_owner(scheduler, session)
    return session


def _install_gr_prompt_cache_guard(scheduler: Any) -> None:
    """Cap native async output caching as well as schedule-time caching."""
    manager = getattr(scheduler, "kv_cache_manager", None)
    original = getattr(manager, "cache_blocks", None)
    if (
        manager is None
        or not callable(original)
        or getattr(manager, "_gr_prompt_cache_guard", False)
    ):
        return

    def cache_prompt(request: Any, num_computed_tokens: int) -> Any:
        if getattr(request, "gr_batch_request", None) is not None:
            num_computed_tokens = min(num_computed_tokens, request.num_prompt_tokens)
        return original(request, num_computed_tokens)

    manager.cache_blocks = cache_prompt
    manager._gr_prompt_cache_guard = True


def _prepare_gr_session(scheduler: Any, request: BeamBatchRequest) -> GRSessionState:
    """Standalone Scheduler calls must check the complete wire and deployment contract."""
    config = getattr(scheduler, "vllm_config", None)
    try:
        validate_gr_request(
            request, config=config, trie_count=getattr(scheduler, "_gr_trie_count", None)
        )
        if config is not None:
            validate_gr_execution_config(config)
            validate_gr_device_config(config, request)
    except ValueError as error:
        raise GRAdmissionError(str(error)) from error
    return _prepare_validated_session(scheduler, request)


def _prepare_validated_session(scheduler: Any, request: BeamBatchRequest) -> GRSessionState:
    """Check live scheduler limits before any native member is registered."""
    if not scheduler.scheduler_config.async_scheduling:
        raise RuntimeError("beam_search requires vLLM async_scheduling")
    config = getattr(scheduler, "vllm_config", None)
    user_kv = None
    hybrid_user_kv = None
    hybrid_cache_salt = None
    try:
        for item in request.items:
            extra = getattr(item.request.sampling_params, "extra_args", None)
            if extra is None or USER_KV_EXTRA_ARG not in extra:
                continue
            cache = get_user_kv_cache(scheduler)
            if len(request.items) != 1:
                raise GRAdmissionError("user_kv requires opt-in Ascend Beam with B=1")
            params = request.beam_params
            if cache is not None:
                widths = (params.dynamic_beam_widths or ()) + (params.per_parent_beam_widths or ())
                if any(width != params.beam_width for width in widths):
                    raise GRAdmissionError("user_kv requires fixed Beam width")
                user_kv = cache.admit(item.request, extra[USER_KV_EXTRA_ARG], params.beam_width)
                continue
            # This branch leaves native token accounting and KV allocation intact.
            # Only the Worker knows which immutable hybrid checkpoint is resident.
            capabilities = beam_capabilities(config)
            if not capabilities.supports_hybrid_user_kv or not callable(
                getattr(scheduler, "_gr_hybrid_kv_rpc", None)
            ):
                raise GRAdmissionError("user_kv requires opt-in Ascend Beam with B=1")
            # The hybrid entry holds only prompt history. Decode rows belong
            # to this request and may grow or shrink at each SID position.
            retained = params.dynamic_beam_widths or (params.beam_width,) * params.max_tokens
            if any(
                stage_candidate_width(
                    width, params.candidate_width, params.per_parent_beam_widths, stage
                )
                != width
                for stage, width in enumerate(retained)
            ):
                raise GRAdmissionError("hybrid user_kv requires matching per-stage K and W")
            hybrid_user_kv = UserKVRef.from_wire(extra[USER_KV_EXTRA_ARG])
            tokens = item.request.prompt_token_ids
            history_length = hybrid_user_kv.history_length
            if tokens is None or history_length >= len(tokens):
                raise GRAdmissionError("hybrid user_kv requires a nonempty prompt suffix")
            alignment = capabilities.hybrid_history_alignment
            if hybrid_user_kv.operation == "populate" and history_length < alignment:
                raise GRAdmissionError(
                    f"hybrid user_kv populate requires at least {alignment} history tokens"
                )
            if history_token_digest(tokens[:history_length]) != hybrid_user_kv.history_digest:
                raise GRAdmissionError(
                    "user_kv history_digest does not match the real token prompt"
                )
            hybrid_cache_salt = item.request.cache_salt
            if hybrid_cache_salt is not None and not isinstance(hybrid_cache_salt, str):
                raise GRAdmissionError("invalid hybrid user KV cache salt")
    except ValueError as error:
        raise GRAdmissionError(str(error)) from error
    session_id = request.batch_id
    engine_requests = tuple(item.request for item in request.items)
    request_ids = tuple(engine_request.request_id for engine_request in engine_requests)
    sessions = getattr(scheduler, "_gr_v1_sessions", {})
    if session_id in sessions:
        raise GRAdmissionError(f"GR session already exists: {session_id}")
    request_sessions = _request_sessions(scheduler)
    duplicate_ids = tuple(
        request_id for request_id in request_ids if request_id in request_sessions
    )
    if duplicate_ids:
        raise GRAdmissionError(f"GR request already belongs to a session: {duplicate_ids[0]}")
    capacity = getattr(scheduler, "_gr_execution_capacity", None)
    if capacity is None:
        from vllm_gr.config import GRConfig

        width = GRConfig.from_vllm_config(config).beam_max_width if config is not None else None
        if config is not None and width is None:
            raise ValueError(
                "Asynchronous scheduling requires beam_max_width to be fixed at startup"
            )
        capacity = GRExecutionCapacity(width or request.beam_params.beam_width)
    try:
        capacity.validate(request.beam_params)
    except ValueError as error:
        raise GRAdmissionError(str(error)) from error
    manager = getattr(scheduler, "kv_cache_manager", None)
    if manager is not None:
        pool = manager.block_pool
        block_size = scheduler.cache_config.block_size
        required_blocks = 0
        for engine_request in engine_requests:
            extent = len(engine_request.prompt_token_ids) + request.beam_params.max_tokens - 1
            required_blocks += (extent + block_size - 1) // block_size
            if extent >= manager.max_model_len:
                raise GRAdmissionError(
                    "Asynchronous scheduling request exceeds the total native KV capacity"
                )
        watermark = manager.watermark_blocks if len(engine_requests) > 1 else 0
        worker_history = (
            getattr(manager, "num_kv_cache_groups", None) == 0
            and beam_capabilities(config).supports_hybrid_cache
        )
        if (
            not worker_history
            and not manager.enable_caching
            and required_blocks + watermark > pool.num_gpu_blocks - 1
        ):
            raise GRAdmissionError(
                "Asynchronous scheduling batch exceeds the total native KV capacity"
            )
    scheduler_config = scheduler.scheduler_config
    max_num_active_reqs = getattr(
        scheduler,
        "max_num_active_reqs",
        getattr(scheduler_config, "max_num_seqs", len(engine_requests)),
    )
    if len(engine_requests) > max_num_active_reqs:
        raise GRAdmissionError("Beam batch size exceeds the native Scheduler active request limit")
    total_prompt_tokens = sum(
        len(engine_request.prompt_token_ids) for engine_request in engine_requests
    )
    if total_prompt_tokens > _prefill_token_budget(scheduler) and not getattr(
        manager, "enable_caching", False
    ):
        raise GRAdmissionError(
            "Beam batch Prefill exceeds the effective native scheduling token "
            "budget; chunked Prefill is not supported by this scheduling layer"
        )
    return GRSessionState(
        session_id=session_id,
        request=request,
        # The final Prefill invocation produces output token 0; the remaining
        # max_tokens - 1 invocations are Decode stages.
        max_decode_steps=max(0, request.beam_params.max_tokens - 1),
        user_kv=user_kv,
        hybrid_user_kv=hybrid_user_kv,
        hybrid_cache_salt=hybrid_cache_salt,
    )


def _register_gr_session(scheduler: Any, session: GRSessionState) -> None:
    """Publish once all native members have been accepted by the Core."""
    _install_gr_prompt_cache_guard(scheduler)
    if getattr(scheduler, "_gr_execution_capacity", None) is None:
        scheduler._gr_execution_capacity = GRExecutionCapacity(
            session.request.beam_params.beam_width
        )
    _sessions(scheduler)[session.session_id] = session
    request_sessions = _request_sessions(scheduler)
    request_sessions.update((request_id, session.session_id) for request_id in session.request_ids)


def add_gr_session(scheduler: Any, request: BeamBatchRequest) -> GRSessionState:
    """Register one validated fixed-membership batch session."""
    session = _prepare_gr_session(scheduler, request)
    _register_gr_session(scheduler, session)
    return session


def can_issue_gr_stage(scheduler: Any, session: GRSessionState) -> bool:
    return (
        getattr(scheduler, "_gr_owner", None) == session.session_id
        and session.resource_status is GRResourceStatus.RUNNING
        and session.status in (GRSessionStatus.WAITING, GRSessionStatus.RUNNING)
        and all(request_id in scheduler.requests for request_id in session.request_ids)
        and len(session._in_flight_dispatches) < GR_LOOKAHEAD_DEPTH
    )


def attach_gr_stage_metadata(
    scheduler: Any, scheduler_output: Any, session: GRSessionState
) -> GRStageMetadata | None:
    request_ids = session.request_ids
    scheduled_ids = tuple(
        request_id
        for request_id in request_ids
        if request_id in scheduler_output.num_scheduled_tokens
    )
    if not scheduled_ids:
        return None
    if scheduled_ids != request_ids:
        raise RuntimeError(
            "native Scheduler split an atomic GR batch stage; all fixed members "
            "must be scheduled together: "
            f"session_id={session.session_id!r}, expected_ids={request_ids!r}, "
            f"scheduled_session_ids={scheduled_ids!r}, "
            f"scheduled_output_ids={tuple(scheduler_output.num_scheduled_tokens)!r}, "
            f"scheduled_tokens={dict(scheduler_output.num_scheduled_tokens)!r}"
        )
    native_requests = tuple(scheduler.requests.get(request_id) for request_id in request_ids)
    if any(native_request is None for native_request in native_requests):
        raise RuntimeError("native Scheduler lost a GR batch member")
    if not can_issue_gr_stage(scheduler, session):
        raise RuntimeError("native Scheduler selected a blocked Asynchronous scheduling dispatch")

    progress = tuple(
        {
            "request_id": request_id,
            "scheduled_tokens": scheduler_output.num_scheduled_tokens[request_id],
            "num_computed_tokens": native_request.num_computed_tokens,
            "num_prompt_tokens": native_request.num_prompt_tokens,
            "num_output_placeholders": getattr(native_request, "num_output_placeholders", None),
            "is_prefill_chunk": bool(native_request.is_prefill_chunk),
        }
        for request_id, native_request in zip(request_ids, native_requests, strict=True)
    )
    prefill_states = tuple(item["is_prefill_chunk"] for item in progress)
    if any(prefill_states):
        raise RuntimeError(
            "beam_search cannot schedule partial Prefill or recompute: "
            f"session_id={session.session_id!r}, progress={progress!r}"
        )
    dispatch_id = session._next_dispatch_id
    # Native _update_after_schedule already advanced this extent, independently
    # of host consumption of preceding dispatches.
    stage_indices = tuple(
        int(native_request.num_computed_tokens - native_request.num_prompt_tokens)
        for native_request in native_requests
    )
    if len(set(stage_indices)) != 1:
        raise RuntimeError(
            "GR batch members crossed the Prefill/Decode stage boundary: "
            f"session_id={session.session_id!r}, dispatch_id={dispatch_id}, "
            f"scheduled_output_ids={tuple(scheduler_output.num_scheduled_tokens)!r}, "
            f"stage_indices={stage_indices!r}, progress={progress!r}"
        )
    stage_index = stage_indices[0]
    if not 0 <= stage_index < session.total_stages:
        raise RuntimeError(
            "native GR stage exceeds the effective generation budget: "
            f"session_id={session.session_id!r}, dispatch_id={dispatch_id}, "
            f"stage_index={stage_index}, total_stages={session.total_stages}, "
            f"progress={progress!r}"
        )
    previous = session.latest_device_state
    expected_previous = (
        None if stage_index == 0 else GRDeviceStateRef(session.session_id, stage_index - 1)
    )
    if previous != expected_previous:
        raise RuntimeError(
            "GR rejects recompute or nonconsecutive native progress: "
            f"session_id={session.session_id!r}, dispatch_id={dispatch_id}, "
            f"stage_index={stage_index}, previous={previous!r}, "
            f"expected_previous={expected_previous!r}, "
            f"scheduled_output_ids={tuple(scheduler_output.num_scheduled_tokens)!r}, "
            f"session_request_ids={request_ids!r}, "
            f"in_flight_dispatches={tuple(sorted(session._in_flight_dispatches))!r}, "
            f"issued_stages={session.issued_stages}, "
            f"completed_stages={session.completed_stages}, progress={progress!r}"
        )
    kind = GRStageKind.PREFILL if stage_index == 0 else GRStageKind.DECODE
    user_kv = session.user_kv
    if user_kv is not None and kind is GRStageKind.PREFILL:
        if scheduler_output.num_scheduled_tokens[request_ids[0]] != (
            native_requests[0].num_prompt_tokens - user_kv.computed_tokens
        ):
            raise RuntimeError("native Scheduler changed the user_kv Prefill token count")
        cache = get_user_kv_cache(scheduler)
        assert cache is not None
        cache.record_hit(user_kv)
    output_state = GRDeviceStateRef(session.session_id, stage_index)
    prompt_tokens = tuple(int(request.num_prompt_tokens) for request in native_requests)
    manager = getattr(scheduler, "kv_cache_manager", None)
    kv_blocks: tuple[tuple[int, ...], ...] | None = None
    if manager is not None:
        # Scheduler owns the native block refcounts. Python references in a
        # Worker cannot prevent block reuse after abort or preemption.
        touched: list[Any] = []
        lease_groups: list[tuple[Any, ...]] = []
        block_rows: list[tuple[int, ...]] = []
        for request_id in request_ids:
            kv = manager.get_blocks(request_id)
            for group in kv.blocks:
                touched.extend(group)
                lease_groups.append(tuple(reversed(group)))
            # Only one uniform KV group can be represented as one row per
            # request. Keep the lease for every group even when publication is
            # unavailable; the Worker rejects unsupported multi-group GR.
            if len(kv.blocks) == 1:
                block_ids = getattr(kv, "get_block_ids", None)
                if callable(block_ids):
                    groups = block_ids()
                    if len(groups) == 1:
                        block_rows.append(tuple(groups[0]))
                else:
                    block_rows.append(
                        tuple(
                            block if isinstance(block, int) else getattr(block, "block_id", block)
                            for block in kv.blocks[0]
                        )
                    )
        if len(block_rows) == len(request_ids):
            kv_blocks = tuple(block_rows)
        if touched:
            manager.block_pool.touch(touched)
            session._kv_dispatch_leases[dispatch_id] = tuple(lease_groups)
    metadata = GRStageMetadata(
        session_id=session.session_id,
        dispatch_id=dispatch_id,
        stage_index=stage_index,
        kind=kind,
        decode_step=None if kind == GRStageKind.PREFILL else stage_index - 1,
        is_last_stage=stage_index == session.total_stages - 1,
        input_device_state=session.latest_device_state,
        output_device_state=output_state,
        beam_params=session.request.beam_params,
        output_options=session.request.output_options,
        num_prompt_tokens=sum(prompt_tokens),
        produces_output=True,
        session_init=session.request if stage_index == 0 else None,
        owner_generation=session.owner_generation,
        execution_capacity=scheduler._gr_execution_capacity,
        kv_blocks=kv_blocks,
        request_ids=request_ids,
        num_prompt_tokens_by_request=prompt_tokens,
        user_kv_plan=user_kv.plan if user_kv is not None else None,
        hybrid_user_kv=session.hybrid_user_kv,
        hybrid_cache_salt=session.hybrid_cache_salt,
    )
    session._dispatch_records[dispatch_id] = metadata
    session._next_dispatch_id += 1
    session._in_flight_dispatches.add(dispatch_id)
    session.worker_resources_allocated = True
    _progress(scheduler)
    session.status = GRSessionStatus.RUNNING
    return metadata


def _stage_completion(
    session: GRSessionState,
    stage_index: int,
    model_output: Any,
    *,
    finished: bool = False,
    device_state: GRDeviceStateRef | None = None,
    error: str | None = None,
) -> GRStageCompletion:
    return GRStageCompletion(
        session_id=session.session_id,
        stage_index=stage_index,
        finished=finished,
        device_state=device_state,
        model_output=model_output,
        error=error,
    )


def _result_mapping(model_output: Any, attribute: str) -> Mapping[Any, Any] | None:
    value = getattr(model_output, attribute, None)
    if value is not None and not isinstance(value, Mapping):
        raise _GRWorkerProtocolError(f"Worker returned an invalid {attribute} mapping")
    return value


def _read_worker_payload(
    session: GRSessionState,
    metadata: GRStageMetadata,
    model_output: Any,
) -> tuple[GRWorkerResult, BeamBatchResult | None, int, bool]:
    """Require a Worker receipt with matching identity for every active dispatch."""
    worker_results = _result_mapping(model_output, GR_WORKER_RESULT_ATTR)
    worker_result = worker_results.get(session.session_id) if worker_results is not None else None
    if worker_result is None:
        raise _GRWorkerProtocolError("Worker omitted GRWorkerResult for a dispatched GR stage")
    if not isinstance(worker_result, GRWorkerResult):
        raise _GRWorkerProtocolError("Worker returned an invalid GRWorkerResult")
    if (
        worker_result.session_id != session.session_id
        or type(worker_result.dispatch_id) is not int
        or worker_result.dispatch_id != metadata.dispatch_id
        or type(worker_result.stage_index) is not int
        or worker_result.stage_index != metadata.stage_index
        or type(worker_result.owner_generation) is not int
        or worker_result.owner_generation != metadata.owner_generation
    ):
        raise _GRWorkerProtocolError("Worker returned a GR result for a different dispatch")
    if type(worker_result.finished) is not bool:
        raise _GRWorkerProtocolError("Worker returned an invalid finished flag")
    if type(worker_result.resources_released) is not bool:
        raise _GRWorkerProtocolError("Worker returned an invalid resource-release proof")

    terminal_result = worker_result.terminal_result
    if terminal_result is None:
        terminal_results = _result_mapping(model_output, GR_BATCH_RESULT_ATTR)
        if terminal_results is not None:
            terminal_result = terminal_results.get(session.session_id)
    if terminal_result is not None:
        if not isinstance(terminal_result, BeamBatchResult):
            raise _GRWorkerProtocolError("Worker returned an invalid BeamBatchResult")
        if terminal_result.batch_id != session.session_id:
            raise _GRWorkerProtocolError("Worker returned a terminal result for another session")
        if (
            terminal_result.failure is not None
            and terminal_result.failure.code == PREFILL_BUDGET_EXCEEDED_CODE
        ):
            raise _GRWorkerProtocolError("Worker returned a pre-dispatch Prefill budget rejection")

    produced = worker_result.produced_token_count
    worker_finished = worker_result.finished
    if worker_result.resources_released and not worker_finished:
        raise _GRWorkerProtocolError("Worker released GR resources before a terminal receipt")
    if not isinstance(produced, int) or isinstance(produced, bool) or produced not in (0, 1):
        raise _GRWorkerProtocolError("Worker returned an invalid produced_token_count")
    if (
        metadata.produces_output
        and produced == 0
        and not worker_finished
        and terminal_result is None
    ):
        raise _GRWorkerProtocolError("Worker returned no token for a non-terminal logical stage")
    if not metadata.produces_output and produced != 0:
        raise _GRWorkerProtocolError("Worker produced a token for a non-output Prefill chunk")
    if produced == 1 and worker_result.device_state != metadata.output_device_state:
        raise _GRWorkerProtocolError("Worker returned a device state for a different logical stage")
    return worker_result, terminal_result, produced, worker_finished


def update_gr_from_output(
    scheduler: Any,
    session: GRSessionState,
    scheduler_output: Any,
    model_output: Any,
) -> GRStageCompletion:
    metadata = getattr(scheduler_output, GR_STAGE_OUTPUT_ATTR, {}).get(session.session_id)
    if metadata is None:
        return _stage_completion(session, session.completed_stages, model_output)

    if (
        metadata.owner_generation != session.owner_generation
        or metadata.dispatch_id not in session._in_flight_dispatches
    ):
        return _stage_completion(session, metadata.stage_index, model_output)
    # The Future has completed, so this submitted work no longer holds native
    # KV blocks, even when its receipt is malformed. This is not proof that
    # the Worker's persistent resources have been released.
    session._in_flight_dispatches.remove(metadata.dispatch_id)
    _progress(scheduler)
    lease_groups = session._kv_dispatch_leases.pop(metadata.dispatch_id, ())
    for blocks in lease_groups:
        # Match native per-group free calls: uncached blocks are prepended,
        # cached blocks appended. Flattening groups changes eviction order.
        scheduler.kv_cache_manager.block_pool.free_blocks(blocks)
    try:
        if session._dispatch_records.get(metadata.dispatch_id) != metadata:
            raise _GRWorkerProtocolError("Scheduler dispatch identity changed")
        worker_result, terminal_result, produced, worker_finished = _read_worker_payload(
            session, metadata, model_output
        )
    except _GRWorkerProtocolError as error:
        return _fail_gr_dispatch(scheduler, session, metadata, model_output, str(error))

    if worker_result.resources_released:
        session.worker_resources_allocated = False
    if session.status in _DRAINING_STATUSES:
        # Cancellation and the first terminal result win over queued successors.
        _drain_resources(scheduler, session)
        return _stage_completion(session, metadata.stage_index, model_output)

    user_kv = session.user_kv
    if (
        user_kv is not None
        and metadata.user_kv_plan is not None
        and metadata.user_kv_plan.needs_staging
        and metadata.kind is GRStageKind.PREFILL
        and produced == 1
        and (terminal_result is None or terminal_result.failure is None)
    ):
        try:
            cache = get_user_kv_cache(scheduler)
            assert cache is not None
            cache.stage(
                user_kv, session.request_ids[0], metadata.kv_blocks[0] if metadata.kv_blocks else ()
            )
        except ValueError as error:
            return _fail_gr_dispatch(scheduler, session, metadata, model_output, str(error))

    finished = worker_finished or terminal_result is not None
    if finished or metadata.is_last_stage:
        _begin_terminal_drain(session, terminal_result)
    return _stage_completion(
        session,
        metadata.stage_index,
        model_output,
        finished=finished,
        device_state=worker_result.device_state,
    )


def _begin_terminal_drain(session: GRSessionState, result: BeamBatchResult | None) -> None:
    session.status = GRSessionStatus.FINISHING
    session.terminal_result_pending = True
    session._pending_terminal_result = result
    session.resource_status = GRResourceStatus.DRAINING


def finish_after_native_termination(session: GRSessionState, member_id: str) -> None:
    """Drain outstanding work, preserving any terminal result already buffered."""
    result = session._pending_terminal_result
    if result is None:
        result = _make_failure_result(
            session,
            "native_termination_without_gr_result",
            f"Native batch member {member_id} terminated before GR produced a terminal result",
        )
    _begin_terminal_drain(session, result)


def _make_failure_result(session: GRSessionState, code: str, message: str) -> BeamBatchResult:
    return BeamBatchResult(
        protocol_version=session.request.protocol_version,
        batch_id=session.session_id,
        output=None,
        failure=BeamBatchFailure(code=code, message=message, item_index=None),
    )


def _fail_gr_dispatch(
    scheduler: Any,
    session: GRSessionState,
    metadata: GRStageMetadata,
    model_output: Any,
    message: str,
) -> GRStageCompletion:
    """Turn a malformed Worker response into one request-scoped failure."""
    session.resource_status = GRResourceStatus.DRAINING
    if session.status not in (GRSessionStatus.ABORTED, GRSessionStatus.FAILED):
        session.status = GRSessionStatus.FINISHING
        session.terminal_result_pending = True
        # A protocol error must not leave an earlier success pending.
        if (
            session._pending_terminal_result is None
            or session._pending_terminal_result.failure is None
        ):
            session._pending_terminal_result = _make_failure_result(
                session, "worker_protocol_error", message
            )
    _drain_resources(scheduler, session)
    return _stage_completion(
        session,
        metadata.stage_index,
        model_output,
        finished=True,
        error=message,
    )


def _gr_session_ready_to_finalize(session: GRSessionState) -> bool:
    return (
        session.status == GRSessionStatus.FINISHING
        and session.terminal_result_pending
        and not session._terminal_emitted
        and not session._in_flight_dispatches
        and not session.worker_resources_allocated
    )


def _gr_terminal_result(session: GRSessionState) -> BeamBatchResult:
    result = session._pending_terminal_result
    if result is not None:
        return result
    return _make_failure_result(
        session,
        "worker_result_unavailable",
        "Worker did not return a terminal BeamBatchResult",
    )


def publish_user_kv_history(
    scheduler: Any, session: GRSessionState, result: BeamBatchResult
) -> BeamBatchResult:
    """Publish staged history after a successful session has drained."""
    hybrid = session.hybrid_user_kv
    if hybrid is not None:
        if hybrid.operation != "populate" or result.failure is not None:
            return result
        if session._hybrid_published or _resolve_hybrid_history(scheduler, session, True):
            session._hybrid_published = True
            return result
        return _make_failure_result(
            session, "user_kv_publish", "Could not publish hybrid history in Worker HBM"
        )
    user_kv = session.user_kv
    if user_kv is None or user_kv.ref.operation != "populate" or result.failure is not None:
        return result
    cache = get_user_kv_cache(scheduler)
    assert cache is not None
    if cache.publish(user_kv):
        return result
    return _make_failure_result(
        session,
        "user_kv_publish",
        "Could not retain user history within the available KV capacity",
    )


def _close_gr_session(scheduler: Any, session: GRSessionState) -> None:
    if session._terminal_emitted:
        return
    session._terminal_emitted = True
    session.terminal_result_pending = False
    session.status = GRSessionStatus.FINISHED
    _release_owner(scheduler, session)


def finish_gr_session(
    scheduler: Any, session: GRSessionState, status: GRSessionStatus
) -> BeamBatchResult | None:
    session.status = status
    session.terminal_result_pending = False
    _drain_resources(scheduler, session)
    if status == GRSessionStatus.FAILED:
        return _make_failure_result(session, "engine_failure", "GR session failed in EngineCore")
    return None


def abort_gr_session(scheduler: Any, session_id: str) -> None:
    from vllm.v1.request import RequestStatus

    session = _sessions(scheduler).get(session_id)
    if session is not None:
        session.status = GRSessionStatus.ABORTED
        session.terminal_result_pending = False
    request_ids = session.request_ids if session is not None else (session_id,)
    scheduler.finish_requests(list(request_ids), RequestStatus.FINISHED_ABORTED)
    if session is not None and not session._in_flight_dispatches:
        _drain_resources(scheduler, session)


def release_gr_session(scheduler: Any, session_id: str) -> None:
    session = _sessions(scheduler).get(session_id)
    if session is None:
        return
    if session._in_flight_dispatches:
        raise RuntimeError("cannot release a GR session with in-flight stages")
    if session.worker_resources_allocated:
        raise RuntimeError(
            "Asynchronous scheduling release requires a matching Worker retirement proof"
        )
    _release_owner(scheduler, session)
