# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""GR session lifecycle on explicit native asynchronous scheduler subclasses."""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from typing import TYPE_CHECKING, Any

from vllm.v1.core.sched.async_scheduler import AsyncScheduler
from vllm.v1.request import RequestStatus

from vllm_gr.config import GRConfig
from vllm_gr.config.execution import validate_gr_execution_config
from vllm_gr.v1.beam.batch_contracts import BeamBatchRequest, GRAdmissionError
from vllm_gr.v1.beam.dispatch import GR_STAGE_OUTPUT_ATTR
from vllm_gr.v1.core.sched import beam_async_scheduler as gr_sessions

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.v1.core.sched.output import SchedulerOutput
    from vllm.v1.core.sched.scheduler import Scheduler as _SchedulerBase
    from vllm.v1.engine import EngineCoreOutputs
    from vllm.v1.outputs import ModelRunnerOutput
    from vllm.v1.request import Request
else:
    _SchedulerBase = object

_GR_FINALIZING_IDS_ATTR = "_gr_v1_finalizing_request_ids"
_GR_NATIVE_UPDATE_IDS_ATTR = "_gr_v1_native_update_request_ids"


def _expand_gr_abort_request_ids(scheduler, request_ids, finished_status):
    """Expand cancellation of any GR member to its complete fixed batch."""
    if request_ids is None or getattr(finished_status, "name", "") != "FINISHED_ABORTED":
        return request_ids
    requested = (request_ids,) if isinstance(request_ids, str) else tuple(request_ids)
    sessions = getattr(scheduler, "_gr_v1_sessions", {})
    request_sessions = getattr(scheduler, "_gr_v1_request_sessions", {})
    expanded: list[str] = []
    seen: set[str] = set()
    for request_id in requested:
        session_id = request_sessions.get(request_id, request_id)
        session = sessions.get(session_id)
        members = session.request_ids if session is not None else (request_id,)
        for member_id in members:
            if member_id in seen:
                continue
            seen.add(member_id)
            expanded.append(member_id)
    return expanded


def _sync_gr_sessions_after_native_finish(scheduler, finished_requests, finished_status) -> None:
    """Mirror the native finished Request objects into GR session state."""
    from vllm_gr.v1.core.sched.beam_session import GRSessionStatus

    status_name = getattr(finished_status, "name", "")
    sessions = getattr(scheduler, "_gr_v1_sessions", {})
    request_sessions = getattr(scheduler, "_gr_v1_request_sessions", {})
    gr_finalizing_ids = getattr(scheduler, _GR_FINALIZING_IDS_ATTR, ())
    gr_native_update_ids = getattr(scheduler, _GR_NATIVE_UPDATE_IDS_ATTR, ())
    for request in finished_requests:
        req_id = request.request_id
        session = sessions.get(request_sessions.get(req_id, req_id))
        if session is None:
            continue
        # Native EOS/stop detection may finish a Request while processing a GR
        # dispatch. The update wrapper reconciles that transition after GR has
        # consumed the same output; it is not an external abort/error.
        if req_id in gr_native_update_ids:
            continue
        gr_terminal_delivery = (
            req_id in gr_finalizing_ids
            and session.status == GRSessionStatus.FINISHING
            and session.terminal_result_pending
        )
        if gr_terminal_delivery:
            continue
        if status_name == "FINISHED_ABORTED":
            session.status = GRSessionStatus.ABORTED
        elif status_name == "FINISHED_ERROR":
            session.status = GRSessionStatus.FAILED
        else:
            session.status = GRSessionStatus.FINISHING
        session.terminal_result_pending = False

        from vllm_gr.v1.core.sched.beam_async_scheduler import _drain_resources

        _drain_resources(scheduler, session)


def _find_gr_output(result, request_id):
    for engine_outputs in result.values():
        for engine_output in engine_outputs.outputs:
            if engine_output.request_id == request_id:
                return engine_outputs, engine_output
    return None, None


def _native_request_terminated(scheduler, result, request_id) -> bool:
    _, target_output = _find_gr_output(result, request_id)
    if target_output is not None and target_output.finish_reason is not None:
        return True
    for engine_outputs in result.values():
        if request_id in (engine_outputs.finished_requests or ()):
            return True
    return request_id not in scheduler.requests


def _reconcile_native_gr_termination(scheduler, result, session) -> None:
    from vllm_gr.v1.core.sched.beam_async_scheduler import (
        finish_after_native_termination,
    )
    from vllm_gr.v1.core.sched.beam_session import GRSessionStatus

    if session.status not in (GRSessionStatus.WAITING, GRSessionStatus.RUNNING):
        return
    terminated_member = next(
        (
            request_id
            for request_id in session.request_ids
            if _native_request_terminated(scheduler, result, request_id)
        ),
        None,
    )
    if terminated_member is not None:
        finish_after_native_termination(session, terminated_member)


def _suppress_native_terminal(result, request_id, target_output) -> None:
    if target_output is not None:
        target_output.finish_reason = None
    for engine_outputs in result.values():
        if engine_outputs.finished_requests is not None:
            engine_outputs.finished_requests.discard(request_id)


def _suppress_batch_member_outputs(result, session) -> None:
    """Keep internal batch members off the single batch-result channel."""
    internal_ids = frozenset(session.request_ids[1:])
    if not internal_ids:
        return
    for engine_outputs in result.values():
        engine_outputs.outputs[:] = [
            output for output in engine_outputs.outputs if output.request_id not in internal_ids
        ]
        if engine_outputs.finished_requests is not None:
            engine_outputs.finished_requests.difference_update(internal_ids)


def _finish_native_gr_request(scheduler, request, request_id, request_status) -> None:
    if request is None or request.is_finished():
        return

    # Every physical dispatch has drained. Any remaining placeholders are
    # speculative reservations and no longer represent real outputs.
    request.num_output_placeholders = 0
    finalizing_ids = getattr(scheduler, _GR_FINALIZING_IDS_ATTR, None)
    if finalizing_ids is None:
        finalizing_ids = set()
        setattr(scheduler, _GR_FINALIZING_IDS_ATTR, finalizing_ids)
    finalizing_ids.add(request_id)
    try:
        scheduler.finish_requests(request_id, request_status)
    finally:
        finalizing_ids.discard(request_id)
        if not finalizing_ids:
            delattr(scheduler, _GR_FINALIZING_IDS_ATTR)


def _discard_pending_native_finish(
    scheduler, client_index, request_id, *, worker_released: bool = False
) -> None:
    finished_by_client = getattr(scheduler, "finished_req_ids_dict", None)
    if finished_by_client is not None:
        pending_finished = finished_by_client.get(client_index)
        if pending_finished is not None:
            pending_finished.discard(request_id)
            if not pending_finished:
                finished_by_client.pop(client_index, None)
    if not worker_released:
        return
    # A fused release retires the Worker's cached request in the consuming
    # frame, so no retirement control frame will carry this ID to the Worker.
    # Leaving it pending would keep has_requests() true forever: while
    # PAUSED_ALL, schedule() early-returns before it can consume the set, so
    # the engine would never look idle and the pause Future would never
    # complete.
    pending_finished_ids = getattr(scheduler, "finished_req_ids", None)
    if pending_finished_ids is not None:
        pending_finished_ids.discard(request_id)


def _finalize_ready_gr_session(scheduler, result, session) -> None:
    """Publish one terminal native output after speculative work drains."""
    from vllm.v1.engine import EngineCoreOutput, EngineCoreOutputs, FinishReason
    from vllm.v1.request import RequestStatus

    from vllm_gr.v1.core.sched.beam_async_scheduler import (
        _close_gr_session,
        _gr_session_ready_to_finalize,
        _gr_terminal_result,
        publish_user_kv_history,
    )
    from vllm_gr.v1.core.sched.beam_session import GRSessionStatus

    request_id = session.session_id
    target_outputs, target_output = _find_gr_output(result, request_id)

    if not _gr_session_ready_to_finalize(session):
        # Native stop detection can race ahead of a queued GR successor. Keep
        # the request open at the frontend until the GR session has drained;
        # the finalizer will synthesize the one authoritative terminal frame.
        if session.status == GRSessionStatus.FINISHING and session.terminal_result_pending:
            for member_id in session.request_ids:
                _, member_output = _find_gr_output(result, member_id)
                _suppress_native_terminal(result, member_id, member_output)
        return

    terminal_result = publish_user_kv_history(scheduler, session, _gr_terminal_result(session))
    native_requests = {
        member_id: scheduler.requests.get(member_id) for member_id in session.request_ids
    }
    native_request = native_requests[request_id]
    client_index = (
        native_request.client_index
        if native_request is not None
        else session.request.items[0].request.client_index
    )

    request_status = (
        RequestStatus.FINISHED_ERROR
        if terminal_result.failure is not None
        else RequestStatus.FINISHED_LENGTH_CAPPED
    )
    finish_reason = (
        FinishReason.ERROR if terminal_result.failure is not None else FinishReason.LENGTH
    )

    for member_id, member_request in native_requests.items():
        _finish_native_gr_request(scheduler, member_request, member_id, request_status)

    if target_outputs is None:
        target_outputs = result.get(client_index)
        if target_outputs is None:
            target_outputs = EngineCoreOutputs(outputs=[])
            result[client_index] = target_outputs
    if target_output is None:
        target_output = EngineCoreOutput(
            request_id=request_id,
            new_token_ids=[],
            finish_reason=finish_reason,
        )
        target_outputs.outputs.append(target_output)
    else:
        # The GR result, rather than the native placeholder token, owns the
        # externally visible terminal status.
        target_output.finish_reason = finish_reason

    kv_params = dict(target_output.kv_transfer_params or {})
    kv_params["gr_batch_result"] = terminal_result
    target_output.kv_transfer_params = kv_params
    finished_requests = set(target_outputs.finished_requests or ())
    finished_requests.add(request_id)
    target_outputs.finished_requests = finished_requests

    # finish_requests() ran after upstream assembled this step's outputs. Avoid
    # publishing the same finished ID again on the next update. A Worker that
    # already proved the release has no cached request left, so the pending
    # native finish must not survive either.
    for member_id in session.request_ids:
        _discard_pending_native_finish(
            scheduler,
            client_index,
            member_id,
            worker_released=not session.worker_resources_allocated,
        )

    _close_gr_session(scheduler, session, accept_correction=terminal_result.failure is None)


class GRBatchRollbackError(RuntimeError):
    """Native admission could not be undone. This engine must stop."""


class GRSchedulerMixin(_SchedulerBase):
    """Own GR admission and completion without mutating native scheduler classes."""

    vllm_config: VllmConfig
    requests: dict[str, Request]
    _gr_pending_enqueues: list[Request] | None = None
    _gr_adding: Iterator[Request] | None = None

    add_gr_session = gr_sessions.add_gr_session
    can_issue_gr_stage = gr_sessions.can_issue_gr_stage
    attach_gr_stage_metadata = gr_sessions.attach_gr_stage_metadata
    update_gr_from_output = gr_sessions.update_gr_from_output
    finish_gr_session = gr_sessions.finish_gr_session
    abort_gr_session = gr_sessions.abort_gr_session
    release_gr_session = gr_sessions.release_gr_session

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        config = args[0] if args else kwargs.get("vllm_config")
        if config is not None:
            validate_gr_execution_config(config)
        super().__init__(*args, **kwargs)

        self._gr_v1_sessions: dict[str, gr_sessions.GRSessionState] = {}
        self._gr_progress = 0
        self._gr_trie_count: int | None = None

    def is_gr_session_retired(self, session_id: str) -> bool:
        return session_id not in self._gr_v1_sessions

    @property
    def gr_progress(self) -> int:
        return self._gr_progress

    def bind_gr_trie_count(self, count: int) -> None:
        if type(count) is not int or count < 1:
            raise RuntimeError("Invalid GR Trie count")
        if self._gr_trie_count is not None and self._gr_trie_count != count:
            raise RuntimeError("GR Trie count cannot change after startup")
        self._gr_trie_count = count

    @property
    def gr_trie_count(self) -> int:
        if self._gr_trie_count is None:
            raise RuntimeError("GR Trie count is not initialized")
        return self._gr_trie_count

    def has_requests(self) -> bool:
        return super().has_requests() or gr_sessions.has_gr_cleanup_work(self)

    def _enqueue_waiting_request(self, request: Request) -> None:
        # EngineCore normally admits requests between passes. On reentry, let
        # vLLM register the new request now but defer its queue selection.
        if self._gr_pending_enqueues is not None and request.request_id not in self.requests:
            self._gr_pending_enqueues.append(request)
            return
        super()._enqueue_waiting_request(request)

    @contextmanager
    def gr_batch_admission(
        self, batch: BeamBatchRequest, members: tuple[Request, ...]
    ) -> Iterator[None]:
        """Register one Core-validated batch synchronously, without publishing a prefix."""
        if self._gr_adding is not None:
            raise RuntimeError("Nested GR batch admission")
        if any(getattr(r, "gr_batch_request", None) is None for r in self.requests.values()):
            raise GRAdmissionError(
                "Asynchronous scheduling requests cannot mix with ordinary or legacy Beam requests"
            )
        for index, (member, item) in enumerate(zip(members, batch.items, strict=True)):
            if (
                member.gr_batch_request is not batch
                or member.gr_batch_member_index != index
                or member.request_id != item.request.request_id
            ):
                raise RuntimeError("Preprocessed GR member does not match the validated batch")
            if member.request_id in self.requests:
                raise GRAdmissionError(f"GR request already exists: {member.request_id}")

        session = gr_sessions._prepare_validated_session(self, batch)
        capacity = getattr(self, "_gr_execution_capacity", None)
        # Native finish reports IDs to the Worker and optionally to each client.
        # A previous generation of an ID may already have a pending notification.
        by_client = self.finished_req_ids_dict
        old_finishes = (
            self.finished_req_ids.intersection(session.request_ids) if self.finished_req_ids else ()
        )
        old_client_finishes = (
            {r.request_id for r in members if r.request_id in by_client.get(r.client_index, ())}
            if by_client
            else ()
        )
        self._gr_adding = iter(members)
        try:
            yield
            if next(self._gr_adding, None) is not None or any(
                self.requests.get(r.request_id) is not r
                or r.is_finished()
                or r.gr_batch_request is not batch
                or r.gr_batch_member_index != index
                for index, r in enumerate(members)
            ):
                raise RuntimeError("Incomplete GR batch registration")
            gr_sessions._register_gr_session(self, session)
        except BaseException as error:
            try:
                self._rollback_gr_batch(session, members, capacity)
                for r in members:
                    if r.request_id not in old_finishes:
                        self.finished_req_ids.discard(r.request_id)
                    if r.request_id not in old_client_finishes:
                        _discard_pending_native_finish(self, r.client_index, r.request_id)
            except BaseException as cleanup:
                raise GRBatchRollbackError(f"GR batch rollback failed: {cleanup!r}") from error
            raise
        finally:
            self._gr_adding = None

    def _rollback_gr_batch(
        self, session: gr_sessions.GRSessionState, members: tuple[Request, ...], capacity: Any
    ) -> None:
        # The session was absent at entry. Undo even a partial mapping update
        # before calling the native finish path, which must not expand IDs.
        if self._gr_v1_sessions.get(session.session_id) is session:
            del self._gr_v1_sessions[session.session_id]
            mapping = gr_sessions._request_sessions(self)
            for request_id in session.request_ids:
                if mapping.get(request_id) == session.session_id:
                    del mapping[request_id]
        self._gr_execution_capacity = capacity
        registered = [r.request_id for r in members if self.requests.get(r.request_id) is r]
        if registered:
            super().finish_requests(registered, RequestStatus.FINISHED_ABORTED)

        # vLLM enqueues before writing requests. A failing ADD can therefore
        # leave an object that finish_requests cannot look up by ID.
        queues = (self.waiting, self.kv_holding_waiting, self.async_kv_waiting)
        for queue in queues:
            queue.remove_requests(members)
        self.deferred_waiting.difference_update(members)
        pending = self._gr_pending_enqueues
        if pending:
            pending[:] = [r for r in pending if r not in members]
        if (
            any(self.requests.get(r.request_id) is r for r in members)
            or any(r in members for queue in queues for r in queue)
            or any(r in self.deferred_waiting or r in self.running for r in members)
        ):
            raise RuntimeError("Native GR requests remain after rollback")

    def add_request(self, request: Request) -> None:
        if self._gr_adding is not None:
            if next(self._gr_adding, None) is not request:
                raise RuntimeError("Unexpected request during GR batch admission")
            return super().add_request(request)
        batch_request = getattr(request, "gr_batch_request", None)
        if (
            batch_request is None
            and GRConfig.from_vllm_config(self.vllm_config).deployment.beam_only
        ):
            raise GRAdmissionError("gr.beam_only accepts only GR Beam requests")
        sessions = getattr(self, "_gr_v1_sessions", {})
        if (batch_request is None and sessions) or (
            batch_request is not None
            and any(getattr(r, "gr_batch_request", None) is None for r in self.requests.values())
        ):
            raise GRAdmissionError(
                "Asynchronous scheduling requests cannot mix with ordinary or legacy Beam requests"
            )
        if batch_request is not None:
            member_index = getattr(request, "gr_batch_member_index", None)
            matching_indices = tuple(
                index
                for index, item in enumerate(batch_request.items)
                if item.request.request_id == request.request_id
            )
            if len(matching_indices) != 1 or (
                member_index is not None
                and (type(member_index) is not int or member_index != matching_indices[0])
            ):
                raise GRAdmissionError("native request does not match its GR batch member")
            if request.request_id in self.requests:
                raise GRAdmissionError(f"GR request already exists: {request.request_id}")
            session = sessions.get(batch_request.batch_id)
            if session is not None:
                if session.request is not batch_request:
                    raise GRAdmissionError(f"GR session already exists: {batch_request.batch_id}")
                return super().add_request(request)
            # Direct Scheduler callers have no Core validation scope.
            duplicate_id = next(
                (
                    item.request.request_id
                    for item in batch_request.items
                    if item.request.request_id in self.requests
                ),
                None,
            )
            if duplicate_id is not None:
                raise GRAdmissionError(f"GR request already exists: {duplicate_id}")
            session = gr_sessions._prepare_gr_session(self, batch_request)
            super().add_request(request)
            gr_sessions._register_gr_session(self, session)
            return
        return super().add_request(request)

    def finish_requests(
        self, request_ids: str | Iterable[str] | None, finished_status: RequestStatus
    ) -> list[Request]:
        request_ids = _expand_gr_abort_request_ids(self, request_ids, finished_status)
        result = super().finish_requests(request_ids, finished_status)
        _sync_gr_sessions_after_native_finish(self, result, finished_status)
        return result

    def reset_prefix_cache(
        self, reset_running_requests: bool = False, reset_connector: bool = False
    ) -> bool:
        native_reset = super().reset_prefix_cache
        return gr_sessions.reset_gr_prefix_cache(
            self,
            lambda: native_reset(
                reset_running_requests=reset_running_requests, reset_connector=reset_connector
            ),
            reset_running_requests=reset_running_requests,
        )

    def schedule(self, throttle_prefills: bool = False) -> SchedulerOutput:
        if self._gr_adding is not None:
            raise RuntimeError("Cannot schedule during GR batch admission")
        # Cache only real prompt KV for V1: generated tokens are device-owned
        # placeholders. Ordinary requests retain native cache semantics.
        original_cache_blocks = self.kv_cache_manager.coordinator.cache_blocks
        cached_patch = getattr(self, "_gr_cache_blocks_patch", None)
        if cached_patch is None or cached_patch[0] is not original_cache_blocks:

            def cache_prompt_blocks(request, num_computed_tokens):
                if getattr(request, "gr_batch_request", None) is not None:
                    num_computed_tokens = min(num_computed_tokens, request.num_prompt_tokens)
                return original_cache_blocks(request, num_computed_tokens)

            cached_patch = (original_cache_blocks, cache_prompt_blocks)
            self._gr_cache_blocks_patch = cached_patch
        self.kv_cache_manager.coordinator.cache_blocks = cached_patch[1]
        try:
            with gr_sessions.gr_admission(self):
                if getattr(self, "_gr_owner", None) is not None:
                    self._gr_pending_enqueues = []
                output = super().schedule(throttle_prefills=throttle_prefills)
            gr_stages = {}
            sessions = getattr(self, "_gr_v1_sessions", {})
            request_sessions = getattr(self, "_gr_v1_request_sessions", {})
            scheduled_session_ids = dict.fromkeys(
                request_sessions[req_id]
                for req_id in output.num_scheduled_tokens
                if req_id in request_sessions
            )
            for session_id in scheduled_session_ids:
                session = sessions.get(session_id)
                if session is None:
                    continue
                metadata = self.attach_gr_stage_metadata(output, session)
                if metadata is not None:
                    gr_stages[session_id] = metadata
            setattr(output, GR_STAGE_OUTPUT_ATTR, gr_stages)
            gr_sessions.attach_gr_retirement(self, output)
            return output
        finally:
            self.kv_cache_manager.coordinator.cache_blocks = original_cache_blocks
            pending = self._gr_pending_enqueues
            self._gr_pending_enqueues = None
            if pending:
                for request in pending:
                    if (
                        self.requests.get(request.request_id) is request
                        and not request.is_finished()
                    ):
                        super()._enqueue_waiting_request(request)

    def update_from_output(
        self, scheduler_output: SchedulerOutput, model_runner_output: ModelRunnerOutput
    ) -> dict[int, EngineCoreOutputs]:
        from vllm_gr.v1.beam.dispatch import GR_STAGE_OUTPUT_ATTR
        from vllm_gr.v1.core.sched.beam_async_scheduler import consume_gr_retirement

        retired_session = consume_gr_retirement(self, scheduler_output, model_runner_output)
        gr_stages = getattr(scheduler_output, GR_STAGE_OUTPUT_ATTR, {})
        sessions = getattr(self, "_gr_v1_sessions", {})
        dispatched_sessions = {
            sid: sessions[sid]
            for sid, metadata in gr_stages.items()
            if sid in sessions
            and metadata.owner_generation == sessions[sid].owner_generation
            and metadata.dispatch_id in sessions[sid]._in_flight_dispatches
        }
        # GR dispatches never mix with ordinary requests. Stale results must
        # not reach native token accounting, even if a new owner reuses the ID.
        if gr_stages and not dispatched_sessions:
            return {}
        completions = [
            self.update_gr_from_output(session, scheduler_output, model_runner_output)
            for session in dispatched_sessions.values()
        ]
        native_update_ids = getattr(self, _GR_NATIVE_UPDATE_IDS_ATTR, None)
        if native_update_ids is None:
            native_update_ids = set()
            setattr(self, _GR_NATIVE_UPDATE_IDS_ATTR, native_update_ids)
        dispatched_request_ids = {
            request_id
            for session in dispatched_sessions.values()
            for request_id in session.request_ids
        }
        added_update_ids = dispatched_request_ids.difference(native_update_ids)
        native_update_ids.update(added_update_ids)
        try:
            # A malformed active receipt is a request failure, not a native
            # sampled token. The normal finalizer clears remaining placeholders
            # only after drain and matching Worker release confirmation.
            if any(completion.error for completion in completions):
                for request_id, num_tokens in scheduler_output.num_scheduled_tokens.items():
                    request = self.requests.get(request_id)
                    if request is not None:
                        request.num_in_flight_tokens -= num_tokens
                result = {}
            else:
                result = super().update_from_output(scheduler_output, model_runner_output)
        finally:
            native_update_ids.difference_update(added_update_ids)
            if not native_update_ids:
                delattr(self, _GR_NATIVE_UPDATE_IDS_ATTR)

        for session in dispatched_sessions.values():
            _suppress_batch_member_outputs(result, session)

        updated_sessions = []
        for session in dispatched_sessions.values():
            _reconcile_native_gr_termination(self, result, session)
            updated_sessions.append(session)

        if retired_session is not None and retired_session.terminal_result_pending:
            updated_sessions.append(retired_session)
        owner = sessions.get(getattr(self, "_gr_owner", None))
        if owner is not None and owner.terminal_result_pending and not owner.issued_stages:
            updated_sessions.append(owner)
        for outputs in result.values():
            for output in outputs.outputs:
                if output.request_id in dispatched_sessions:
                    output.new_token_ids = []

        # A terminal result may arrive before a look-ahead successor. Buffer it
        # in GRSessionState and publish only after every physical dispatch has
        # drained, together with a genuinely finished native output.
        for session in updated_sessions:
            _finalize_ready_gr_session(self, result, session)

        return result


class GRAsyncScheduler(GRSchedulerMixin, AsyncScheduler):
    """Importable GR scheduler for native asynchronous execution."""
