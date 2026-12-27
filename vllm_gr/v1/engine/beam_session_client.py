# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Online and offline frontend adapters for one-shot GR session submission."""

from __future__ import annotations

import asyncio
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import msgspec
from vllm.v1.engine.core_client import (
    AsyncMPClient,
    MPClient,
    SyncMPClient,
)

from vllm_gr.v1.beam.batch_contracts import (
    BeamBatchFailure,
    BeamBatchOutput,
    BeamBatchRequest,
    BeamBatchResult,
    BeamOutputSequence,
    BeamRequestOutput,
    GRDuplicateRequestError,
    GRLocalAdmissionError,
    validate_terminal_beam_batch_result,
)
from vllm_gr.v1.engine.beam_admission import validate_gr_submission_route
from vllm_gr.v1.engine.output_processor import track_beam_members


@dataclass(slots=True)
class SyncGRSessionHandle:
    request: BeamBatchRequest


@dataclass(slots=True)
class AsyncGRSessionHandle:
    request: BeamBatchRequest
    output_collector: Any


def _normalize_inproc_result(result: BeamBatchResult) -> BeamBatchResult:
    # Strip only Struct wrappers before typed conversion. Token/parent tuples
    # stay intact, and convert still validates their elements and constraints.
    # Unexpected container shapes retain the ordinary typed wire boundary.
    try:
        if type(result) is not BeamBatchResult:
            raise TypeError
        output = result.output
        if type(output) is not BeamBatchOutput or result.failure is not None:
            raise TypeError
        if type(output.items) is not tuple:
            raise TypeError
        items = []
        astuple = msgspec.structs.astuple
        for item in output.items:
            if type(item) is not BeamRequestOutput or type(item.sequences) is not tuple:
                raise TypeError
            sequences = []
            for sequence in item.sequences:
                if type(sequence) is not BeamOutputSequence:
                    raise TypeError
                sequences.append(astuple(sequence))
            items.append((item.item_index, item.request_id, sequences))
        return msgspec.convert(
            (result.protocol_version, result.batch_id, (items,), None), type=BeamBatchResult
        )
    except TypeError:
        return msgspec.msgpack.decode(msgspec.msgpack.encode(result), type=BeamBatchResult)


def _terminal_result(request: BeamBatchRequest, output: Any) -> BeamBatchResult:
    params = getattr(output, "kv_transfer_params", None) or {}
    result = params.get("gr_batch_result")
    # kv_transfer_params is an untyped IPC field, so array-like msgspec
    # structs arrive as plain lists after a multiprocess round trip.
    # msgspec.convert trusts constructed Structs. Strip those wrappers before
    # typed conversion so inproc values receive the same nested validation.
    if isinstance(result, BeamBatchResult):
        result = _normalize_inproc_result(result)
    elif isinstance(result, (list, tuple)):
        result = msgspec.convert(result, type=BeamBatchResult)
    if isinstance(result, BeamBatchResult):
        validate_terminal_beam_batch_result(request, result)
        return result
    return BeamBatchResult(
        protocol_version=request.protocol_version,
        batch_id=request.batch_id,
        output=None,
        failure=BeamBatchFailure(
            code="worker_result_unavailable",
            message="A4/A5 did not attach gr_batch_result to the terminal output",
            item_index=None,
        ),
    )


def _validate_frontend_route(engine: Any, request: BeamBatchRequest) -> None:
    validate_gr_submission_route(request, getattr(engine, "vllm_config", None))
    core = engine.engine_core
    if isinstance(core, MPClient) and len(core.core_engines) != 1:
        raise GRLocalAdmissionError("GR Beam requires a single EngineCore")
    # Native OutputProcessor registers only the leader, but a Core abort by
    # any member ID would cancel that member's entire batch.
    processor = engine.output_processor
    states = getattr(processor, "request_states", {})
    members = getattr(processor, "_gr_beam_members", {})
    if states or members:
        if request.batch_id in states or request.batch_id in members:
            raise GRDuplicateRequestError(f"GR request already exists: {request.batch_id}")
        for item in request.items:
            request_id = item.request.request_id
            if request_id in states or request_id in members:
                raise GRDuplicateRequestError(f"GR request already exists: {request_id}")


def submit_gr_session_sync(engine: Any, request: BeamBatchRequest) -> SyncGRSessionHandle:
    _validate_frontend_route(engine, request)
    native_request = request.items[0].request
    from vllm_gr.v1.engine.core_client import GRInprocClient, send_beam_batch

    core = engine.engine_core
    if not isinstance(core, (GRInprocClient, SyncMPClient)):
        raise GRLocalAdmissionError("GR Beam requires GRInprocClient or SyncMPClient")
    engine.output_processor.add_request(native_request, None)
    try:
        if isinstance(core, SyncMPClient):
            send_beam_batch(core, request)
        else:
            core.submit_gr_session(request)
    except BaseException:
        # EngineCore never accepted the session, so nothing will ever finish
        # this frontend registration. Drop it before the caller sees the error.
        engine.output_processor.abort_requests([native_request.request_id], internal=True)
        raise
    track_beam_members(engine.output_processor, request)
    return SyncGRSessionHandle(request)


def wait_gr_session_sync(
    engine: Any, session_id: str, handle: SyncGRSessionHandle
) -> BeamBatchResult:
    if handle.request.batch_id != session_id:
        raise ValueError("GR session handle does not match session_id")
    native_request = handle.request.items[0].request
    output_id = getattr(native_request, "external_req_id", None) or session_id
    while True:
        for output in engine.step():
            if output.request_id == output_id and output.finished:
                return _terminal_result(handle.request, output)


def abort_gr_session_sync(engine: Any, session_id: str) -> None:
    # A retry must reach Core even after frontend routing has been removed.
    engine.output_processor.abort_requests([session_id], internal=True)
    core = engine.engine_core
    if hasattr(core, "engine_core"):
        from vllm_gr.v1.engine.core_client import inproc_engine_failure

        if inproc_engine_failure(core) is not None:
            # EngineCore failed during a step. Its in-flight dispatches will
            # never drain, so the session cannot retire; the caller already
            # holds the EngineDeadError that carries the failure as its cause.
            return
    core.abort_requests([session_id])
    if hasattr(core, "engine_core"):
        while not core.engine_core.is_gr_session_retired(session_id):
            engine.step()
    else:
        while not core.call_utility("is_gr_session_retired", session_id):
            time.sleep(0.001)


def release_gr_session_sync(engine: Any, session_id: str) -> None:
    # EngineCore releases the scheduler state after all queued stages drain.
    return None


async def submit_gr_session_async(engine: Any, request: BeamBatchRequest) -> AsyncGRSessionHandle:
    from vllm.v1.engine.exceptions import EngineDeadError
    from vllm.v1.engine.output_processor import RequestOutputCollector

    from vllm_gr.v1.engine.output_processor import (
        add_beam_queue_usage,
        remove_beam_queue_usage,
    )

    _validate_frontend_route(engine, request)
    native_request = request.items[0].request
    from vllm_gr.v1.engine.core_client import send_beam_batch_async

    core = engine.engine_core
    if not isinstance(core, AsyncMPClient):
        raise GRLocalAdmissionError("Async GR Beam requires AsyncMPClient")
    scheduler = engine.scheduler_config
    count = len(request.items)
    engine.check_admission(count, native_request.request_id)
    collector = RequestOutputCollector(native_request.sampling_params.output_kind, request.batch_id)
    tracked = count > 1 and (
        scheduler.max_num_queued_reqs is not None or scheduler.max_num_queued_tokens is not None
    )
    if tracked:
        # Native admission checks current queue pressure. Account for the
        # full admitted batch before the next request checks that pressure.
        add_beam_queue_usage(
            engine.output_processor,
            native_request.request_id,
            count,
            sum(len(item.request.prompt_token_ids) for item in request.items[1:]),
        )
    try:
        engine.output_processor.add_request(native_request, None, queue=collector)
    except BaseException:
        if tracked:
            remove_beam_queue_usage(engine.output_processor, native_request.request_id)
        raise
    track_beam_members(engine.output_processor, request)
    engine._run_output_handler()
    try:
        await send_beam_batch_async(core, request)
    except (EngineDeadError, GRLocalAdmissionError):
        # Nothing reached EngineCore, so nothing will finish this registration.
        # Other failures may have been delivered; the caller's rollback aborts
        # those through EngineCore as well.
        engine.output_processor.abort_requests([native_request.request_id], internal=True)
        raise
    return AsyncGRSessionHandle(request, collector)


async def wait_gr_session_async(
    engine: Any, session_id: str, handle: AsyncGRSessionHandle
) -> BeamBatchResult:
    if handle.request.batch_id != session_id:
        raise ValueError("GR session handle does not match session_id")
    while True:
        output = await handle.output_collector.get()
        if output.finished:
            return _terminal_result(handle.request, output)


async def abort_gr_session_async(engine: Any, session_id: str) -> None:
    engine.output_processor.abort_requests([session_id], internal=True)
    core = engine.engine_core
    await core.abort_requests_async([session_id])
    while not await core.call_utility_async("is_gr_session_retired", session_id):
        await asyncio.sleep(0.001)


async def release_gr_session_async(engine: Any, session_id: str) -> None:
    # EngineCore releases the scheduler state after all queued stages drain.
    return None


def install_gr_frontend_methods(llm_engine_cls: type[Any], async_llm_cls: type[Any]) -> None:
    from vllm_gr.v1.engine.output_processor import install_beam_queue_accounting

    install_beam_queue_accounting()
    llm_engine_cls.submit_gr_session = submit_gr_session_sync
    llm_engine_cls.wait_gr_session = wait_gr_session_sync
    llm_engine_cls.abort_gr_session = abort_gr_session_sync
    llm_engine_cls.release_gr_session = release_gr_session_sync
    async_llm_cls.submit_gr_session = submit_gr_session_async
    async_llm_cls.wait_gr_session = wait_gr_session_async
    async_llm_cls.abort_gr_session = abort_gr_session_async
    async_llm_cls.release_gr_session = release_gr_session_async


# Native frontend submission methods wrapped by the dead-engine rollback.
_FRONTEND_NATIVE: dict[str, Callable[..., Any]] = {}


def llm_engine_add_request(
    self: Any, request_id: str, prompt: Any, params: Any, *args: Any, **kwargs: Any
) -> Any:
    """Roll back frontend registration on a failed hand-off to EngineCore.

    Native ``LLMEngine.add_request`` registers each request (and, with n > 1,
    each child and its parent) with the output processor before handing it to
    EngineCore. A dead engine rejects the hand-off with EngineDeadError, which
    would leave the registration behind on every retry. In-process admission
    rejections are synchronous and need the same cleanup.
    """
    from vllm.sampling_params import SamplingParams
    from vllm.v1.engine import EngineCoreRequest
    from vllm.v1.engine.exceptions import EngineDeadError

    from vllm_gr.platforms.errors import GRDeviceRequestError
    from vllm_gr.sampling_params import validate_sampling_integers
    from vllm_gr.v1.beam.batch_contracts import GRAdmissionError
    from vllm_gr.v1.engine.core import has_gr_config

    # Native add_request uses the preprocessed request's own params when
    # supplied. Validate the parent before registering or sending any child.
    sampling = prompt.params if isinstance(prompt, EngineCoreRequest) else params
    for_ipc = isinstance(self.engine_core, SyncMPClient)
    if (
        isinstance(sampling, SamplingParams)
        and (for_ipc or sampling.n > 1)
        and has_gr_config(self.vllm_config)
    ):
        try:
            validate_sampling_integers(sampling, for_ipc=for_ipc)
        except GRDeviceRequestError as exc:
            raise GRLocalAdmissionError(str(exc)) from exc

    processor = self.output_processor
    states, parents = len(processor.request_states), len(processor.parent_requests)
    try:
        return _FRONTEND_NATIVE["llm_engine_add_request"](
            self, request_id, prompt, params, *args, **kwargs
        )
    except (EngineDeadError, GRAdmissionError) as exc:
        # Dicts keep insertion order, so this call's entries are the tail.
        added = list(processor.request_states)[states:]
        added_parents = list(processor.parent_requests)[parents:]
        if added or added_parents:
            processor.abort_requests(added + added_parents, internal=True)
        # Native parallel sampling registers each child immediately before ADD.
        # Only the earlier children reached a live Core before this rejection.
        if isinstance(exc, GRAdmissionError) and len(added) > 1:
            self.engine_core.abort_requests(added[:-1])
        raise


async def async_llm_add_request(self: Any, request: Any, *args: Any, **kwargs: Any) -> Any:
    """AsyncLLM counterpart of ``llm_engine_add_request`` for one request.

    ``AsyncLLM.add_request`` checks ``errored`` before it registers anything,
    but EngineCore can die between that check and the hand-off.
    """
    from vllm.v1.engine.exceptions import EngineDeadError

    try:
        return await _FRONTEND_NATIVE["async_llm_add_request"](self, request, *args, **kwargs)
    except EngineDeadError:
        self.output_processor.abort_requests([request.request_id], internal=True)
        raise
