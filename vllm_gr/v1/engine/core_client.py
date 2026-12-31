# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

import logging
import os
import traceback
import weakref
from collections.abc import Callable
from contextvars import ContextVar
from typing import Any

from vllm.config import VllmConfig
from vllm.v1.engine import EngineCoreOutputs, EngineCoreRequest
from vllm.v1.engine.core_client import AsyncMPClient, InprocClient, SyncMPClient
from vllm.v1.engine.exceptions import EngineDeadError
from vllm.v1.executor import Executor

from vllm_gr.v1.beam.batch_contracts import BeamBatchRequest
from vllm_gr.v1.engine.core import GREngineCore
from vllm_gr.v1.engine.wire import GRRequestType

logger = logging.getLogger(__name__)

# Only the synchronous constructor runs the worker startup on this stack.
# Include the PID so that a fork cannot inherit a positive result.
_inproc_core_pid: ContextVar[int | None] = ContextVar("gr_inproc_core_pid", default=None)


def building_gr_inproc_core() -> bool:
    """Whether this process is building a Core for GRInprocClient."""
    return _inproc_core_pid.get() == os.getpid()


# Beam admission requires DP=1. The frontend checks the route before
# registration. Send one frame to the native client's sole Core.
async def send_beam_batch_async(client: AsyncMPClient, batch: BeamBatchRequest) -> None:
    for item in batch.items:
        item.request.client_index = client.client_index
    await client._send_input(GRRequestType.SUBMIT_GR_SESSION, batch)
    client._ensure_output_queue_task()


def send_beam_batch(client: SyncMPClient, batch: BeamBatchRequest) -> None:
    for item in batch.items:
        item.request.client_index = 0
    client._send_input(GRRequestType.SUBMIT_GR_SESSION, batch)


def inproc_engine_failure(client: Any) -> BaseException | None:
    """Return the exception that ended an in-process EngineCore, if any."""
    return getattr(client, "_gr_engine_failure", None)


def _release_failure_frames(failure: BaseException) -> None:
    # The recorded failure keeps its traceback, and every frame on it keeps its
    # locals, such as the logits of the step that ran out of memory. Clearing
    # the frames drops those locals; messages, causes and the formatted
    # traceback (file and line) stay intact.
    seen: set[int] = set()
    pending: list[BaseException | None] = [failure]
    while pending:
        exc = pending.pop()
        if exc is None or id(exc) in seen:
            continue
        seen.add(id(exc))
        traceback.clear_frames(exc.__traceback__)
        pending.extend((exc.__cause__, exc.__context__))


class GRInprocClient(InprocClient):
    """Use the native in-process protocol with one explicitly constructed GR Core."""

    def __init__(
        self,
        vllm_config: VllmConfig,
        executor_class: type[Executor],
        collect_stats: bool,
        *,
        executor_fail_callback: Callable[[], None] | None = None,
    ) -> None:
        # InprocClient.__init__ hardcodes EngineCore and would load a second model.
        token = _inproc_core_pid.set(os.getpid())
        try:
            self.engine_core = GREngineCore(
                vllm_config,
                executor_class,
                collect_stats,
                executor_fail_callback=executor_fail_callback,
            )
        finally:
            _inproc_core_pid.reset(token)
        try:
            # The callback must not retain the client. Native shutdown detaches it.
            self._finalizer = weakref.finalize(self, self.engine_core.shutdown)
        except BaseException:
            try:
                self.engine_core.shutdown()
            except Exception:
                logger.exception("Failed to close GR Core after finalizer registration failed")
            raise

    def _ensure_alive(self) -> None:
        failure = inproc_engine_failure(self)
        if failure is not None:
            raise EngineDeadError() from failure

    def get_output(self) -> EngineCoreOutputs:
        self._ensure_alive()
        try:
            return super().get_output()
        except EngineDeadError as exc:
            self._gr_engine_failure = exc
            raise
        except Exception as exc:
            # As in MP, a failed step is fatal. Its pending dispatches cannot drain.
            self._gr_engine_failure = exc
            raise EngineDeadError() from exc

    def add_request(self, request: EngineCoreRequest) -> None:
        self._ensure_alive()
        super().add_request(request)

    def submit_gr_session(self, batch_request: BeamBatchRequest) -> None:
        self._ensure_alive()
        from vllm_gr.v1.core.sched.gr_scheduler import GRBatchRollbackError

        try:
            self.engine_core.submit_gr_session(batch_request)
        except GRBatchRollbackError as exc:
            self._gr_engine_failure = exc
            raise EngineDeadError() from exc

    def abort_requests(self, request_ids: list[str]) -> None:
        if inproc_engine_failure(self) is None:
            super().abort_requests(request_ids)

    def shutdown(self, timeout: float | None = None) -> None:
        try:
            super().shutdown(timeout)
        finally:
            failure = inproc_engine_failure(self)
            if failure is not None:
                _release_failure_frames(failure)
