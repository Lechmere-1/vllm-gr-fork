# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
# Copyright contributors to the vLLM project
# Adapted from https://github.com/vllm-project/vllm
"""GR EngineCore lifecycle and session admission."""

from __future__ import annotations

from collections.abc import Mapping
from copy import copy
from typing import Any

import numpy as np
from vllm.exceptions import VLLMValidationError
from vllm.logger import init_logger
from vllm.outputs import RequestError
from vllm.v1.engine import core as native
from vllm.v1.engine.core import EngineCore
from vllm.version import __version_tuple__

from vllm_gr.config import GRConfig
from vllm_gr.config.parser import GR_CONFIG_KEY
from vllm_gr.config.scheduler import select_gr_scheduler
from vllm_gr.v1.beam.batch_contracts import (
    BeamBatchRequest,
    GRAdmissionError,
)
from vllm_gr.v1.core.user_kv_cache import get_user_kv_cache
from vllm_gr.v1.engine import hot_update
from vllm_gr.v1.engine.prompt_hash_memo import preprocess_gr_prompt

logger = init_logger(__name__)


def has_gr_config(runtime: Any) -> bool:
    additional = getattr(runtime, "additional_config", None)
    return isinstance(additional, Mapping) and GR_CONFIG_KEY in additional


def _release_partial_core(engine: Any) -> None:
    # Native shutdown expects all three objects. Construction can fail
    # after executor creation but before the scheduler has been assigned.
    if not hasattr(engine, "model_executor"):
        return
    for attr, method in (
        ("structured_output_manager", "clear_backend"),
        ("model_executor", "shutdown"),
        ("scheduler", "shutdown"),
    ):
        if attr == "model_executor" and not engine._gr_owns_startup_cleanup:
            continue
        resource = getattr(engine, attr, None)
        if resource is not None:
            try:
                getattr(resource, method)()
            except Exception:
                logger.exception("Could not release %s after Core startup failure", attr)
    try:
        # The native helper also unfreezes the GC heap.
        native.cleanup_dist_env_and_memory()
    except Exception:
        logger.exception("Could not release distributed state after Core startup failure")


def check_gr_pause(scheduler: Any, mode: str, clear_cache: bool) -> None:
    from vllm_gr.v1.core.sched.beam_async_scheduler import has_active_gr_sessions

    if mode == "keep" and clear_cache and has_active_gr_sessions(scheduler):
        raise ValueError(
            "Cannot clear the KV cache while keeping active GR Beam sessions. "
            "Use clear_cache=False to keep them, or mode='wait' where supported to drain them."
        )


def gr_pause_error() -> RequestError:
    return RequestError(
        code="engine_paused",
        message="Generation is paused. Please retry after it resumes.",
        retryable=True,
    )


def _validate_gr_submission(self, batch_request) -> None:
    from vllm_gr.config.execution import require_beam_config
    from vllm_gr.v1.engine.beam_admission import validate_gr_request

    try:
        # A non-Beam Core uses the native scheduler, which has no Trie capacity.
        require_beam_config(self.vllm_config)
        validate_gr_request(
            batch_request,
            config=self.vllm_config,
            trie_count=self.scheduler.gr_trie_count,
        )
    except ValueError as error:
        raise GRAdmissionError(str(error)) from error


class GREngineCore(EngineCore):
    """GR lifecycle for an explicitly constructed Core with a resolved GR config."""

    service_status = hot_update.service_status
    pause = hot_update.pause
    resume = hot_update.resume
    reload_trie = hot_update.reload_trie

    def __init__(
        self,
        vllm_config,
        executor_class,
        collect_stats,
        executor_fail_callback=None,
        include_finished_set=False,
    ):
        if not has_gr_config(vllm_config):
            raise ValueError("GREngineCore requires a resolved GR configuration")
        self._gr_shutdown_started = False
        if GRConfig.from_vllm_config(vllm_config).user_kv.enabled:
            from vllm_gr.config.execution import validate_user_kv_startup
            from vllm_gr.platforms import get_current_gr_platform

            validate_user_kv_startup(vllm_config, get_current_gr_platform(required=False))
        select_gr_scheduler(vllm_config)
        self._gr_owns_startup_cleanup = True

        def create_executor(config):
            # Native callback registration precedes vLLM's cleanup block.
            # Keep the executor reachable if registration itself fails.
            self.model_executor = executor_class(config)
            if executor_fail_callback is not None:
                self.model_executor.register_failure_callback(executor_fail_callback)
            # EngineCore.__init__ in 0.36 closes the executor from profiling
            # through _initialize_kv_caches. The 0.34 vendor baseline does not.
            # Keep this handoff in sync with the native constructor on upgrades.
            self._gr_owns_startup_cleanup = __version_tuple__[:2] == (0, 34)
            return self.model_executor

        try:
            super().__init__(
                vllm_config,
                create_executor,
                collect_stats,
                None,
                include_finished_set,
            )
            self._bind_gr_runtime()
        except BaseException:
            # Readiness runs before socket threads start. Release each acquired
            # resource independently even when a previous teardown step fails.
            self._gr_shutdown_started = True
            _release_partial_core(self)
            raise
        self._gr_core_ready = True

    def collective_rpc(self, method, timeout=None, args=(), kwargs=None):
        # Offline weight reload bypasses the managed pause/clear lifecycle.
        # Requalifying graphs cannot make history written by old weights valid.
        if (
            method == "reload_weights"
            and get_user_kv_cache(self.scheduler) is not None
            and not self.reset_prefix_cache()
        ):
            raise RuntimeError("Cannot reload weights while user KV or native prefixes are busy")
        return super().collective_rpc(method, timeout, args, kwargs)

    def _initialize_kv_caches(self, vllm_config):
        kv_cache_config = super()._initialize_kv_caches(vllm_config)
        # Native cleanup ends here, before StructuredOutputManager is constructed.
        self._gr_owns_startup_cleanup = True
        return kv_cache_config

    def _bind_gr_runtime(self) -> None:
        from vllm_gr.v1.engine.worker_readiness import verify_engine_backend_readiness

        config = GRConfig.from_vllm_config(self.vllm_config)
        trie_count = verify_engine_backend_readiness(self)
        if config.user_kv.enabled:
            from vllm_gr.v1.engine.user_kv_init import init_user_kv_cache

            init_user_kv_cache(self, config)
        if config.beam_max_width is not None:
            self.scheduler.bind_gr_trie_count(trie_count)

    def is_gr_session_retired(self, session_id: str) -> bool:
        """Query on the Core thread without blocking the next BatchQueue drain."""
        # Cancellation can race with rejection on a non-Beam Core. Its
        # native scheduler never admitted a session that needs draining.
        if GRConfig.from_vllm_config(self.vllm_config).beam_max_width is None:
            return True
        return self.scheduler.is_gr_session_retired(session_id)

    def submit_gr_session(self, batch_request: BeamBatchRequest) -> None:
        """Preprocess and admit one complete GR session on the core thread."""
        if not batch_request.items:
            logger.error("Rejecting an empty beam_search batch")
            return
        engine_requests = tuple(item.request for item in batch_request.items)
        if getattr(self, "reject_new_requests", False):
            # In-process callers receive argument errors before the pause error.
            _validate_gr_submission(self, batch_request)
            raise gr_pause_error().to_exception()
        try:
            from vllm_gr.config.execution import validate_gr_execution_runtime
            from vllm_gr.platforms.errors import GRDeviceRequestError
            from vllm_gr.v1.beam.admission import validate_gr_device_config

            _validate_gr_submission(self, batch_request)
            # Deployment configuration stays on the preprocessing error path: an
            # engine started with the wrong settings is a server fault, not
            # something the caller can fix by resending.
            validate_gr_execution_runtime(self.vllm_config)
            validate_gr_device_config(
                self.vllm_config,
                batch_request,
                platform_validator=getattr(self, "_gr_validate_platform_request", None),
            )
            preprocessed_batch = []
            for engine_request in engine_requests:
                tokens = engine_request.prompt_token_ids
                if tokens.max() > np.iinfo(np.int32).max:
                    raise GRAdmissionError("GR prompt token IDs must fit in signed int32")
                owned_request = copy(engine_request)
                owned_request.prompt_token_ids = tokens.astype(np.int32)
                if engine_request.block_hashes is not None:
                    owned_request.block_hashes = engine_request.block_hashes.copy()
                # Native Request construction only reads nested sampling fields. GR
                # replaces stop_token_ids below; it never mutates the original list.
                # The Worker separately detaches every mutable field it retains.
                owned_request.sampling_params = copy(engine_request.sampling_params)
                preprocessed_batch.append(preprocess_gr_prompt(self, owned_request))
        except GRDeviceRequestError as error:
            raise GRAdmissionError(str(error)) from error
        except (GRAdmissionError, VLLMValidationError):
            raise
        except Exception:
            handler = getattr(self, "_handle_request_preproc_error", None)
            if handler is None:
                raise  # InprocClient has no output-socket error handler.
            # The batch has one external result channel, owned by the first item.
            handler(engine_requests[0])
            return
        for member_index, preprocessed in enumerate(preprocessed_batch):
            native_request = preprocessed[0]
            # GR owns stop-token/EOS handling. Native tokens are placeholders for
            # the device-owned batch state and cannot terminate members alone.
            native_request.sampling_params.ignore_eos = True
            native_request.sampling_params.stop_token_ids = []
            native_request.gr_batch_request = batch_request
            native_request.gr_batch_member_index = member_index
        members = tuple(entry[0] for entry in preprocessed_batch)
        with self.scheduler.gr_batch_admission(batch_request, members):
            for preprocessed in preprocessed_batch:
                self.add_request(*preprocessed)
                # Native Core has already invoked the abort/connector release hook.
                if preprocessed[0].abort_immediately:
                    raise GRAdmissionError("GR batch member aborted during admission")

    def pause_scheduler(self, mode="abort", clear_cache=True, *args, **kwargs):
        check_gr_pause(self.scheduler, mode, clear_cache)
        return super().pause_scheduler(mode, clear_cache, *args, **kwargs)

    def shutdown(self) -> None:
        if not self._gr_shutdown_started:
            self._gr_shutdown_started = True
            super().shutdown()
