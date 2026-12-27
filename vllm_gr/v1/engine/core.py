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
from vllm.logger import init_logger
from vllm.v1.engine import core as native
from vllm.v1.engine.core import EngineCore
from vllm.v1.request import Request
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


PreparedBatch = tuple[tuple[Request, int], ...]


def _prepare_member(core: Any, batch: BeamBatchRequest, index: int) -> tuple[Request, int]:
    source = batch.items[index].request
    tokens = source.prompt_token_ids
    if tokens.max() > np.iinfo(np.int32).max:
        raise GRAdmissionError("GR prompt token IDs must fit in signed int32")
    owned = copy(source)
    owned.prompt_token_ids = tokens.astype(np.int32)
    if source.block_hashes is not None:
        owned.block_hashes = source.block_hashes.copy()
    owned.sampling_params = copy(source.sampling_params)
    request, wave = preprocess_gr_prompt(core, owned)
    # Native tokens are placeholders. Only the device can finish a beam.
    request.sampling_params.ignore_eos = True
    request.sampling_params.stop_token_ids = []
    request.gr_batch_request = batch
    request.gr_batch_member_index = index
    return request, wave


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

    def add_request(self, request, request_wave: int = 0) -> None:
        # Beam members already passed batch admission and use internal logprobs.
        validate = getattr(self, "_gr_validate_ordinary", None)
        if validate is not None and getattr(request, "gr_batch_request", None) is None:
            from vllm_gr.platforms.errors import GRDeviceRequestError

            try:
                validate(request)
            except GRDeviceRequestError as exc:
                raise GRAdmissionError(str(exc)) from exc
        super().add_request(request, request_wave)

    def is_gr_session_retired(self, session_id: str) -> bool:
        """Query on the Core thread without blocking the next BatchQueue drain."""
        # Cancellation can race with rejection on a non-Beam Core. Its
        # native scheduler never admitted a session that needs draining.
        if GRConfig.from_vllm_config(self.vllm_config).beam_max_width is None:
            return True
        return self.scheduler.is_gr_session_retired(session_id)

    def _prepare_gr_batch(self, batch: BeamBatchRequest) -> PreparedBatch:
        from vllm_gr.config.execution import validate_gr_execution_runtime
        from vllm_gr.platforms.errors import GRDeviceRequestError
        from vllm_gr.v1.beam.admission import validate_gr_device_config

        _validate_gr_submission(self, batch)
        validate_gr_execution_runtime(self.vllm_config)
        try:
            validate_gr_device_config(
                self.vllm_config,
                batch,
                platform_validator=getattr(self, "_gr_validate_platform_request", None),
            )
        except GRDeviceRequestError as error:
            raise GRAdmissionError(str(error)) from error
        return tuple(_prepare_member(self, batch, i) for i in range(len(batch.items)))

    def submit_gr_session(self, batch_request: BeamBatchRequest) -> None:
        """Publish the session only after every native ADD has succeeded."""
        if not batch_request.items:
            logger.error("Rejecting an empty beam_search batch")
            return
        entries = self._prepare_gr_batch(batch_request)
        self._admit_gr_batch(batch_request, entries)

    def _admit_gr_batch(self, batch_request: BeamBatchRequest, entries: PreparedBatch) -> None:
        members = tuple(request for request, _ in entries)
        with self.scheduler.gr_batch_admission(batch_request, members):
            for request, wave in entries:
                self.add_request(request, wave)
                if request.abort_immediately:
                    raise GRAdmissionError("GR batch member aborted during admission")

    def pause_scheduler(self, mode="abort", clear_cache=True, *args, **kwargs):
        check_gr_pause(self.scheduler, mode, clear_cache)
        return super().pause_scheduler(mode, clear_cache, *args, **kwargs)

    def shutdown(self) -> None:
        if not self._gr_shutdown_started:
            self._gr_shutdown_started = True
            super().shutdown()
