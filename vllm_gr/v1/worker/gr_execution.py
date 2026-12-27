# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Device routing and input ownership for native GR dispatches."""

from __future__ import annotations

from collections.abc import Callable
from copy import copy, deepcopy
from typing import Any, Literal

from vllm.v1.core.sched.output import NewRequestData, SchedulerOutput

from vllm_gr.v1.worker.runner import require_gr_runner


def _is_retirement(scheduler_output: Any) -> bool:
    from vllm_gr.v1.beam.dispatch import GR_RETIRE_OUTPUT_ATTR

    return getattr(scheduler_output, GR_RETIRE_OUTPUT_ATTR, None) is not None


def _is_beam_stage(scheduler_output: Any) -> bool:
    from vllm_gr.v1.beam.dispatch import GR_STAGE_OUTPUT_ATTR

    return bool(getattr(scheduler_output, GR_STAGE_OUTPUT_ATTR, None))


def classify_frame(scheduler_output: Any) -> Literal["retirement", "beam", "ordinary"]:
    """Follow dispatch priority. Zero-token cleanup can be an ordinary frame."""
    if _is_retirement(scheduler_output):
        return "retirement"
    return "beam" if _is_beam_stage(scheduler_output) else "ordinary"


def _copy_record(value: Any) -> Any:
    # These native dataclasses store their fields (including GR metadata) in
    # __dict__. Preserve the complete shallow state without copy's reducer.
    if type(value) in (SchedulerOutput, NewRequestData):
        local = object.__new__(type(value))
        local.__dict__ = value.__dict__.copy()
        return local
    return copy(value)


def worker_input(scheduled: Any) -> Any:
    """Detach mutable fields retained by native Worker request state.

    Tensors, immutable GR metadata and cached-step data stay shared.
    Native resume sends a new request record with replacement block lists.
    """
    local = _copy_record(scheduled)
    local.num_scheduled_tokens = dict(scheduled.num_scheduled_tokens)
    local.finished_req_ids = set(scheduled.finished_req_ids)
    local.scheduled_new_reqs = []
    for request in scheduled.scheduled_new_reqs:
        owned = _copy_record(request)
        owned.block_ids = tuple(list(group) for group in request.block_ids)
        prompt = request.prompt_token_ids
        owned.prompt_token_ids = copy(prompt)
        prefill = getattr(request, "prefill_token_ids", None)
        if prefill is not None:
            owned.prefill_token_ids = owned.prompt_token_ids if prefill is prompt else copy(prefill)
        # Native SamplingParams retains flat scalar containers and optional
        # nested parameters. Detach both; remaining fields are immutable scalars.
        # clone() is shallow when skip_clone=True. A shared memo preserves
        # aliases between fields and any values in its cached-property dict.
        params = request.sampling_params
        owned.sampling_params = copy(params)
        if params is not None:
            memo = {id(params): owned.sampling_params}
            for name in (
                "stop",
                "stop_token_ids",
                "logprob_token_ids",
                "_all_stop_token_ids",
                "logit_bias",
                "allowed_token_ids",
                "bad_words",
            ):
                value = getattr(params, name)
                if value is not None:
                    key = id(value)
                    if key not in memo:
                        memo[key] = copy(value)
                    setattr(owned.sampling_params, name, memo[key])
            for name in (
                "structured_outputs",
                "extra_args",
                "_bad_words_token_ids",
                "repetition_detection",
            ):
                value = getattr(params, name)
                if value is not None:
                    setattr(owned.sampling_params, name, deepcopy(value, memo))
            owned.sampling_params.__dict__ = deepcopy(params.__dict__, memo)
        local.scheduled_new_reqs.append(owned)
    return local


def execute_gr_stage(
    worker: Any,
    scheduled: Any,
    original: Callable[..., Any],
    *args: Any,
    **kwargs: Any,
) -> Any:
    require_gr_runner(worker)
    if worker._gr_pending_stage_sample is not False:
        raise RuntimeError("GR sampling must consume the previous dispatch")
    try:
        result = worker.execute_gr_stage(worker_input(scheduled), original, *args, **kwargs)
    except Exception as error:
        worker._gr_pending_stage_sample = error
        raise
    if result is None:
        worker._gr_pending_stage_sample = True
    return result


def execute_gr_retirement(worker: Any, scheduled: Any) -> Any:
    require_gr_runner(worker)
    return worker.retire_gr_stage(worker_input(scheduled))


def _dispatch_retirement_frame(self: Any, scheduler_output: Any) -> Any:
    """Handle a GR retirement control frame; returns the retire output.

    Returns None when ``scheduler_output`` is not a retirement frame (the
    caller continues with the normal dispatch).
    """
    if not _is_retirement(scheduler_output):
        return None
    return execute_gr_retirement(self, scheduler_output)


def _dispatch_stage_frame(
    self: Any,
    scheduler_output: Any,
    orig_execute_model: Callable[..., Any],
    *args: Any,
    **kwargs: Any,
) -> Any:
    """Handle a persistent GR stage frame (beam_search execution).

    Returns ``_NOT_A_STAGE_FRAME`` when ``scheduler_output`` is not a stage
    frame; otherwise the stage runner's execute() result.  On an execution
    failure the error is recorded on the stage runner before re-raising —
    the native BatchQueue associates the execute and sample Futures, so
    sampling must also fail or valid-looking stale logits could hide a
    failed execute Future from that native path.
    """
    if not _is_beam_stage(scheduler_output):
        return _NOT_A_STAGE_FRAME
    return execute_gr_stage(self, scheduler_output, orig_execute_model, *args, **kwargs)


# Sentinel distinguishing "not a stage frame" from a legitimate None result.
_NOT_A_STAGE_FRAME = object()
