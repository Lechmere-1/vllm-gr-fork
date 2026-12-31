# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""EngineCore Beam admission checks."""

from __future__ import annotations

from typing import Any

from vllm_gr.config import GRConfig
from vllm_gr.config.execution import require_beam_config, validate_gr_core_backend
from vllm_gr.v1.beam.admission import (
    validate_decode_token_budget,
    validate_gr_batch_size,
    validate_gr_device_config,
    validate_gr_generation_budget,
)
from vllm_gr.v1.beam.batch_contracts import (
    BeamBatchParams,
    BeamBatchRequest,
    GRLocalAdmissionError,
    validate_gr_batch_routing,
)
from vllm_gr.v1.beam.dispatch import validate_dispatch_request


def _reject_candidate_width_below_dynamic_schedule(
    gr_config: Any,
    params: BeamBatchParams,
) -> None:
    """A configured K must cover every dynamic stage width.

    An explicit request-level ``per_parent_beam_widths`` schedule takes
    precedence over the configured scalar and is validated on its own.

    K is forwarded to every stage, so each stage samples K candidates per
    parent and keeps its own ``output_width``: ``K=4`` with ``(2, 2, 2)`` runs
    TopK=4 and retains 2.  The one unsupported combination is a stage that
    retains more beams than its parents supply candidates.  This reads the
    *configured* K so the rejection is a request-level error at admission
    instead of a contract failure deep in the worker.  Leaving K unset keeps
    dynamic Beam widths working exactly as before.
    """

    if params.per_parent_beam_widths is not None:
        return
    widths = params.dynamic_beam_widths
    if widths is None:
        return
    configured = gr_config.beam_candidate_width
    if configured is None:
        return
    for index, width in enumerate(widths):
        if width > configured:
            raise ValueError(
                f"vllm-gr gr.candidate_width={configured} is below "
                f"dynamic_beam_widths[{index}]={width}: each parent must supply at "
                "least as many candidates as the stage retains"
            )


def validate_gr_submission_route(request: BeamBatchRequest, config: Any) -> None:
    """Reject locally before registering a route or sending a GR-only message."""
    try:
        parallel = getattr(config, "parallel_config", None)
        validate_gr_batch_routing(request, parallel_config=parallel)
        require_beam_config(config)
        validate_gr_core_backend(config)
        if getattr(parallel, "data_parallel_size", 1) != 1:
            raise ValueError("GR Beam requires data_parallel_size=1")
    except ValueError as exc:
        raise GRLocalAdmissionError(str(exc)) from exc


def validate_gr_request(
    request: BeamBatchRequest, *, config: Any = None, trie_count: int | None = None
) -> None:
    """Enforce the same deployment limits at the frontend and on direct Core submissions."""
    validate_dispatch_request(request, trie_count=trie_count)
    validate_gr_batch_routing(request, parallel_config=getattr(config, "parallel_config", None))
    if config is not None:
        gr_config = GRConfig.from_vllm_config(config)
        validate_gr_batch_size(gr_config, len(request.items))
        validate_gr_generation_budget(gr_config, request.beam_params.max_tokens)
        _reject_candidate_width_below_dynamic_schedule(gr_config, request.beam_params)
        validate_decode_token_budget(request, config)


__all__ = [
    "validate_gr_batch_size",
    "validate_gr_device_config",
    "validate_gr_generation_budget",
    "validate_gr_request",
    "validate_gr_submission_route",
]
