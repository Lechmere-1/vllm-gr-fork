# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Check ordinary generation and Beam requests against native worker capabilities."""

from __future__ import annotations

import math
from ctypes import c_float

from vllm_gr.config import GRConfig
from vllm_gr.config.beam_widths import stage_candidate_width
from vllm_gr.config.models import runtime_constraint_table
from vllm_gr.platforms.errors import GRDeviceRequestError
from vllm_gr.platforms.npu.gr.options import (
    candidate_capacity,
    validate_unconstrained_steps,
)


def validate_ordinary_request(req) -> None:
    """Check the same request contract at Core admission and worker dispatch."""
    from vllm_gr.sampling_params import validate_sampling_integers

    if getattr(req, "lora_request", None) is not None:
        raise GRDeviceRequestError("Offline thinking does not support LoRA")
    # Mixed prompts carry placeholder token IDs at embedding positions.
    # This runner passes only token IDs into the model.
    if req.prompt_embeds is not None:
        raise GRDeviceRequestError("Offline thinking requires token-only prompts")
    params = req.sampling_params
    if (
        params is None
        or params.n != 1
        or params.num_logprobs is not None
        or params.prompt_logprobs is not None
        or params.prompt_logprob_token_ids is not None
        or params.thinking_token_budget is not None
        or params.trace_decode_token_ids is not None
        or params.min_tokens
        or params.presence_penalty
        or params.frequency_penalty
        or params.repetition_penalty != 1
        or params.min_p
        or params.logit_bias
        or params.allowed_token_ids is not None
        or params.bad_words
        or params.structured_outputs is not None
    ):
        raise GRDeviceRequestError(
            "Offline thinking supports temperature, top-k and top-p sampling"
        )
    validate_sampling_integers(params)


def validate_gr_request(config, request) -> None:
    if request is None:
        return  # Deployment capacity is validated by resolve_options.
    params = request.beam_params
    widths = params.per_parent_beam_widths
    if (
        widths is None
        and params.dynamic_beam_widths is None
        and params.candidate_width not in (None, params.beam_width)
    ):
        raise GRDeviceRequestError("For fixed-width Prefill, candidate_width must equal beam_width")
    gr = GRConfig.from_vllm_config(config)
    table = runtime_constraint_table(gr)
    constrained = table is not None and table.enabled
    if not constrained:
        validate_unconstrained_steps(gr, params.max_tokens)
    # The worker stores FP32 temperatures with or without a table.
    # Underflow would turn a positive value into the zero-temperature sentinel.
    if params.temperature > 0:
        temperature = c_float(params.temperature).value
        if not math.isfinite(temperature) or temperature == 0:
            raise GRDeviceRequestError(
                "NPU beam_search requires positive temperature "
                "to be representable as a finite nonzero float32 value"
            )
    capacity = candidate_capacity(gr)
    retained = params.dynamic_beam_widths or (params.beam_width,) * (len(widths) if widths else 1)
    for stage, width in enumerate(retained):
        k = stage_candidate_width(width, params.candidate_width, widths, stage)
        if k > capacity:
            raise GRDeviceRequestError(
                f"Stage {stage} candidate_width={k} exceeds Beam workspace capacity {capacity}"
            )
    if not constrained:
        return
    assert table is not None
    if widths is None:
        widths = (
            (params.candidate_width,)
            if params.candidate_width is not None
            else params.dynamic_beam_widths or (params.beam_width,)
        )
    assert table.max_top_k is not None
    if max(widths) > table.max_top_k:
        raise GRDeviceRequestError(
            f"candidate_width={max(widths)} exceeds constraint_table.max_top_k={table.max_top_k}"
        )
