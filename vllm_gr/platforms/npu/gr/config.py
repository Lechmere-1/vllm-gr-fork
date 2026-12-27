# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Translate GR configuration into native Beam execution options."""

from __future__ import annotations

from vllm_gr.config import GRAttentionBackend, GRConfig, resolve_candidate_width
from vllm_gr.config.models import ConstraintBackendKind, runtime_constraint_table
from vllm_gr.platforms.npu.gr.beam.registry import resolve_beam_model
from vllm_gr.platforms.npu.gr.options import (
    read_execution_options,
    validate_unconstrained_steps,
)


def needs_stage_adapter(config) -> bool:
    if "vllm_gr" not in (config.additional_config or {}):
        return False
    gr = GRConfig.from_vllm_config(config)
    return gr.beam_max_width is not None or gr.attention_backend is GRAttentionBackend.CUSTOM


def resolve_options(config, *, model=None):
    """Resolve Ascend-only options from native additional_config."""
    gr = GRConfig.from_vllm_config(config)
    options = read_execution_options(config)
    # Schedules already validate W[0] == K[0]. Their maxima can differ.
    if (
        gr.deployment.beam_width is None
        and gr.beam_max_width is not None
        and gr.beam_candidate_width not in (None, gr.beam_max_width)
    ):
        raise ValueError("For fixed-width Prefill, beam_candidate_width must equal beam_max_width")
    table = runtime_constraint_table(gr)
    canonical = table is not None and table.enabled
    if not canonical:
        validate_unconstrained_steps(gr)
    else:
        assert table is not None
        if table.backend not in (ConstraintBackendKind.AUTO, ConstraintBackendKind.PLATFORM):
            raise ValueError("Native Ascend constraints require backend: auto or platform")
        assert table.max_top_k is not None
        candidate_width = resolve_candidate_width(gr)
        if candidate_width > table.max_top_k:
            raise ValueError(
                f"candidate_width={candidate_width} exceeds constraint_table.max_top_k={table.max_top_k}"
            )
    resolved = dict(options)
    if canonical or gr.beam_sid_stage_vocab:
        spec = resolve_beam_model(config)
        enabled = gr.deployment.npu_stage_lm_head and (
            spec is None or spec.capabilities.supports_stage_projection
        )
        if model is not None and enabled:
            from vllm_gr.platforms.npu.gr.beam.projection import StageProjection

            enabled = StageProjection.supports(model)
        resolved["stage_lm_head"] = enabled
    return resolved
