# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Translate GR configuration into native Beam execution options."""

from __future__ import annotations

from collections.abc import Mapping

from vllm_gr.config import GRAttentionBackend, GRConfig, resolve_candidate_width
from vllm_gr.config.models import ConstraintBackendKind, runtime_constraint_table
from vllm_gr.config.parser import GR_CONFIG_KEY
from vllm_gr.platforms.npu.gr.options import (
    read_execution_options,
    validate_unconstrained_steps,
)


def ordinary_generation_enabled(config) -> bool:
    """Use the engine's published admission decision, including explicit Beam-only."""
    additional = config.additional_config or {}
    if not isinstance(additional.get(GR_CONFIG_KEY), Mapping):
        if read_execution_options(additional).get("offline_thinking"):
            raise ValueError("offline_thinking requires a resolved vllm_gr configuration")
        return False
    return not GRConfig.from_vllm_config(config).deployment.beam_only


def needs_stage_adapter(config) -> bool:
    if ordinary_generation_enabled(config):
        return True
    if GR_CONFIG_KEY not in (config.additional_config or {}):
        return False
    gr = GRConfig.from_vllm_config(config)
    return gr.beam_max_width is not None or gr.attention_backend is GRAttentionBackend.CUSTOM


def resolve_options(config, *, model=None):
    """Resolve Ascend-only options from native additional_config."""
    gr = GRConfig.from_vllm_config(config)
    options = read_execution_options(config.additional_config)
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
        enabled = gr.deployment.npu_stage_lm_head
        if model is not None and enabled:
            from vllm_gr.platforms.npu.gr.beam.projection import StageProjection

            enabled = StageProjection.supports(model)
        resolved["stage_lm_head"] = enabled
    return resolved
