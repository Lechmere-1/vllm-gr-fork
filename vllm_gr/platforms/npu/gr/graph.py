# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Resolve the device graph inputs once, before profiling or capture."""

from __future__ import annotations

from vllm_ascend_native.graph.manager import AscendGraphManager, GraphSettings
from vllm_gr.config.models import (
    CONSTRAINT_TABLE_MAX_DECODE_STEPS,
    parse_cached_prefill_spec,
    runtime_constraint_table,
)
from vllm_gr.engine.startup import building_offline_llm
from vllm_gr.models import projection_capabilities
from vllm_gr.v1.worker.prefill_graph_common import get_default_buckets

from .options import beam_capacity
from .runtime import use_offline_beam_kernels


def _repeat_deltas(budget, offset, shapes):
    from ..repeat_delta import RepeatDeltas

    pages = 0
    if budget:
        # Only qualified candidate pairs with a common prefix can need a
        # correction. Single lengths reuse their original history directly.
        full_lengths: dict[int, set[int]] = {}
        for full, query in shapes:
            full_lengths.setdefault(full - query, set()).add(full)
        pages = max(
            (prefix // 128 for prefix, sizes in full_lengths.items() if len(sizes) > 1),
            default=0,
        )
    return RepeatDeltas(budget, offset, pages)


def build_graph_manager(runner, gr, options, *, constrained=False):
    config = runner.vllm_config
    deployment = gr.deployment
    table = runtime_constraint_table(gr)
    delta_budget = gr.user_kv.repeat_delta_budget_mib * 1024**2
    settings = GraphSettings(
        make_repeat_deltas=lambda offset, shapes: _repeat_deltas(delta_budget, offset, shapes),
        max_batch=beam_capacity(gr, config.scheduler_config)[0],
        batch_sizes=deployment.beam_batch_sizes,
        prefill_kv_bound=deployment.prefill_kv_bound,
        steps=max(0, gr.beam_max_decode_steps - 1),
        widths=gr.beam_graph_widths or (),
        decode_graphs=gr.beam_graph_active,
        width=gr.beam_max_width,
        batch=gr.beam_graph_batch_size,
        prefill_buckets=tuple(get_default_buckets(config))
        if deployment.prefill_graph_enabled
        else (),
        bsnd_specs=deployment.npu_bsnd_capture_specs,
        cached_specs=tuple(
            map(parse_cached_prefill_spec, deployment.npu_cached_prefill_specs or ())
        ),
        generation=CONSTRAINT_TABLE_MAX_DECODE_STEPS if table is not None and table.enabled else 1,
        offline=building_offline_llm(),
        offline_beam=use_offline_beam_kernels(config),
        user_kv=gr.user_kv.enabled,
        repeat_prefill_shapes=gr.user_kv.repeat_prefill_shapes,
        user_kv_max_blocks=gr.user_kv.max_blocks or 0,
        prefix_caching=deployment.prefix_policy != "off",
        piecewise_supported=lambda: projection_capabilities(runner.get_model()).piecewise_capture,
    )
    return AscendGraphManager(runner, settings, options, constrained=constrained)
