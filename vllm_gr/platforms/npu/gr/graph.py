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


def build_graph_manager(runner, gr, options, *, constrained=False):
    from vllm.config import CompilationMode

    config = runner.vllm_config
    deployment = gr.deployment
    table = runtime_constraint_table(gr)
    settings = GraphSettings(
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

    enabled = (
        settings.offline
        and settings.offline_beam
        and getattr(config.model_config.hf_text_config, "qk_norm", True)
        and settings.width == 128
        and all(w == 128 for w in settings.widths)
        and 1 <= settings.max_batch <= 8
        and settings.steps == 2
        and getattr(getattr(config, "compilation_config", None), "mode", None)
        == CompilationMode.VLLM_COMPILE
        and (getattr(config, "additional_config", None) or {}).get("ascend_fused_qkv", True) is True
    )
    if enabled:
        from .capture_view import uses_ascend_norms

        enabled = uses_ascend_norms(config)
    manager = _PairedGraphManager if enabled else AscendGraphManager
    return manager(runner, settings, options, constrained=constrained)


class _PairedGraphManager(AscendGraphManager):
    """Use a per-capture view, leaving the serving runner and module tree untouched."""

    def startup_plan_factors(self):
        factors = super().startup_plan_factors()
        from .capture_view import paired_model

        if self.use_zero_page and paired_model(self.runner, self.device) is not None:
            factors["paired_kv_policy"] = "paired-kv-v1"
        return factors

    def _capture(self, entry, metadata):
        if self.use_zero_page and self.steps == 2:
            from copy import copy

            from .capture_view import capture_view

            variant = capture_view(self, entry, metadata)
            if variant is not None:
                from vllm.logger import init_logger

                scope = copy(self)
                scope.runner = copy(self.runner)
                scope.runner.model = variant
                AscendGraphManager._capture(scope, entry, metadata)
                entry.paired_kv = True
                init_logger(f"vllm.{__name__}").info(
                    "Paired KV capture layout=%s rows=%d",
                    getattr(entry, "layout", "decode"),
                    len(entry.ids),
                )
                return
        super()._capture(entry, metadata)
        entry.paired_kv = False
