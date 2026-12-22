# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Beam execution attached to the official Ascend ModelRunner V2."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from contextlib import ExitStack, nullcontext
from itertools import chain
from typing import Any, cast

import torch
from vllm.model_executor.model_loader.reload.inplace import get_parameter_for_reload
from vllm_ascend.worker.v2.model_runner import NPUModelRunner

from vllm_gr.v1.beam.dispatch import (
    GR_RETIRE_OUTPUT_ATTR,
    GR_STAGE_OUTPUT_ATTR,
    GRRetireMetadata,
    GRStageMetadata,
)
from vllm_gr.v1.worker import gr_gc
from vllm_gr.v1.worker.runner import (
    close_gr_attention,
    initialize_gr_attention,
    require_gr_runner,
    sample_gr_tokens,
)

from .execution import AscendBeamRuntime
from .kv_cache import extend_kv_cache, install_beam_kv_allocation_policy


class AscendGRModelRunner(NPUModelRunner):
    """Use the official runner for ordinary requests and native lifecycle."""

    _gr_ascend_beam: AscendBeamRuntime
    _gr_pending_stage_sample: bool | Exception
    _gr_failed_stage_owner: tuple[str, int | None] | None = None
    _gr_last_native_retirement: GRRetireMetadata | None = None
    _gr_ready: bool

    def load_model(self, *args: Any, **kwargs: Any) -> None:
        from vllm.config import set_current_vllm_config

        from vllm_gr.platforms import fence_attention_selection_cache

        beam = self._gr_ascend_beam
        if getattr(self, "_gr_pending_stage_sample", False) is not False:
            raise RuntimeError("GR sampling must drain before reloading the model")
        self._gr_failed_stage_owner = None
        beam.close()
        close_gr_attention(self)
        try:
            spec = beam.model_spec
            with spec.model_load_context(self.vllm_config) if spec else nullcontext():
                super().load_model(*args, **kwargs)
            with set_current_vllm_config(self.vllm_config):
                beam.initialize()
                initialize_gr_attention(self)
        except BaseException:
            beam.close()
            raise
        finally:
            fence_attention_selection_cache()

    def initialize_kv_cache(self, kv_cache_config, kv_cache_allocation_context=None) -> None:
        beam = self._gr_ascend_beam
        beam.release_cache()
        if beam.requires_beam_kv_allocation:
            install_beam_kv_allocation_policy()
        graph = beam.graph_manager
        if graph is None or not graph.extra_blocks:
            allocation = kv_cache_config
        else:
            allocation = extend_kv_cache(kv_cache_config, graph.extra_blocks)
        super().initialize_kv_cache(allocation, kv_cache_allocation_context)
        if beam.requires_beam_kv_allocation:
            beam.bind_cache(kv_cache_config, self.kv_caches_by_layer, allocation.num_blocks)

    def capture_model(self, *, profile_only: bool = False) -> int:
        graph = self._gr_ascend_beam.graph_manager
        if not profile_only and graph is not None:
            graph.require_startup_kv()
        captured = super().capture_model(profile_only=profile_only)
        if not profile_only and graph is not None:
            before = torch.npu.mem_get_info(self.device)[0]
            graph.capture_startup()
            captured += max(0, before - torch.npu.mem_get_info(self.device)[0])
        if not profile_only:
            gr_gc.freeze_gc_after_graph_capture(self)
        return captured

    def _dummy_sampler_run(self, hidden_states: torch.Tensor) -> None:
        if not self._gr_ascend_beam.gr.deployment.beam_only:
            super()._dummy_sampler_run(hidden_states)

    @torch.inference_mode()
    def execute_model(self, scheduler_output, *args: Any, **kwargs: Any):
        beam = self._gr_ascend_beam.beam_execution
        retirement = getattr(scheduler_output, GR_RETIRE_OUTPUT_ATTR, None)
        if retirement is not None:
            require_gr_runner(self)
            assert beam is not None
            result = beam.retire(scheduler_output)
            if self._gr_last_native_retirement != retirement:
                # Record success only after native cleanup, so failures can retry.
                self.finish_requests(scheduler_output)
                self._gr_last_native_retirement = retirement
            if isinstance(self._gr_pending_stage_sample, Exception) and (
                self._gr_failed_stage_owner == (retirement.session_id, retirement.owner_generation)
            ):
                self._gr_pending_stage_sample = False
                self._gr_failed_stage_owner = None
            return result
        stages = getattr(scheduler_output, GR_STAGE_OUTPUT_ATTR, None)
        if not stages:
            if beam is not None:
                beam.cancel_finished(scheduler_output.finished_req_ids)
            return super().execute_model(scheduler_output, *args, **kwargs)

        require_gr_runner(self)
        assert beam is not None
        if self._gr_pending_stage_sample is not False:
            raise RuntimeError("GR sampling must consume the preceding stage")
        self.finish_requests(scheduler_output)
        gr_gc._enter_worker_execute()
        try:
            result = beam.execute(scheduler_output)
        except Exception as error:
            owner: tuple[str, int | None] | None
            if beam.session is not None:
                owner = (beam.session.session_id, beam.owner_generation)
            else:
                # Dispatch validation can fail before Beam records the owner.
                stage = (
                    next(iter(stages.values()))
                    if isinstance(stages, Mapping) and len(stages) == 1
                    else None
                )
                owner = (
                    (stage.session_id, stage.owner_generation)
                    if isinstance(stage, GRStageMetadata)
                    else None
                )
            # BatchQueue can submit sampling before observing the execute failure.
            self._gr_failed_stage_owner = owner
            self._gr_pending_stage_sample = error
            raise
        finally:
            gr_gc._exit_worker_execute()
        if result is None:
            self._gr_pending_stage_sample = True
        return result

    _sample_tokens_with_gr = sample_gr_tokens(NPUModelRunner.sample_tokens)

    def sample_tokens(self, *args: Any, **kwargs: Any) -> Any:
        self._gr_failed_stage_owner = None
        return self._sample_tokens_with_gr(*args, **kwargs)

    def sample_gr_stage(self, grammar_output=None):
        if grammar_output is not None:
            raise ValueError("Structured output cannot be combined with GR Beam")
        beam = self._gr_ascend_beam.beam_execution
        assert beam is not None
        return beam.sample()

    @property
    def constraint_backend(self):
        return self._gr_ascend_beam.constraint_backend

    def synchronize(self) -> None:
        self._gr_ascend_beam.synchronize()

    def gr_graph_status(self) -> dict:
        graph = self._gr_ascend_beam.graph_manager
        if graph is None:
            report = {"mode": "eager", "captured": [], "fallback": {}}
        else:
            status = graph.status()
            report = {**status, "captured": status["decode_shapes"], "fallback": {}}
        if getattr(self._gr_ascend_beam, "hybrid_user_cache", None) is not None:
            report["hybrid_user_kv_enabled"] = True
        return report

    def reload_weights(
        self,
        weights_iterator: Iterable[tuple[str, torch.Tensor]] | None = None,
        weights_path: str | None = None,
        is_checkpoint_format: bool = True,
    ) -> None:
        if weights_iterator is not None and not is_checkpoint_format:
            # Resolve the first parameter before tearing down the serving graphs.
            weights_iterator = iter(weights_iterator)
            try:
                first = next(weights_iterator)
            except StopIteration:
                pass
            else:
                name, _ = first
                get_parameter_for_reload(self.get_model(), name)
                weights_iterator = chain((first,), weights_iterator)
        self.prepare_gr_weight_update()
        super().reload_weights(weights_iterator, weights_path, is_checkpoint_format)
        self.finish_gr_weight_update()

    def prepare_gr_weight_update(self) -> None:
        execution = self._gr_ascend_beam.beam_execution
        graph = self._gr_ascend_beam.graph_manager
        if execution is not None:
            execution.assert_drained()
        cache = getattr(self._gr_ascend_beam, "hybrid_user_cache", None)
        if cache is not None and not cache.reset():
            raise RuntimeError("Weight reload requires a resolved user history")
        self._gr_ready = False
        if graph is not None:
            graph.close()
        if execution is not None:
            execution.history = None

    def finish_gr_weight_update(self) -> None:
        execution = self._gr_ascend_beam.beam_execution
        graph = self._gr_ascend_beam.graph_manager
        if execution is not None:
            execution.refresh_projection_weights()
        if graph is not None:
            graph.capture_startup()
            if isinstance(self._gr_ascend_beam, AscendBeamRuntime):
                self._gr_ascend_beam.warmup_hybrid_graphs()
        self._gr_ready = True

    def shutdown(self) -> None:
        with ExitStack() as cleanup:
            cleanup.callback(super().shutdown)
            cleanup.callback(close_gr_attention, self)
            cleanup.callback(self._gr_ascend_beam.close)


def bind_beam_runner(runner: NPUModelRunner, gr) -> AscendGRModelRunner:
    # The vendor factory owns device, FLA, workspace, and static-kernel setup.
    # The subclass only adds dispatch hooks and has the same Python layout.
    if type(runner) is not NPUModelRunner:
        raise TypeError("GR Beam requires the official Ascend ModelRunner V2")
    runner.__class__ = AscendGRModelRunner
    bound_runner = cast(AscendGRModelRunner, runner)
    bound_runner._gr_ascend_beam = AscendBeamRuntime(bound_runner, gr)
    return bound_runner
