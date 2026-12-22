# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Ascend GR Beam integration for the official vLLM-Ascend Worker."""

from contextlib import contextmanager

from vllm import envs
from vllm_ascend.worker.worker import NPUWorker

from vllm_gr.config import GRAttentionBackend, GRConfig
from vllm_gr.config.parser import ASCEND_KV_PLAN_KEY
from vllm_gr.logger import init_logger
from vllm_gr.v1.engine.worker_readiness import worker_backend_readiness
from vllm_gr.v1.worker.gr_context import get_beam_graph_runtime_stats
from vllm_gr.v1.worker.gr_gc import freeze_gc_after_warmup
from vllm_gr.v1.worker.hot_update import reload_trie

logger = init_logger(__name__)
_STARTUP_FAILURE_MESSAGE = (
    "Ascend GR Beam startup failed. You must recreate the worker before retrying."
)


class AscendGRWorker(NPUWorker):
    get_gr_worker_readiness = worker_backend_readiness
    gr_freeze_gc_after_warmup = freeze_gc_after_warmup
    reload_trie = reload_trie

    def __init__(self, *args, **kwargs):
        from vllm_gr.platforms import install_gr_platform_on_worker
        from vllm_gr.platforms.ascend.config_compat import install_ascend_config_filter

        install_ascend_config_filter()
        super().__init__(*args, **kwargs)
        # worker_cls proved this process runs a GR engine: take the platform
        # slot so vLLM's native attention seam consults the GR platform, and
        # carry this engine's Beam intent in the native backend field before
        # any runner is built (vllm-ascend resets the field at config creation).
        install_gr_platform_on_worker(self.vllm_config)
        self._gr_budget_result: int | None = None
        self._gr_startup_failed = False
        self._gr_budget_snapshot: dict[str, object] | None = None

    def _make_model_runner(self):
        from vllm_gr.platforms.npu import require_v2_model_runner

        require_v2_model_runner(self.vllm_config)
        gr = GRConfig.from_vllm_config(self.vllm_config)
        runner = super()._make_model_runner()
        if gr.beam_max_width is None and gr.attention_backend is not GRAttentionBackend.CUSTOM:
            return runner

        from .v2.runner import bind_beam_runner

        return bind_beam_runner(runner, gr)

    def load_model(self) -> None:
        beam = getattr(self.model_runner, "_gr_ascend_beam", None)
        if beam is None or beam.gr.beam_max_width is None:
            super().load_model()
            return

        if self._gr_startup_failed:
            # Native attention registrations still belong to this worker's config.
            raise RuntimeError(_STARTUP_FAILURE_MESSAGE)

        if beam.kv_budget_source == "startup_plan":
            self.cache_config.kv_cache_memory_bytes = None
        self._gr_budget_result = None
        self._gr_startup_failed = True
        if self._gr_budget_snapshot is not None:
            self.vllm_config.additional_config.pop(ASCEND_KV_PLAN_KEY, None)
            self._gr_budget_snapshot = None
        super().load_model()
        self._gr_startup_failed = False

    def get_gr_beam_graph_runtime_stats(self):
        beam = getattr(self.model_runner, "_gr_ascend_beam", None)
        if beam is None:
            return get_beam_graph_runtime_stats(self)
        return beam.graph_statistics()

    def finish_gr_hybrid_user_kv(self, session_id: str, generation: int, publish: bool) -> bool:
        """Resolve the staged HBM generation after the scheduler checks the terminal result."""
        beam = self.model_runner._gr_ascend_beam
        cache = beam.hybrid_user_cache
        if cache is None:
            return False
        return cache.resolve((session_id, generation), publish=publish)

    def reset_gr_hybrid_user_kv(self) -> bool:
        beam = self.model_runner._gr_ascend_beam
        if beam.hybrid_user_cache is None or beam.beam_execution is None:
            return False
        beam.beam_execution.assert_drained()
        return beam.hybrid_user_cache.reset()

    @contextmanager
    def _include_gr_memory_in_native_budget(self):
        runner = self.model_runner
        beam = getattr(runner, "_gr_ascend_beam", None)
        if beam is None or self.cache_config.kv_cache_memory_bytes is not None:
            yield 0
            return
        reserved = beam.reserved_memory_bytes()
        model_bytes = runner.model_memory_usage
        runner.model_memory_usage = model_bytes + reserved
        try:
            yield reserved
        finally:
            runner.model_memory_usage = model_bytes

    def determine_available_memory(self) -> int:
        beam = getattr(self.model_runner, "_gr_ascend_beam", None)
        if beam is None or beam.gr.beam_max_width is None:
            return super().determine_available_memory()
        if self._gr_budget_result is not None:
            return self._gr_budget_result
        if self._gr_startup_failed:
            raise RuntimeError(_STARTUP_FAILURE_MESSAGE)
        if beam.beam_workspace is None or beam.beam_execution is None:
            raise RuntimeError(
                "Ascend GR Beam must be initialized before determining its KV budget"
            )
        if beam.kv_cache is not None:
            raise RuntimeError("Ascend GR KV budget must be determined before binding KV cache")

        original = self.cache_config.kv_cache_memory_bytes
        graph = beam.graph_manager
        prior_probes = graph.profile_capture_count if graph is not None else 0
        try:
            # Native profiling starts after GR setup and uses model memory to
            # account for allocations that are already live.
            with self._include_gr_memory_in_native_budget() as reserved:
                if original is None and envs.VLLM_ENABLE_STARTUP_PLAN:
                    self._gr_budget_snapshot = {
                        **beam.startup_plan_factors(reserved),
                        "requested_memory_bytes": int(self.requested_memory),
                    }
                    self.vllm_config.additional_config[ASCEND_KV_PLAN_KEY] = (
                        self._gr_budget_snapshot
                    )
                available = super().determine_available_memory()

            applied = self.cache_config.kv_cache_memory_bytes
            source = "automatic"
            if original is not None and original > 0:
                source = "explicit"
            elif original is None and applied is not None and applied > 0:
                source = "startup_plan"
            beam.kv_budget_source = source
            graph_bytes = beam.profile_graph_memory() if source == "automatic" else 0
            available -= graph_bytes
            if (reserved or graph_bytes) and available <= 0:
                raise RuntimeError("Insufficient NPU memory for KV cache and GR Beam resources")
            if graph_bytes:
                self.available_kv_cache_memory_bytes = available
        except BaseException:
            # Native startup-plan application may have updated the shared
            # CacheConfig before profiling raised.
            self.cache_config.kv_cache_memory_bytes = original
            self._gr_startup_failed = True
            raise

        self._gr_budget_result = available
        probes = graph.profile_capture_count - prior_probes if graph is not None else 0
        logger.info(
            "GR KV budget source=%s graph_probe=%d reserved_bytes=%d graph_bytes=%d available_bytes=%d",
            source,
            probes,
            reserved,
            graph_bytes,
            available,
        )
        return available

    def compile_or_warm_up_model(self):
        beam = getattr(self.model_runner, "_gr_ascend_beam", None)
        execution = getattr(beam, "beam_execution", None)
        if beam is not None and execution is not None and beam.capabilities.supports_hybrid_cache:
            from vllm_ascend.worker.worker import CompilationTimes, set_random_seed

            # The vendor dummy run has no stage inputs or Beam parent history.
            beam.warmup_beam_advance()
            beam.warmup_hybrid_graphs()
            set_random_seed(self.model_config.seed)
            return CompilationTimes(
                language_model=self.vllm_config.compilation_config.compilation_time, encoder=0.0
            )
        # Vendor's saved startup plan includes measured graph capture memory.
        # Keep the other GR reservations in that budget without charging the
        # captured Decode banks again.
        with self._include_gr_memory_in_native_budget():
            compilation = super().compile_or_warm_up_model()
        if beam is not None:
            beam.warmup_beam_advance()
        return compilation

    def _start_weight_update(self, is_draft: bool = False) -> None:
        runner = self.model_runner
        if (
            not is_draft
            and hasattr(runner, "prepare_gr_weight_update")
            and not self._weight_update_active
        ):
            # These vendor checks do not mutate weights. Complete them before
            # closing graphs, but tear down before the transfer engine can
            # move parameters used by a captured graph.
            self._check_nz_disabled()
            self._check_weight_transfer_engine()
            runner.prepare_gr_weight_update()
        super()._start_weight_update(is_draft=is_draft)

    def finish_weight_update(self) -> None:
        super().finish_weight_update()
        if hasattr(self.model_runner, "finish_gr_weight_update"):
            self.model_runner.finish_gr_weight_update()
