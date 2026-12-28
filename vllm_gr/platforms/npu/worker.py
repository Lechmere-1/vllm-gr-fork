# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Native vLLM Worker lifecycle for a single Ascend A2 device."""

from __future__ import annotations

import gc
import logging
from collections.abc import Iterable
from contextlib import ExitStack
from typing import TYPE_CHECKING

import torch
from vllm.config import set_current_vllm_config
from vllm.distributed import (
    destroy_distributed_environment,
    destroy_model_parallel,
    ensure_model_parallel_initialized,
    init_distributed_environment,
)
from vllm.platforms.interface import set_assigned_physical_gpu_ids
from vllm.utils.torch_utils import set_random_seed
from vllm.v1.worker.utils import request_memory
from vllm.v1.worker.worker_base import WorkerBase
from vllm.v1.worker.workspace import (
    init_workspace_manager,
    is_workspace_manager_initialized,
    reset_workspace_manager,
)

from vllm_gr.v1.worker.readiness import worker_backend_readiness

from . import require_v2_model_runner
from .memory import npu_memory_snapshot, profile_non_kv_memory
from .model_runner import AscendModelRunner
from .platform import require_single_rank
from .runtime import check_device, check_runtime, install_npu_allocator_compat

if TYPE_CHECKING:
    from torch.nn import Module
    from vllm.config import VllmConfig
    from vllm.tasks import SupportedTask
    from vllm.v1.kv_cache_interface import KVCacheConfig, KVCacheLayerConfig
    from vllm.v1.worker.worker_base import CompilationTimes

logger = logging.getLogger(__name__)


class AscendWorker(WorkerBase):
    device: torch.device | None
    # rc0 includes the PP transport in startup fingerprints. Native NPU is single-rank.
    _pp_transport: None = None
    get_gr_worker_readiness = worker_backend_readiness

    def __init__(
        self,
        vllm_config: VllmConfig,
        local_rank: int,
        rank: int,
        distributed_init_method: str,
        is_driver_worker: bool = False,
    ) -> None:
        super().__init__(vllm_config, local_rank, rank, distributed_init_method, is_driver_worker)
        require_v2_model_runner(vllm_config)
        if "vllm_gr" in (vllm_config.additional_config or {}):
            from vllm_gr.config import GRAttentionBackend, GRConfig

            gr = GRConfig.from_vllm_config(vllm_config)
            if gr.beam_max_width is not None or gr.attention_backend is GRAttentionBackend.CUSTOM:
                from vllm_gr.platforms import install_gr_platform_on_worker

                install_gr_platform_on_worker(vllm_config)
        self.model_runner: AscendModelRunner | None = None
        self._resources = ExitStack()
        self._kv_budget: int | None = None
        self._save_kv_plan = False

    def _make_model_runner(self) -> AscendModelRunner:
        assert self.device is not None
        return AscendModelRunner(self.vllm_config, self.device)

    def _close_runner(self) -> None:
        if self.model_runner is not None:
            runner, self.model_runner = self.model_runner, None
            runner.shutdown()

    def init_device(self) -> None:
        require_single_rank(self.parallel_config)
        if self.rank != 0:
            raise ValueError("A single-rank Ascend Worker requires rank 0")
        if self.device is not None:
            raise RuntimeError("The Ascend Worker is already initialized")
        if torch.distributed.is_initialized() or is_workspace_manager_initialized():
            raise RuntimeError("The Ascend Worker requires its own distributed and workspace state")

        check_runtime()
        install_npu_allocator_compat()
        assigned = self.parallel_config.assigned_physical_gpu_ids
        if assigned is not None:
            set_assigned_physical_gpu_ids(assigned)
        visible_rank = self.current_platform.logical_device_id_to_visible_device_id(self.local_rank)
        device = torch.device("npu", visible_rank)

        try:
            self.current_platform.set_device(device)
            self.device = device
            self._resources.callback(torch.npu.empty_cache)
            self._resources.callback(gc.collect)
            check_device()

            # Register cleanup before the native calls, which may allocate a
            # subset of the groups before raising.
            self._resources.callback(destroy_distributed_environment)
            self._resources.callback(destroy_model_parallel)
            with set_current_vllm_config(self.vllm_config):
                init_distributed_environment(
                    world_size=1,
                    rank=self.rank,
                    distributed_init_method=self.distributed_init_method,
                    local_rank=self.local_rank,
                    backend="hccl",
                )
                if torch.distributed.get_backend() != "hccl":
                    raise RuntimeError("Ascend distributed initialization did not select HCCL")
                ensure_model_parallel_initialized(1, 1, 1, 1, backend="hccl")
                set_random_seed(self.model_config.seed)

                # Account for communication allocations before budgeting KV
                # memory; profiling and the physical KV layout belong to V2.
                gc.collect()
                torch.npu.empty_cache()
                self.init_snapshot = npu_memory_snapshot(device)
                self.requested_memory = request_memory(self.init_snapshot, self.cache_config)

                self._resources.callback(reset_workspace_manager)
                init_workspace_manager(device, num_ubatches=1)
                self._resources.callback(self._close_runner)
                self.model_runner = self._make_model_runner()
        except BaseException:
            self._cleanup_failed_startup()
            raise

    def _cleanup_failed_startup(self) -> None:
        try:
            self.shutdown()
        except Exception:
            logger.exception("Failed to clean up partial Ascend Worker initialization")

    def _require_runner(self) -> AscendModelRunner:
        if self.model_runner is None:
            raise RuntimeError("The Ascend Worker is not initialized")
        return self.model_runner

    def load_model(self, *, load_dummy_weights: bool = False) -> None:
        runner = self._require_runner()
        try:
            with set_current_vllm_config(self.vllm_config):
                runner.load_model(load_dummy_weights=load_dummy_weights)
        except BaseException:
            self._cleanup_failed_startup()
            raise
        finally:
            from vllm_gr.platforms import fence_attention_selection_cache

            fence_attention_selection_cache()

    def reload_weights(
        self,
        weights_iterator: Iterable[tuple[str, torch.Tensor]] | None = None,
        weights_path: str | None = None,
        is_checkpoint_format: bool = True,
    ) -> None:
        runner = self._require_runner()
        with set_current_vllm_config(self.vllm_config):
            runner.reload_weights(weights_iterator, weights_path, is_checkpoint_format)

    def reload_trie(self, path: str, version: str) -> dict:
        from vllm_gr.v1.worker.hot_update import reload_trie

        self._require_runner()
        return reload_trie(self, path, version)

    def get_model(self) -> Module:
        return self._require_runner().get_model()

    def get_supported_tasks(self) -> tuple[SupportedTask, ...]:
        """Expose the generation task to the native vLLM EngineCore frontend."""
        return ("generate",)

    def synchronize_device(self) -> None:
        if self.device is not None:
            torch.npu.synchronize(self.device)

    def get_kv_cache_layer_configs(self) -> dict[str, KVCacheLayerConfig]:
        return self._require_runner().get_kv_cache_layer_configs()

    def _apply_kv_plan(self, runner: AscendModelRunner, suffix: int) -> None:
        from vllm import envs

        if not envs.VLLM_ENABLE_STARTUP_PLAN:
            return
        from vllm.v1.worker.startup_plan import maybe_apply_startup_plan

        from vllm_gr.config.parser import ASCEND_KV_PLAN_KEY

        graph = runner.graph_manager
        factors = {
            "backend": "native_ascend",
            "requested_memory_bytes": int(self.requested_memory),
            "suffix_bytes": suffix,
            "workspace_bytes": runner.postprocessing_memory_bytes(),
            "graph": graph.startup_plan_factors() if graph is not None else None,
        }
        if runner.constraint_backend is not None:
            # Include terminal output packing in the constrained activation peak.
            factors["constraint_scorer_memory_policy"] = "shared_window_packing_v13"
        self.vllm_config.additional_config[ASCEND_KV_PLAN_KEY] = factors
        maybe_apply_startup_plan(self)
        self._save_kv_plan = self.cache_config.kv_cache_memory_bytes is None

    def determine_available_memory(self) -> int:
        runner = self._require_runner()
        assert self.device is not None
        if self._kv_budget is not None:
            return self._kv_budget
        if not runner.capabilities.requires_beam_kv_allocation:
            # No paged KV groups or suffix banks are allocated for a hybrid model.
            return 0
        suffix = runner.beam_execution.suffix_memory_bytes() if runner.beam_execution else 0
        original = self.cache_config.kv_cache_memory_bytes
        try:
            if original is None:
                self._apply_kv_plan(runner, suffix)
            self._kv_budget = self._measure_kv_budget(runner, suffix)
        except BaseException:
            self.cache_config.kv_cache_memory_bytes = original
            self._save_kv_plan = False
            raise
        return self._kv_budget

    def _measure_kv_budget(self, runner: AscendModelRunner, suffix: int) -> int:
        # Explicit KV and a cache hit both give the final scheduler budget.
        # Warm the compiler and ops without charging the graph plan twice.
        if self.cache_config.kv_cache_memory_bytes is not None:
            runner.profile_run()
            gc.collect()
            torch.npu.empty_cache()
            return self.cache_config.kv_cache_memory_bytes
        non_kv_memory = profile_non_kv_memory(self.init_snapshot, self.device, runner.profile_run)
        available = self.requested_memory - non_kv_memory - suffix - runner.graph_reserved_bytes()
        if available <= 0:
            raise RuntimeError("Insufficient NPU memory for KV Cache after model profiling")
        return int(available)

    def initialize_from_config(self, config: KVCacheConfig) -> None:
        from vllm.v1.attention.backends.utils import record_kv_cache_layout

        self.cache_config.num_gpu_blocks = config.num_blocks
        if config.kv_cache_layout is not None:
            record_kv_cache_layout(self.cache_config, config.kv_cache_layout)
        self.cache_config.hash_block_size = config.hash_block_size
        self.cache_config.cache_hit_alignment_tokens = config.cache_hit_alignment_tokens
        self._require_runner().initialize_kv_cache(config)

    def compile_or_warm_up_model(self) -> CompilationTimes:
        from vllm.v1.worker.worker_base import CompilationTimes

        # Memory profiling has already executed and warmed the model at
        # its configured compile sizes before allocating persistent KV.
        self._require_runner().capture_startup_graphs()
        if self._save_kv_plan and self._kv_budget is not None:
            from vllm.v1.worker.startup_plan import maybe_save_startup_plan

            maybe_save_startup_plan(self, self._kv_budget)
            self._save_kv_plan = False
        return CompilationTimes(
            language_model=self.vllm_config.compilation_config.compilation_time,
            encoder=0.0,
        )

    def execute_model(self, scheduler_output, intermediate_tensors=None):
        return self._require_runner().execute_model(scheduler_output, intermediate_tensors)

    def sample_tokens(self, grammar_output=None):
        return self._require_runner().sample_tokens(grammar_output)

    def finish_gr_hybrid_user_kv(self, session_id: str, generation: int, publish: bool) -> bool:
        """Resolve the staged HBM generation after the scheduler checks the terminal result."""
        beam = self._require_runner()
        cache = beam.hybrid_user_cache
        if cache is None:
            return False
        return cache.resolve((session_id, generation), publish=publish)

    def reset_gr_hybrid_user_kv(self) -> bool:
        beam = self._require_runner()
        if beam.hybrid_user_cache is None or beam.beam_execution is None:
            return False
        beam.beam_execution.assert_drained()
        return beam.hybrid_user_cache.reset()

    def get_gr_beam_graph_runtime_stats(self):
        return self._require_runner().gr_graph_status()

    def shutdown(self) -> None:
        try:
            self._resources.close()
        finally:
            self.device = None
            self._kv_budget = None
            self._save_kv_plan = False
