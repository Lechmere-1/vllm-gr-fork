# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Install the GR adapter before allocating native worker resources."""

from __future__ import annotations

import inspect

from vllm_ascend_native.worker.model_runner import AscendModelRunner
from vllm_ascend_native.worker.worker import AscendWorker
from vllm_gr.v1.worker.readiness import worker_backend_readiness

from .beam.registry import resolve_beam_model
from .config import needs_stage_adapter
from .runtime import check_runtime


class AscendGRWorker(AscendWorker):
    get_gr_worker_readiness = worker_backend_readiness

    def _check_runtime(self) -> None:
        check_runtime()

    def __init__(
        self, vllm_config, local_rank, rank, distributed_init_method, is_driver_worker=False
    ):
        super().__init__(vllm_config, local_rank, rank, distributed_init_method, is_driver_worker)
        self._stage_adapter = None
        if needs_stage_adapter(vllm_config):
            from vllm_gr.platforms import (
                get_current_gr_platform,
                install_gr_platform_on_worker,
            )

            # vLLM can return None for missing platform attributes.
            factory = getattr(get_current_gr_platform(), "get_stage_adapter", None)
            adapter = factory() if callable(factory) else None
            if adapter is None:
                raise RuntimeError(
                    "Ascend GR platform must provide a stage adapter via get_stage_adapter()"
                )
            if inspect.isabstract(adapter):
                raise RuntimeError("Ascend GR stage adapter must implement all abstract methods")
            methods = (
                ("initialize", 1),
                ("execute_model", 2),
                ("sample_tokens", 2),
                ("graph_status", 1),
            )
            for method, arity in methods:
                fn = getattr(adapter, method, None)
                if not callable(fn):
                    raise RuntimeError(f"Ascend GR stage adapter must implement {method}()")
                if inspect.isclass(adapter):
                    try:
                        inspect.signature(fn).bind(*([None] * arity))
                    except (TypeError, ValueError) as exc:
                        raise RuntimeError(
                            f"Invalid stage adapter signature for {method}()"
                        ) from exc
            install_gr_platform_on_worker(vllm_config)
            self._stage_adapter = adapter

    def _make_model_runner(self) -> AscendModelRunner:
        from vllm_gr.models import model_features

        from .beam import provider

        assert self.device is not None
        model = self.vllm_config.model_config
        features = model_features(model.hf_config.model_type)
        # The compiler receives the vLLM config, independent of the runner instance.
        if self._stage_adapter is not None:
            text = getattr(model, "hf_text_config", model.hf_config)
            options = self.vllm_config.additional_config
            options["ascend_fused_qkv"] = model_features(text.model_type).fused_qkv and options.get(
                "ascend_fused_qkv", True
            )
        runner_cls = AscendModelRunner
        if self._stage_adapter is not None and resolve_beam_model(self.vllm_config) is not None:
            from .beam.hybrid_runner import HybridModelRunner

            runner_cls = HybridModelRunner
        return runner_cls(
            self.vllm_config,
            self.device,
            stage_adapter=self._stage_adapter,
            beam_provider=provider,
            unquantized_moe=features.unquantized_moe,
        )

    def load_model(self, *, load_dummy_weights: bool = False) -> None:
        try:
            super().load_model(load_dummy_weights=load_dummy_weights)
        finally:
            from vllm_gr.platforms import fence_attention_selection_cache

            fence_attention_selection_cache()

    def reload_trie(self, path: str, version: str) -> dict:
        from vllm_gr.v1.worker.hot_update import reload_trie

        self._require_runner()
        return reload_trie(self, path, version)

    def determine_available_memory(self) -> int:
        capabilities = getattr(self._require_runner(), "capabilities", None)
        if capabilities is not None and not capabilities.requires_beam_kv_allocation:
            # The hybrid runner owns its history without paged KV or suffix banks.
            return 0
        return super().determine_available_memory()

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

    def finish_gr_hybrid_user_kv(self, session_id: str, generation: int, publish: bool) -> bool:
        """Resolve the staged HBM generation after the scheduler checks the terminal result."""
        cache = getattr(self._require_runner(), "hybrid_user_cache", None)
        if cache is None:
            return False
        return cache.resolve((session_id, generation), publish=publish)

    def reset_gr_hybrid_user_kv(self) -> bool:
        runner = self._require_runner()
        cache = getattr(runner, "hybrid_user_cache", None)
        if cache is None or runner.beam_execution is None:
            return False
        runner.beam_execution.assert_drained()
        return cache.reset()

    def get_gr_beam_graph_runtime_stats(self):
        return self._require_runner().gr_graph_status()
