# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Ascend platform extensions for GR."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

from vllm_ascend.platform import NPUPlatform

from ..interface import GRPlatform
from . import ASCEND_KV_BLOCK_SIZE

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.v1.executor.abstract import Executor

    from vllm_gr.v1.beam.capabilities import BeamCapabilities
    from vllm_gr.v1.core.user_kv_cache import UserKVGraphPolicy


class AscendGRPlatform(GRPlatform, NPUPlatform):
    native_platform_type = NPUPlatform
    backend_id = "ascend"
    vendor_distribution = "vllm-ascend"
    beam_attention_backend_cls = (
        "vllm_gr.v1.attention.backends.ascend_v2.AscendBeamAttentionBackend"
    )
    canonical_constraint_backend = "npu"
    default_worker_decision = True
    supports_unconstrained = True
    supports_dynamic_width = True
    supports_sid_stage_vocab = True

    def get_beam_capabilities(self, config: VllmConfig) -> BeamCapabilities | None:
        from .beam.registry import resolve_beam_model

        spec = resolve_beam_model(config)
        return spec.capabilities if spec else None

    def get_gr_worker_cls(self) -> str:
        return "vllm_gr.v1.worker.npu.worker.AscendGRWorker"

    def check_environment(self) -> dict[str, str]:
        from .environment import check_ascend_environment

        return check_ascend_environment(require_npu_platform=True)

    def check_cli_environment(self) -> dict[str, str]:
        from .environment import check_fla_runtime

        return {**self.check_environment(), **check_fla_runtime()}

    def prepare_gr_engine(self) -> int:
        from .spawn_patch import apply_npu_spawn_patch

        spawn_count = int(apply_npu_spawn_patch())
        from vllm.v1.engine.core import EngineCoreProc

        from .config_compat import apply_engine_core_config_sanitizer

        apply_engine_core_config_sanitizer(EngineCoreProc)
        return spawn_count

    def check_and_update_gr_config(self, config) -> None:
        cache, model = config.cache_config, config.model_config
        # EngineArgs paths can carry configs whose model_config is not yet
        # constructed (and it is legitimately None in unit-test doubles);
        # the retired AscendConfigService tolerated that via getattr, and
        # config-finalization order must not depend on model presence here.
        if not getattr(cache, "user_specified_block_size", False) and not getattr(
            model, "is_hybrid", False
        ):
            cache.block_size = ASCEND_KV_BLOCK_SIZE
        from vllm_gr.config import GRAttentionBackend, GRConfig

        gr = GRConfig.from_vllm_config(config)
        if gr.beam_max_width is not None or gr.attention_backend is GRAttentionBackend.CUSTOM:
            self.validate_gr_request(config, None)
        # Native plugin initialization can replace the process entrypoint again.
        from vllm.v1.engine.core import EngineCoreProc

        from .config_compat import apply_engine_core_config_sanitizer

        apply_engine_core_config_sanitizer(EngineCoreProc)

    def get_beam_limits(self, config):
        from vllm_gr.config import GRConfig

        from .admission import local_kv_geometry

        heads, size = None, None
        if GRConfig.from_vllm_config(config).beam_max_decode_steps > 3:
            heads, size = local_kv_geometry(config)
        return replace(
            super().get_beam_limits(config),
            max_decode_rows=getattr(
                getattr(config, "scheduler_config", None), "max_num_batched_tokens", None
            ),
            retain_candidate_widths=True,
            local_kv_heads=heads,
            head_size=size,
        )

    def validate_gr_request(self, config, request) -> None:
        from vllm_gr.config import GRConfig

        from .admission import validate_npu_device_config

        validate_npu_device_config(GRConfig.from_vllm_config(config), request)

    def validate_user_kv_startup(self, config: VllmConfig) -> None:
        from .user_kv import validate_ascend_user_kv_startup

        validate_ascend_user_kv_startup(config)

    def get_user_kv_graph_policy(self, executor: Executor) -> UserKVGraphPolicy:
        from .user_kv import load_ascend_user_kv_graph_policy

        return load_ascend_user_kv_graph_policy(executor)
