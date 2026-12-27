# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""GR platform integration for the independently owned Ascend V2 runner."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

from vllm_ascend_native.platform import WORKER_CLS, AscendPlatform
from vllm_ascend_native.runtime.runtime import prepare_runtime
from vllm_gr.platforms.interface import GRPlatform

from .. import require_v2_model_runner
from . import options as backend_config
from .admission import validate_gr_request, validate_ordinary_request
from .config import needs_stage_adapter, ordinary_generation_enabled, resolve_options
from .runtime import check_runtime, check_triton_environment

if TYPE_CHECKING:
    from vllm_ascend_native.worker.model_runner import StageAdapter


class AscendGRPlatform(GRPlatform, AscendPlatform):
    native_platform_type = AscendPlatform
    backend_id = "ascend"
    canonical_constraint_backend = "platform"
    beam_attention_backend_cls = "vllm_ascend_native.attention.backend.AscendAttentionBackend"
    default_use_v2_model_runner = True
    default_worker_decision = True
    requires_beam_only = True
    requires_custom_beam_attention = True
    supports_unconstrained = True
    supports_dynamic_width = True
    supports_sid_stage_vocab = True
    supports_online_trie_reload = True

    def beam_only_for_engine(self, additional_config):
        options = backend_config.read_execution_options(additional_config)
        return not options.get("offline_thinking", False)

    def get_gr_worker_cls(self) -> str:
        return "vllm_gr.platforms.npu.gr.worker.AscendGRWorker"

    def get_stage_adapter(self) -> StageAdapter:
        from . import runner

        return runner

    def check_and_update_gr_config(self, config) -> None:
        require_v2_model_runner(config)
        resolve_options(config)
        if ordinary_generation_enabled(config):
            # Standalone thinking has no Beam width, so it skips Beam runtime checks.
            for key in ("lora_config", "watermark_config", "speculative_config"):
                if getattr(config, key, None) is not None:
                    raise ValueError(f"Offline thinking does not support {key}")
            for key in ("logits_processors", "return_sampling_mask"):
                if getattr(config.model_config, key, None):
                    raise ValueError(f"Offline thinking does not support {key}")
            if getattr(getattr(config, "aux_output_config", None), "enabled", False):
                raise ValueError("Offline thinking does not support routed-expert outputs")
            # vLLM also discovers plugins when the explicit processor list is empty.
            # Reject them without importing or executing third-party processors.
            from importlib.metadata import entry_points

            if entry_points(group="vllm.logits_processors"):
                raise ValueError("Offline thinking does not support installed logits_processors")
        # vLLM normalizes explicit worker paths from earlier releases before
        # the GR configuration is available.
        parallel = getattr(config, "parallel_config", None)
        if (
            parallel is not None
            and parallel.worker_cls == WORKER_CLS
            and needs_stage_adapter(config)
        ):
            parallel.worker_cls = self.get_gr_worker_cls()

    def get_ordinary_request_validator(self, config):
        return validate_ordinary_request if ordinary_generation_enabled(config) else None

    def validate_user_kv_startup(self, config) -> None:
        from .user_kv import validate_ascend_user_kv_startup

        validate_ascend_user_kv_startup(config)

    def get_user_kv_graph_policy(self, executor):
        from .user_kv import load_ascend_user_kv_graph_policy

        return load_ascend_user_kv_graph_policy(executor)

    def validate_gr_request(self, config, request) -> None:
        validate_gr_request(config, request)

    def get_beam_limits(self, config):
        heads, size = self.beam_kv_geometry(config)
        return replace(
            super().get_beam_limits(config),
            runner_generation="v2",
            retain_candidate_widths=True,
            max_decode_rows=config.scheduler_config.max_num_batched_tokens,
            local_kv_heads=heads,
            head_size=size,
        )

    def check_environment(self):
        from vllm_ascend_native.ops.xllm.loader import REQUIRED_OPS, require_ops

        report = check_runtime()
        require_ops(*REQUIRED_OPS)
        return report

    def check_cli_environment(self):
        return check_triton_environment(self.check_environment())

    def prepare_gr_engine(self) -> int:
        patch_count, self.worker_shutdown_timeout = prepare_runtime()
        return patch_count

    def beam_kv_geometry(self, config):
        model = config.model_config
        return model.hf_config.num_key_value_heads, model.get_head_size()

    def validate_constraint_backend(self, *, device, dtype, max_rows, max_top_k):
        backend_config.validate_constraint_backend(device=device, dtype=dtype, max_top_k=max_top_k)

    def create_constraint_backend(self, table, *, device, dtype, max_rows, max_top_k):
        from vllm_gr.platforms.npu.gr.beam.constraints import AscendConstraintBackend

        self.validate_constraint_backend(
            device=device, dtype=dtype, max_rows=max_rows, max_top_k=max_top_k
        )
        return AscendConstraintBackend(
            table,
            device=device,
            dtype=dtype,
            max_rows=max_rows,
            max_top_k=max_top_k,
        )

    def release_accelerator_memory(self):
        from vllm_ascend_native.runtime.memory import release_accelerator_memory

        release_accelerator_memory()
