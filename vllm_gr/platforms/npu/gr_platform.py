# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""GR platform integration for the independently owned Ascend V2 runner."""

from __future__ import annotations

import math
import os
from collections.abc import Mapping
from ctypes import c_float
from dataclasses import replace

import torch

from vllm_gr.config import GRConfig, resolve_candidate_width
from vllm_gr.config.beam_widths import stage_candidate_width
from vllm_gr.config.models import ConstraintBackendKind, runtime_constraint_table
from vllm_gr.platforms.errors import GRDeviceRequestError
from vllm_gr.platforms.interface import GRPlatform

from .admission import candidate_capacity, validate_unconstrained_steps
from .beam.qwen3_5 import Qwen35DenseSpec
from .beam.registry import resolve_beam_model
from .platform import AscendPlatform, require_v2_model_runner
from .runtime import check_runtime

OPTIONS_KEY = "ascend_gr"


def resolve_options(config, *, model=None):
    """Resolve Ascend-only options from native additional_config."""
    gr = GRConfig.from_vllm_config(config)
    options = (config.additional_config or {}).get(OPTIONS_KEY, {})
    if isinstance(options, Mapping) and "stage_lm_head" in options:
        raise ValueError("ascend_gr.stage_lm_head has moved to gr.npu_stage_lm_head")
    if not isinstance(options, Mapping) or options.keys() - {
        "enable_static_kernel",
        "enable_super_kernel",
    }:
        raise ValueError("Unknown Ascend GR backend option")
    for key in ("enable_static_kernel", "enable_super_kernel"):
        if type(options.get(key, False)) is not bool:
            raise ValueError(f"Ascend {key} must be a boolean")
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
        if isinstance(spec, Qwen35DenseSpec) and gr.beam_sid_stage_vocab and not canonical:
            # SID-only scores already normalize over each tokenizer family. Keep
            # the full normalization window for table-constrained requests.
            enabled = (
                gr.deployment.npu_stage_lm_head
                and gr.deployment.beam_batch_sizes == (1,)
                and gr.beam_max_width is not None
                and gr.beam_max_width <= 128
                and config.model_config.dtype == torch.bfloat16
                and getattr(config, "lora_config", None) is None
            )
        elif model is not None and enabled:
            from .candidates import StageProjection

            enabled = StageProjection.supports(model)
        resolved["stage_lm_head"] = enabled
    return resolved


class AscendGRPlatform(GRPlatform, AscendPlatform):
    native_platform_type = AscendPlatform
    backend_id = "ascend"
    canonical_constraint_backend = "platform"
    beam_attention_backend_cls = "vllm_gr.platforms.npu.attention.AscendAttentionBackend"
    default_use_v2_model_runner = True
    default_worker_decision = True
    requires_beam_only = True
    requires_custom_beam_attention = True
    supports_unconstrained = True
    supports_dynamic_width = True
    supports_sid_stage_vocab = True
    supports_online_trie_reload = True

    def get_beam_capabilities(self, config):
        spec = resolve_beam_model(config)
        return spec.capabilities if spec is not None else None

    def get_gr_worker_cls(self) -> str:
        return "vllm_gr.platforms.npu.worker.AscendWorker"

    def check_and_update_gr_config(self, config) -> None:
        require_v2_model_runner(config)
        resolve_options(config)

    def validate_user_kv_startup(self, config) -> None:
        from .user_kv import validate_ascend_user_kv_startup

        validate_ascend_user_kv_startup(config)

    def get_user_kv_graph_policy(self, executor):
        from .user_kv import load_ascend_user_kv_graph_policy

        return load_ascend_user_kv_graph_policy(executor)

    def validate_gr_request(self, config, request) -> None:
        if request is None:
            return  # Deployment capacity is validated by resolve_options.
        params = request.beam_params
        widths = params.per_parent_beam_widths
        if (
            widths is None
            and params.dynamic_beam_widths is None
            and params.candidate_width not in (None, params.beam_width)
        ):
            raise GRDeviceRequestError(
                "For fixed-width Prefill, candidate_width must equal beam_width"
            )
        gr = GRConfig.from_vllm_config(config)
        table = runtime_constraint_table(gr)
        constrained = table is not None and table.enabled
        if not constrained:
            validate_unconstrained_steps(gr, params.max_tokens)
        # The worker stores FP32 temperatures with or without a table.
        # Underflow would turn a positive value into the zero-temperature sentinel.
        if params.temperature > 0:
            temperature = c_float(params.temperature).value
            if not math.isfinite(temperature) or temperature == 0:
                raise GRDeviceRequestError(
                    "NPU beam_search requires positive temperature "
                    "to be representable as a finite nonzero float32 value"
                )
        capacity = candidate_capacity(gr)
        retained = params.dynamic_beam_widths or (params.beam_width,) * (
            len(widths) if widths else 1
        )
        spec = resolve_beam_model(config)
        for stage, width in enumerate(retained):
            k = stage_candidate_width(width, params.candidate_width, widths, stage)
            if k > capacity:
                raise GRDeviceRequestError(
                    f"Stage {stage} candidate_width={k} exceeds Beam workspace capacity {capacity}"
                )
            if spec is not None:
                spec.validate_stage_width(params.beam_width, width, k)
        if not constrained:
            return
        assert table is not None
        if widths is None:
            widths = (
                (params.candidate_width,)
                if params.candidate_width is not None
                else params.dynamic_beam_widths or (params.beam_width,)
            )
        assert table.max_top_k is not None
        if max(widths) > table.max_top_k:
            raise GRDeviceRequestError(
                f"candidate_width={max(widths)} exceeds constraint_table.max_top_k={table.max_top_k}"
            )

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
        from .ops.xllm import REQUIRED_OPS, require_ops

        report = check_runtime()
        require_ops(*REQUIRED_OPS)
        return report

    def check_cli_environment(self):
        from vllm_gr.platforms.compat import (
            SUPPORTED_TRITON_ASCEND_VERSION,
            require_runtime_version,
        )

        report = self.check_environment()
        try:
            from vllm.triton_utils.importing import HAS_TRITON, backends
        except ImportError as error:
            raise RuntimeError("Install the native Triton-Ascend overlay after Triton") from error
        report["triton-ascend"] = require_runtime_version(
            "triton-ascend", SUPPORTED_TRITON_ASCEND_VERSION
        )
        backend = backends.get("ascend")
        if backend is None:
            raise RuntimeError("The active Triton installation lacks the Ascend backend")
        if not HAS_TRITON or backend.driver is None or not backend.driver.is_active():
            raise RuntimeError("Triton requires an active Ascend driver")
        report["triton-torch-launcher"] = (
            "Manual installs require docker/ascend/triton-torch-cxx20.patch "
            "for Torch 2.14 headers (not checked)"
        )
        return report

    def prepare_gr_engine(self) -> int:
        from .runtime import install_npu_allocator_compat
        from .spawn_patch import apply_npu_spawn_patch

        # A zero request drain timeout still needs a process cleanup window.
        # The API server reads this override before joining EngineCore.
        key = "VLLM_WORKER_SHUTDOWN_TIMEOUT_SECONDS"
        value = os.environ.get(key, "").strip() or "15"
        if not value.isdecimal():
            raise ValueError(f"{key} must be a non-negative integer")
        os.environ[key] = value
        self.worker_shutdown_timeout = int(value)
        return int(apply_npu_spawn_patch()) + int(install_npu_allocator_compat())

    def beam_kv_geometry(self, config):
        hf = config.model_config.hf_config
        if resolve_beam_model(config) is not None:
            hf = hf.text_config
        return hf.num_key_value_heads, hf.head_dim

    def validate_constraint_backend(self, *, device, dtype, max_rows, max_top_k):
        if device.type != "npu" or dtype not in (torch.float16, torch.bfloat16):
            raise ValueError("Ascend constraints require NPU FP16/BF16")
        if not 1 <= max_top_k <= 256:
            raise ValueError("Ascend Constraint Top-K supports at most 256 candidates")

    def create_constraint_backend(self, table, *, device, dtype, max_rows, max_top_k):
        from .candidates import AscendConstraintBackend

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
        if torch.npu.is_initialized():
            torch.npu.synchronize()
            torch.npu.empty_cache()
