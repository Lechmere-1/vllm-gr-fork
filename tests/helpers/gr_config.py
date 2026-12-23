# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Fixtures for GR deployment settings and constraint artifacts."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from vllm_gr.config import (
    CONSTRAINT_TABLE_FORMAT,
    ConstraintBackendKind,
    ConstraintConfig,
    ConstraintMode,
    ConstraintTableSpec,
    GRConfig,
)
from vllm_gr.config.models import DeploymentOptions
from vllm_gr.platforms.interface import GRPlatform


def attention_test_config(**kwargs: Any) -> Any:
    """Build a native host test config without chunked Prefill or graph capture."""
    from vllm.config import (
        CompilationConfig,
        CUDAGraphMode,
        SchedulerConfig,
        VllmConfig,
    )

    return VllmConfig(
        scheduler_config=SchedulerConfig.default_factory(
            enable_chunked_prefill=False, max_num_batched_tokens=8192
        ),
        compilation_config=CompilationConfig(cudagraph_mode=CUDAGraphMode.NONE),
        **kwargs,
    )


def test_platform(device: str | None) -> GRPlatform:
    """Supply native defaults for the platform simulated by an EngineArgs test."""
    from tests.helpers.cuda_platform import CudaGRPlatform

    if device == "cuda":
        return CudaGRPlatform()
    if device == "npu":
        from vllm_gr.platforms.npu.gr_platform import AscendGRPlatform

        return AscendGRPlatform()

    class GenericPlatform(GRPlatform):  # type: ignore[misc]
        device_type = "cpu"

        def get_gr_worker_cls(self) -> Any:
            return "tests.fixtures.GenericWorker"

    return GenericPlatform()


setattr(test_platform, "__test__", False)


def publish_test_limits(config: Any, device: str) -> None:
    """Publish the simulated engine's platform capabilities for frontend tests."""
    if not hasattr(config, "additional_config"):
        config.additional_config = {}
    device = device.split(":", 1)[0]
    if device == "npu":
        # Frontend-only fixtures may omit worker-side geometry and scheduling.
        hf = getattr(getattr(config, "model_config", None), "hf_config", None)
        scheduler = getattr(config, "scheduler_config", None)
        model = SimpleNamespace(
            hf_config=SimpleNamespace(
                num_key_value_heads=getattr(hf, "num_key_value_heads", 8),
                head_dim=getattr(hf, "head_dim", 128),
            ),
            get_head_size=lambda: getattr(hf, "head_dim", 128),
        )
        limits_config = SimpleNamespace(
            model_config=model,
            scheduler_config=SimpleNamespace(
                max_num_batched_tokens=getattr(scheduler, "max_num_batched_tokens", 8192)
            ),
        )
    else:
        limits_config = config
    limits = test_platform(device).get_beam_limits(limits_config)
    if device not in ("cuda", "npu"):
        limits = replace(limits, constraint_backend=None)
    config.additional_config["vllm_gr_limits"] = asdict(limits)


class SchedulerConfigStub(SimpleNamespace):
    """Resolve the native scheduler on the lightweight engine config fixtures."""

    scheduler_cls: Any = None

    def get_scheduler_cls(self) -> Any:
        from vllm.config import SchedulerConfig

        return SchedulerConfig.get_scheduler_cls(self)


def config_host(
    additional_config: object | None = None, *, device: str = "cuda"
) -> SimpleNamespace:
    return SimpleNamespace(
        additional_config={} if additional_config is None else additional_config,
        scheduler_config=SchedulerConfigStub(async_scheduling=True, max_num_batched_tokens=8192),
        cache_config=SimpleNamespace(block_size=16, user_specified_block_size=False),
        model_config=SimpleNamespace(
            is_hybrid=False,
            hf_config=SimpleNamespace(num_key_value_heads=8, head_dim=128),
            get_head_size=lambda: 128,
        ),
        use_v2_model_runner=device == "npu",
    )


class OpaqueAdditionalConfig:
    """Upstream-compatible non-mapping additional configuration."""

    def compute_hash(self) -> str:
        return "opaque-config"


def fixed_beam_mapping(path: str, *, enabled: bool = True) -> dict[str, Any]:
    return {
        "gr": {
            "beam_graph_enabled": True,
            "beam_width": [32] * 3,
            "candidate_width": [32] * 3,
            "max_decode_steps": 3,
            "constraint_mode": "table" if enabled else "none",
            "constraint_table": {
                "path": path,
                "backend": "cpu",
                "format": CONSTRAINT_TABLE_FORMAT,
                "max_top_k": 128,
                "digests": {"artifact": "sha256:" + "a" * 64, "tokenizer": "sha256:" + "b" * 64},
            }
            if enabled
            else None,
        }
    }


def stepped_table_mapping() -> dict[str, Any]:
    return {
        "gr": {
            "beam_width": [64, 128, 128],
            "candidate_width": [64] * 3,
            "constraint_mode": "table",
            "constraint_table": {
                "path": "/tmp/constraint_table.safetensors",
                "backend": "auto",
                "max_top_k": 128,
                "digests": {"artifact": "sha256:" + "a" * 64, "tokenizer": "sha256:" + "b" * 64},
            },
        }
    }


def table_constraint(*, max_top_k: int = 128) -> ConstraintConfig:
    return ConstraintConfig(
        mode=ConstraintMode.TABLE,
        table=ConstraintTableSpec(
            backend=ConstraintBackendKind.CUDA,
            path="/tmp/constraint_table.safetensors",
            max_top_k=max_top_k,
            artifact_digest="sha256:" + "a" * 64,
            tokenizer_digest="sha256:" + "b" * 64,
        ),
    )


def engine_args_from_file(tmp_path: Path, mapping: Mapping[str, object]) -> SimpleNamespace:
    """Prepare native EngineArgs transport from a scenario file."""
    import json

    from vllm_gr.config import gr_config_to_mapping, load_gr_config

    path = tmp_path / "scenario.yaml"
    path.write_text(json.dumps(mapping), encoding="utf-8")

    return SimpleNamespace(
        additional_config={"vllm_gr": gr_config_to_mapping(load_gr_config(path))}
    )


def prepared_engine_args(
    *, config: Path | None = None, gr: Mapping[str, Any] | None = None, **kwargs: Any
) -> Any:
    from vllm.engine.arg_utils import EngineArgs

    from vllm_gr.config.parser import read_settings
    from vllm_gr.engine.startup import prepare_engine_settings

    document = read_settings(config) if config else None
    values, _, _ = prepare_engine_settings(document, kwargs, gr)
    return EngineArgs(**values)


def worker_config(config: GRConfig, host: Any = None) -> Any:
    """Publish one worker fixture through the same snapshot used by the driver."""
    if host is None:
        host = SimpleNamespace()
    if not hasattr(host, "additional_config"):
        host.additional_config = {}
    config.write_to_vllm_config(host)
    return host


def update_worker_config(worker: Any, **changes: Any) -> GRConfig:
    config = replace(GRConfig.from_vllm_config(worker.vllm_config), **changes)
    config.write_to_vllm_config(worker.vllm_config)
    return config


def engine_config(**options: object) -> SimpleNamespace:
    """A test engine carrying a validated GR snapshot."""
    host = SimpleNamespace(additional_config={})
    set_deployment(host, **options)
    return host


def set_deployment(host: SimpleNamespace, **options: object) -> None:
    config = GRConfig.from_vllm_config(host)
    if config.beam_max_width is None:
        config = replace(config, beam_max_width=128)
    deployment = DeploymentOptions.from_mapping({**config.deployment.to_mapping(), **options})
    host._vllm_gr_parsed_config = replace(config, deployment=deployment)


def npu_dynamic_engine_args(
    model: str,
    artifact: Path,
    artifact_digest: str,
    tokenizer_digest: str,
    *,
    beam_width: int,
    graph: bool,
    explicit_widths: bool,
) -> dict[str, Any]:
    """Build the real NPU dynamic-beam ST startup arguments without device imports."""
    config: dict[str, Any] = {
        "prefill_graph_enabled": False,
        "worker_decision": True,
        "beam_width": [beam_width] * 3,
        "max_decode_steps": 3,
        "beam_graph_enabled": False,
        "decode_graph_batch_size": 2,
        "decode_graph_widths": [8, 16, 32],
        "npu_decode_execution": "xllm",
        "constraint_mode": "table",
        "constraint_table": {
            "backend": "platform",
            "max_top_k": beam_width,
            "path": str(artifact),
            "format": "constraint_table_v1",
            "digests": {"artifact": artifact_digest, "tokenizer": tokenizer_digest},
        },
        "candidate_width": [beam_width] * 3,
    }
    kwargs: dict[str, Any] = dict(
        model=model,
        trust_remote_code=True,
        dtype="float16",
        seed=0,
        async_scheduling=True,
        enable_prefix_caching=True,
        enable_chunked_prefill=False,
        max_model_len=512,
        max_num_batched_tokens=512,
        max_num_seqs=64,
        max_logprobs=beam_width,
        gpu_memory_utilization=0.5,
        worker_extension_cls="tests.e2e.test_dynamic_beam_npu.DynamicBeamTestWorkerExtension",
    )
    config["beam_graph_enabled"] = graph
    if not explicit_widths:
        config.pop("decode_graph_widths")
    return dict(kwargs, gr=config, attention_config={"backend": "CUSTOM"}, enforce_eager=not graph)


def serving_beam_engine_args(
    model: str, config: dict[str, Any], gpu_memory_utilization: float
) -> dict[str, Any]:
    """Build the serving regression's real engine inputs from width schedules."""
    from vllm_gr.config.parser import gr_config_to_mapping, load_gr_config

    return dict(
        model=model,
        trust_remote_code=True,
        async_scheduling=True,
        enable_chunked_prefill=False,
        max_model_len=2048,
        max_num_batched_tokens=8192,
        # V1 owns one logical request; beam rows are managed by the worker.
        max_num_seqs=1,
        enforce_eager=not config["beam_graph_enabled"],
        enable_log_requests=False,
        shutdown_timeout=10,
        max_logprobs=2 * max(config["candidate_width"]),
        gpu_memory_utilization=gpu_memory_utilization,
        additional_config={"vllm_gr": gr_config_to_mapping(load_gr_config(overrides=config))},
        attention_config={"backend": "CUSTOM"},
    )
