# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Collect the local worker's initialized backend state for EngineCore."""

from __future__ import annotations

from typing import Any

from vllm_gr.config import GRConfig
from vllm_gr.config.parser import gr_config_to_mapping
from vllm_gr.constraints.versioned_table import current_backend


def _runtime_versions() -> dict[str, str | None]:
    from vllm_gr.platforms import current_gr_platform
    from vllm_gr.platforms.compat import installed_version

    distributions = {"vllm", "vllm-gr"}
    distributions.update(
        name
        for name in (
            current_gr_platform.vendor_distribution,
            current_gr_platform.plugin_distribution,
        )
        if name is not None
    )
    return {name: installed_version(name) for name in sorted(distributions)}


def _checked_backend_name(value: object) -> str:
    if (
        not isinstance(value, tuple)
        or len(value) != 2
        or any(not isinstance(part, str) or not part for part in value)
    ):
        raise RuntimeError(
            "Beam attention full_cls_name() must return a tuple of two non-empty strings"
        )
    return ".".join(value)


def _checked_decode_mode(value: object) -> str | None:
    if value is not None and not isinstance(value, str):
        raise RuntimeError("Beam attention decode_mode must be a string or None")
    return value


def worker_backend_readiness(worker: Any) -> dict[str, Any]:
    from vllm.v1.worker.worker_base import WorkerWrapperBase

    from vllm_gr.platforms import current_gr_platform

    # Callable executor RPCs receive the native wrapper, not its loaded Worker.
    if isinstance(worker, WorkerWrapperBase):
        worker = worker.worker
    runner = worker.model_runner
    if not getattr(runner, "_gr_ready", False):
        raise RuntimeError("GR Worker must initialize its GR ModelRunner before serving")
    config = runner.vllm_config
    gr = GRConfig.from_vllm_config(config)
    if getattr(runner, "_gr_loaded_config", gr) != gr:
        raise RuntimeError("GR configuration changed after model initialization")
    backend = current_backend(getattr(runner, "constraint_backend", None))
    metadata = getattr(getattr(backend, "info", None), "table_metadata", None)
    attention = sorted(
        {
            (
                _checked_backend_name(layer.attn_backend.full_cls_name()),
                f"{type(layer.impl).__module__}.{type(layer.impl).__qualname__}",
                _checked_decode_mode(getattr(layer.impl, "decode_mode", None)),
            )
            for layer in getattr(runner, "_gr_attention_layers", ())
        },
        key=lambda item: (item[0], item[1], item[2] is not None, item[2] or ""),
    )
    platform_cls = type(current_gr_platform)
    runner_cls = type(runner)
    return {
        "ready": True,
        "platform": f"{platform_cls.__module__}.{platform_cls.__qualname__}",
        "runner": f"{runner_cls.__module__}.{runner_cls.__qualname__}",
        "versions": _runtime_versions(),
        "worker_classes": [f"{cls.__module__}.{cls.__qualname__}" for cls in type(worker).__mro__],
        "gr_config": gr_config_to_mapping(gr),
        "max_model_len": config.model_config.max_model_len,
        "trie_count": 1 if backend is None else getattr(metadata, "trie_count", None),
        "constraint_digest": getattr(metadata, "artifact_digest", None),
        "attention_by_kind": current_gr_platform.collect_attention_by_kind(runner),
        "attention_implementations": [
            {"backend": backend, "impl": impl, "decode_mode": mode}
            for backend, impl, mode in attention
        ],
        "hybrid_user_kv_enabled": getattr(runner, "hybrid_user_cache", None) is not None,
        "graph": runner.gr_graph_status(),
    }
