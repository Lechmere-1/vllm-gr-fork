# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Check actual GR worker initialization before accepting requests."""

from __future__ import annotations

from typing import Any

from vllm_gr.config import GRAttentionBackend, GRConfig
from vllm_gr.config.models import runtime_constraint_table
from vllm_gr.config.parser import gr_config_to_mapping
from vllm_gr.v1.beam.capabilities import beam_capabilities
from vllm_gr.v1.worker.readiness import (
    _checked_decode_mode,
    _runtime_versions,
    worker_backend_readiness,
)


def validate_worker_readiness(config: Any, reports: Any, *, expected_workers: int) -> int:
    from vllm_gr.platforms import current_gr_platform

    if not isinstance(reports, (list, tuple)) or len(reports) != expected_workers or not reports:
        raise RuntimeError(f"GR startup requires {expected_workers} worker reports")
    gr = GRConfig.from_vllm_config(config)
    expected_config = gr_config_to_mapping(gr)
    table = runtime_constraint_table(gr)
    expected_versions = _runtime_versions()
    expected_hybrid_user_kv = beam_capabilities(config).supports_hybrid_user_kv
    platform_cls = type(current_gr_platform)
    expected_platform = f"{platform_cls.__module__}.{platform_cls.__qualname__}"
    expected_worker = config.parallel_config.worker_cls
    if isinstance(expected_worker, type):
        expected_worker = f"{expected_worker.__module__}.{expected_worker.__qualname__}"
    first = None
    trie_count: int | None = None
    for index, report in enumerate(reports):
        if not isinstance(report, dict) or report.get("ready") is not True:
            raise RuntimeError(f"GR worker {index} is not ready: {report}")
        count = report.get("trie_count")
        if type(count) is not int or count < 1:
            raise RuntimeError(f"GR worker {index} reported an invalid Trie count")
        if trie_count is not None and count != trie_count:
            raise RuntimeError("Workers disagree on the loaded constraint table Trie count")
        trie_count = count
        if report.get("platform") != expected_platform:
            raise RuntimeError(f"GR worker {index} selected a different platform")
        if report.get("versions") != expected_versions:
            raise RuntimeError(f"GR worker {index} has different runtime or plugin versions")
        if expected_worker not in report.get("worker_classes", ()):
            raise RuntimeError(f"GR worker {index} did not use the configured Worker class")
        if not isinstance(report.get("runner"), str) or not report["runner"]:
            raise RuntimeError(f"GR worker {index} did not report an initialized ModelRunner")
        if report.get("gr_config") != expected_config:
            raise RuntimeError(f"GR worker {index} received a different GR configuration")
        if report.get("hybrid_user_kv_enabled") is not expected_hybrid_user_kv:
            raise RuntimeError(
                f"GR worker {index} hybrid user-KV readiness mismatch: "
                f"expected {expected_hybrid_user_kv}, got {report.get('hybrid_user_kv_enabled')!r}"
            )
        length = report.get("max_model_len")
        if type(length) is not int or not 0 < length <= config.model_config.max_model_len:
            raise RuntimeError(f"GR worker {index} has an invalid max_model_len")
        if (
            table is not None
            and table.enabled
            and report.get("constraint_digest") != table.artifact_digest
        ):
            raise RuntimeError(f"GR worker {index} loaded a different constraint artifact")
        if gr.attention_backend is GRAttentionBackend.CUSTOM:
            implementations = report.get("attention_implementations")
            if not isinstance(implementations, list) or not implementations:
                raise RuntimeError(f"GR worker {index} has no Beam attention implementation")
            for implementation in implementations:
                if not isinstance(implementation, dict) or any(
                    not isinstance(implementation.get(field), str) or not implementation[field]
                    for field in ("backend", "impl")
                ):
                    raise RuntimeError(
                        f"GR worker {index} has an invalid Beam attention implementation"
                    )
                mode = _checked_decode_mode(implementation.get("decode_mode"))
                requested = current_gr_platform.requested_decode_mode(gr)
                if requested is not None and mode != requested:
                    raise RuntimeError(
                        f"GR worker {index} did not select the requested decode mode"
                    )
        overrides = getattr(config.attention_config, "backend_per_kind", None) or {}
        for kind, names in report.get("attention_by_kind", {}).items():
            expected = overrides.get(kind)
            if expected is not None and names != [getattr(expected, "name", expected)]:
                raise RuntimeError(
                    f"GR worker {index} ignored the explicit {kind} attention backend"
                )
        graph = report.get("graph")
        if not isinstance(graph, dict) or not {"captured", "fallback"} <= graph.keys():
            raise RuntimeError(f"GR worker {index} did not report graph execution status")
        if graph["captured"] and (not gr.beam_graph_enabled or config.model_config.enforce_eager):
            raise RuntimeError(f"GR worker {index} captured graphs for an eager configuration")
        # These are actual initialized outcomes, not a second configuration plan.
        if first is not None and report != first:
            raise RuntimeError(
                "GR workers disagree on implementations, versions, constraints or graph execution"
            )
        first = report
    assert trie_count is not None
    return trie_count


def _external_launcher_reports(executor: Any, expected_workers: int) -> list[Any]:
    """Collect the single local worker report from every externally launched rank."""
    from torch import distributed as dist
    from vllm.distributed.parallel_state import get_world_group

    group = get_world_group().cpu_group
    actual = dist.get_world_size(group)
    try:
        if actual != expected_workers:
            raise RuntimeError(
                f"External launcher readiness expected {expected_workers} ranks, got {actual}"
            )
        local = executor.collective_rpc(worker_backend_readiness)
        if not isinstance(local, (list, tuple)) or len(local) != 1:
            raise RuntimeError(
                "External launcher executor must return its single local worker report"
            )
        report = local[0]
    except Exception as exc:
        # Enter the collective on failed ranks as well; every peer must see the failure.
        report = {"ready": False, "error": f"{type(exc).__name__}: {exc}"}
    reports: list[Any] = [None] * actual
    dist.all_gather_object(reports, report, group=group)
    return reports


def _validate_gr_batch_queue(engine: Any) -> None:
    """Check the native queue and its configured limit once before Beam startup."""
    queue = getattr(engine, "batch_queue", None)
    size = getattr(engine, "batch_queue_size", 0)
    if queue is None or size < 2:
        raise RuntimeError(
            "beam_search requires a non-blocking EngineCore batch queue with at least two slots"
        )
    capacity = getattr(queue, "maxlen", None)
    if capacity is not None and capacity < size:
        raise RuntimeError(
            f"EngineCore batch queue capacity {capacity} is smaller than batch_queue_size {size}"
        )


def verify_engine_backend_readiness(engine: Any) -> int | None:
    config = engine.vllm_config
    gr = GRConfig.from_vllm_config(config)
    if gr.beam_max_width is None and gr.attention_backend is not GRAttentionBackend.CUSTOM:
        return None
    parallel = config.parallel_config
    expected = parallel.world_size
    if gr.beam_max_width is not None:
        _validate_gr_batch_queue(engine)
    if expected > 1 and parallel.distributed_executor_backend == "external_launcher":
        reports = _external_launcher_reports(engine.model_executor, expected)
    else:
        reports = engine.model_executor.collective_rpc(worker_backend_readiness)
    trie_count = validate_worker_readiness(config, reports, expected_workers=expected)
    from vllm_gr.v1.beam.admission import engine_request_validator

    engine._gr_validate_platform_request = engine_request_validator(config)
    if expected == 1 and reports[0]["hybrid_user_kv_enabled"]:
        engine.scheduler._gr_hybrid_kv_rpc = engine.model_executor.collective_rpc
    return trie_count
