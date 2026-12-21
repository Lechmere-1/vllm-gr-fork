# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Validate native Ascend Beam measurements and compare two offline runs."""

import argparse
import math
from pathlib import Path
from typing import Any

import regex as re

from benchmarks.beam_search.compare_latency_ab import (
    COUNTS,
    GATED_METRICS,
    THRESHOLD_ROUNDING_TOLERANCE,
)
from benchmarks.beam_search.measure_latency import OFFLINE_TIMING_PROTOCOL
from benchmarks.beam_search.runtime_checks_npu import verify_graph_execution
from tests.e2e.beam_performance_gate import (
    FIXED_WORKLOAD,
    MAX_BASELINE_REGRESSION_PERCENT,
    latency_statistics,
)
from tests.e2e.run_offline_benchmark_npu import summarize_prefill_graph
from tests.helpers.result import read_json, write_json

NATIVE_PLATFORM = "vllm_ascend_native.platform.AscendPlatform"
NATIVE_RUNNER = "vllm_ascend_native.worker.model_runner.AscendModelRunner"
# Saved baselines and standalone comparisons may use these native V2 pairs.
LEGACY_RUNNERS = {
    "vllm_gr.platforms.npu.platform.AscendPlatform": (
        "vllm_gr.platforms.npu.model_runner.AscendModelRunner"
    ),
    "vllm_gr.platforms.npu.backend.platform.AscendPlatform": (
        "vllm_gr.platforms.npu.backend.worker.model_runner.AscendModelRunner"
    ),
}


def validate_runtime(runtime: dict[str, Any], *, allow_legacy: bool = False) -> int:
    """Check the recorded identities and return the number of verified workers."""
    runners = runtime.get("runner_classes")
    if (
        not isinstance(runners, list)
        or not runners
        or any(not isinstance(name, str) or not name.strip() for name in runners)
    ):
        raise ValueError("Missing or invalid Ascend runner classes")
    platform = runtime.get("platform")
    if platform == NATIVE_PLATFORM:
        expected_runner = NATIVE_RUNNER
    elif allow_legacy and isinstance(platform, str) and platform in LEGACY_RUNNERS:
        expected_runner = LEGACY_RUNNERS[platform]
    else:
        raise ValueError("Expected the native Ascend platform")
    if any(name != expected_runner for name in runners):
        raise ValueError("Expected the native Ascend ModelRunner V2")
    if runtime.get("runner") != runners[0]:
        raise ValueError("Inconsistent Ascend runner identity")
    identities = runtime.get("worker_identities")
    if not isinstance(identities, list) or len(identities) != len(runners):
        raise ValueError("Expected one Ascend V2 identity per worker")
    for rank, (runner, identity) in enumerate(zip(runners, identities, strict=True)):
        if (
            not isinstance(identity, dict)
            or identity.get("runner") != runner
            or identity.get("native_v2") is not True
            or not isinstance(identity.get("device"), str)
            or not re.fullmatch(r"npu(?::[0-9]+)?", identity["device"], re.IGNORECASE)
        ):
            raise ValueError(f"Invalid Ascend V2 identity for worker {rank}")
    cann = runtime.get("cann")
    if not isinstance(cann, str) or not cann.strip():
        raise ValueError("Missing Ascend CANN version")
    return len(runners)


def _hardware(runtime: dict[str, Any]) -> str:
    return f"{runtime['device']} (CANN {runtime['cann']})"


def _validate_captured_shapes(workers: Any, count: int) -> None:
    expected = {(count, int(FIXED_WORKLOAD["beam_width"]))}
    if not isinstance(workers, list) or not workers:
        raise ValueError("Missing Ascend Decode worker reports")
    for rank, worker in enumerate(workers):
        shapes = worker.get("captured_shapes") if isinstance(worker, dict) else None
        if not isinstance(shapes, list) or any(
            not isinstance(shape, list)
            or len(shape) != 2
            or any(type(dim) is not int for dim in shape)
            for shape in shapes
        ):
            raise ValueError(f"Invalid captured Decode shapes for worker {rank}")
        captured = {tuple(shape) for shape in shapes}
        if captured != expected:
            raise ValueError(
                f"B={count} worker {rank} captured Decode shapes {sorted(captured)}, "
                f"expected {sorted(expected)}"
            )


def measured_case(raw: dict[str, Any], count: int, *, allow_legacy: bool = False) -> dict[str, Any]:
    """Apply the same latency and Decode checks in Ready and standalone runs."""
    if validate_runtime(raw["runtime"], allow_legacy=allow_legacy) != len(raw["after"]):
        raise ValueError("Missing Ascend ModelRunner V2 worker evidence")
    samples = raw["samples_ms"]
    statistics = latency_statistics(samples)
    workers = verify_graph_execution(
        raw["before"],
        raw["after"],
        count,
        {"generated_steps": FIXED_WORKLOAD["generated_steps"], "dynamic_beam_widths": None},
        int(FIXED_WORKLOAD["beam_width"]),
        measured_calls=len(samples),
    )
    _validate_captured_shapes(raw["after"], count)
    return {
        "samples_ms": samples,
        **statistics,
        "decode_workers": workers,
    }


def _workload(raw: dict[str, Any], count: int) -> dict[str, Any]:
    """Validate the per-batch settings and return the shared workload identity."""
    mode = raw.get("profile")
    if (
        mode not in ("decode", "full")
        or type(raw["batch_size"]) is not int
        or raw["batch_size"] != count
    ):
        raise ValueError(f"B={count} needs a matching standalone Ascend profile")
    workload = raw["workload"].copy()
    gr = workload["gr"].copy()
    length = workload["input_tokens"]
    width = FIXED_WORKLOAD["beam_width"]
    steps = FIXED_WORKLOAD["generated_steps"]
    full = mode == "full"
    if (
        type(length) is not int
        or length <= 1
        or workload["max_model_len"] < length + steps
        or not 0 < workload["gpu_memory_utilization"] <= 1
        or workload["timing_protocol"] != OFFLINE_TIMING_PROTOCOL
        or workload["warmup_runs"] != FIXED_WORKLOAD["warmup_runs"]
        or workload["measured_runs"] != FIXED_WORKLOAD["measured_runs"]
        or workload.pop("max_num_batched_tokens")
        != max(workload["max_model_len"], count * length, count * width)
        or gr["beam_width"] != [width] * steps
        or gr["candidate_width"] != [width] * steps
        or gr["max_decode_steps"] != steps
        or gr["constraint_mode"] != "table"
        or gr["worker_decision"] is not True
        or gr["beam_graph_enabled"] is not True
        or gr.pop("beam_batch_sizes") != [count]
        or gr.pop("decode_graph_batch_size") != count
        or gr["decode_graph_widths"] != [width]
        or gr["prefill_graph_enabled"] is not full
        or (full and gr.pop("prefill_token_buckets") != [count * length])
    ):
        raise ValueError(f"B={count} unexpected offline Beam settings")
    for key in ("sid_begin_id", "sid_end_id"):
        if type(workload.get(key)) is not int or workload[key] < 0:
            raise ValueError(f"B={count} missing or invalid {key}")
    digests = gr["constraint_table"]["digests"]
    for key in ("driver_sha256", "model_sha256"):
        if not re.fullmatch("[0-9a-f]{64}", workload[key]):
            raise ValueError(f"Invalid {key}")
    for value in (
        raw["prompt"],
        digests["artifact"],
        digests["tokenizer"],
        workload.get("constraint_digest", ""),
    ):
        if not re.fullmatch("sha256:[0-9a-f]{64}", value):
            raise ValueError("Invalid prompt or constraint table fingerprint")
    return {**workload, "gr": gr, "profile": mode, "prompt": raw["prompt"]}


def _read_run(root: Path) -> dict[str, Any]:
    cases = {}
    workload = runtime = None
    for count in COUNTS:
        raw = read_json(root / f"b{count}" / "measurement.json")
        identity = _workload(raw, count)
        if workload is not None and (workload != identity or runtime != raw["runtime"]):
            raise ValueError(f"B={count} workload or runtime changed within {root}")
        workload, runtime = identity, raw["runtime"]
        case = measured_case(raw, count, allow_legacy=True)
        for key in ("vllm_gr", "vllm", "torch", "torch_npu", "device"):
            if not isinstance(runtime.get(key), str) or not runtime[key].strip():
                raise ValueError(f"B={count} missing {key} identity")
        for worker in runtime["worker_identities"]:
            uuid = worker.get("device_uuid")
            if (
                not isinstance(uuid, str)
                or uuid.strip().lower() in ("", "none", "unknown")
                or uuid.strip().replace("-", "") == "0" * 32
            ):
                raise ValueError(f"B={count} missing or invalid worker device UUID")
        allocated, reserved = raw["peak_allocated_bytes"], raw["peak_reserved_bytes"]
        if type(allocated) is not int or type(reserved) is not int or not 0 < allocated <= reserved:
            raise ValueError(f"B={count} invalid NPU allocator peaks")
        calls = len(case["samples_ms"])
        prefill = []
        for start, end in zip(raw["before"], raw["after"], strict=True):
            stats = summarize_prefill_graph(start, end, measured_calls=calls)
            if stats.get("non_replays") != (0 if raw["profile"] == "full" else calls):
                raise ValueError(f"B={count} unexpected measured Prefill replay coverage: {stats}")
            if start.get("decode_mode") != "xllm" or end.get("decode_mode") != "xllm":
                raise ValueError(f"B={count} expected xLLM Decode")
            prefill.append(stats)
        cases[str(count)] = {
            **case,
            "prefill_workers": prefill,
            "peak_allocated_bytes": allocated,
            "peak_reserved_bytes": reserved,
        }
    # Raw identities must agree across all batches above. Tokenizer metadata
    # may differ across versions, so compare the validated tensor digest instead.
    assert workload is not None
    raw_digests = workload["gr"]["constraint_table"].pop("digests")
    return {
        "workload": workload,
        "constraint_digests": raw_digests,
        "runtime": runtime,
        "cases": cases,
    }


def _worker_identities(runtime: dict[str, Any]) -> list[dict[str, Any]]:
    # _read_run validated each native V2 pair. Keep the recorded paths in
    # the report and normalize only the class rename for comparison.
    return [dict(worker, runner=NATIVE_RUNNER) for worker in runtime["worker_identities"]]


def compare_runs(reference: Path, candidate: Path) -> dict[str, Any]:
    """Compare version stacks without creating or accepting a CI baseline."""
    if reference.resolve() == candidate.resolve():
        raise ValueError("Use two independent measurement directories")
    left, right = _read_run(reference), _read_run(candidate)
    if left["workload"] != right["workload"]:
        raise ValueError("Incompatible Ascend workloads or timing drivers")
    for key in ("device", "cann"):
        if not left["runtime"].get(key) or left["runtime"][key] != right["runtime"][key]:
            raise ValueError(f"Incompatible Ascend runtimes for {key}")

    if _worker_identities(left["runtime"]) != _worker_identities(right["runtime"]):
        raise ValueError("Incompatible Ascend runtimes for worker_identities")

    changes: dict[str, dict[str, float]] = {}
    failures = []
    limit = MAX_BASELINE_REGRESSION_PERCENT
    for batch, old in left["cases"].items():
        new = right["cases"][batch]
        changes[batch] = {}
        for metric in GATED_METRICS:
            delta = (new[metric] / old[metric] - 1) * 100
            changes[batch][metric] = delta
            if delta > limit and not math.isclose(
                delta, limit, rel_tol=0, abs_tol=THRESHOLD_ROUNDING_TOLERANCE
            ):
                failures.append(f"B={batch} {metric} {delta:+.3f}% exceeds +{limit}%")
    return {
        "reference": left,
        "candidate": right,
        "max_regression_percent": limit,
        "change_percent": changes,
        "failures": failures,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Use a fresh output file for each comparison")
    report = compare_runs(args.reference, args.candidate)
    write_json(args.output, report)
    for batch, metrics in report["change_percent"].items():
        print(f"B={batch}", *(f"{key}={delta:+.2f}%" for key, delta in metrics.items()))
    for failure in report["failures"]:
        print(failure)
    raise SystemExit(1 if report["failures"] else 0)
