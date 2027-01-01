# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Summarize repeated fixed-sample Beam Recall gates without loading a model.

Exit status is 0 when the configured gate passes, 1 when it fails, and 2 when
the result still needs confirmation (or the arguments are invalid).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import statistics
import sys
from pathlib import Path
from typing import Any

# Direct script invocation has the script directory on sys.path, not the checkout.
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from benchmarks.baseline import (
    read_baseline,
    select_hardware_baseline,
    write_json,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
GPU_RECALL_BASELINE = REPO_ROOT / "tests" / "baseline" / "beam_v1_recall_gpu.json"
NPU_RECALL_BASELINE = GPU_RECALL_BASELINE.with_name("beam_v1_recall_npu.json")
RECALL_SAMPLE_IDS = GPU_RECALL_BASELINE.with_name("beam_v1_recall_sample_ids.json")
TIER_TASKS = {
    "ready": ("video",),
    "merge": ("ad", "product"),
    "nightly": ("label_cond", "interactive"),
}
TASKS = tuple(task for tasks in TIER_TASKS.values() for task in tasks)
GROUPS = {
    "sid2pid": ("video", "ad", "label_cond", "interactive"),
    "sid2iid": ("product",),
}
SHARED_KEYS = (
    "source_sha256",
    "sample_ids",
    "constraint_workload_digest",
    "prompt_workload_digest",
    "interactive_tailcut_count",
    "model_revision",
    "engine_config",
)
IDENTITY_KEYS = SHARED_KEYS + (
    "prefill_graph_buckets",
    "prefill_graph_capture_num_reqs",
    "v1_startup_capture_batch_size",
)


def recall_groups(tier: str | None) -> dict[str, tuple[str, ...]]:
    """Keep the original engine boundaries within the selected gate."""
    if tier is None:
        return GROUPS
    selected = TIER_TASKS[tier]
    return {
        group: tuple(task for task in tasks if task in selected)
        for group, tasks in GROUPS.items()
        if any(task in selected for task in tasks)
    }


def read_recall_sample_ids(path: Path) -> dict[str, list[int]]:
    """Validate the shared ordered source rows before measurement or replay."""
    samples = read_baseline(path)
    if set(samples) != set(TASKS):
        raise ValueError(f"Expected sample IDs for all five Recall tasks in {path}")
    for task, rows in samples.items():
        if (
            not isinstance(rows, list)
            or len(rows) != 1000
            or any(type(row) is not int or row < 0 for row in rows)
            or len(set(rows)) != len(rows)
        ):
            raise ValueError(f"{task}: expected 1000 distinct nonnegative sample IDs in {path}")
    return samples


def read_recall_baseline(path: Path) -> dict[str, Any]:
    """Expand shared IDs while keeping historical, self-contained references readable."""
    document = read_baseline(path)
    if "sample_ids_file" not in document:
        return document
    if document.pop("sample_ids_file") != RECALL_SAMPLE_IDS.name:
        raise ValueError(f"Invalid Recall sample_ids_file in {path}")
    samples = read_recall_sample_ids(path.with_name(RECALL_SAMPLE_IDS.name))

    def require_object(value: Any, field: str) -> dict[str, Any]:
        if not isinstance(value, dict):
            raise ValueError(f"Expected a JSON object for {field} in {path}")
        return value

    tasks = require_object(document.setdefault("tasks", {}), "tasks")
    profiles = require_object(document.get("hardware_baselines", {}), "hardware_baselines")
    # Check each merged task set before adding shared rows. Otherwise an ID-only
    # entry could hide a task missing from one of the hardware profiles.
    for profile in profiles.values() or (document,):
        require_object(profile, "hardware_baselines entry")
        overrides = require_object(profile.get("tasks", {}), "tasks")
        if set(tasks).union(overrides) != set(samples):
            raise ValueError(f"Recall tasks do not match shared sample IDs in {path}")
    for profile in (document, *profiles.values()):
        for name, task in profile.get("tasks", {}).items():
            if "sample_ids" in require_object(task, f"tasks.{name}"):
                raise ValueError(f"Cannot override shared Recall sample IDs in {path}")
    for task, rows in samples.items():
        tasks.setdefault(task, {})["sample_ids"] = rows
    return document


def default_recall_baseline(device: str) -> Path:
    """Select the platform's calibration independently of the shared sample IDs."""
    if device == "npu":
        return NPU_RECALL_BASELINE
    if device == "cuda":
        return GPU_RECALL_BASELINE
    raise ValueError(f"Unsupported Recall device: {device}")


def recall_baseline_path(device: str = "cuda") -> Path:
    default = default_recall_baseline(device)
    return Path(os.environ.get("V1_RECALL_BASELINE_FILE") or default).resolve()


def _read_seconds(path):
    value = int(path.read_text(encoding="utf-8"))
    if value < 0:
        raise ValueError(f"negative elapsed time in {path}")
    return value


def _check_ascend_graph(metrics, task):
    profile = metrics.get("graph_profile")
    runtime = metrics.get("graph_runtime") or {}
    provenance = metrics.get("runtime_provenance") or {}
    workers = runtime.get("decode_workers")
    captures = runtime.get("captured_shapes")
    runners = provenance.get("runner_classes")
    identities = provenance.get("worker_identities")
    if (
        profile
        != {
            "backend": "ascend_v2",
            "decode_batch_size": 4,
            "decode_width": 128,
            "prefill_graph_enabled": False,
        }
        or runtime.get("stats_api") != "ascend_v2"
        or not isinstance(provenance.get("accelerator"), str)
        or not provenance["accelerator"].strip()
        or not isinstance(runners, list)
        or not runners
        or not all(isinstance(runner, str) and runner for runner in runners)
        or not isinstance(workers, list)
        or not isinstance(captures, list)
        or len(workers) != len(runners)
        or len(captures) != len(runners)
        or not isinstance(identities, list)
        or len(identities) != len(runners)
        or any(
            not isinstance(identity, dict)
            or identity.get("runner") != runner
            or not isinstance(identity.get("device"), str)
            or "npu" not in identity["device"].lower()
            or identity.get("native_v2") is not True
            for runner, identity in zip(runners, identities)
        )
        or any(not isinstance(shapes, list) or [4, 128] not in shapes for shapes in captures)
        or any(
            worker != {"full_dispatches": 500, "expected": 500, "fallbacks": 0}
            for worker in workers
        )
        or metrics.get("batch_counts") != {"4": 250}
    ):
        raise ValueError(f"{task}: Ascend V2 B=4 Decode replay was not verified")


def _valid_cuda_captures(runtime, effective_budget):
    captures = runtime.get("captures")
    profiles = runtime.get("effective_profiles")
    if not captures or not profiles:
        return False
    if runtime.get("stats_api") != "native_v2":
        return all(any(width == 4 for _, width in worker) for worker in captures)

    # graph_delta records one profile and one list of FULL shapes per worker.
    if (
        type(effective_budget) is not int
        or not isinstance(captures, list)
        or not isinstance(profiles, list)
        or len(captures) != len(profiles)
    ):
        return False
    # Lengths are checked above. The Buildkite CPU agent runs Python before 3.10.
    for shapes, profile in zip(captures, profiles):
        if not isinstance(shapes, list) or not isinstance(profile, dict):
            return False
        runner = profile.get("runner")
        buckets = profile.get("buckets")
        if (
            not isinstance(runner, str)
            or not runner.strip()
            or not isinstance(buckets, list)
            or not all(type(bucket) is int for bucket in buckets)
            or not isinstance(profile.get("kv_bounds", {}), dict)
        ):
            return False
        for shape in shapes:
            if not isinstance(shape, list) or len(shape) != 2:
                return False
            tokens, width = shape
            if type(tokens) is not int or type(width) is not int:
                return False
            if not 0 < width <= tokens <= effective_budget:
                return False
        if not any(width == 4 for _, width in shapes):
            return False
        if buckets != sorted({tokens for tokens, _ in shapes}):
            return False
    return True


def _valid_recall(value):
    # JSON booleans compare equal to 0 and 1, but are not Recall measurements.
    return type(value) in (int, float) and 0 <= value <= 1


def _task_result(run_dir, task, device):
    files = list((run_dir / task).glob("*_bs4_1000.json"))
    if len(files) != 1:
        raise ValueError(f"{run_dir.name}/{task}: expected one B=4 1000-sample metrics file")
    metrics = json.loads(files[0].read_text(encoding="utf-8"))
    for key in ("constraint_workload_digest", "prompt_workload_digest"):
        digest = metrics.get(key)
        if (
            not isinstance(digest, str)
            or not digest.startswith("sha256:")
            or len(digest) != 71
            or any(char not in "0123456789abcdef" for char in digest[7:])
        ):
            raise ValueError(f"{run_dir.name}/{task}: missing or invalid {key}; rerun Recall")
    if (
        metrics.get("task") != task
        or metrics.get("total_samples") != 1000
        or metrics.get("batch_size") != 4
        or metrics.get("beam_width") != 128
        or metrics.get("temperature") != 0.6
        or len(metrics.get("sample_ids", [])) != 1000
        or not all(_valid_recall(metrics.get(key)) for key in ("recall@32", "pid_recall@32"))
        or not isinstance(metrics.get("elapsed_time"), (int, float))
        or not math.isfinite(metrics["elapsed_time"])
        or metrics["elapsed_time"] < 0
    ):
        raise ValueError(f"{run_dir.name}/{task}: incomplete or invalid accuracy result")
    keys = SHARED_KEYS if device == "npu" else IDENTITY_KEYS
    identity = {key: metrics[key] for key in keys if key != "engine_config"}
    identity["engine_config"] = {
        "max_model_len": metrics["engine_config"]["max_model_len"],
        "max_num_batched_tokens": metrics["engine_config"]["max_num_batched_tokens"],
    }
    policy = {
        key: metrics["engine_config"][key]
        for key in (
            "async_scheduling",
            "enable_prefix_caching",
            "enable_chunked_prefill",
            "max_num_seqs",
            "max_logprobs",
            "enforce_eager",
            "dtype",
            "seed",
        )
    }
    # Requested compilation settings cannot prove how the engine ran.
    effective_wrap = metrics.get("effective_ir_enable_torch_wrap")
    if device == "cuda" and not policy["enforce_eager"] and effective_wrap is not False:
        raise ValueError(
            f"{run_dir.name}/{task}: compiled CUDA OneRec requires "
            "effective_ir_enable_torch_wrap=false; rerun Recall"
        )
    graph_profile = metrics.get("graph_profile")
    graph_runtime = metrics.get("graph_runtime")
    effective_budget = metrics.get("effective_max_num_batched_tokens")
    if device == "npu":
        _check_ascend_graph(metrics, task)
    elif (
        not isinstance(graph_profile, dict)
        or set(graph_profile)
        != {
            "prefill_bucket_grid",
            "prefill_capture_num_reqs",
            "prefill_kv_bound",
            "v1_startup_capture_batch_size",
        }
        or not isinstance(graph_runtime, dict)
        or not _valid_cuda_captures(graph_runtime, effective_budget)
        or not isinstance(graph_runtime.get("dispatches"), dict)
        or graph_runtime["dispatches"].get("replay:4", 0)
        != graph_runtime.get("expected_b4_replays", -1)
        or graph_runtime.get("expected_b4_replays", 0) <= 0
        or any(
            key.startswith("fallback:4:") and count
            for key, count in graph_runtime.get("dispatches", {}).items()
        )
    ):
        raise ValueError(f"{run_dir.name}/{task}: B=4 graph execution was not verified")
    elif graph_runtime.get("stats_api") == "native_v2":
        # Cross-check the measured batches before scaling by the number of workers.
        batches = metrics["total_samples"] // metrics["batch_size"]
        counts = metrics.get("batch_counts")
        if counts != {"4": batches} or type(counts["4"]) is not int:
            raise ValueError(f"{run_dir.name}/{task}: expected {batches} B=4 batches")
        expected_replays = batches * len(graph_runtime["captures"])
        if graph_runtime["expected_b4_replays"] != expected_replays:
            raise ValueError(
                f"{run_dir.name}/{task}: expected {expected_replays} B=4 graph replays, "
                f"got {graph_runtime['expected_b4_replays']}"
            )
    if (
        graph_runtime.get("stats_api") in ("native_v2", "ascend_v2")
        and effective_budget != identity["engine_config"]["max_num_batched_tokens"]
    ):
        raise ValueError(f"{run_dir.name}/{task}: effective V2 engine token budget differs")
    return {
        "recall@32": metrics["recall@32"],
        "pid_recall@32": metrics["pid_recall@32"],
        "inference_seconds": metrics["elapsed_time"],
        "task_work_seconds": _read_seconds(run_dir / task / "wall_seconds.txt"),
        "commit": metrics.get("commit"),
        "identity": identity,
        "runtime_identities": {
            key: metrics[key] for key in ("artifact_digest", "tokenizer_digest")
        },
        "graph_profile": graph_profile,
        "graph_runtime": graph_runtime,
        "effective_max_num_batched_tokens": effective_budget,
        "effective_ir_enable_torch_wrap": effective_wrap,
        "engine_policy": policy,
        "runtime_provenance": metrics.get("runtime_provenance"),
    }


def _stats(values, scale=1):
    return {
        "min": min(values) * scale,
        "median": statistics.median(values) * scale,
        "max": max(values) * scale,
        "mean": statistics.mean(values) * scale,
        "range": (max(values) - min(values)) * scale,
        "sample_stddev": (statistics.stdev(values) if len(values) > 1 else 0.0) * scale,
        "max_abs_deviation_from_median": max(
            abs(value - statistics.median(values)) for value in values
        )
        * scale,
    }


def _select_recall_baseline(document, accelerator):
    """Adapt the Recall schema to the shared hardware baseline selector."""
    schema = document.get("schema_version")
    if type(schema) is int and schema == 2:
        selected, name = select_hardware_baseline(document, accelerator)
    elif type(schema) is int and schema == 1:
        name = (document.get("runtime_provenance") or {}).get("accelerator")
        selected, name = select_hardware_baseline(
            {"hardware_baselines": {name: document}}, accelerator
        )
    else:
        raise ValueError("Unsupported Recall baseline schema")
    recorded = (selected.get("runtime_provenance") or {}).get("accelerator")
    if (
        not isinstance(recorded, str)
        or recorded.strip().casefold() != accelerator.strip().casefold()
    ):
        raise ValueError(f"Recall baseline does not match accelerator {accelerator!r}")
    selected["schema_version"] = 1
    return selected, name


def _ascend_identity(expected):
    """Apply the Ascend scheduler's 128-token alignment to a portable reference."""
    config = expected["engine_config"]
    budget = ((config["max_num_batched_tokens"] + 127) // 128) * 128
    return {**expected, "engine_config": {**config, "max_num_batched_tokens": budget}}


def _check_ascend_inputs(candidate, workload):
    """Compare portable inputs with the committed workload using Ascend alignment."""
    for key in ("batch_size", "beam_width", "temperature", "sample_count_per_task"):
        if candidate[key] != workload.get(key):
            raise ValueError(f"fixed Recall input differs: {key}")
    if candidate["engine_policy"] != workload["engine_policy"]:
        raise ValueError("NPU Recall engine policy differs from the fixed workload")
    for task in candidate["tasks"]:
        expected = _ascend_identity(workload["tasks"][task])
        for key in SHARED_KEYS:
            if candidate["tasks"][task][key] != expected[key]:
                raise ValueError(f"{task}: fixed Recall input differs: {key}")


def _check_baseline_groups(baseline):
    if baseline.get("execution_groups") != [list(group) for group in GROUPS.values()]:
        raise ValueError("invalid B=4 1000-sample Recall baseline: execution_groups")


def recall_floors(baseline, candidate, *, keys=IDENTITY_KEYS, prefill_bucket_grid=None, tier=None):
    """Validate workload identity and calibration before using any SID floors."""
    graph_profile = baseline.get("graph_profile")
    if prefill_bucket_grid is not None and isinstance(graph_profile, dict):
        graph_profile = {**graph_profile, "prefill_bucket_grid": prefill_bucket_grid}
    if isinstance(graph_profile, dict) and "prefill_bucket_grid" in graph_profile:
        expected_grid = graph_profile["prefill_bucket_grid"]
        recorded_grid = candidate["graph_profile"].get("prefill_bucket_grid")
        if recorded_grid != expected_grid:
            raise ValueError(
                "CUDA Prefill grid mismatch. Check V1_RECALL_PREFILL_TOKEN_BUCKETS "
                f"against the original job. Recorded {recorded_grid!r}, expected {expected_grid!r}."
            )
    _check_baseline_groups(baseline)
    if (
        baseline.get("schema_version") != 1
        or baseline.get("batch_size") != 4
        or baseline.get("beam_width") != 128
        or baseline.get("temperature") != 0.6
        or baseline.get("sample_count_per_task") != 1000
        or candidate["execution_groups"] != [list(group) for group in recall_groups(tier).values()]
        or set(candidate["tasks"]) != set(TASKS if tier is None else TIER_TASKS[tier])
        or graph_profile != candidate["graph_profile"]
        or baseline.get("engine_policy") != candidate["engine_policy"]
        or set(baseline.get("tasks", {})) != set(TASKS)
    ):
        raise ValueError("invalid B=4 1000-sample Recall baseline")
    floors, calibration_repeats = _calibrated_sid_floors(baseline)
    for task, measured in candidate["tasks"].items():
        expected = baseline["tasks"][task]
        if prefill_bucket_grid is not None:
            expected = {**expected, "prefill_graph_buckets": prefill_bucket_grid}
        for key in keys:
            if measured[key] != expected.get(key):
                raise ValueError(f"{task}: baseline input differs: {key}")
    return {task: floors[task] for task in candidate["tasks"]}, calibration_repeats


def _calibrated_sid_floors(baseline):
    """Apply the same calibration checks and task overrides to each profile."""
    calibration = baseline.get("calibration_sid_recall32")
    if not isinstance(calibration, dict) or set(calibration) != set(TASKS):
        raise ValueError("baseline must contain SID calibration results for every task")
    source_ci = baseline.get("source_ci", {})
    if not isinstance(source_ci, dict):
        raise ValueError("baseline source_ci must be an object")
    # Legacy baselines without provenance used ten measurements. New
    # calibrations declare their actual count; never duplicate samples.
    calibration_repeats = source_ci.get("calibration_repeats", 10)
    if type(calibration_repeats) is not int or calibration_repeats < 3:
        raise ValueError("baseline must declare at least three calibration measurements")
    floor_overrides = baseline.get("sid_recall32_floor_overrides", {})
    if not isinstance(floor_overrides, dict) or any(
        task not in TASKS or not _valid_recall(floor) for task, floor in floor_overrides.items()
    ):
        raise ValueError("invalid SID Recall@32 floor overrides")
    floors = {}
    for task in TASKS:
        expected = baseline["tasks"][task]
        # PID is required for the diagnostic summary, but only SID has a floor.
        if not _valid_recall(expected.get("pid_recall@32")):
            raise ValueError(f"{task}: missing or invalid baseline pid_recall@32")
        values = calibration[task]
        if (
            not isinstance(values, list)
            or len(values) != calibration_repeats
            or not all(_valid_recall(value) for value in values)
            or not _valid_recall(expected.get("recall@32"))
            or values[0] != expected["recall@32"]
        ):
            raise ValueError(f"{task}: invalid historical SID calibration")
        floors[task] = floor_overrides.get(task, min(values))
    return floors, calibration_repeats


def _l4_diagnostic(candidate, variability):
    """Compare matched inputs after the Ascend verdict, without changing it."""
    try:
        l4, _ = _select_recall_baseline(read_recall_baseline(GPU_RECALL_BASELINE), "NVIDIA L4")
        _check_baseline_groups(l4)
        _check_ascend_inputs(candidate, l4)
        floors, _ = _calibrated_sid_floors(l4)
    except (OSError, ValueError, TypeError, KeyError, AttributeError) as error:
        return {"unavailable": str(error)}
    return {
        task: {
            "sid_floor": floors[task],
            "delta_pp": stats["sid_recall32_pp"]["median"] - 100 * floors[task],
        }
        for task, stats in variability.items()
    }


def recall_verdict(values, floor):
    """Apply screening and confirmation to one task in measurement order."""
    if values[0] >= floor:
        return "PASS"
    if len(values) < 3:
        return "PENDING"
    return "FAIL" if all(value < floor for value in values[:3]) else "PASS"


def check_run_commit(run, commit):
    """Require each task to identify the revision recorded in commit.txt."""
    if not commit:
        raise ValueError("Empty results commit in commit.txt")
    for task in run["tasks"]:
        recorded = run["tasks"][task]["commit"]
        if recorded != commit:
            raise ValueError(
                f"run {run['number']}/{task}: metrics commit {recorded!r} does not match "
                f"the results commit {commit!r}"
            )


def has_ready_graph_stats(runs, device):
    """Check every task, including confirmation runs, against the native runner."""
    expected_api = "ascend_v2" if device == "npu" else "native_v2"
    return all(
        run["tasks"][task]["graph_runtime"].get("stats_api") == expected_api
        for run in runs
        for task in run["tasks"]
    )


def summarize(
    root,
    repeats,
    baseline_path=None,
    *,
    prefill_bucket_grid=None,
    device="cuda",
    workload=None,
    tier=None,
):
    if device not in ("cuda", "npu"):
        raise ValueError(f"Unsupported Recall device: {device}")
    npu = device == "npu"
    if npu:
        if prefill_bucket_grid is not None:
            raise ValueError("Ascend Recall does not accept a CUDA bucket override")
        if baseline_path is None:
            baseline_path = recall_baseline_path(device)
    selected = TASKS if tier is None else TIER_TASKS[tier]
    groups = recall_groups(tier)
    keys = SHARED_KEYS if npu else IDENTITY_KEYS
    if repeats <= 0:
        raise ValueError("repeats must be positive")
    candidate = {
        "schema_version": 1,
        "commit": (root / "commit.txt").read_text(encoding="utf-8").strip(),
        "metric_scale": "fraction",
        "sample_selection": "pandas sample(n=1000, random_state=42) on source row IDs",
        "batch_size": 4,
        "beam_width": 128,
        "temperature": 0.6,
        "sample_count_per_task": 1000,
        "execution_groups": [list(tasks) for tasks in groups.values()],
        "graph_profile": None,
        "engine_policy": None,
        "runtime_provenance": None,
        "tasks": {},
    }
    runs = []
    for index in range(1, repeats + 1):
        run_dir = root / "runs" / f"run-{index:02d}"
        if tier is not None:
            measured = {p.name for p in run_dir.iterdir() if p.is_dir() and p.name != "groups"}
            if measured != set(selected):
                raise ValueError(f"{run_dir.name}: expected {tier} Recall tasks {selected}")
        run = {
            "number": index,
            "wall_seconds": _read_seconds(run_dir / "total_wall_seconds.txt"),
            "sid_group_wall_seconds": _read_seconds(
                run_dir / "groups" / "sid2pid" / "wall_seconds.txt"
            ),
            "product_group_wall_seconds": _read_seconds(
                run_dir / "groups" / "sid2iid" / "wall_seconds.txt"
            )
            if "sid2iid" in groups
            else None,
            "tasks": {task: _task_result(run_dir, task, device) for task in selected},
        }
        if baseline_path is not None:
            check_run_commit(run, candidate["commit"])
        if index == 1:
            candidate["graph_profile"] = run["tasks"][selected[0]]["graph_profile"]
            candidate["engine_policy"] = run["tasks"][selected[0]]["engine_policy"]
            candidate["runtime_provenance"] = run["tasks"][selected[0]]["runtime_provenance"]
            candidate["tasks"] = {
                task: {
                    "recall@32": run["tasks"][task]["recall@32"],
                    "pid_recall@32": run["tasks"][task]["pid_recall@32"],
                    **run["tasks"][task]["identity"],
                    **run["tasks"][task]["runtime_identities"],
                }
                for task in selected
            }
        else:
            for task in selected:
                for key in keys:
                    if run["tasks"][task]["identity"][key] != candidate["tasks"][task][key]:
                        raise ValueError(f"run {index}/{task}: input differs from run 1: {key}")
        for task in selected:
            if (
                run["tasks"][task]["graph_profile"] != candidate["graph_profile"]
                or run["tasks"][task]["engine_policy"] != candidate["engine_policy"]
                or run["tasks"][task]["runtime_provenance"] != candidate["runtime_provenance"]
            ):
                raise ValueError(f"run {index}/{task}: graph, engine, or runtime profile differs")
        runs.append(run)

    variability = {
        task: {
            "sid_recall32_pp": _stats([run["tasks"][task]["recall@32"] for run in runs], scale=100),
            "pid_recall32_pp": _stats(
                [run["tasks"][task]["pid_recall@32"] for run in runs], scale=100
            ),
        }
        for task in selected
    }
    total_times = _stats([run["wall_seconds"] for run in runs])
    failures = []
    baseline = None
    floors = None
    calibration_repeats = None
    baseline_hardware = None
    suspected_tasks = []
    if baseline_path is not None:
        document = read_recall_baseline(baseline_path)
        accelerator = (candidate["runtime_provenance"] or {}).get("accelerator")
        baseline, baseline_hardware = _select_recall_baseline(document, accelerator)
        if npu:
            # A custom calibration must still use the committed Ascend inputs.
            if workload is None and Path(baseline_path).resolve() != NPU_RECALL_BASELINE:
                workload = read_recall_baseline(NPU_RECALL_BASELINE)
            if workload is not None:
                _check_ascend_inputs(candidate, workload)
        floors, calibration_repeats = recall_floors(
            baseline,
            candidate,
            keys=keys,
            prefill_bucket_grid=prefill_bucket_grid,
            tier=tier,
        )
        for task in selected:
            values = [run["tasks"][task]["recall@32"] for run in runs]
            if values[0] < floors[task]:
                suspected_tasks.append(task)
            if recall_verdict(values, floors[task]) == "FAIL":
                failures.append(
                    f"{task}: SID Recall@32 below committed baseline "
                    f"{floors[task]:.4%} in all three measurements"
                )
    confirmation_required = bool(suspected_tasks) and repeats < 3
    result = {
        "schema_version": 1,
        "repeat_count": repeats,
        "tier": tier,
        "device": device,
        "first_run_baseline_candidate": "b4_baseline_candidate.json",
        "runs": runs,
        "total_wall_seconds": _read_seconds(root / "total_wall_seconds.txt"),
        "per_run_wall_seconds": total_times,
        "task_variability": variability,
        "baseline_file": str(baseline_path) if baseline_path is not None else None,
        "baseline_hardware": baseline_hardware,
        "baseline_sid_recall32_floors": floors,
        "baseline_calibration_repeats": calibration_repeats,
        "suspected_tasks": suspected_tasks,
        "confirmation_required": confirmation_required,
        "confirmation_runs": 3 if baseline is not None else None,
        "baseline_failures": failures,
    }
    uses_native_v2 = not npu and has_ready_graph_stats(runs, device)
    runner_label = "ModelRunner V2" if uses_native_v2 else "ModelRunner V1"
    if npu:
        runner_label = "Ascend ModelRunner V2"
    lines = [
        f"## {runner_label} B=4 OneRec Recall@32: {repeats} "
        f"{'run' if repeats == 1 else 'runs'} × {len(selected)} "
        f"{'task' if len(selected) == 1 else 'tasks'} × 1000 samples",
        "",
        "Each run starts a fresh engine per mapping, uses the same fixed samples, and includes "
        "model initialization, constraint artifact construction and graph capture in "
        "its wall time. Model download and source-catalog generation happen outside "
        "these timings.",
        "",
        (
            "The candidate file records the initial measurement. No Recall floor is configured."
            if baseline_path is None
            else "The SID floor defaults to each task's minimum Recall@32 "
            f"from {calibration_repeats} calibration measurements on fixed samples. "
            "A hardware profile can set an explicit task floor. A result below the effective "
            "floor triggers two fresh confirmation runs. The gate fails only if all three "
            "measurements for the same task are below that floor."
        ),
        "",
    ]
    if npu:
        lines.extend(
            (
                "Verified 250 B=4 batches and 500 FULL Decode replays per worker and task "
                "with zero Decode fallbacks. Prefill replay is outside this check.",
                "",
            )
        )
    if uses_native_v2:
        lines.extend(
            (
                "### Effective ModelRunner V2 graph profile",
                "",
                "The calibration measurements used ModelRunner V1. This run records "
                "native V2 FULL replays and matches the calibrated scheduler token budget. "
                "Requested buckets above that budget are clamped to the V1 effective boundary.",
                "",
                "| Task | Effective scheduler token budget | Largest captured FULL B=4 bucket |",
                "| --- | ---: | ---: |",
            )
        )
        for task in selected:
            item = runs[0]["tasks"][task]
            largest = max(
                tokens
                for worker in item["graph_runtime"]["captures"]
                for tokens, batch in worker
                if batch == 4
            )
            lines.append(f"| {task} | {item['effective_max_num_batched_tokens']} | {largest} |")
        lines.append("")
    if baseline is not None:
        hardware_label = "NPU model" if npu else "GPU model"
        lines.extend(
            (
                f"{hardware_label}: {candidate['runtime_provenance']['accelerator']}. "
                f"Selected baseline: {baseline_hardware}.",
                "",
                "### Accuracy compared with the committed baseline",
                "",
                "Current values are medians across the available measurements "
                "(one measurement when there is one run). Delta = current - "
                "baseline, in percentage points. Only the SID baseline is gated; "
                "the PID baseline is a fixed reference for comparison.",
                "",
                "| Task | SID baseline | Current SID | Delta SID (pp) | "
                "PID baseline | Current PID | Delta PID (pp) |",
                "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
            )
        )
        for task in selected:
            sid_baseline = floors[task]
            sid_current = statistics.median(run["tasks"][task]["recall@32"] for run in runs)
            pid_baseline = baseline["tasks"][task]["pid_recall@32"]
            pid_current = statistics.median(run["tasks"][task]["pid_recall@32"] for run in runs)
            lines.append(
                f"| {task} | {sid_baseline:.4%} | {sid_current:.4%} | "
                f"{(sid_current - sid_baseline) * 100:+.4f} | {pid_baseline:.4%} | "
                f"{pid_current:.4%} | {(pid_current - pid_baseline) * 100:+.4f} |"
            )
    if npu:
        diagnostic = _l4_diagnostic(candidate, variability)
        result["nvidia_l4_diagnostic"] = diagnostic
        lines.extend(["", "### NVIDIA L4 comparison (diagnostic only)", ""])
        if "unavailable" in diagnostic:
            lines.append(f"Comparison unavailable: {diagnostic['unavailable']}")
        else:
            lines.extend(
                [
                    "| Task | NVIDIA L4 SID floor | Ascend median minus L4 floor (pp) |",
                    "| --- | ---: | ---: |",
                ]
            )
            for task, row in diagnostic.items():
                lines.append(f"| {task} | {row['sid_floor']:.4%} | {row['delta_pp']:+.4f} |")
    columns = {"Wall s": "wall_seconds", "Shared SID group s": "sid_group_wall_seconds"}
    if "sid2iid" in groups:
        columns["Product group s"] = "product_group_wall_seconds"
    if repeats > 1:
        columns = {"Run": "number", **columns}
    lines.extend(["", "| " + " | ".join(columns) + " |", "| ---: " * len(columns) + "|"])
    for run in runs:
        lines.append("| " + " | ".join(str(run[key]) for key in columns.values()) + " |")
    if repeats > 1:
        lines.extend(
            (
                "",
                "| Task | SID min | SID median | SID max | SID range (pp) | "
                "SID sample SD (pp) | PID range (pp) |",
                "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
            )
        )
        for task in selected:
            sid = variability[task]["sid_recall32_pp"]
            pid = variability[task]["pid_recall32_pp"]
            lines.append(
                f"| {task} | {sid['min']:.4f}% | {sid['median']:.4f}% | "
                f"{sid['max']:.4f}% | {sid['range']:.4f} | "
                f"{sid['sample_stddev']:.4f} | {pid['range']:.4f} |"
            )
    single_baseline = baseline is not None and repeats == 1
    if single_baseline:
        lines.extend(
            (
                "",
                "### Task timing",
                "",
                "| Task | Inference s | Task work s |",
                "| --- | ---: | ---: |",
            )
        )
    else:
        lines.extend(
            ("", "| Task | Run | SID Recall@32 | PID Recall@32 | Inference s | Task work s |")
        )
        lines.append("| --- | ---: | ---: | ---: | ---: | ---: |")
    for task in selected:
        for run in runs:
            item = run["tasks"][task]
            if single_baseline:
                lines.append(
                    f"| {task} | {item['inference_seconds']:.1f} | {item['task_work_seconds']} |"
                )
            else:
                lines.append(
                    f"| {task} | {run['number']} | {item['recall@32']:.4%} | "
                    f"{item['pid_recall@32']:.4%} | {item['inference_seconds']:.1f} | "
                    f"{item['task_work_seconds']} |"
                )
    lines.append("")
    if repeats > 1:
        lines.append(
            f"Per-repeat wall time: min {total_times['min']:.0f} s, "
            f"median {total_times['median']:.1f} s, max {total_times['max']:.0f} s, "
            f"sample SD {total_times['sample_stddev']:.1f} s."
        )
    lines.append(
        f"Total wall time: {result['total_wall_seconds']} s."
        if repeats == 1
        else f"All {repeats} repeats wall time: {result['total_wall_seconds']} s."
    )
    if repeats > 1:
        lines.append(
            "This variation is on one fixed 1000-sample set; it does not estimate "
            "uncertainty relative to the full test sets."
        )
    if baseline_path is not None:
        status = (
            "FAILED" if failures else "pending confirmation" if confirmation_required else "passed"
        )
        lines.append(f"Baseline check: {status}.")
        if confirmation_required:
            lines.append("Confirmation needed for: " + ", ".join(suspected_tasks) + ".")
    if failures:
        lines.extend(("", *[f"- {failure}" for failure in failures]))
    return candidate, result, "\n".join(lines) + "\n", failures


def write_summary(
    root,
    repeats,
    baseline_path=None,
    *,
    prefill_bucket_grid=None,
    device="cuda",
    workload=None,
    tier=None,
    publish=True,
):
    """Validate the completed runs and optionally publish their comparison."""
    candidate, result, summary, failures = summarize(
        root,
        repeats,
        baseline_path,
        prefill_bucket_grid=prefill_bucket_grid,
        device=device,
        workload=workload,
        tier=tier,
    )
    # CI, local pytest and offline replay must validate every repeat before
    # publishing a verdict. Historical calibration analysis uses summarize().
    if result["baseline_file"] is not None and not has_ready_graph_stats(result["runs"], device):
        raise ValueError("Recall gate requires native ModelRunner V2 graph statistics")
    if not publish:
        return result, failures
    write_json(root / "b4_baseline_candidate.json", candidate)
    write_json(root / "b4_repeat_summary.json", result)
    (root / "b4_repeat_summary.md").write_text(summary, encoding="utf-8")
    print(summary, flush=True)
    if path := os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(path, "a", encoding="utf-8") as stream:
            stream.write(summary)
    return result, failures


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cuda", "npu"), default="cuda")
    parser.add_argument("--tier", choices=TIER_TASKS, help="Omit for a five-task recording")
    parser.add_argument("--result-dir", type=Path, required=True)
    parser.add_argument("--repeats", type=int, required=True)
    args = parser.parse_args()
    baseline_path = recall_baseline_path(args.device)
    if not baseline_path.is_file():
        raise SystemExit(f"Missing Recall baseline: {baseline_path}")
    bucket_grid = None
    if args.device == "cuda":
        bucket_grid = (
            ",".join(os.environ.get("V1_RECALL_PREFILL_TOKEN_BUCKETS", "").split()) or None
        )
    if args.repeats == 2:
        parser.error("A configured Recall gate requires one screening run or at least three runs")
    result, failures = write_summary(
        args.result_dir,
        args.repeats,
        baseline_path,
        prefill_bucket_grid=bucket_grid,
        device=args.device,
        tier=args.tier,
    )
    if failures:
        raise SystemExit("Recall gate failed: " + "; ".join(failures))
    if result["confirmation_required"]:
        print(
            "Recall result needs confirmation: " + ", ".join(result["suspected_tasks"]),
            file=sys.stderr,
        )
        raise SystemExit(2)


if __name__ == "__main__":
    main()
