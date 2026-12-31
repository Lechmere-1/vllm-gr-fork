# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Weekly full-split OneRec Recall@32 gate. Do not reuse the sampled L4 workload."""

from __future__ import annotations

import hashlib
import os
import subprocess
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Literal

import pytest

from benchmarks.beam_search.compare_recall_baseline import default_recall_baseline
from tests.e2e.beam_recall_gate import _model_snapshot, _run_logged
from tests.e2e.beam_search_recall_full import (
    GROUPS,
    ITEM_MAPPING,
    METRICS,
    MODES,
    SETTINGS,
    SHARDS,
    groups_for_shard,
)
from tests.helpers.baseline import get_baseline_path, read_baseline
from tests.helpers.paths import REPO_ROOT
from tests.helpers.result import read_json, write_json

BASELINES = {
    "cuda": get_baseline_path("beam_search_recall_accuracy_full_gpu.json"),
    "npu": get_baseline_path("beam_search_recall_accuracy_full_npu.json"),
}
MAX_DROP_PP = 0.1
DROP_TOLERANCE_PP = 1e-12
WORKLOAD_FIELDS = (
    "schema_version",
    "sample_selection",
    "metric_scale",
    "model",
    "model_revision",
    "dataset",
    "dataset_revision",
    "modelscope_revision",
    "item_mapping",
    "item_mapping_digests",
    "constraint_workload_digests",
)


def _require_assertions() -> None:
    # This helper is imported outside pytest's assertion rewriting, including for replay.
    if not __debug__:
        raise RuntimeError(
            "Full Recall requires Python assertions. Remove -O or -OO and unset PYTHONOPTIMIZE."
        )


def _parallel_shard() -> int | None:
    if os.environ.get("V1_FULL_RECALL_SHARDED") != "1":
        return None
    index = os.environ.get("BUILDKITE_PARALLEL_JOB", "")
    count = os.environ.get("BUILDKITE_PARALLEL_JOB_COUNT")
    if count != str(len(SHARDS)) or index not in {str(i) for i in range(len(SHARDS))}:
        pytest.fail(f"Invalid full Recall parallel job {index!r} of {count!r}")
    return int(index)


def _reference(device: Literal["cuda", "npu"]) -> dict[str, Any]:
    reference: dict[str, Any] = read_baseline(BASELINES[device])
    if device == "npu":
        # Check the full workload before selecting a shard. Scores and runtime are device-specific.
        cuda = read_baseline(BASELINES["cuda"])
        for field in (*WORKLOAD_FIELDS, "settings"):
            assert reference[field] == cuda[field], f"Full Recall baselines differ: {field}"
        tasks = reference["tasks"]
        assert tasks.keys() == cuda["tasks"].keys(), "Full Recall baselines differ: tasks"
        for task, row in cuda["tasks"].items():
            for field in ("sample_count", "item_type", "prompt_workload_digest"):
                assert tasks[task][field] == row[field], (
                    f"Full Recall baselines differ: tasks.{task}.{field}"
                )
    return reference


def _snapshots(
    reference: dict[str, Any], device: Literal["cuda", "npu"], shard: int | None = None
) -> tuple[Path, Path]:
    from huggingface_hub import snapshot_download

    model, _ = _model_snapshot(expected=(reference["model"], reference["model_revision"]))
    groups = groups_for_shard(shard)
    splits = {task: f"{task}/{task}_test.parquet" for tasks in groups.values() for task in tasks}
    catalogs = [f"sid2{kind.lower()}.json" for kind in groups]
    dataset = snapshot_download(
        repo_id=reference["dataset"],
        repo_type="dataset",
        revision=reference["dataset_revision"],
        allow_patterns=[f"benchmark_data/{path}" for path in [*splits.values(), *catalogs]],
    )
    data = Path(dataset) / "benchmark_data"
    # The sampled gate pins each complete Parquet file before selecting rows.
    sources = read_baseline(default_recall_baseline(device))["tasks"]
    for task, relative in splits.items():
        expected = sources[task]["source_sha256"]
        with (data / relative).open("rb") as stream:
            actual = hashlib.file_digest(stream, "sha256").hexdigest()
        if actual != expected:
            pytest.fail(f"{relative} SHA256 mismatch: expected {expected}, got {actual}")
    return model, data


def _worker_log(output: Path, kind: str, mode: str) -> Path:
    return output / f"{kind.lower()}-{mode}.log"


def _measure(
    reference: dict[str, Any],
    work: Path,
    output: Path,
    device: Literal["cuda", "npu"],
    shard: int | None = None,
) -> dict[str, Any]:
    model, data = _snapshots(reference, device, shard)
    # The mirror revision identifies the same benchmark files used in calibration.
    result = {
        key: reference[key]
        for key in (
            "model",
            "model_revision",
            "dataset",
            "dataset_revision",
            "modelscope_revision",
        )
    }
    result.update(
        schema_version=1,
        metric_scale="fraction",
        sample_selection="full test split",
        item_mapping=ITEM_MAPPING,
        item_mapping_digests={},
        vllm_gr_commit=subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, text=True
        ).strip(),
        constraint_table_digests={},
        constraint_workload_digests={},
        tasks={},
    )
    env = {
        **os.environ,
        "VLLM_GR_TARGET_DEVICE": device,
        "VLLM_ENABLE_V1_MULTIPROCESSING": "0",
        "PYTHONUNBUFFERED": "1",
    }
    env.pop("VLLM_USE_V2_MODEL_RUNNER", None)
    for kind, tasks in groups_for_shard(shard).items():
        for mode in MODES:
            log = _worker_log(output, kind, mode)
            name = log.stem
            part = work / f"{name}.json"
            _run_logged(
                [
                    sys.executable,
                    "-m",
                    "tests.e2e.beam_search_recall_full",
                    "--device",
                    device,
                    *(["--shard", str(shard)] if shard is not None else []),
                    str(model),
                    str(data),
                    kind,
                    mode,
                    str(part),
                ],
                env,
                log,
            )
            group = read_json(part)
            expected_mode = "table" if mode == "constrained" else "none"
            assert group["constraint_mode"] == expected_mode, f"{name}: wrong constraint mode"
            # The compiled constraint table identifies legal SIDs, but item
            # Recall also depends on which PID or IID each SID resolves to.
            mapping = result["item_mapping_digests"].setdefault(kind, group["item_mapping_digest"])
            assert mapping == group["item_mapping_digest"], f"{kind}: modes differ in item mapping"
            settings = result.setdefault("settings", group["settings"])
            assert settings == group["settings"] == SETTINGS, f"{name}: inconsistent settings"
            runtime = result.setdefault("runtime", group["runtime"])
            assert runtime == group["runtime"], "Inconsistent runtime across Recall measurements"
            if mode == "constrained":
                digests = group["digests"]
                result["constraint_table_digests"][kind] = {
                    "artifact": digests["artifact"],
                    "tokenizer": digests["tokenizer"],
                }
                result["constraint_workload_digests"][kind] = digests["workload"]
            assert set(group["tasks"]) == set(tasks)
            for task in tasks:
                measured = group["tasks"][task]
                row = result["tasks"].setdefault(task, {"item_type": kind})
                count = measured["sample_count"]
                mode_count = row.setdefault("sample_count", count)
                assert mode_count == count, f"{task}: modes differ in size"
                digest = row.setdefault(
                    "prompt_workload_digest", measured["prompt_workload_digest"]
                )
                assert digest == measured["prompt_workload_digest"], (
                    f"{task}: modes differ in ordered prompts"
                )
                row[mode] = measured["metrics"]
    return result


def _check_result(path: Path, device: Literal["cuda", "npu"], shard: int | None = None) -> None:
    _require_assertions()
    expected, actual = _reference(device), read_json(path)
    assert actual.keys() == expected.keys()
    # Select expected tasks and catalog digests from the job assignment, never the result.
    groups = groups_for_shard(shard)
    for field in WORKLOAD_FIELDS:
        target = expected[field]
        if shard is not None and field in ("item_mapping_digests", "constraint_workload_digests"):
            target = {kind: target[kind] for kind in groups}
        assert actual[field] == target, f"Full Recall workload mismatch: {field}"
    runtime = actual["runtime"]
    for key in ("dtype", "entrypoint"):
        assert runtime[key] == expected["runtime"][key], f"Runtime mismatch: {key}"
    assert 0 < runtime["gpu_memory_utilization"] < 1
    # Whole-file artifact digests embed runtime tokenizer metadata and may
    # differ across environments; retain them for diagnostics only.
    assert actual["constraint_table_digests"].keys() == groups.keys()
    for kind, digests in actual["constraint_table_digests"].items():
        assert digests.keys() == {"artifact", "tokenizer"}, f"constraint digests for {kind}"
        assert all(
            isinstance(value, str) and value.startswith("sha256:") and len(value) == 71
            for value in digests.values()
        ), f"invalid constraint digests for {kind}"
    if device == "cuda":
        cuda = runtime.get("cuda")
        assert isinstance(cuda, str) and cuda.strip() and "torch_npu" not in runtime, (
            "CUDA results require a CUDA version and no NPU runtime"
        )
    else:
        torch_npu = runtime.get("torch_npu")
        assert isinstance(torch_npu, str) and torch_npu.strip() and "cuda" not in runtime, (
            "Ascend results require a torch_npu version and no CUDA runtime"
        )
        workers = runtime["worker_identities"]
        assert workers and all(
            worker["native_v2"] is True and "npu" in worker["device"].lower() for worker in workers
        ), "Ascend requires native V2 workers"
    assert actual["settings"] == expected["settings"] == SETTINGS
    tasks = {task: kind for kind, names in groups.items() for task in names}
    assert expected["tasks"].keys() == {task for names in GROUPS.values() for task in names}
    assert actual["tasks"].keys() == tasks.keys(), f"Expected full Recall tasks: {sorted(tasks)}"
    failures: list[str] = []
    for task, kind in tasks.items():
        row, baseline_row = actual["tasks"][task], expected["tasks"][task]
        assert (
            row.keys()
            == baseline_row.keys()
            == {
                "sample_count",
                "item_type",
                "prompt_workload_digest",
                *MODES,
            }
        )
        assert row["item_type"] == baseline_row["item_type"] == kind
        assert row["sample_count"] == baseline_row["sample_count"] > 0, f"{task}: incomplete split"
        assert row["prompt_workload_digest"] == baseline_row["prompt_workload_digest"], (
            f"tasks.{task}.prompt_workload_digest: ordered prompts differ from the baseline"
        )
        for mode in MODES:
            assert row[mode].keys() == baseline_row[mode].keys() == set(METRICS)
            for metric in METRICS:
                key = f"tasks.{task}.{mode}.{metric}"
                measured, baseline_score = row[mode][metric], baseline_row[mode][metric]
                # JSON booleans compare equal to 0 and 1.
                assert type(baseline_score) in (int, float) and 0 < baseline_score <= 1, (
                    f"{key}: invalid Recall baseline"
                )
                assert type(measured) in (int, float) and 0 <= measured <= 1, (
                    f"{key}: invalid Recall"
                )
                drop_pp = (baseline_score - measured) * 100
                if drop_pp >= MAX_DROP_PP - DROP_TOLERANCE_PP:
                    failures.append(
                        f"{key}: measured={measured:.10g}, baseline={baseline_score:.10g}, "
                        f"drop={drop_pp:.6f} percentage points"
                    )
    if failures:
        raise AssertionError(
            f"Recall dropped by {MAX_DROP_PP:g} percentage points or more:\n" + "\n".join(failures)
        )


@contextmanager
def _claim_output(output: Path) -> Iterator[None]:
    output.mkdir(parents=True, exist_ok=True)
    lock = output / ".full-recall.lock"
    try:
        lock.touch(exist_ok=False)
    except FileExistsError:
        pytest.fail(
            f"Full Recall output directory already in use: {output}. Use a fresh directory."
        )
    try:
        yield
    finally:
        lock.unlink()


def run_full_recall(tmp_path: Path, *, device: Literal["cuda", "npu"]) -> None:
    if not (directory := os.environ.get("V1_FULL_RECALL_OUTPUT_DIR", "")):
        pytest.skip("Set V1_FULL_RECALL_OUTPUT_DIR to run the full OneRec gate")
    _require_assertions()
    baseline = BASELINES[device]
    if not baseline.is_file():
        pytest.fail(f"Missing full Recall baseline: {baseline}")
    shard = _parallel_shard()
    output = Path(directory).resolve()
    if shard is not None:
        output = output / f"shard-{shard}"
        print(f"Full Recall shard {shard}: {groups_for_shard(shard)}", flush=True)
    with _claim_output(output):
        path = output / baseline.name
        if path.exists():
            pytest.fail(f"Refusing to overwrite an existing result or baseline: {path}")
        # A failed run can leave worker logs without a final result.
        for kind in groups_for_shard(shard):
            for mode in MODES:
                log = _worker_log(output, kind, mode)
                if log.exists():
                    pytest.fail(f"Refusing to overwrite an existing worker log: {log}")
        result = _measure(_reference(device), tmp_path, output, device, shard)
        # Preserve the measured artifact even when the subsequent comparison fails.
        write_json(path, result)
        print(f"Full Recall result: {path}")
        _check_result(path, device, shard)
