# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""CPU checks for repeated OneRec accuracy-gate aggregation."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from benchmarks.beam_search.compare_recall_baseline import (
    GPU_RECALL_BASELINE,
    RECALL_SAMPLE_IDS,
    TASKS,
    read_recall_baseline,
    summarize,
)
from tests.benchmarks.beam_search.beam_recall import (
    make_repeated_results,
    set_sid_recall,
)
from tests.helpers.paths import REPO_ROOT


@pytest.mark.cpu_test  # type: ignore[misc]
@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.parametrize("field", ["tasks", "hardware_baselines"])  # type: ignore[misc]
@pytest.mark.parametrize("value", [None, []])  # type: ignore[misc]
def test_shared_recall_requires_objects(tmp_path: Path, field: str, value: object) -> None:
    document = json.loads(GPU_RECALL_BASELINE.read_text(encoding="utf-8"))
    document[field] = value
    (tmp_path / RECALL_SAMPLE_IDS.name).write_bytes(RECALL_SAMPLE_IDS.read_bytes())
    reference = tmp_path / "reference.json"
    reference.write_text(json.dumps(document), encoding="utf-8")
    with pytest.raises(ValueError, match=field) as error:
        read_recall_baseline(reference)
    assert str(reference) in str(error.value)


@pytest.mark.cpu_test  # type: ignore[misc]
@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.parametrize(  # type: ignore[misc]
    "invalid",
    ["missing", "task", "count", "duplicate", "negative", "boolean", "override", "profile"],
)
def test_invalid_shared_recall_samples(tmp_path: Path, invalid: str) -> None:
    document = json.loads(GPU_RECALL_BASELINE.read_text(encoding="utf-8"))
    samples = json.loads(RECALL_SAMPLE_IDS.read_text(encoding="utf-8"))
    task = samples["video"]
    if invalid == "task":
        del samples["ad"]
    elif invalid == "count":
        task.pop()
    elif invalid == "duplicate":
        task[0] = task[1]
    elif invalid == "negative":
        task[0] = -1
    elif invalid == "boolean":
        task[0] = True
    elif invalid == "override":
        document["hardware_baselines"]["NVIDIA L4"]["tasks"]["video"]["sample_ids"] = task
    elif invalid == "profile":
        del document["tasks"]["video"]
        del document["hardware_baselines"]["NVIDIA L4"]["tasks"]["video"]
    if invalid != "missing":
        (tmp_path / RECALL_SAMPLE_IDS.name).write_text(json.dumps(samples), encoding="utf-8")
    reference = tmp_path / "reference.json"
    reference.write_text(json.dumps(document), encoding="utf-8")
    with pytest.raises(ValueError, match="Missing baseline|sample IDs"):
        read_recall_baseline(reference)


def test_ten_repeats_report_variation_and_confirm_task_specific_regression(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    make_repeated_results(tmp_path, monkeypatch)
    candidate, result, summary, failures = summarize(tmp_path, 10)
    assert not failures
    assert len(result["runs"]) == 10
    assert result["per_run_wall_seconds"]["min"] == 101
    assert result["per_run_wall_seconds"]["max"] == 110
    assert result["task_variability"]["video"]["sid_recall32_pp"]["range"] == pytest.approx(0.103)
    assert "| video | 7 | 3.9070% |" in summary
    assert candidate["tasks"]["video"]["recall@32"] == pytest.approx(0.04001)

    baseline_path = tmp_path / "baseline.json"
    candidate["calibration_sid_recall32"] = {
        task: [run["tasks"][task]["recall@32"] for run in result["runs"]] for task in TASKS
    }
    baseline_path.write_text(json.dumps(candidate), encoding="utf-8")
    _, result, summary, failures = summarize(tmp_path, 10, baseline_path)
    assert not failures
    assert result["baseline_sid_recall32_floors"]["video"] == pytest.approx(0.03907)
    assert result["confirmation_required"] is False
    assert "| Task | SID baseline | Current SID | Delta SID (pp) | " in summary
    assert "| video | 3.9070% | 4.0045% | +0.0975 | 3.0010% | 3.0055% | +0.0045 |" in summary
    assert "Historical median" not in summary
    assert "Baseline check: passed." in summary

    set_sid_recall(tmp_path, 1, "video", 0.038)
    _, result, summary, failures = summarize(tmp_path, 1, baseline_path)
    assert not failures
    assert result["suspected_tasks"] == ["video"]
    assert result["confirmation_required"] is True
    assert "| video | 3.9070% | 3.8000% | -0.1070 | 3.0010% | 3.0010% | +0.0000 |" in summary
    assert "| Task | Inference s | Task work s |" in summary
    assert "| Task | Run | SID Recall@32 |" not in summary
    assert "| Run | Five-task wall s |" not in summary
    assert "| Task | SID min | SID median |" not in summary
    assert "Total wall time:" in summary
    assert "Baseline check: pending confirmation." in summary

    set_sid_recall(tmp_path, 2, "video", 0.038)
    _, result, summary, failures = summarize(tmp_path, 3, baseline_path)
    assert not failures
    assert result["confirmation_required"] is False

    set_sid_recall(tmp_path, 3, "video", 0.038)
    _, result, summary, failures = summarize(tmp_path, 3, baseline_path)
    assert failures == [
        "video: SID Recall@32 below committed baseline 3.9070% in all three measurements"
    ]
    assert result["baseline_failures"] == failures
    assert "Baseline check: FAILED." in summary


def test_repeated_gate_rejects_changed_sample_identity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    make_repeated_results(tmp_path, monkeypatch)
    file = tmp_path / "runs" / "run-02" / "ad" / "model_ad_bw128_bs4_1000.json"
    metrics = json.loads(file.read_text(encoding="utf-8"))
    metrics["sample_ids"][0] = -1
    file.write_text(json.dumps(metrics), encoding="utf-8")
    with pytest.raises(ValueError, match="run 2/ad: input differs from run 1: sample_ids"):
        summarize(tmp_path, 10)


@pytest.mark.l1  # type: ignore[misc]
def test_recall_ignores_runtime_artifact_metadata_when_workload_is_unchanged(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    make_repeated_results(tmp_path, monkeypatch)
    candidate, result, _, _ = summarize(tmp_path, 3)
    candidate["source_ci"] = {"calibration_repeats": 3}
    candidate["calibration_sid_recall32"] = {
        task: [run["tasks"][task]["recall@32"] for run in result["runs"]] for task in TASKS
    }
    baseline = tmp_path / "baseline.json"
    baseline.write_text(json.dumps(candidate), encoding="utf-8")
    for run in (1, 2, 3):
        for task in TASKS:
            path = tmp_path / "runs" / f"run-{run:02d}" / task / f"model_{task}_bw128_bs4_1000.json"
            metrics = json.loads(path.read_text(encoding="utf-8"))
            metrics["artifact_digest"] = f"artifact-{run}"
            metrics["tokenizer_digest"] = f"tokenizer-{run}"
            path.write_text(json.dumps(metrics), encoding="utf-8")
    _, result, _, failures = summarize(tmp_path, 3, baseline)
    assert failures == []
    assert (
        result["runs"][1]["tasks"]["video"]["runtime_identities"]["artifact_digest"] == "artifact-2"
    )


@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.parametrize(  # type: ignore[misc]
    "key", ["constraint_workload_digest", "prompt_workload_digest"]
)
def test_recall_rejects_changed_workload_against_the_baseline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, key: str
) -> None:
    make_repeated_results(tmp_path, monkeypatch)
    candidate, result, _, _ = summarize(tmp_path, 3)
    candidate["source_ci"] = {"calibration_repeats": 3}
    candidate["calibration_sid_recall32"] = {
        task: [run["tasks"][task]["recall@32"] for run in result["runs"]] for task in TASKS
    }
    baseline = tmp_path / "baseline.json"
    baseline.write_text(json.dumps(candidate), encoding="utf-8")
    path = tmp_path / "runs/run-01/video/model_video_bw128_bs4_1000.json"
    metrics = json.loads(path.read_text(encoding="utf-8"))
    metrics[key] = "sha256:" + "c" * 64
    path.write_text(json.dumps(metrics), encoding="utf-8")
    with pytest.raises(ValueError, match=f"video: baseline input differs: {key}"):
        summarize(tmp_path, 1, baseline)
    del metrics[key]
    path.write_text(json.dumps(metrics), encoding="utf-8")
    with pytest.raises(ValueError, match=f"missing or invalid {key}"):
        summarize(tmp_path, 1, baseline)


@pytest.mark.l1  # type: ignore[misc]
def test_recall_checks_explicit_bucket_grid_against_calibrated_inputs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    make_repeated_results(tmp_path, monkeypatch)
    baseline, result, _, _ = summarize(tmp_path, 3)
    baseline["source_ci"] = {"calibration_repeats": 3}
    baseline["calibration_sid_recall32"] = {
        task: [run["tasks"][task]["recall@32"] for run in result["runs"]] for task in TASKS
    }
    grid = baseline["graph_profile"]["prefill_bucket_grid"]
    calibrated_grid = "16,32,48,64"
    baseline["graph_profile"]["prefill_bucket_grid"] = calibrated_grid
    for task in TASKS:
        baseline["tasks"][task]["prefill_graph_buckets"] = calibrated_grid
    path = tmp_path / "baseline.json"
    path.write_text(json.dumps(baseline), encoding="utf-8")

    with pytest.raises(
        ValueError, match="CUDA Prefill grid mismatch.*V1_RECALL_PREFILL_TOKEN_BUCKETS"
    ):
        summarize(tmp_path, 1, path)
    assert summarize(tmp_path, 1, path, prefill_bucket_grid=grid)[3] == []

    metrics_path = tmp_path / "runs/run-01/video/model_video_bw128_bs4_1000.json"
    measured = metrics_path.read_text(encoding="utf-8")
    metrics = json.loads(measured)
    metrics["prefill_graph_buckets"] = calibrated_grid
    metrics_path.write_text(json.dumps(metrics), encoding="utf-8")
    with pytest.raises(ValueError, match="video: baseline input differs: prefill_graph_buckets"):
        summarize(tmp_path, 1, path, prefill_bucket_grid=grid)
    metrics_path.write_text(measured, encoding="utf-8")

    baseline["tasks"]["video"]["prompt_workload_digest"] = "sha256:" + "a" * 64
    path.write_text(json.dumps(baseline), encoding="utf-8")
    with pytest.raises(ValueError, match="video: baseline input differs: prompt_workload_digest"):
        summarize(tmp_path, 1, path, prefill_bucket_grid=grid)


@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.parametrize(  # type: ignore[misc]
    "accelerator,selected,regression",
    [
        ("NVIDIA L4", "NVIDIA L4", False),
        (" nvidia a100-pcie-40gb ", "NVIDIA A100-PCIE-40GB", True),
    ],
)
def test_recall_selects_the_measured_gpu_baseline(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    accelerator: str,
    selected: str,
    regression: bool,
) -> None:
    make_repeated_results(tmp_path, monkeypatch, accelerator=accelerator)
    candidate, result, _, _ = summarize(tmp_path, 3)
    candidate["schema_version"] = 2
    candidate["source_ci"] = {"calibration_repeats": 3}
    calibration = {
        task: [run["tasks"][task]["recall@32"] for run in result["runs"]] for task in TASKS
    }
    candidate["hardware_baselines"] = {}
    for model in ("NVIDIA A100-PCIE-40GB", "NVIDIA L4"):
        candidate["hardware_baselines"][model] = {
            "runtime_provenance": {**candidate["runtime_provenance"], "accelerator": model},
            "tasks": {"video": {"recall@32": 0.05}},
            "calibration_sid_recall32": {**calibration, "video": [0.05] * 3},
        }
    candidate["hardware_baselines"]["NVIDIA L4"]["sid_recall32_floor_overrides"] = {
        "video": calibration["video"][0],
    }
    baseline = tmp_path / "baseline.json"
    baseline.write_text(json.dumps(candidate), encoding="utf-8")
    _, report, summary, failures = summarize(tmp_path, 1, baseline)
    assert report["baseline_hardware"] == selected
    expected_floor = 0.05 if regression else calibration["video"][0]
    assert report["baseline_sid_recall32_floors"]["video"] == expected_floor
    assert report["baseline_sid_recall32_floors"]["ad"] == min(calibration["ad"])
    assert report["confirmation_required"] is regression
    assert not failures
    assert f"Selected baseline: {selected}." in summary
    _, _, _, failures = summarize(tmp_path, 3, baseline)
    assert bool(failures) is regression


@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.parametrize("schema", [1, 2])  # type: ignore[misc]
def test_recall_never_uses_another_gpu_reference(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, schema: int
) -> None:
    make_repeated_results(tmp_path, monkeypatch, accelerator="NVIDIA H200")
    profile, _, _, _ = summarize(tmp_path, 3)
    profile["runtime_provenance"]["accelerator"] = "NVIDIA L4"
    baseline = (
        profile
        if schema == 1
        else {"schema_version": 2, "hardware_baselines": {"NVIDIA L4": profile}}
    )
    path = tmp_path / "baseline.json"
    path.write_text(json.dumps(baseline), encoding="utf-8")
    with pytest.raises(ValueError, match="accelerator.*NVIDIA H200"):
        summarize(tmp_path, 1, path)


@pytest.mark.parametrize("calibration_repeats", [3, 10])  # type: ignore[misc]
def test_declared_calibration_count_keeps_screening_and_confirmation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, calibration_repeats: int
) -> None:
    make_repeated_results(tmp_path, monkeypatch)
    candidate, result, _, _ = summarize(tmp_path, calibration_repeats)
    candidate["source_ci"] = {"calibration_repeats": calibration_repeats}
    candidate["calibration_sid_recall32"] = {
        task: [run["tasks"][task]["recall@32"] for run in result["runs"]] for task in TASKS
    }
    baseline = tmp_path / "baseline.json"
    baseline.write_text(json.dumps(candidate), encoding="utf-8")
    floor = min(candidate["calibration_sid_recall32"]["video"])
    set_sid_recall(tmp_path, 1, "video", floor)
    _, result, summary, failures = summarize(tmp_path, 1, baseline)
    assert not failures and not result["confirmation_required"]
    assert result["baseline_calibration_repeats"] == calibration_repeats
    assert f"from {calibration_repeats} calibration measurements" in summary
    for run in (1, 2, 3):
        set_sid_recall(tmp_path, run, "video", floor - 0.001)
    _, result, _, failures = summarize(tmp_path, 1, baseline)
    assert not failures and result["confirmation_required"]
    _, _, _, failures = summarize(tmp_path, 3, baseline)
    assert len(failures) == 1 and failures[0].startswith("video:")


@pytest.mark.parametrize("calibration_repeats", [0, 1, 2, True, 3.0, "3"])  # type: ignore[misc]
def test_invalid_calibration_count_is_rejected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, calibration_repeats: object
) -> None:
    make_repeated_results(tmp_path, monkeypatch)
    candidate, result, _, _ = summarize(tmp_path, 3)
    candidate["source_ci"] = {"calibration_repeats": calibration_repeats}
    candidate["calibration_sid_recall32"] = {
        task: [run["tasks"][task]["recall@32"] for run in result["runs"]] for task in TASKS
    }
    baseline = tmp_path / "baseline.json"
    baseline.write_text(json.dumps(candidate), encoding="utf-8")
    with pytest.raises(ValueError, match="at least three calibration measurements"):
        summarize(tmp_path, 1, baseline)


def test_calibration_samples_must_match_declared_count(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    make_repeated_results(tmp_path, monkeypatch)
    candidate, result, _, _ = summarize(tmp_path, 3)
    candidate["source_ci"] = {"calibration_repeats": 3}
    candidate["calibration_sid_recall32"] = {
        task: [run["tasks"][task]["recall@32"] for run in result["runs"]] for task in TASKS
    }
    candidate["calibration_sid_recall32"]["ad"].pop()
    baseline = tmp_path / "baseline.json"
    baseline.write_text(json.dumps(candidate), encoding="utf-8")
    with pytest.raises(ValueError, match="ad: invalid historical SID calibration"):
        summarize(tmp_path, 1, baseline)


def test_graph_profile_comes_from_metrics_and_requires_b4_replay(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    make_repeated_results(tmp_path, monkeypatch)
    monkeypatch.setenv("VLLM_GR_PREFILL_GRAPH_KV_BOUND", "changed")
    candidate, _, _, _ = summarize(tmp_path, 1)
    assert candidate["graph_profile"]["prefill_kv_bound"] == "8192"
    path = tmp_path / "runs" / "run-01" / "video" / "model_video_bw128_bs4_1000.json"
    metrics = json.loads(path.read_text(encoding="utf-8"))
    metrics["graph_runtime"]["dispatches"] = {"fallback:4:no_graph": 250}
    path.write_text(json.dumps(metrics), encoding="utf-8")
    with pytest.raises(ValueError, match="B=4 graph execution"):
        summarize(tmp_path, 1)


@pytest.mark.l1  # type: ignore[misc]
def test_recall_baseline_schema_rejects_boolean_and_null_provenance(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    make_repeated_results(tmp_path, monkeypatch)
    profile, _, _, _ = summarize(tmp_path, 3)
    path = tmp_path / "baseline.json"
    profile["schema_version"] = True
    path.write_text(json.dumps(profile), encoding="utf-8")
    with pytest.raises(ValueError, match="Unsupported Recall baseline schema"):
        summarize(tmp_path, 1, path)

    profile["schema_version"] = 1
    profile["runtime_provenance"] = None
    path.write_text(json.dumps(profile), encoding="utf-8")
    with pytest.raises(ValueError, match="invalid or duplicate accelerator"):
        summarize(tmp_path, 1, path)


@pytest.mark.l1  # type: ignore[misc]
def test_compare_recall_script_runs_without_the_tests_package(tmp_path: Path) -> None:
    env = os.environ.copy()
    env.pop("PYTHONPATH", None)
    completed = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "benchmarks/beam_search/compare_recall_baseline.py"),
            "--help",
        ],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
    assert "No module named 'tests'" not in completed.stderr


def test_different_tasks_dipping_in_different_rounds_do_not_fail(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    make_repeated_results(tmp_path, monkeypatch)
    candidate, result, _, _ = summarize(tmp_path, 10)
    candidate["calibration_sid_recall32"] = {
        task: [run["tasks"][task]["recall@32"] for run in result["runs"]] for task in TASKS
    }
    baseline = tmp_path / "baseline.json"
    baseline.write_text(json.dumps(candidate), encoding="utf-8")
    for run, task in ((1, "video"), (2, "ad"), (3, "product")):
        set_sid_recall(tmp_path, run, task, 0.038)
    _, result, _, failures = summarize(tmp_path, 3, baseline)
    assert result["suspected_tasks"] == ["video"]
    assert failures == []


@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.parametrize("version", ["0.36.0rc0+cu130", "0.36.0", "0.37.0"])  # type: ignore[misc]
def test_compiled_cuda_recall_requires_effective_ir_setting(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, version: str
) -> None:
    from benchmarks.beam_search.compare_recall_baseline import _task_result

    make_repeated_results(tmp_path, monkeypatch, native_v2=True)
    run = tmp_path / "runs/run-01"
    path = next((run / "video").glob("*_bs4_1000.json"))
    metrics = json.loads(path.read_text())
    metrics["engine_config"]["compilation_config"] = {"ir_enable_torch_wrap": False}
    metrics.pop("effective_ir_enable_torch_wrap", None)
    metrics["runtime_provenance"]["vllm"] = version
    for override in (
        {},
        {"effective_ir_enable_torch_wrap": True},
        {"effective_ir_enable_torch_wrap": None},
        {"effective_ir_enable_torch_wrap": 0},
    ):
        path.write_text(json.dumps({**metrics, **override}))
        with pytest.raises(ValueError, match="effective_ir_enable_torch_wrap"):
            _task_result(run, "video", "cuda")
    metrics["effective_ir_enable_torch_wrap"] = False
    path.write_text(json.dumps(metrics))
    assert _task_result(run, "video", "cuda")["effective_ir_enable_torch_wrap"] is False


pytestmark = pytest.mark.cpu_test
