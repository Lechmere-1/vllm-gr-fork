# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Exercise baseline review with recorded results, without loading a model."""

import json
import shutil
import subprocess
from argparse import Namespace
from pathlib import Path
from typing import Any

import pytest

from benchmarks.baseline import read_baseline, write_json
from benchmarks.beam_search.compare_recall_baseline import TASKS, summarize
from tests.benchmarks.beam_search.beam_recall import (
    make_repeated_results,
    set_sid_recall,
)
from tests.helpers.paths import REPO_ROOT
from tools.ci.review_baselines import (
    LATENCY,
    LEGACY_RECALL,
    RECALL,
    SAMPLE_IDS,
    compare_files,
    performance_gate,
    report,
)

pytestmark = [pytest.mark.cpu_test, pytest.mark.l1]


def options() -> Namespace:
    return Namespace(
        recall_dir=None, recall_tier=None, latency_result=None, repeats=1, prefill_bucket_grid=None
    )


def latency(ms: float, source: Path = REPO_ROOT / LATENCY) -> dict[str, Any]:
    run = performance_gate.load_baseline(source, accelerator="NVIDIA L4")["reference"]
    for case in run["cases"].values():
        case.update(samples_ms=[ms] * 20, mean=ms, p50=ms, p90=ms, cv_percent=0)
    measurement: dict[str, Any] = run
    return measurement


def test_latency_reuses_each_run_and_checks_identity(tmp_path: Path) -> None:
    old, new = tmp_path / "old", tmp_path / "new"
    write_json(old, performance_gate.make_baseline(latency(100)))
    measurements = [latency(ms) for ms in (103, 104, 105)]
    write_json(new, performance_gate.make_calibrated_baseline(measurements))
    args = options()
    text = "\n".join(compare_files(LATENCY, old, new, args))
    assert "| B=1 mean | 103 | 107.12 | 103 | PASS | PASS |" in text
    assert "| B=2 mean | 104 | 108.16 | 104 | PASS | PASS |" in text
    assert "| B=4 mean | 105 | 109.2 | 105 | PASS | PASS |" in text
    assert text.count("**FAIL -> PASS**") == 9
    assert "Historical replay" in text

    args.latency_result = tmp_path / "measured.json"
    measured = latency(106)
    write_json(args.latency_result, performance_gate.make_baseline(measured))
    text = "\n".join(compare_files(LATENCY, old, new, args))
    assert text.count("**FAIL -> PASS**") == 9
    assert "| B=2 p90 | 104 | 108.16 | 106 | FAIL | PASS |" in text
    assert "| B=4 p90 | 105 | 109.2 | 106 | FAIL | PASS |" in text
    measured["fingerprints"]["prompt"] = "sha256:" + "a" * 64
    write_json(args.latency_result, performance_gate.make_baseline(measured))
    text = "\n".join(compare_files(LATENCY, old, new, args))
    assert "Not comparable" in text and "fingerprints" in text and "PASS" not in text


def test_latency_device_only_profile(tmp_path: Path) -> None:
    path = tmp_path / "hardware.json"
    profile = performance_gate.make_baseline(latency(100))
    write_json(path, {"schema_version": 2, "hardware_baselines": {"NVIDIA L4": profile}})
    proposed = tmp_path / "proposed.json"
    write_json(proposed, performance_gate.make_baseline(latency(105, path)))
    assert "| B=1 mean | 103 | 108.15 | 105 | FAIL | PASS |" in "\n".join(
        compare_files(LATENCY, path, proposed, options())
    )


def test_latency_shows_distinct_limits_near_boundary(tmp_path: Path) -> None:
    old, new = tmp_path / "old", tmp_path / "new"
    write_json(old, performance_gate.make_baseline(latency(100)))
    write_json(new, performance_gate.make_baseline(latency(100.0000001)))
    args = options()
    args.latency_result = tmp_path / "measured.json"
    write_json(args.latency_result, performance_gate.make_baseline(latency(103.00000005)))
    lines = compare_files(LATENCY, old, new, args)
    line = next(line for line in lines if line.startswith("| B=1 mean |"))
    assert "**FAIL -> PASS**" in line
    before, after, measured = map(float, line.split("|")[2:5])
    assert before < measured < after


def test_latency_single_run_override_ignores_inherited_calibration(tmp_path: Path) -> None:
    old, new = tmp_path / "old", tmp_path / "new"
    write_json(old, performance_gate.make_baseline(latency(100)))
    proposed = performance_gate.make_calibrated_baseline([latency(100) for _ in range(3)])
    override = latency(106)
    proposed["hardware_baselines"] = {
        override["runtime"]["device"]: performance_gate.make_baseline(override)
    }
    write_json(new, proposed)

    text = "\n".join(compare_files(LATENCY, old, new, options()))
    assert text.count("**FAIL -> PASS**") == 9
    assert "| B=4 p90 | 105 | 111.3 | 106 | FAIL | PASS |" in text
    assert "Run 2," not in text


@pytest.fixture  # type: ignore[misc]
def recall_profile(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    make_repeated_results(tmp_path, monkeypatch, native_v2=True)
    baseline, result, _, _ = summarize(tmp_path, 10)
    baseline["commit"] = "calibration-commit"
    baseline["calibration_sid_recall32"] = {
        task: [run["tasks"][task]["recall@32"] for run in result["runs"]] for task in TASKS
    }
    profile: dict[str, Any] = baseline
    return profile


@pytest.mark.parametrize("recorded", [False, True])  # type: ignore[misc]
@pytest.mark.parametrize("side", ["old", "new"])  # type: ignore[misc]
def test_missing_pid_reference_is_not_comparable(
    tmp_path: Path, recall_profile: dict[str, Any], side: str, recorded: bool
) -> None:
    old, new = tmp_path / "old", tmp_path / "new"
    write_json(old, recall_profile)
    write_json(new, recall_profile)
    del recall_profile["tasks"]["video"]["pid_recall@32"]
    write_json(tmp_path / side, recall_profile)
    args = options()
    if recorded:
        args.recall_dir = tmp_path
    text = "\n".join(compare_files(RECALL, old, new, args))
    assert "Not comparable" in text and "pid_recall@32" in text
    assert "PASS" not in text


@pytest.mark.parametrize("value", [False, True])  # type: ignore[misc]
def test_boolean_sid_calibration_is_not_comparable(
    tmp_path: Path, recall_profile: dict[str, Any], value: bool
) -> None:
    old, new = tmp_path / "old", tmp_path / "new"
    write_json(old, recall_profile)
    # The fourth sample contributes to the floor even though only three are replayed.
    recall_profile["calibration_sid_recall32"]["video"][3] = value
    write_json(new, recall_profile)
    text = "\n".join(compare_files(RECALL, old, new, options()))
    assert "Not comparable" in text and "video: invalid historical SID calibration" in text
    assert "PASS" not in text
    with pytest.raises(ValueError, match="video: invalid historical SID calibration"):
        summarize(tmp_path, 1, new)


@pytest.mark.parametrize("value", [0, 1])  # type: ignore[misc]
def test_sid_reference_distinguishes_numbers_from_booleans(
    tmp_path: Path, recall_profile: dict[str, Any], value: int
) -> None:
    baseline = tmp_path / "baseline.json"
    recall_profile["calibration_sid_recall32"]["video"][0] = value
    recall_profile["tasks"]["video"]["recall@32"] = value
    write_json(baseline, recall_profile)
    summarize(tmp_path, 1, baseline)
    recall_profile["tasks"]["video"]["recall@32"] = bool(value)
    write_json(baseline, recall_profile)
    with pytest.raises(ValueError, match="video: invalid historical SID calibration"):
        summarize(tmp_path, 1, baseline)


@pytest.mark.parametrize("field", ["recall@32", "pid_recall@32"])  # type: ignore[misc]
def test_boolean_recorded_recall_is_rejected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, field: str
) -> None:
    make_repeated_results(tmp_path, monkeypatch, native_v2=True)
    metrics_file = next((tmp_path / "runs/run-01/video").glob("*_bs4_1000.json"))
    metrics = read_baseline(metrics_file)
    metrics[field] = True
    write_json(metrics_file, metrics)
    with pytest.raises(ValueError, match="video: incomplete or invalid accuracy result"):
        summarize(tmp_path, 1)


@pytest.mark.parametrize("pid", [True, "0.1", -0.1, 1.1, float("nan")])  # type: ignore[misc]
def test_invalid_pid_reference_fails_shared_validation(
    tmp_path: Path, recall_profile: dict[str, Any], pid: object
) -> None:
    baseline = tmp_path / "baseline.json"
    recall_profile["tasks"]["ad"]["pid_recall@32"] = pid
    baseline.write_text(json.dumps(recall_profile), encoding="utf-8")
    with pytest.raises(ValueError, match="ad: .*pid_recall@32"):
        summarize(tmp_path, 1, baseline)


@pytest.mark.parametrize(  # type: ignore[misc]
    "field, value",
    [("commit", "other-build"), ("commit", None), ("stats_api", "legacy_v1"), ("stats_api", None)],
)
def test_incompatible_confirmation_evidence(
    tmp_path: Path, recall_profile: dict[str, Any], field: str, value: str | None
) -> None:
    baseline = tmp_path / "baseline.json"
    write_json(baseline, recall_profile)
    metrics_file = next((tmp_path / "runs/run-02/ad").glob("*_bs4_1000.json"))
    metrics = read_baseline(metrics_file)
    section = metrics if field == "commit" else metrics["graph_runtime"]
    if value is None:
        del section[field]
    else:
        section[field] = value
    write_json(metrics_file, metrics)
    args = options()
    args.recall_dir = tmp_path
    args.repeats = 3
    text = "\n".join(compare_files(RECALL, baseline, baseline, args))
    assert "Not comparable" in text and "PASS" not in text
    expected = "run 2/ad" if field == "commit" else "CUDA Recall recordings require native_v2"
    assert expected in text


@pytest.mark.parametrize("workers, incomplete", [(1, 1), (2, 250)])  # type: ignore[misc]
def test_confirmation_requires_all_cuda_replays(
    tmp_path: Path, recall_profile: dict[str, Any], workers: int, incomplete: int
) -> None:
    old, new = tmp_path / "old", tmp_path / "new"
    write_json(old, recall_profile)
    recall_profile["sid_recall32_floor_overrides"] = {"video": 0.037}
    write_json(new, recall_profile)
    # Only the second run clears the proposed floor.
    for number, recall in enumerate((0.0369, 0.0371, 0.0369), 1):
        set_sid_recall(tmp_path, number, "video", recall)
    args = options()
    args.recall_dir = tmp_path
    args.repeats = 3
    path = next((tmp_path / "runs/run-02/video").glob("*_bs4_1000.json"))
    metrics = read_baseline(path)
    graph = metrics["graph_runtime"]
    # A worker can capture more than one FULL bucket for the same batch size.
    graph["captures"] = [[[16, 4], [24, 4]]] * workers
    graph["effective_profiles"] = [
        {"runner": "MockRunner", "buckets": [16, 24], "kv_bounds": {}}
    ] * workers
    graph["dispatches"]["replay:4"] = graph["expected_b4_replays"] = 250 * workers
    write_json(path, metrics)
    assert "**FAIL -> PASS**" in "\n".join(compare_files(RECALL, old, new, args))

    graph["dispatches"]["replay:4"] = graph["expected_b4_replays"] = incomplete
    write_json(path, metrics)
    text = "\n".join(compare_files(RECALL, old, new, args))
    assert "Not comparable" in text and "run-02/video" in text
    assert "PASS" not in text


@pytest.mark.parametrize("tokens", [8192, 12288])  # type: ignore[misc]
def test_cuda_confirmation_checks_capture_budget_not_requested_grid(
    tmp_path: Path, recall_profile: dict[str, Any], tokens: int
) -> None:
    old, new = tmp_path / "old", tmp_path / "new"
    recall_profile["tasks"]["product"]["engine_config"]["max_num_batched_tokens"] = 8192
    recall_profile["sid_recall32_floor_overrides"] = {"product": 0.0667}
    write_json(old, recall_profile)
    recall_profile["sid_recall32_floor_overrides"]["product"] = 0.066
    write_json(new, recall_profile)
    args = options()
    args.recall_dir = tmp_path
    args.repeats = 3
    args.prefill_bucket_grid = "16,8192,12288"
    # Only run 2 clears the proposed floor. Its profile agrees with its captured shape.
    for number, recall in enumerate((0.0659, 0.0661, 0.0659), 1):
        for path in (tmp_path / f"runs/run-{number:02d}").glob("*/*_bs4_1000.json"):
            metrics = read_baseline(path)
            metrics["graph_profile"]["prefill_bucket_grid"] = args.prefill_bucket_grid
            metrics["prefill_graph_buckets"] = args.prefill_bucket_grid
            if metrics["task"] == "product":
                metrics["recall@32"] = recall
                metrics["engine_config"]["max_num_batched_tokens"] = 8192
                metrics["effective_max_num_batched_tokens"] = 8192
                if number == 2:
                    graph = metrics["graph_runtime"]
                    graph["captures"] = [[[tokens, 4]]]
                    graph["effective_profiles"][0]["buckets"] = [tokens]
            write_json(path, metrics)

    text = "\n".join(compare_files(RECALL, old, new, args))
    if tokens == 8192:
        assert "**FAIL -> PASS**" in text
    else:
        assert "Not comparable" in text and "run-02/product" in text and "PASS" not in text


@pytest.mark.parametrize(  # type: ignore[misc]
    "field, value",
    [
        ("batch_counts", None),
        ("batch_counts", {"4": 249, "2": 2}),
        ("effective_profiles", [None]),
        ("effective_profiles", [{"runner": " ", "buckets": [16]}]),
        ("effective_profiles", [{"runner": "MockRunner", "buckets": [32]}]),
        ("effective_profiles", [{"runner": "MockRunner", "buckets": [16]}] * 2),
        ("captures", [[[0, 4]]]),
        ("captures", [[[16, 4], [False, 1]]]),
        ("captures", [[None]]),
    ],
)
def test_confirmation_rejects_inconsistent_cuda_evidence(
    tmp_path: Path, recall_profile: dict[str, Any], field: str, value: object
) -> None:
    baseline = tmp_path / "baseline.json"
    write_json(baseline, recall_profile)
    path = next((tmp_path / "runs/run-02/video").glob("*_bs4_1000.json"))
    metrics = read_baseline(path)
    section = metrics if field == "batch_counts" else metrics["graph_runtime"]
    if value is None:
        del section[field]
    else:
        section[field] = value
    write_json(path, metrics)
    args = options()
    args.recall_dir = tmp_path
    args.repeats = 3
    text = "\n".join(compare_files(RECALL, baseline, baseline, args))
    assert "Not comparable" in text and "run-02/video" in text and "PASS" not in text
    with pytest.raises(ValueError, match="run-02/video"):
        summarize(tmp_path, 3)


def test_historical_recall_attributes_only_replayed_runs(
    tmp_path: Path, recall_profile: dict[str, Any]
) -> None:
    path = tmp_path / "baseline.json"
    recall_profile["source_ci"] = {
        "commit": "default-build",
        "calibration_runs": [
            {"number": 4, "commit": "floor-only"},
            {"number": 2, "commit": "other-build"},
            {"number": 1},
            {"number": 3},
        ],
    }
    write_json(path, recall_profile)
    args = options()
    text = "\n".join(compare_files(RECALL, path, path, args))
    assert "Run 1 `default-build`, Run 2 `other-build`, Run 3 `default-build`" in text
    assert "floor-only" not in text and "calibration-commit" not in text
    args.recall_dir = tmp_path
    text = "\n".join(compare_files(RECALL, path, path, args))
    assert "Source commit `test-commit`" in text and "other-build" not in text


def test_recall_shows_distinct_floors_near_boundary(
    tmp_path: Path, recall_profile: dict[str, Any]
) -> None:
    old, new = tmp_path / "old", tmp_path / "new"
    recall_profile["sid_recall32_floor_overrides"] = {"video": 0.037159920634920705}
    write_json(old, recall_profile)
    recall_profile["sid_recall32_floor_overrides"] = {"video": 0.03715992}
    write_json(new, recall_profile)
    for number in (1, 2, 3):
        set_sid_recall(tmp_path, number, "video", 0.03715992)
    args = options()
    args.recall_dir = tmp_path
    args.repeats = 3
    lines = compare_files(RECALL, old, new, args)
    line = next(line for line in lines if line.startswith("| video |"))
    assert "**FAIL -> PASS**" in line
    before, after, measured = line.split(" | ")[1:4]
    assert float(before.rstrip("%")) > float(after.rstrip("%"))
    assert measured.split(", ") == [after] * 3


@pytest.mark.parametrize(  # type: ignore[misc]
    "tier, tasks",
    [
        ("ready", ("video",)),
        ("merge", ("ad", "product")),
        ("nightly", ("label_cond", "interactive")),
        (None, TASKS),
    ],
)
def test_recorded_recall_compares_both_policies_for_selected_tasks(
    tmp_path: Path, recall_profile: dict[str, Any], tier: str | None, tasks: tuple[str, ...]
) -> None:
    old, new = tmp_path / "old", tmp_path / "new"
    write_json(old, recall_profile)
    recall_profile["sid_recall32_floor_overrides"] = {tasks[0]: 0.038}
    write_json(new, recall_profile)
    recording = tmp_path / (tier or "full")
    recording.mkdir()
    for name in ("commit.txt", "total_wall_seconds.txt"):
        shutil.copy(tmp_path / name, recording)
    excluded = set(TASKS).difference(tasks)
    if "product" not in tasks:
        excluded.add("sid2iid")
    for number in (1, 2, 3):
        run = f"runs/run-{number:02d}"
        shutil.copytree(tmp_path / run, recording / run, ignore=shutil.ignore_patterns(*excluded))
        set_sid_recall(recording, number, tasks[0], 0.038)

    args = options()
    args.recall_dir = recording
    args.recall_tier = tier
    args.repeats = 3
    lines = compare_files(RECALL, old, new, args)
    rows = [line for line in lines if line.startswith("| ") and "%" in line]
    assert [line.split(" | ")[0][2:] for line in rows] == list(tasks)
    assert "| FAIL | PASS | **FAIL -> PASS**" in rows[0]


def test_recall_screening_confirmation_and_recovery(
    tmp_path: Path, recall_profile: dict[str, Any]
) -> None:
    baseline = recall_profile
    old, new = tmp_path / "old", tmp_path / "new"
    write_json(old, baseline)
    # Even a much higher PID reference must not introduce a PID gate.
    baseline["tasks"]["video"]["pid_recall@32"] = 1.0
    baseline["sid_recall32_floor_overrides"] = {"video": 0.038}
    write_json(new, baseline)
    for number in (1, 2, 3):
        set_sid_recall(tmp_path, number, "video", 0.038)
    args = options()
    args.recall_dir = tmp_path
    text = "\n".join(compare_files(RECALL, old, new, args))
    assert "Source commit `test-commit`" in text
    assert "| video | 3.907000% | 3.800000% | 3.800000% | PENDING | PASS |" in text
    assert "FAIL" not in text
    args.repeats = 3
    assert "**FAIL -> PASS**" in "\n".join(compare_files(RECALL, old, new, args))
    set_sid_recall(tmp_path, 3, "video", 0.04)
    assert "FAIL" not in "\n".join(compare_files(RECALL, old, new, args))
    baseline["tasks"]["video"]["model_revision"] = "other"
    write_json(new, baseline)
    text = "\n".join(compare_files(RECALL, old, new, args))
    assert "Not comparable" in text and "model_revision" in text and "PASS" not in text


def test_changed_files_and_hardware_profiles(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def git(*args: str) -> str:
        return subprocess.check_output(["git", *args], text=True).strip()

    def commit(message: str) -> None:
        git("add", "tests")
        git(
            "-c",
            "user.name=Test",
            "-c",
            "user.email=test@example.org",
            "commit",
            "--no-gpg-sign",
            "-m",
            message,
        )

    for variable in ("GIT_DIR", "GIT_INDEX_FILE", "GIT_WORK_TREE", "GIT_COMMON_DIR"):
        monkeypatch.delenv(variable, raising=False)
    monkeypatch.chdir(tmp_path)
    git("init")
    git("config", "core.longpaths", "false")
    git("config", "core.hooksPath", str(tmp_path / "no-hooks"))
    make_repeated_results(tmp_path, monkeypatch)
    document, result, _, _ = summarize(tmp_path, 10)
    document["calibration_sid_recall32"] = {
        task: [run["tasks"][task]["recall@32"] for run in result["runs"]] for task in TASKS
    }
    document["schema_version"] = 2
    document["hardware_baselines"] = {
        device: {"runtime_provenance": {"accelerator": device}}
        for device in ("NVIDIA A100-PCIE-40GB", "NVIDIA L4")
    }
    write_json(Path(LEGACY_RECALL), document)
    write_json(Path(LATENCY), {})
    commit("original")
    args = options()
    args.base = git("rev-parse", "HEAD")
    assert report(args) == ""
    profiles = document["hardware_baselines"]
    profiles.pop("NVIDIA A100-PCIE-40GB")
    profiles["NVIDIA L4"]["sid_recall32_floor_overrides"] = {"video": 0.0}
    profiles["NVIDIA L4"]["environment_binding"] = {"gpu_memory_utilization": 0.7}
    # Even a renamed reference must show changes to hardware profiles and floors.
    Path(LEGACY_RECALL).unlink()
    write_json(Path(RECALL), document)
    Path(LATENCY).unlink()
    write_json(Path("tests/baseline/other file.json"), {})
    commit("proposal")
    # An uncommitted edit must not change the report for the committed PR.
    Path(RECALL).write_text("invalid", encoding="utf-8")
    text = report(args)
    assert RECALL in text and LEGACY_RECALL not in text
    assert text.count("Manual review required") == 2
    assert "Removed device" in text and "NVIDIA A100-PCIE-40GB" in text
    assert "NVIDIA L4" in text and "| 0.000000% |" in text
    assert "Not comparable" not in text
    assert "environment_binding" in text

    # Migrate the committed inline baseline without changing any input.
    args.base = git("rev-parse", "HEAD")
    samples = {task: document["tasks"][task].pop("sample_ids") for task in TASKS}
    document["sample_ids_file"] = Path(SAMPLE_IDS).name
    write_json(Path(SAMPLE_IDS), samples)
    write_json(Path(RECALL), document)
    commit("share sample IDs")
    Path(SAMPLE_IDS).write_text("invalid", encoding="utf-8")
    text = report(args)
    assert "Not comparable" not in text and "| video |" in text

    # A change only to row order must compare the two different committed lists.
    args.base = git("rev-parse", "HEAD")
    samples["video"].reverse()
    write_json(Path(SAMPLE_IDS), samples)
    commit("reverse video IDs")
    text = report(args)
    assert "Shared CUDA and Ascend" in text
    assert "Not comparable" in text and "sample_ids" in text and "| video |" not in text
