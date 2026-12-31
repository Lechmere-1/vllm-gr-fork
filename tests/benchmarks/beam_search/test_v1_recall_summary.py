# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""CI contracts for Beam Recall calibration and reporting artifacts."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from benchmarks.beam_search.compare_recall_baseline import (
    TASKS,
    main,
    read_recall_baseline,
    summarize,
)
from tests.benchmarks.beam_search.beam_recall import (
    install_l4_reference,
    make_repeated_results,
    set_sid_recall,
)
from tests.helpers.baseline import get_baseline_path, select_hardware_baseline
from tests.helpers.paths import REPO_ROOT


def test_committed_baseline_uses_measured_upgrade_calibration() -> None:
    path = get_baseline_path("beam_v1_recall_gpu.json")
    document = read_recall_baseline(path)
    assert len(document["hardware_baselines"]) > 1
    for model in document["hardware_baselines"]:
        baseline, selected = select_hardware_baseline(document, model)
        assert selected == baseline["runtime_provenance"]["accelerator"] == model
        count = baseline["source_ci"]["calibration_repeats"]
        assert count >= 3
        for task in TASKS:
            values = baseline["calibration_sid_recall32"][task]
            assert len(values) == count
            assert values[0] == baseline["tasks"][task]["recall@32"]
            assert len(baseline["tasks"][task]["sample_ids"]) == 1000
        source_ci = baseline["source_ci"]
        if "calibration_runs" in source_ci:
            assert source_ci["commit"] == baseline["commit"]
            runs = source_ci["calibration_runs"]
            assert len(runs) == count
            for run in runs:
                assert run["job_id"]
                assert set(run["metrics_artifacts"]) == set(TASKS)
            for task in TASKS:
                assert len({run["metrics_artifacts"][task]["artifact_id"] for run in runs}) == count
                for run in runs:
                    source = run["metrics_artifacts"][task]
                    assert source["artifact_id"] and len(source["sha256"]) == 64
        else:
            assert source_ci["workflow_run_id"] and source_ci["artifact_id"]
            assert len(source_ci["artifact_sha256"]) == 64


def test_cli_writes_repeat_artifacts_and_step_summary(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    make_repeated_results(tmp_path, monkeypatch, accelerator="NVIDIA L4", native_v2=True)
    workload, _, _, _ = summarize(tmp_path, 1)
    install_l4_reference(tmp_path, monkeypatch, workload)
    step_summary = tmp_path / "github-summary.md"
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(step_summary))
    monkeypatch.delenv("V1_RECALL_PREFILL_TOKEN_BUCKETS", raising=False)
    monkeypatch.setattr(
        sys, "argv", ["compare_recall_baseline", "--result-dir", str(tmp_path), "--repeats", "10"]
    )
    main()
    assert (tmp_path / "b4_baseline_candidate.json").exists()
    repeated = json.loads((tmp_path / "b4_repeat_summary.json").read_text(encoding="utf-8"))
    assert repeated["baseline_hardware"] == "NVIDIA L4"
    assert repeated["repeat_count"] == 10
    assert len(repeated["runs"]) == 10
    assert "All 10 repeats wall time: 1050 s." in step_summary.read_text(encoding="utf-8")


def test_cli_confirmed_failure_preserves_reports(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    make_repeated_results(tmp_path, monkeypatch, native_v2=True)
    candidate, result, _, _ = summarize(tmp_path, 10)
    candidate["calibration_sid_recall32"] = {
        task: [run["tasks"][task]["recall@32"] for run in result["runs"]] for task in TASKS
    }
    baseline = tmp_path / "baseline.json"
    baseline.write_text(json.dumps(candidate), encoding="utf-8")
    monkeypatch.setenv("V1_RECALL_BASELINE_FILE", str(baseline))
    monkeypatch.delenv("V1_RECALL_PREFILL_TOKEN_BUCKETS", raising=False)
    monkeypatch.setattr(
        sys, "argv", ["compare_recall_baseline", "--result-dir", str(tmp_path), "--repeats", "3"]
    )
    for run in (1, 2, 3):
        set_sid_recall(tmp_path, run, "video", 0.038)
    with pytest.raises(SystemExit, match="Recall gate failed"):
        main()
    assert (tmp_path / "b4_baseline_candidate.json").exists()
    assert (tmp_path / "b4_repeat_summary.json").exists()
    assert "FAILED" in (tmp_path / "b4_repeat_summary.md").read_text(encoding="utf-8")


def _run_summary_cli(root: Path, baseline: Path, repeats: int) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    env.pop("PYTHONPATH", None)
    env.pop("GITHUB_STEP_SUMMARY", None)
    env.pop("V1_RECALL_PREFILL_TOKEN_BUCKETS", None)
    env["V1_RECALL_BASELINE_FILE"] = str(baseline)
    return subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "benchmarks/beam_search/compare_recall_baseline.py"),
            "--result-dir",
            str(root),
            "--repeats",
            str(repeats),
        ],
        cwd=root.parent,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )


@pytest.mark.l1  # type: ignore[misc]
def test_cli_exit_status_separates_pass_pending_and_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    make_repeated_results(tmp_path, monkeypatch, native_v2=True)
    candidate, result, _, _ = summarize(tmp_path, 3)
    candidate["source_ci"] = {"calibration_repeats": 3}
    candidate["calibration_sid_recall32"] = {
        task: [run["tasks"][task]["recall@32"] for run in result["runs"]] for task in TASKS
    }
    baseline = tmp_path / "baseline.json"
    baseline.write_text(json.dumps(candidate), encoding="utf-8")

    passed = _run_summary_cli(tmp_path, baseline, 1)
    assert passed.returncode == 0, passed.stderr

    set_sid_recall(tmp_path, 1, "video", 0.001)
    pending = _run_summary_cli(tmp_path, baseline, 1)
    assert pending.returncode == 2, pending.stderr
    assert "needs confirmation" in pending.stderr
    assert "video" in pending.stderr
    report = json.loads((tmp_path / "b4_repeat_summary.json").read_text(encoding="utf-8"))
    assert report["confirmation_required"] is True

    for run in (1, 2, 3):
        set_sid_recall(tmp_path, run, "video", 0.001)
    failed = _run_summary_cli(tmp_path, baseline, 3)
    assert failed.returncode == 1, failed.stderr
    assert "Recall gate failed" in failed.stderr
    assert (tmp_path / "b4_repeat_summary.md").exists()

    two_repeats = _run_summary_cli(tmp_path, baseline, 2)
    assert two_repeats.returncode == 2, two_repeats.stderr
    assert "one screening run or at least three runs" in two_repeats.stderr


pytestmark = pytest.mark.cpu_test
