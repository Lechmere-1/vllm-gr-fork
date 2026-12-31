# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Measure native V2 Beam latency and compare with a fixed JSON baseline."""

import json
import os
import platform
import subprocess
import tempfile
from importlib.metadata import version
from pathlib import Path
from typing import Any

import pytest

from benchmarks.beam_search.compare_latency_ab import COUNTS
from tests.e2e.beam_performance_gate import (
    FIXED_WORKLOAD,
    L4_BATCH_ORDER,
    compare_performance_baseline,
    is_l4,
    make_baseline,
    make_calibrated_baseline,
    prepare_triples,
    read_measurement,
)
from tests.helpers.baseline import get_baseline_path
from tests.helpers.paths import REPO_ROOT
from tests.helpers.result import get_result_path, write_json

pytestmark = [pytest.mark.gpu_test, pytest.mark.l4, pytest.mark.slow, pytest.mark.timeout(0)]


BASELINE_FILENAME = "beam_v1_performance.json"
CANDIDATE_RUNS = 4


def _run_measurement(output_dir: Path, triples: Path, runtime: dict[str, Any]) -> dict[str, Any]:
    for name in ("offline.json", "commit.txt", "gpu.csv"):
        (output_dir / name).unlink(missing_ok=True)
    write_json(output_dir / "runtime.json", runtime)
    # Measure the heaviest batch before sustained work can depress L4 clocks.
    order = L4_BATCH_ORDER if is_l4(runtime["device"]) else COUNTS
    env = dict(os.environ)
    env.pop("VLLM_USE_V2_MODEL_RUNNER", None)
    subprocess.run(
        ["bash", "tests/system/run_beam_v1_performance.sh", "--prefill-grid"],
        cwd=REPO_ROOT,
        env={
            **env,
            "VLLM_GR_TARGET_DEVICE": "cuda",
            "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
            "TRIPLES_PATH": str(triples),
            "V1_PERF_REPO_ROOT": str(REPO_ROOT),
            "V1_PERF_DRIVER": str(REPO_ROOT / "benchmarks/beam_search/measure_latency.py"),
            "V1_PERF_OUTPUT_DIR": str(output_dir),
            "VLLM_GR_TEST_MODEL": str(FIXED_WORKLOAD["model"]),
            "V1_PERF_MODEL_REVISION": str(FIXED_WORKLOAD["revision"]),
            "V1_PERF_BATCH_SIZES": " ".join(str(size) for size in order),
            "V1_PERF_INPUT_LEN": str(FIXED_WORKLOAD["input_tokens_including_sid_begin"]),
            "V1_PERF_GENERATED_STEPS": str(FIXED_WORKLOAD["generated_steps"]),
            "V1_PERF_MAX_MODEL_LEN": "8192",
            "V1_PERF_GPU_MEMORY_UTILIZATION": "0.7",
            "V1_PERF_BEAM_WIDTH": "128",
            "V1_PERF_WARMUP_RUNS": "10",
            "V1_PERF_MEASURED_RUNS": "20",
            "V1_PERF_MEASURE_ONLY": "1",
            "V1_PERF_OFFLINE_ONLY": "1",
        },
        check=True,
    )
    measurement = read_measurement(output_dir)
    recorded = measurement["settings"]["batch_sizes"]
    if recorded != list(order):
        raise ValueError(f"Recorded batch order {recorded} differs from requested {list(order)}")
    return measurement


def _artifact_path(path: Path) -> str:
    """Record a repository-relative POSIX path for repository artifacts."""
    resolved = path.resolve()
    if resolved.is_relative_to(REPO_ROOT):
        return resolved.relative_to(REPO_ROOT).as_posix()
    return str(path)


def _write_baseline_candidate(path: Path, runs: list[dict[str, Any]]) -> None:
    candidate = make_calibrated_baseline(runs)
    # The job embeds all measurements in one artifact. Buildkite assigns its
    # ID and URL after the test exits, and review happens after publication.
    candidate["source"] = {
        "selection": "Equal arithmetic mean of per-run statistics from this checkout.",
        "comment_url": None,
        "calibration_runs": [
            {
                "build_url": os.environ.get("BUILDKITE_BUILD_URL"),
                "job_id": os.environ.get("BUILDKITE_JOB_ID"),
                "attempt": int(os.environ.get("BUILDKITE_RETRY_COUNT") or 0) + 1,
                "artifact_id": None,
                "artifact_path": _artifact_path(path),
                "artifact_url": None,
                "artifact_sha256": None,
                "commit": run["commit"],
            }
            for run in runs
        ],
    }
    # A unique temporary file keeps a stale or linked path from corrupting
    # another file and lets concurrent publishers share an output directory.
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        dir=path.parent, prefix=f"{path.name}.", suffix=".tmp"
    )
    os.close(descriptor)
    temporary = Path(temporary_name)
    try:
        write_json(temporary, candidate)
        temporary.replace(path)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise


def _update_result(path: Path, result: dict[str, Any]) -> None:
    """Replace the result atomically so a failed update keeps the previous file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        dir=path.parent, prefix=f"{path.name}.", suffix=".tmp"
    )
    os.close(descriptor)
    temporary = Path(temporary_name)
    try:
        write_json(temporary, result)
        temporary.replace(path)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise


def _candidate_path(output: str) -> Path:
    candidate_file = Path(output) / BASELINE_FILENAME
    resolved = candidate_file.resolve()
    if resolved == get_baseline_path(BASELINE_FILENAME):
        pytest.fail("The candidate must not replace the checked-in baseline")
    override = os.environ.get("V1_PERF_BASELINE_FILE")
    if override and resolved == get_baseline_path(BASELINE_FILENAME, override=override):
        pytest.fail("The candidate must not replace the configured baseline")
    # Never publish an old candidate when a retry fails during measurement.
    candidate_file.unlink(missing_ok=True)
    return candidate_file


def _cuda_runtime() -> dict[str, Any]:
    import torch

    assert torch.cuda.is_available(), "Beam performance requires a visible CUDA device"
    # The pinned text model uses the native V2 runner in the CUDA GR worker.
    return {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "vllm": version("vllm"),
        "vllm_gr": version("vllm-gr"),
        "device": torch.cuda.get_device_name(),
        "runner": "v2",
        "beam_graph_enabled": True,
        "graph_replay_verified": False,
    }


def _finish_calibration(
    candidate_file: Path,
    runs: list[dict[str, Any]],
    tmp_path: Path,
    triples: Path,
    runtime: dict[str, Any],
) -> None:
    for number in range(len(runs) + 1, CANDIDATE_RUNS + 1):
        run = _run_measurement(tmp_path / f"run-{number}", triples, runtime)
        if runs and run["commit"] != runs[0]["commit"]:
            raise ValueError("Candidate measurements must come from the same commit")
        runs.append(run)
    _write_baseline_candidate(candidate_file, runs)
    print(f"Performance baseline candidate: {candidate_file}", flush=True)


def test_beam_h100_calibration(tmp_path: Path) -> None:
    """Collect a reviewable candidate without requiring an accepted H100 profile."""
    if not (output := os.environ.get("V1_PERF_H100_OUTPUT_DIR", "")):
        pytest.skip("Set V1_PERF_H100_OUTPUT_DIR to opt in to H100 calibration")
    candidate_file = _candidate_path(output)
    runtime = _cuda_runtime()
    assert "H100" in runtime["device"], f"Expected H100, got {runtime['device']}"
    triples = prepare_triples(tmp_path)
    _finish_calibration(candidate_file, [], tmp_path, triples, runtime)


def test_beam_v1_performance(tmp_path: Path) -> None:
    if not (output := os.environ.get("V1_PERF_OUTPUT_DIR", "")):
        pytest.skip("Set V1_PERF_OUTPUT_DIR to opt in to the Beam V1 benchmark")

    output_dir = Path(output).resolve()
    baseline_file = get_baseline_path(
        BASELINE_FILENAME, override=os.environ.get("V1_PERF_BASELINE_FILE")
    )
    if baseline_file.is_relative_to(output_dir):
        pytest.fail("The accepted baseline must be outside the measurement output directory")
    candidate_file = _candidate_path(output)
    output_dir.mkdir(parents=True, exist_ok=True)
    model = str(FIXED_WORKLOAD["model"])
    result_file = get_result_path(output_dir, model, "beam_v1_performance")
    runtime = _cuda_runtime()
    triples = prepare_triples(tmp_path)
    measurement = _run_measurement(output_dir, triples, runtime)
    result = make_baseline(measurement)
    result["comparison"] = {"complete": False, "failures": ["Comparison has not completed"]}
    write_json(result_file, result)
    # Commit and GPU metadata are now preserved in the combined result.
    for name in ("commit.txt", "gpu.csv"):
        (output_dir / name).unlink()
    print(f"Performance result: {result_file}", flush=True)
    try:
        report = compare_performance_baseline(baseline_file, result_file)
    except (OSError, ValueError, KeyError, TypeError) as error:
        report = {"complete": False, "failures": [str(error)]}
    result["comparison"] = report
    comparison_saved = False
    try:
        _update_result(result_file, result)
        comparison_saved = True
    except OSError as error:
        print(f"Performance result update failed: {error}", flush=True)
    print(json.dumps(report, indent=2), flush=True)

    # Finish the candidate even if the first run failed the comparison. A
    # calibration failure is recorded separately so it cannot mask the gate.
    runs = [measurement]
    calibration_failure: str | None = None
    try:
        _finish_calibration(candidate_file, runs, tmp_path, triples, runtime)
    except (OSError, ValueError, KeyError, TypeError, subprocess.CalledProcessError) as error:
        calibration_failure = str(error)
        print(f"Performance baseline candidate failed: {error}", flush=True)
    result["candidate"] = {
        "complete": calibration_failure is None,
        "runs": len(runs),
        "failures": [] if calibration_failure is None else [calibration_failure],
    }
    try:
        _update_result(result_file, result)
        comparison_saved = True
    except OSError as error:
        print(f"Performance result update failed: {error}", flush=True)

    if not report["complete"]:
        pytest.fail(report["failures"][0] if report["failures"] else "Comparison incomplete")
    failures = list(report["failures"])
    failures.extend(f"Calibration: {failure}" for failure in result["candidate"]["failures"])
    assert not report["failures"], "\n".join(failures)
    assert comparison_saved, "The result file does not contain the completed comparison"
