# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Gate fixed OneRec offline latency on Ascend ModelRunner V2."""

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from benchmarks.beam_search.compare_latency_ab import (
    COUNTS,
    CROSS_RUNTIME_SETUP_KEYS,
    artifact_workload_digest,
)
from tests.e2e.beam_performance_gate import (
    CALIBRATED_SCHEMA_VERSION,
    FIXED_WORKLOAD,
    compare_performance_baseline,
    load_baseline,
    make_baseline,
    make_calibrated_baseline,
    prepare_triples,
    same_workload_settings,
)
from tests.e2e.compare_beam_performance_npu import measured_case, validate_runtime
from tests.helpers.baseline import get_baseline_path, read_baseline
from tests.helpers.paths import REPO_ROOT
from tests.helpers.result import get_result_path, read_json, write_json

pytestmark = [
    pytest.mark.l4,
    pytest.mark.npu_test,
    pytest.mark.model_test,
    pytest.mark.slow,
    pytest.mark.timeout(0),
]

BASELINE = "beam_search_performance_npu.json"
CANDIDATE_RUNS = 4
DRIVER = "tests.e2e.run_beam_performance_npu"


def _run(module: str, args: list[str], log: Path) -> None:
    env = {**os.environ, "VLLM_GR_TARGET_DEVICE": "npu", "VLLM_ENABLE_V1_MULTIPROCESSING": "0"}
    if not env.get("VLLM_PLUGINS"):
        env["VLLM_PLUGINS"] = "vllm_gr,vllm_gr_ascend"
    env.pop("VLLM_USE_V2_MODEL_RUNNER", None)
    env.pop("V1_PERF_REPO_ROOT", None)
    log.parent.mkdir(parents=True, exist_ok=True)
    print(f"Running {module}, log at {log}", flush=True)
    with log.open("w", encoding="utf-8") as stream:
        subprocess.run(
            [sys.executable, "-u", "-m", module, *args],
            cwd=REPO_ROOT,
            env=env,
            stdout=stream,
            stderr=subprocess.STDOUT,
            check=True,
        )


def _prepare(tmp_path: Path, output: Path) -> dict[str, Any]:
    triples = prepare_triples(tmp_path)
    _run(
        "benchmarks.beam_search.measure_latency",
        [
            "prepare",
            "--model",
            str(FIXED_WORKLOAD["model"]),
            "--revision",
            str(FIXED_WORKLOAD["revision"]),
            "--triples",
            str(triples),
            "--output-dir",
            str(tmp_path),
            "--prompt",
            str(REPO_ROOT / "tests/resources/single_one_rec_prompt.txt"),
            "--beam-width",
            str(FIXED_WORKLOAD["beam_width"]),
            "--warmup-runs",
            str(FIXED_WORKLOAD["warmup_runs"]),
            "--measured-runs",
            str(FIXED_WORKLOAD["measured_runs"]),
        ],
        output / "prepare.log",
    )
    setup = read_json(tmp_path / "setup.json")
    # Reuse the fixed inputs only. Timing thresholds must come from the measured NPU.
    workload = load_baseline(
        get_baseline_path("beam_v1_performance.json"), accelerator="NVIDIA L4"
    )["reference"]
    settings = {k: setup[k] for k in CROSS_RUNTIME_SETUP_KEYS}
    inputs = {"settings": settings, "timing_protocol": setup.get("timing_protocol")}
    if not same_workload_settings(workload, inputs):
        raise ValueError("Beam performance setup differs from the fixed workload")
    if artifact_workload_digest(tmp_path, setup) != workload["fingerprints"]["constraints"]:
        raise ValueError("Beam performance constraints differ from the fixed workload")
    # Bind the NPU calibration to both the shared timing code and the NPU driver.
    driver = Path(__file__).with_name("run_beam_performance_npu.py")
    settings["benchmark_driver_sha256"] = hashlib.sha256(
        bytes.fromhex(setup["benchmark_driver_sha256"]) + driver.read_bytes()
    ).hexdigest()
    return {
        "commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, text=True
        ).strip(),
        **inputs,
        "fingerprints": workload["fingerprints"],
        "runtime_identities": {k: setup[k] for k in ("artifact_digest", "tokenizer_digest")},
    }


def _hardware(runtime: dict[str, Any]) -> str:
    return f"{runtime['device']} (CANN {runtime['cann']})"


def _measure(tmp_path: Path, run: Path, inputs: dict[str, Any]) -> dict[str, Any]:
    # Each Ascend engine captures one exact (batch, width) Decode shape.
    cases = {}
    runtime = None
    for count in COUNTS:
        root = run / f"b{count}"
        _run(DRIVER, [str(tmp_path / "setup.json"), str(count), str(root)], root / "worker.log")
        raw = read_json(root / "measurement.json")
        if raw["batch_size"] != count or raw["prompt"] != inputs["fingerprints"]["prompt"]:
            raise ValueError(f"B={count} batch size or prompt identity mismatch")
        if runtime is not None and raw["runtime"] != runtime:
            raise ValueError("Ascend runtime changed between batch sizes")
        runtime = raw["runtime"]
        cases[str(count)] = measured_case(raw, count)
        print(
            f"B={count} mean={cases[str(count)]['mean']:.3f} ms, "
            f"p50={cases[str(count)]['p50']:.3f} ms, p90={cases[str(count)]['p90']:.3f} ms, "
            f"Decode={cases[str(count)]['decode_workers']}",
            flush=True,
        )
    assert runtime is not None
    return {**inputs, "hardware": _hardware(runtime), "runtime": runtime, "cases": cases}


def _validate_profile(profile: dict[str, Any], *, allow_legacy: bool = False) -> None:
    # Schema 1 is a single recording. It is never an accepted Ascend reference.
    if profile["schema_version"] != CALIBRATED_SCHEMA_VERSION:
        raise ValueError("Expected a calibrated Ascend ModelRunner V2 baseline")
    runtime = profile["reference"]["runtime"]
    expected = FIXED_WORKLOAD["measured_runs"] * (FIXED_WORKLOAD["generated_steps"] - 1)
    for run in profile["calibration"]["measurements"]:
        worker_count = validate_runtime(run["runtime"], allow_legacy=allow_legacy)
        if run["runtime"] != runtime:
            raise ValueError("Inconsistent Ascend calibration runtime")
        if run["hardware"] != _hardware(run["runtime"]):
            raise ValueError("Ascend calibration hardware disagrees with device or CANN version")
        for count, case in run["cases"].items():
            workers = case.get("decode_workers")
            if (
                not isinstance(workers, list)
                or len(workers) != worker_count
                or any(
                    not isinstance(w, dict)
                    or w.get("expected") != expected
                    or w.get("full_dispatches") != expected
                    or w.get("fallbacks") != 0
                    for w in workers
                )
            ):
                raise ValueError(f"B={count} missing FULL Decode calibration evidence")


def _write_candidate(path: Path, runs: list[dict[str, Any]]) -> None:
    """Publish only a complete calibration from this checkout."""
    if len(runs) != CANDIDATE_RUNS or len({run["commit"] for run in runs}) != 1:
        raise ValueError("Expected four complete measurements from the same commit")
    candidate = make_calibrated_baseline(runs)
    _validate_profile(candidate)
    sources = []
    for number, run in enumerate(runs, start=1):
        artifact = path.parent / f"run-{number}" / "result.json"
        sources.append(
            {
                "build_url": os.environ.get("BUILDKITE_BUILD_URL"),
                "job_id": os.environ.get("BUILDKITE_JOB_ID"),
                "attempt": int(os.environ.get("BUILDKITE_RETRY_COUNT") or 0) + 1,
                "artifact_id": None,
                "artifact_path": str(artifact),
                "artifact_url": None,
                "artifact_sha256": hashlib.sha256(artifact.read_bytes()).hexdigest(),
                "commit": run["commit"],
            }
        )
    candidate["source"] = {
        "selection": "Equal arithmetic mean of per-run statistics from this checkout.",
        "comment_url": None,
        "calibration_runs": sources,
    }
    temporary = path.with_suffix(".json.tmp")
    write_json(temporary, candidate)
    temporary.replace(path)


def _reviewed_profile(baseline: Path, device: str) -> dict[str, Any] | None:
    """Validate every accepted Ascend profile and match the measured device."""
    document = read_baseline(baseline)
    profiles = document.get("hardware_baselines")
    target = device.strip().casefold()
    if profiles is None:
        profile = load_baseline(baseline)
        _validate_profile(profile, allow_legacy=True)
        expected = profile["reference"]["runtime"]["device"]
        if not isinstance(expected, str) or not expected.strip():
            raise ValueError("Missing Ascend baseline device")
        return profile if expected.strip().casefold() == target else None
    if not isinstance(profiles, dict):
        raise ValueError("Baseline hardware_baselines must be an object")
    if not profiles:
        if set(document) != {"schema_version", "hardware_baselines"}:
            raise ValueError(
                "Empty Ascend baseline must contain only schema_version and hardware_baselines"
            )
        if document.get("schema_version") != CALIBRATED_SCHEMA_VERSION:
            raise ValueError("Expected a calibrated Ascend ModelRunner V2 baseline")
        return None
    matched = None
    for key in profiles:
        profile = load_baseline(baseline, accelerator=key)
        _validate_profile(profile, allow_legacy=True)
        expected = profile["reference"]["runtime"]["device"]
        if (
            not isinstance(key, str)
            or not key.strip()
            or not isinstance(expected, str)
            or not expected.strip()
            or key.strip().casefold() != expected.strip().casefold()
        ):
            raise ValueError(f"Baseline key {key!r} disagrees with its device {expected!r}")
        if key.strip().casefold() == target:
            matched = profile
    return matched


def _compare_first_run(
    baseline: Path, result_path: Path, result: dict[str, Any]
) -> Exception | None:
    # Save the measurement before reading the accepted reference. A bad or
    # missing reference must not prevent collection of this job's candidate.
    write_json(result_path, result)
    error: Exception | None = None
    try:
        profile = _reviewed_profile(baseline, result["reference"]["runtime"]["device"])
        if profile is None:
            result["mode"] = "calibration"
            write_json(result_path, result)
            return None
        report = compare_performance_baseline(baseline, result_path)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        error = exc
        result["error"] = str(exc)
        report = {"complete": False, "failures": [str(exc)]}
    result["comparison"] = report
    write_json(result_path, result)
    print(json.dumps(report, indent=2), flush=True)
    return error


def test_beam_search_performance_npu(tmp_path: Path) -> None:
    if not (output := os.environ.get("PERF_OUTPUT_DIR", "")):
        pytest.skip("Set PERF_OUTPUT_DIR to run the NPU Beam Search performance test")
    root = Path(output).resolve()
    baseline = get_baseline_path(BASELINE, override=os.environ.get("V1_PERF_BASELINE_FILE"))
    if baseline.is_relative_to(root):
        pytest.fail("Keep the accepted baseline outside the measurement output directory")
    candidate = Path(output) / BASELINE
    if candidate.resolve() == get_baseline_path(BASELINE):
        pytest.fail("The candidate must not replace the checked-in baseline")
    # Refuse before touching any file so a rejected rerun preserves its outputs.
    if root.exists() and any(root.iterdir()):
        pytest.fail("Use a fresh output directory for NPU Beam performance")
    root.mkdir(parents=True, exist_ok=True)
    result_path = get_result_path(root, str(FIXED_WORKLOAD["model"]), "beam_search_performance_npu")
    result: dict[str, Any] = {"mode": "comparison"}
    comparison_error: Exception | None = None
    try:
        inputs = _prepare(tmp_path, root)
        runs = []
        for number in range(1, CANDIDATE_RUNS + 1):
            run = root / f"run-{number}"
            measured = _measure(tmp_path, run, inputs)
            recording = make_baseline(measured)
            write_json(run / "result.json", recording)
            runs.append(measured)
            if number == 1:
                result.update(recording)
                comparison_error = _compare_first_run(baseline, result_path, result)
        _write_candidate(candidate, runs)
    except Exception as exc:
        result["error"] = str(exc)
        write_json(result_path, result)
        raise
    print(f"Performance baseline candidate: {candidate}", flush=True)
    if result["mode"] == "calibration":
        print("Calibration only. No reviewed latency baseline for this device.", flush=True)
        return
    report = result["comparison"]
    if not report["complete"]:
        if comparison_error is not None:
            raise comparison_error
        raise ValueError(result["error"])
    assert not report["failures"], "\n".join(report["failures"])
