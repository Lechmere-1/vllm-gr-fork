# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Host tests for the fixed Ascend Beam Search latency gate."""

import copy
import hashlib
import os
import subprocess
import sys
from contextlib import nullcontext
from importlib.metadata import PackageNotFoundError
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import pytest

from benchmarks.beam_search.measure_latency import OFFLINE_TIMING_PROTOCOL
from tests.benchmarks.beam_search.test_beam_v1_performance_ab import write_artifact
from tests.e2e import run_beam_performance_npu as driver
from tests.e2e import test_beam_search_performance_npu as gate
from tests.e2e.beam_performance_gate import (
    load_baseline,
    make_calibrated_baseline,
    same_workload_settings,
)
from tests.e2e.compare_beam_performance_npu import compare_runs
from tests.helpers import baseline
from tests.helpers.paths import REPO_ROOT
from tests.helpers.result import read_json, write_json

pytestmark = [pytest.mark.cpu_test, pytest.mark.l1]

RUNNER = "vllm_gr.platforms.npu.model_runner.AscendModelRunner"
PLATFORM = "vllm_gr.platforms.npu.platform.AscendPlatform"
WORKER = {"runner": RUNNER, "device": "npu:0", "native_v2": True}


def cuda_profile() -> dict[str, Any]:
    profile: dict[str, Any] = load_baseline(
        baseline.get_baseline_path("beam_v1_performance.json"), accelerator="NVIDIA L4"
    )
    return profile


def test_checked_in_npu_latency_baseline() -> None:
    path = baseline.get_baseline_path(gate.BASELINE)
    document = read_json(path)
    assert set(document) == {"schema_version", "hardware_baselines"}
    assert document["schema_version"] == 2
    profiles = document.get("hardware_baselines")
    assert isinstance(profiles, dict)
    assert "vllm_gr.v1.worker.npu.v2.runner.AscendGRModelRunner" not in path.read_text()
    workload = cuda_profile()["reference"]
    for device in profiles:
        profile = load_baseline(path, accelerator=device)
        gate._validate_profile(profile)
        reference = profile["reference"]
        assert reference["fingerprints"] == workload["fingerprints"]
        assert same_workload_settings(workload, reference)


@pytest.fixture  # type: ignore[misc]
def recording(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    workload = cuda_profile()["reference"]
    inputs = {key: workload[key] for key in ("settings", "fingerprints", "commit")}
    runtime = {
        "device": "Ascend910B3",
        "platform": PLATFORM,
        "runner": RUNNER,
        "runner_classes": [RUNNER],
        "worker_identities": [WORKER.copy()],
        "cann": "9.3.0",
        "python": "3.12",
        "torch": "2.14.0",
        "vllm": "0.36.0rc0",
        "vllm_gr": "0.36.0rc0",
    }
    cases = {
        count: {
            "batch_size": count,
            "prompt": inputs["fingerprints"]["prompt"],
            "runtime": runtime.copy(),
            "samples_ms": [100.0] * 20,
            # Warmup counters are intentionally nonzero.
            "before": [{"full_dispatches": 20, "fallbacks": 1}],
            "after": [{"captured_shapes": [[count, 128]], "full_dispatches": 60, "fallbacks": 1}],
        }
        for count in (1, 2, 4)
    }
    calls = []
    timings: dict[int, list[float]] = {}

    def run(module: str, args: list[str], log: Path) -> None:
        assert module == gate.DRIVER
        _, batch, output = args
        assert log.parent == Path(output)
        calls.append(int(batch))
        row = cases[int(batch)].copy()
        number = int(Path(output).parent.name.removeprefix("run-"))
        if number in timings:
            row["samples_ms"] = timings[number]
        write_json(Path(output) / "measurement.json", row)

    monkeypatch.setattr(gate, "_prepare", lambda *_: inputs)
    monkeypatch.setattr(gate, "_run", run)
    monkeypatch.setattr(baseline, "BASELINE_DIR", tmp_path)
    monkeypatch.delenv("V1_PERF_BASELINE_FILE", raising=False)
    monkeypatch.setenv("PERF_OUTPUT_DIR", str(tmp_path / "calibration"))
    return {"calls": calls, "cases": cases, "timings": timings}


def _first_candidate(tmp_path: Path) -> Path:
    """A missing reference fails only after the first candidate has been saved."""
    with pytest.raises(ValueError, match="Missing baseline"):
        gate.test_beam_search_performance_npu(tmp_path)
    baseline: str = gate.BASELINE
    assert not (tmp_path / baseline).exists()
    return tmp_path / "calibration" / baseline


def _calibrated_for_device(tmp_path: Path, device: str) -> dict[str, Any]:
    profile = read_json(_first_candidate(tmp_path))
    for run in profile["calibration"]["measurements"]:
        run["runtime"]["device"] = device
        run["hardware"] = f"{device} (CANN {run['runtime']['cann']})"
    candidate: dict[str, Any] = make_calibrated_baseline(profile["calibration"]["measurements"])
    return candidate


@pytest.mark.parametrize("wrapped", [False, True])  # type: ignore[misc]
def test_unprofiled_device_publishes_calibration(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, recording: dict[str, Any], wrapped: bool
) -> None:
    profile = _calibrated_for_device(tmp_path, "Ascend910B4")
    if wrapped:
        profile = {"schema_version": 2, "hardware_baselines": {"Ascend910B4": profile}}
    write_json(tmp_path / gate.BASELINE, profile)
    output = tmp_path / "unprofiled"
    monkeypatch.setenv("PERF_OUTPUT_DIR", str(output))
    recording["calls"].clear()
    gate.test_beam_search_performance_npu(tmp_path)
    assert recording["calls"] == [1, 2, 4] * 4
    result = read_json(next(output.glob("result_*.json")))
    assert result["mode"] == "calibration"
    assert "comparison" not in result
    gate._validate_profile(load_baseline(output / gate.BASELINE, accelerator="Ascend910B3"))


def test_empty_baseline_publishes_calibration(
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    recording: dict[str, Any],
) -> None:
    write_json(tmp_path / gate.BASELINE, {"schema_version": 2, "hardware_baselines": {}})
    output = tmp_path / "calibration-only"
    monkeypatch.setenv("PERF_OUTPUT_DIR", str(output))
    recording["calls"].clear()
    gate.test_beam_search_performance_npu(tmp_path)
    assert recording["calls"] == [1, 2, 4] * 4
    result = read_json(next(output.glob("result_*.json")))
    assert result["mode"] == "calibration"
    assert "Calibration only" in capsys.readouterr().out
    assert (output / gate.BASELINE).is_file()


@pytest.mark.parametrize("layout", ["device_entry", "candidate_fields"])  # type: ignore[misc]
def test_misplaced_candidate_fails_after_publishing_candidate(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    recording: dict[str, Any],
    layout: str,
) -> None:
    candidate = read_json(_first_candidate(tmp_path))
    document: dict[str, Any] = {"schema_version": 2, "hardware_baselines": {}}
    if layout == "device_entry":
        document[candidate["reference"]["runtime"]["device"]] = candidate
    else:
        document.update(candidate)
    write_json(tmp_path / gate.BASELINE, document)
    output = tmp_path / "misplaced-baseline"
    monkeypatch.setenv("PERF_OUTPUT_DIR", str(output))
    recording["calls"].clear()
    with pytest.raises(ValueError, match="only schema_version and hardware_baselines"):
        gate.test_beam_search_performance_npu(tmp_path)
    assert recording["calls"] == [1, 2, 4] * 4
    result = read_json(next(output.glob("result_*.json")))
    assert result["mode"] == "comparison"
    assert result["error"] and not result["comparison"]["complete"]
    assert (output / gate.BASELINE).is_file()


@pytest.mark.parametrize("layout", ["wrong_key", "cuda"])  # type: ignore[misc]
def test_calibration_requires_valid_ascend_profiles(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    recording: dict[str, Any],
    layout: str,
) -> None:
    if layout == "wrong_key":
        profile = _calibrated_for_device(tmp_path, "Ascend910B4")
        write_json(
            tmp_path / gate.BASELINE,
            {
                "schema_version": profile["schema_version"],
                "hardware_baselines": {"Ascend910B4x": profile},
            },
        )
    else:
        write_json(
            tmp_path / gate.BASELINE,
            read_json(REPO_ROOT / "tests/baseline/beam_v1_performance.json"),
        )
    output = tmp_path / "invalid-baseline"
    monkeypatch.setenv("PERF_OUTPUT_DIR", str(output))
    recording["calls"].clear()
    with pytest.raises(ValueError):
        gate.test_beam_search_performance_npu(tmp_path)
    assert recording["calls"] == [1, 2, 4] * 4
    result = read_json(next(output.glob("result_*.json")))
    assert result["mode"] == "comparison"
    assert result["error"] and not result["comparison"]["complete"]
    assert (output / gate.BASELINE).is_file()


def test_baseline_read_error_completes_candidate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, recording: dict[str, Any]
) -> None:
    write_json(tmp_path / gate.BASELINE, {"unused": True})

    def unreadable(_: Path) -> dict[str, Any]:
        raise PermissionError(13, "Permission denied")

    monkeypatch.setattr(gate, "read_baseline", unreadable)
    output = tmp_path / "unreadable-baseline"
    monkeypatch.setenv("PERF_OUTPUT_DIR", str(output))
    recording["calls"].clear()
    with pytest.raises(PermissionError, match="Permission denied"):
        gate.test_beam_search_performance_npu(tmp_path)
    assert recording["calls"] == [1, 2, 4] * 4
    result = read_json(next(output.glob("result_*.json")))
    assert result["error"] and not result["comparison"]["complete"]
    assert (output / gate.BASELINE).is_file()


def test_compare_and_publish_current_job(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, recording: dict[str, Any]
) -> None:
    candidate = _first_candidate(tmp_path)
    assert recording["calls"] == [1, 2, 4] * 4
    profile = load_baseline(candidate, accelerator="Ascend910B3")
    assert len(profile["calibration"]["measurements"]) == 4
    assert profile["reference"]["hardware"] == "Ascend910B3 (CANN 9.3.0)"
    assert profile["reference"]["runtime"]["runner"] == RUNNER
    assert profile["reference"]["runtime"]["worker_identities"] == [WORKER]
    assert profile["reference"]["cases"]["1"]["mean"] == 100
    assert "samples_ms" not in profile["reference"]["cases"]["1"]

    accepted = tmp_path / gate.BASELINE
    accepted.write_bytes(candidate.read_bytes())
    output = tmp_path / "compare"
    monkeypatch.setenv("PERF_OUTPUT_DIR", str(output))
    monkeypatch.setenv("BUILDKITE_JOB_ID", "current-job")
    # A newer CANN version on the same device can use the accepted profile.
    for case in recording["cases"].values():
        case["runtime"]["cann"] = "9.4.0"
    # Exactly +3% passes. The three slower runs affect only the new candidate.
    recording["timings"].update(
        {n: [value] * 20 for n, value in enumerate((103, 105, 107, 109), 1)}
    )
    gate.test_beam_search_performance_npu(tmp_path)
    assert recording["calls"] == [1, 2, 4] * 8
    result = read_json(next(output.glob("result_*.json")))
    report = result["comparison"]
    assert len(report["rows"]) == 9 and not report["failures"]
    assert report["baseline_hardware"] == "Ascend910B3"
    assert report["baseline_calibration_runs"] == 4
    assert result["reference"]["cases"]["1"]["mean"] == 103

    current = load_baseline(output / gate.BASELINE, accelerator="Ascend910B3")
    gate._validate_profile(current)
    assert current["reference"]["hardware"] == "Ascend910B3 (CANN 9.4.0)"
    assert current["reference"]["cases"]["1"]["mean"] == 106
    runs = current["calibration"]["measurements"]
    assert len(runs) == 4
    sources = current["source"]["calibration_runs"]
    assert len(sources) == len(runs)
    for i, source in enumerate(sources, 1):
        raw = output / f"run-{i}" / "result.json"
        assert runs[i - 1] == read_json(raw)["reference"]
        assert source["job_id"] == "current-job"
        assert source["commit"] == runs[i - 1]["commit"]
        assert Path(source["artifact_path"]) == raw
        assert source["artifact_sha256"] == hashlib.sha256(raw.read_bytes()).hexdigest()
    assert accepted.read_bytes() == candidate.read_bytes()


def test_regression_still_publishes_candidate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, recording: dict[str, Any]
) -> None:
    original = _first_candidate(tmp_path).read_bytes()
    accepted = tmp_path / "custom.json"
    accepted.write_bytes(original)
    monkeypatch.setenv("V1_PERF_BASELINE_FILE", str(accepted))
    output = tmp_path / "regression"
    monkeypatch.setenv("PERF_OUTPUT_DIR", str(output))
    recording["cases"][4]["samples_ms"] = [100.0] * 17 + [105.0] * 3
    with pytest.raises(AssertionError, match="B=4 p90"):
        gate.test_beam_search_performance_npu(tmp_path)
    assert len(read_json(next(output.glob("result_*.json")))["comparison"]["failures"]) == 1
    assert load_baseline(output / gate.BASELINE)["reference"]["cases"]["4"]["p90"] == 105
    assert accepted.read_bytes() == original


def test_incomplete_candidate_keeps_first_verdict(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, recording: dict[str, Any]
) -> None:
    (tmp_path / gate.BASELINE).write_bytes(_first_candidate(tmp_path).read_bytes())
    output = tmp_path / "reused"
    monkeypatch.setenv("PERF_OUTPUT_DIR", str(output))
    recording["timings"][4] = [100.0] * 19
    with pytest.raises(ValueError, match="20 finite"):
        gate.test_beam_search_performance_npu(tmp_path)
    result = read_json(next(output.glob("result_*.json")))
    assert result["comparison"]["complete"] and result["error"]
    assert not (output / gate.BASELINE).exists()


def test_rejected_rerun_preserves_candidate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, recording: dict[str, Any]
) -> None:
    candidate = _first_candidate(tmp_path)
    original = candidate.read_bytes()
    calls = len(recording["calls"])
    monkeypatch.setenv("PERF_OUTPUT_DIR", str(tmp_path / "calibration"))
    with pytest.raises(pytest.fail.Exception, match="fresh"):
        gate.test_beam_search_performance_npu(tmp_path)
    assert candidate.read_bytes() == original
    assert len(recording["calls"]) == calls


@pytest.mark.parametrize(
    "fault",
    [
        "runner",
        "platform",
        "device",
        "batch",
        "samples",
        "prompt",
        "shape",
        "extra_shape",
        "fallback",
        "replay",
    ],
)  # type: ignore[misc]
def test_reject_invalid_measurement(tmp_path: Path, recording: dict[str, Any], fault: str) -> None:
    raw = recording["cases"][2]
    if fault == "runner":
        raw["runtime"]["runner"] = "v1"
    elif fault == "platform":
        raw["runtime"]["platform"] = "vllm_gr.platforms.npu.platform.OtherPlatform"
    elif fault == "device":
        raw["runtime"]["device"] = "Ascend910B4"
    elif fault == "batch":
        raw["batch_size"] = 4
    elif fault == "samples":
        raw["samples_ms"].pop()
    elif fault == "prompt":
        raw["prompt"] = "sha256:" + "a" * 64
    elif fault == "shape":
        raw["after"][0]["captured_shapes"] = [[1, 128]]
    elif fault == "extra_shape":
        raw["after"][0]["captured_shapes"] = [[2, 128], [1, 128]]
    elif fault == "fallback":
        raw["after"][0]["fallbacks"] += 1
    else:
        raw["after"][0]["full_dispatches"] -= 1
    with pytest.raises((ValueError, RuntimeError)):
        gate.test_beam_search_performance_npu(tmp_path)
    output = tmp_path / "calibration"
    assert not (output / gate.BASELINE).exists()
    assert read_json(next(output.glob("result_*.json")))["error"]


@pytest.mark.parametrize("fault", ["missing", "single", "runner", "replay"])  # type: ignore[misc]
def test_only_reviewed_device_calibrations(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, recording: dict[str, Any], fault: str
) -> None:
    profile = read_json(_first_candidate(tmp_path))
    root = tmp_path / "calibration"
    if fault == "single":
        profile = read_json(root / "run-1/result.json")
    elif fault in ("runner", "replay"):
        runs = copy.deepcopy(profile["calibration"]["measurements"])
        if fault == "runner":
            runs[1]["runtime"]["runner"] = "v1"
        else:
            runs[1]["cases"]["4"]["decode_workers"][0]["fallbacks"] = 1
        profile = make_calibrated_baseline(runs)
    if fault != "missing":
        write_json(tmp_path / gate.BASELINE, profile)
    output = tmp_path / "compare"
    monkeypatch.setenv("PERF_OUTPUT_DIR", str(output))
    with pytest.raises(ValueError):
        gate.test_beam_search_performance_npu(tmp_path)
    failed = read_json(next(output.glob("result_*.json")))
    assert failed["error"] and failed["reference"]["cases"]["1"]["samples_ms"]
    assert not failed["comparison"]["complete"]
    assert (output / gate.BASELINE).is_file()
    assert (tmp_path / gate.BASELINE).exists() == (fault != "missing")


@pytest.mark.parametrize(  # type: ignore[misc]
    ("changes", "error"),
    [
        ({"runner_classes": []}, "runner classes"),
        ({"runner_classes": [""]}, "runner classes"),
        ({"runner_classes": ["   "]}, "runner classes"),
        ({"runner_classes": [RUNNER, None]}, "runner classes"),
        ({"runner_classes": "x"}, "runner classes"),
        ({"cann": "  "}, "CANN version"),
        ({"worker_identities": None}, "identity per worker"),
        ({"worker_identities": []}, "identity per worker"),
        ({"worker_identities": [{**WORKER, "native_v2": False}]}, "Ascend V2 identity"),
        ({"worker_identities": [{**WORKER, "device": "cpu"}]}, "Ascend V2 identity"),
        ({"platform": "vllm_gr.platforms.npu.platform.OtherPlatform"}, "native Ascend"),
        (
            {
                "runner": "vllm_gr.v1.worker.npu.v2.runner.AscendGRModelRunner",
                "runner_classes": ["vllm_gr.v1.worker.npu.v2.runner.AscendGRModelRunner"],
                "worker_identities": [
                    {
                        "runner": "vllm_gr.v1.worker.npu.v2.runner.AscendGRModelRunner",
                        "device": "npu:0",
                        "native_v2": True,
                    }
                ],
            },
            "native Ascend ModelRunner V2",
        ),
    ],
)
def test_comparison_rejects_invalid_saved_runtime(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    recording: dict[str, Any],
    changes: dict[str, Any],
    error: str,
) -> None:
    profile = read_json(_first_candidate(tmp_path))
    runs = profile["calibration"]["measurements"]
    # Identical bad values in every run pass a consistency-only check.
    for run in runs:
        run["runtime"].update(changes)
    write_json(tmp_path / gate.BASELINE, make_calibrated_baseline(runs))
    monkeypatch.setenv("PERF_OUTPUT_DIR", str(tmp_path / "compare"))
    with pytest.raises(ValueError, match=error):
        gate.test_beam_search_performance_npu(tmp_path)


def test_check_each_saved_worker(tmp_path: Path, recording: dict[str, Any]) -> None:
    runs = read_json(_first_candidate(tmp_path))["calibration"]["measurements"]
    for run in runs:
        run["runtime"]["runner_classes"].append(RUNNER)
        run["runtime"]["worker_identities"].append({**WORKER, "device": "npu:1"})
        for case in run["cases"].values():
            workers = case["decode_workers"]
            workers.append(workers[0].copy())
    gate._validate_profile(make_calibrated_baseline(runs))
    for run in runs:
        run["runtime"]["worker_identities"][1]["device"] = "cuda:1"
    with pytest.raises(ValueError, match="identity for worker 1"):
        gate._validate_profile(make_calibrated_baseline(runs))


@pytest.mark.parametrize("hardware", ["Ascend910B4 (CANN 9.3.0)", "Ascend910B3 (CANN 9.2.0)"])  # type: ignore[misc]
def test_reject_inconsistent_saved_hardware(
    tmp_path: Path, recording: dict[str, Any], hardware: str
) -> None:
    runs = read_json(_first_candidate(tmp_path))["calibration"]["measurements"]
    for run in runs:
        run["hardware"] = hardware
    with pytest.raises(ValueError, match="calibration hardware"):
        gate._validate_profile(make_calibrated_baseline(runs))


@pytest.mark.parametrize("expected", [38, None])  # type: ignore[misc]
def test_reject_inconsistent_saved_replay_count(
    tmp_path: Path, recording: dict[str, Any], expected: int | None
) -> None:
    runs = read_json(_first_candidate(tmp_path))["calibration"]["measurements"]
    worker = runs[-1]["cases"]["4"]["decode_workers"][0]
    if expected is None:
        del worker["expected"]
    else:
        worker["expected"] = expected
    with pytest.raises(ValueError, match="B=4 missing FULL Decode"):
        gate._validate_profile(make_calibrated_baseline(runs))


def test_protect_accepted_baseline_and_reject_stale_results(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, recording: dict[str, Any]
) -> None:
    accepted = tmp_path / gate.BASELINE
    write_json(accepted, {"unchanged": True})
    monkeypatch.setenv("PERF_OUTPUT_DIR", str(tmp_path))
    monkeypatch.setenv("V1_PERF_BASELINE_FILE", str(tmp_path.parent / "override.json"))
    with pytest.raises(pytest.fail.Exception, match="checked-in baseline"):
        gate.test_beam_search_performance_npu(tmp_path)
    assert read_json(accepted) == {"unchanged": True}
    monkeypatch.setenv("PERF_OUTPUT_DIR", str(tmp_path / "calibration"))
    write_json(tmp_path / "calibration/run-1/b1/measurement.json", {})
    with pytest.raises(pytest.fail.Exception, match="fresh"):
        gate.test_beam_search_performance_npu(tmp_path)
    assert not recording["calls"]


def test_worker_launch_uses_in_process_v2(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    launch = Mock()
    monkeypatch.setattr(subprocess, "run", launch)
    monkeypatch.delenv("VLLM_PLUGINS", raising=False)
    monkeypatch.setenv("VLLM_USE_V2_MODEL_RUNNER", "0")
    monkeypatch.setenv("VLLM_ENABLE_V1_MULTIPROCESSING", "1")
    gate._run(gate.DRIVER, ["setup.json", "1", str(tmp_path)], tmp_path / "worker.log")
    env = launch.call_args.kwargs["env"]
    assert env["VLLM_GR_TARGET_DEVICE"] == "npu"
    assert env["VLLM_PLUGINS"] == "vllm_gr,vllm_gr_ascend"
    assert env["VLLM_ENABLE_V1_MULTIPROCESSING"] == "0"
    assert "VLLM_USE_V2_MODEL_RUNNER" not in env


def test_worker_launch_preserves_explicit_plugins(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    launch = Mock()
    monkeypatch.setattr(subprocess, "run", launch)
    monkeypatch.setenv("VLLM_PLUGINS", "vllm_gr_ascend,vllm_gr")
    gate._run(gate.DRIVER, ["setup.json", "1", str(tmp_path)], tmp_path / "worker.log")
    assert launch.call_args.kwargs["env"]["VLLM_PLUGINS"] == "vllm_gr_ascend,vllm_gr"


@pytest.mark.parametrize("profile", [None, "full", "decode"])  # type: ignore[misc]
def test_driver_measures_only_after_warmup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, profile: str | None
) -> None:
    import vllm.platforms as vllm_platforms

    from vllm_gr import platforms

    prompt = tmp_path / "prompt.txt"
    prompt.write_text("request", encoding="utf-8")
    setup = cuda_profile()["reference"]["settings"]
    setup.update(
        prompt=str(prompt),
        gr={
            "beam_graph_enabled": True,
            "worker_decision": True,
            "beam_width": [128, 128, 128],
            "candidate_width": [128, 128, 128],
            "max_decode_steps": 3,
            "constraint_mode": "table",
            "constraint_table": {
                "backend": "npu",
                "max_top_k": 128,
                "path": str(tmp_path / "constraint_table.safetensors"),
                "format": "constraint_table_v1",
                "digests": {
                    "artifact": "sha256:" + "a" * 64,
                    "tokenizer": "sha256:" + "b" * 64,
                },
            },
        },
    )
    monkeypatch.delenv("VLLM_USE_V2_MODEL_RUNNER", raising=False)
    monkeypatch.delenv("VLLM_ENABLE_V1_MULTIPROCESSING", raising=False)
    tokenizer = SimpleNamespace(encode=lambda text, **_: [42] if text == "\n" else [int(text[-1])])
    worker = SimpleNamespace(device=SimpleNamespace(index=2))
    llm = SimpleNamespace(get_tokenizer=lambda: tokenizer, collective_rpc=lambda fn: [fn(worker)])
    npu = SimpleNamespace(is_available=lambda: True, get_device_name=lambda _: "Ascend910B3")

    class AscendPlatform:
        @classmethod
        def get_device_uuid(cls, index: int) -> str:
            return f"device-{index}"

    AscendPlatform.__module__ = "vllm_gr.platforms.npu.platform"
    AscendPlatform.__qualname__ = "AscendPlatform"

    class AscendGRPlatform(AscendPlatform):
        pass

    AscendGRPlatform.__module__ = "vllm_gr.platforms.npu.gr_platform"
    AscendGRPlatform.__qualname__ = "AscendGRPlatform"

    native_platform = AscendPlatform()
    monkeypatch.setattr(vllm_platforms, "current_platform", native_platform)
    monkeypatch.setattr(platforms, "_vendor_platform", None)
    monkeypatch.setattr(platforms, "_current_gr_platform", None)
    monkeypatch.setattr(platforms, "_native_platform", None)
    monkeypatch.setattr(platforms, "get_current_gr_platform", lambda: AscendGRPlatform())
    monkeypatch.setattr(platforms, "fence_attention_selection_cache", lambda: None)
    monkeypatch.setattr(platforms, "select_gr_attention_backend", lambda _config: False)

    def construct_engine(*_args: Any, **_kwargs: Any) -> Any:
        assert os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] == "0"
        assert platforms.install_gr_platform_on_worker(SimpleNamespace(attention_config=None))
        assert type(vllm_platforms.current_platform) is AscendGRPlatform
        return nullcontext(llm)

    engine = Mock(side_effect=construct_engine)
    gr = SimpleNamespace(__file__=str(REPO_ROOT / "vllm_gr/entrypoints/gr.py"), GRLLM=engine)
    snapshot = Mock(return_value="pinned")

    def installed(name: str) -> str:
        if name == "vllm-ascend":
            raise PackageNotFoundError(name)
        return "0.36.0rc0"

    for name, module in {
        "torch_npu": SimpleNamespace(__version__="2.14.0", npu=npu),
        "torch_npu.utils": SimpleNamespace(
            get_cann_version=lambda name: "9.3.0" if name == "CANN" else None
        ),
        "huggingface_hub": SimpleNamespace(snapshot_download=snapshot),
        "vllm_gr.entrypoints": SimpleNamespace(gr=gr),
        "vllm_gr.sampling_params": SimpleNamespace(BeamSearchParams=SimpleNamespace),
    }.items():
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.setattr(driver, "version", installed)
    check = Mock(return_value=[WORKER])
    monkeypatch.setattr(driver, "verify_npu_workers", check)
    timer = Mock(side_effect=range(1, 31))
    monkeypatch.setattr(driver, "_measure_offline_batch", timer)
    monkeypatch.setattr(driver, "read_graph_execution", lambda *_a, **_kw: [timer.call_count])
    if profile:
        table = setup["gr"]["constraint_table"]
        table["digests"]["artifact"] = write_artifact(tmp_path, table["digests"]["tokenizer"])
        setup["model"] = str(tmp_path)
        (tmp_path / "config.json").write_text("{}", encoding="utf-8")
        (tmp_path / "model.safetensors").write_bytes(b"weights")
        resets: list[int] = []
        npu.reset_peak_memory_stats = lambda: resets.append(timer.call_count)
        npu.max_memory_allocated = lambda: 50
        npu.max_memory_reserved = lambda: 100
    driver.measure_batch(setup, 2, tmp_path, profile=profile)
    check.assert_called_once_with(llm)
    if profile:
        snapshot.assert_not_called()
        assert resets == [10]
        saved = read_json(tmp_path / "measurement.json")
        assert saved["peak_allocated_bytes"] == 50 and saved["peak_reserved_bytes"] == 100
        assert "path" not in saved["workload"]["gr"]["constraint_table"]
        assert saved["profile"] == profile
        assert saved["runtime"]["worker_identities"] == [{**WORKER, "device_uuid": "device-2"}]
        assert saved["workload"]["constraint_digest"] == driver._constraint_digest(table)
    else:
        snapshot.assert_called_once_with(repo_id=setup["model"], revision=setup["revision"])
        assert "profile" not in read_json(tmp_path / "measurement.json")
    kwargs = engine.call_args.kwargs
    assert kwargs["gr"]["constraint_table"]["backend"] == "platform"
    assert setup["gr"]["constraint_table"]["backend"] == "npu"
    assert kwargs["gr"]["beam_batch_sizes"] == [2]
    assert kwargs["gr"]["decode_graph_batch_size"] == 2
    assert kwargs["gr"]["decode_graph_widths"] == [128]
    assert kwargs["gr"]["prefill_graph_enabled"] is (profile == "full")
    if profile == "full":
        assert kwargs["gr"]["prefill_token_buckets"] == [2048]
    from vllm_gr.config import load_gr_config
    from vllm_gr.platforms.npu.gr_platform import resolve_options

    native_config = load_gr_config(overrides=kwargs["gr"])
    vllm_config = SimpleNamespace(additional_config={})
    native_config.write_to_vllm_config(vllm_config)
    assert resolve_options(vllm_config) == {"stage_lm_head": True}
    assert not kwargs["enable_prefix_caching"] and not kwargs["enable_chunked_prefill"]
    _, prompts, params, _, rows, count, width = timer.call_args.args
    assert len(prompts) == count == 2 and width == params.beam_width == 128
    assert params.max_tokens == 5 and params.temperature == 0
    assert rows == [[42] * 1022 + [i] for i in range(4)]
    raw = read_json(tmp_path / "measurement.json")
    assert raw["runtime"]["platform"] == PLATFORM
    assert raw["runtime"]["runner"] == RUNNER
    assert raw["runtime"]["runner_classes"] == [RUNNER]
    assert raw["runtime"]["worker_identities"] == (
        [{**WORKER, "device_uuid": "device-2"}] if profile else [WORKER]
    )
    assert raw["runtime"]["cann"] == "9.3.0"
    assert "vllm_ascend" not in raw["runtime"]
    assert raw["samples_ms"] == list(range(11, 31))
    assert raw["before"] == [10] and raw["after"] == [30]


def test_prepare_uses_cuda_l4_hardware_profile(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    profile = cuda_profile()
    reference = profile["reference"]
    monkeypatch.setattr(baseline, "BASELINE_DIR", tmp_path)
    write_json(
        tmp_path / "beam_v1_performance.json",
        {
            "schema_version": profile["schema_version"],
            "hardware_baselines": {"NVIDIA L4": profile},
        },
    )
    setup = {**reference["settings"], **reference["runtime_identities"]}
    setup["timing_protocol"] = "beam-compact-decode-sync-v1"
    setup["benchmark_driver_sha256"] = "f" * 64
    write_json(tmp_path / "setup.json", setup)
    monkeypatch.setattr(gate, "prepare_triples", lambda _: tmp_path / "triples.json")
    monkeypatch.setattr(gate, "_run", Mock())
    monkeypatch.setattr(
        gate, "artifact_workload_digest", lambda *_: reference["fingerprints"]["constraints"]
    )
    inputs = gate._prepare(tmp_path, tmp_path / "out")
    assert inputs["fingerprints"] == reference["fingerprints"]
    assert "cases" not in inputs
    driver = REPO_ROOT / "tests/e2e/run_beam_performance_npu.py"
    assert inputs["timing_protocol"] == setup["timing_protocol"]
    assert (
        inputs["settings"]["benchmark_driver_sha256"]
        == hashlib.sha256(
            bytes.fromhex(setup["benchmark_driver_sha256"]) + driver.read_bytes()
        ).hexdigest()
    )


@pytest.mark.parametrize("changed", ["settings", "constraints", "timing"])  # type: ignore[misc]
def test_calibration_rejects_workload_drift(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, changed: str
) -> None:
    setup = cuda_profile()["reference"]["settings"]
    setup["timing_protocol"] = "other" if changed == "timing" else "beam-compact-decode-sync-v1"
    if changed == "settings":
        setup["warmup_runs"] = 0
    write_json(tmp_path / "setup.json", setup)
    monkeypatch.setattr(gate, "prepare_triples", lambda _: tmp_path / "triples.json")
    monkeypatch.setattr(gate, "_run", Mock())
    monkeypatch.setattr(gate, "artifact_workload_digest", lambda *_: "invalid")
    with pytest.raises(ValueError, match="fixed workload"):
        gate._prepare(tmp_path, tmp_path / "out")


def test_driver_rejects_multiprocessing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("VLLM_ENABLE_V1_MULTIPROCESSING", "1")
    with pytest.raises(ValueError, match="MULTIPROCESSING=0"):
        driver.measure_batch({}, 1, tmp_path, profile="full")


def _standalone(
    root: Path,
    recording: dict[str, Any],
    mode: str = "full",
    *,
    tokenizer: str = "b",
    tensor: int = 1,
) -> None:
    root.mkdir(exist_ok=True)
    tokenizer_digest = "sha256:" + tokenizer * 64
    digests = {
        "artifact": write_artifact(root, tokenizer_digest, tensor),
        "tokenizer": tokenizer_digest,
    }
    digest = driver._constraint_digest(
        {"path": root / "constraint_table.safetensors", "digests": digests}
    )
    full = mode == "full"
    for count, raw in copy.deepcopy(recording["cases"]).items():
        raw["runtime"]["torch_npu"] = "2.14.0"
        raw["runtime"]["worker_identities"][0]["device_uuid"] = "card-a"
        gr = {
            "beam_graph_enabled": True,
            "worker_decision": True,
            "constraint_mode": "table",
            "beam_width": [128] * 3,
            "candidate_width": [128] * 3,
            "max_decode_steps": 3,
            "beam_batch_sizes": [count],
            "decode_graph_batch_size": count,
            "decode_graph_widths": [128],
            "prefill_graph_enabled": full,
            "constraint_table": {"digests": digests},
        }
        if full:
            gr["prefill_token_buckets"] = [count * 1024]
        raw.update(
            profile=mode,
            workload={
                "driver_sha256": "e" * 64,
                "constraint_digest": digest,
                "model_sha256": "f" * 64,
                "timing_protocol": OFFLINE_TIMING_PROTOCOL,
                "input_tokens": 1024,
                "max_model_len": 8192,
                "max_num_batched_tokens": 8192,
                "gpu_memory_utilization": 0.7,
                "warmup_runs": 10,
                "measured_runs": 20,
                "gr": gr,
            },
            peak_allocated_bytes=50,
            peak_reserved_bytes=100,
        )
        raw["before"][0].update(decode_mode="xllm", replays={"TND": 10 if full else 0, "BSND": 0})
        raw["after"][0].update(decode_mode="xllm", replays={"TND": 30 if full else 0, "BSND": 0})
        write_json(root / f"b{count}" / "measurement.json", raw)


@pytest.mark.parametrize("mode", ["decode", "full"])  # type: ignore[misc]
def test_version_comparison(tmp_path: Path, recording: dict[str, Any], mode: str) -> None:
    left, right = tmp_path / "old", tmp_path / "new"
    _standalone(left, recording, mode)
    for raw in recording["cases"].values():
        raw["runtime"]["vllm"] = "new"
        raw["samples_ms"] = [103.0] * 20
    _standalone(right, recording, mode, tokenizer="c")
    report = compare_runs(left, right)
    assert report["reference"]["constraint_digests"] != report["candidate"]["constraint_digests"]
    assert not report["failures"]
    assert report["change_percent"]["1"]["mean"] == pytest.approx(3)
    case = report["candidate"]["cases"]["4"]
    assert case["decode_workers"][0]["full_dispatches"] == 40
    assert case["prefill_workers"][0]["TND"] == (20 if mode == "full" else 0)
    assert case["peak_allocated_bytes"] == 50
    recording["cases"][2]["samples_ms"] = [100.0] * 17 + [110.0] * 3
    _standalone(right, recording, mode)
    failures = compare_runs(left, right)["failures"]
    assert len(failures) == 1 and "B=2 p90" in failures[0]


@pytest.mark.parametrize(  # type: ignore[misc]
    ("fault", "reason"),
    [
        ("uuid", "worker_identities"),
        ("missing_uuid", "UUID"),
        ("mixed_uuid", "changed within"),
        ("mixed_digest", "changed within"),
        ("tensor", "workloads"),
        ("warmup_only", "Prefill"),
        ("partial_decode", "Decode replays"),
        ("missing_counters", "Prefill"),
        ("device", "device"),
        ("model", "workloads"),
        ("prompt", "workloads"),
        ("driver", "workloads"),
        ("memory", "allocator"),
        ("mode", "workloads"),
        ("bucket", "Beam settings"),
        ("calls", "Beam settings"),
        ("fingerprint", "fingerprint"),
        ("decode_mode", "xLLM Decode"),
        ("mixed", "changed within"),
    ],
)
def test_reject_incompatible_version_comparison(
    tmp_path: Path, recording: dict[str, Any], fault: str, reason: str
) -> None:
    left, right = tmp_path / "old", tmp_path / "new"
    _standalone(left, recording)
    _standalone(
        right,
        recording,
        "decode" if fault == "mode" else "full",
        tensor=2 if fault == "tensor" else 1,
    )
    for batch in (1, 2, 4):
        path = right / f"b{batch}" / "measurement.json"
        raw = read_json(path)
        if fault == "uuid" or (fault == "mixed_uuid" and batch == 4):
            raw["runtime"]["worker_identities"][0]["device_uuid"] = "card-b"
        elif fault == "missing_uuid":
            del raw["runtime"]["worker_identities"][0]["device_uuid"]
        elif fault == "mixed_digest" and batch == 4:
            raw["workload"]["gr"]["constraint_table"]["digests"]["tokenizer"] = "sha256:" + "1" * 64
        elif fault == "warmup_only":
            raw["after"][0]["replays"]["TND"] = 10
        elif fault == "partial_decode":
            raw["after"][0]["full_dispatches"] -= 1
        elif fault == "missing_counters":
            del raw["before"][0]["replays"]
        elif fault == "device":
            raw["runtime"]["device"] = "Ascend910B4"
        elif fault in ("model", "driver"):
            raw["workload"][f"{fault}_sha256"] = "3" * 64
        elif fault == "memory":
            raw["peak_allocated_bytes"] = 0
        elif fault == "prompt":
            raw["prompt"] = "sha256:" + "1" * 64
        elif fault == "calls":
            raw["workload"]["warmup_runs"] = 0
        elif fault == "fingerprint":
            raw["workload"]["gr"]["constraint_table"]["digests"]["artifact"] = ""
        elif fault == "decode_mode":
            raw["after"][0]["decode_mode"] = "eager"
        elif fault == "bucket":
            raw["workload"]["gr"]["prefill_token_buckets"] = [64]
        elif fault == "mixed" and batch == 4:
            raw["workload"]["gpu_memory_utilization"] = 0.6
        write_json(path, raw)
    with pytest.raises((ValueError, RuntimeError), match=reason):
        compare_runs(left, right)
