# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Check Recall process isolation, confirmation runs and retained diagnostics."""

import json
import os
import runpy
import shutil
import subprocess
import sys
from pathlib import Path
from threading import Barrier
from types import SimpleNamespace
from unittest.mock import Mock, patch
from uuid import UUID

import pytest

from benchmarks.beam_search.compare_recall_baseline import (
    RECALL_SAMPLE_IDS,
    TASKS,
    main,
    read_recall_baseline,
    summarize,
)
from benchmarks.beam_search.measure_onerec_recall import recall_gr_config
from tests.benchmarks.beam_search.beam_recall import (
    check_profile_only_replay,
    install_l4_reference,
    make_repeated_results,
    set_sid_recall,
)
from tests.e2e import beam_recall_gate as benchmark
from tests.e2e import test_beam_search_recall_gpu as cuda
from tests.helpers.baseline import select_hardware_baseline
from tests.helpers.paths import REPO_ROOT
from tests.helpers.result import write_json
from tools.ci import cuda_devices
from vllm_gr.config import gr_config_from_mapping
from vllm_gr.v1.attention.backends import beam_prefix_policy as policy

pytestmark = [pytest.mark.l1, pytest.mark.cpu_test]


def _record_cuda_tier(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> tuple[Path, list[list[str]]]:
    source = tmp_path / "source"
    source.mkdir()
    make_repeated_results(source, monkeypatch, accelerator="NVIDIA L4", native_v2=True)
    reference, _, _, _ = summarize(source, 1)
    install_l4_reference(tmp_path, monkeypatch, reference)
    monkeypatch.delenv("VLLM_GR_TEST_MODEL", raising=False)
    monkeypatch.setenv("V1_RECALL_OUTPUT_DIR", str(tmp_path / "results"))
    monkeypatch.setenv("BUILDKITE", "true")
    monkeypatch.setenv("V1_RECALL_PARALLEL_GROUPS", "1")
    monkeypatch.delenv("V1_RECALL_PREFILL_TOKEN_BUCKETS", raising=False)
    monkeypatch.delenv("V1_RECALL_REPEATS", raising=False)
    monkeypatch.setitem(
        sys.modules,
        "huggingface_hub",
        SimpleNamespace(snapshot_download=Mock(return_value="model")),
    )
    monkeypatch.setattr(
        benchmark,
        "_prepare_inputs",
        lambda _, groups: (tmp_path, {g: tmp_path / g for g in groups}),
    )
    monkeypatch.setattr(subprocess, "check_output", lambda *a, **kw: "test-commit\n")
    monkeypatch.setattr(shutil, "which", lambda _: None)
    calls: list[list[str]] = []

    def measure(command: list[str], env: dict[str, str], log: Path) -> None:
        tasks = command[command.index("--task-types") + 1 : command.index("--num-prompts")]
        assert command[command.index("--num-prompts") + 1] == "1000"
        assert Path(command[command.index("--sample-ids-file") + 1]) == RECALL_SAMPLE_IDS
        if tasks != ["product"]:
            assert command[command.index("--prefill-token-budget") + 1] == "10000"
        calls.append(tasks)
        run = Path(command[command.index("--result-dir") + 1])
        for task in tasks:
            shutil.copytree(source / "runs" / run.name / task, run / task)
        log.write_text("CUDA V2\n")

    monkeypatch.setattr(benchmark, "_run_logged", measure)
    return source, calls


@pytest.mark.parametrize(  # type: ignore[misc]
    "tier,expected",
    [
        ("ready", [["video"]]),
        ("merge", [["ad"], ["product"]]),
        ("nightly", [["label_cond", "interactive"]]),
    ],
)
def test_cuda_tier_runs_in_one_job_and_replays_offline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, tier: str, expected: list[list[str]]
) -> None:
    source, calls = _record_cuda_tier(tmp_path, monkeypatch)
    set_sid_recall(source, 1, expected[0][0], 0.01)
    getattr(cuda, f"test_beam_search_recall_gpu_{tier}")(tmp_path)
    assert calls == expected * 3
    output = tmp_path / "results" / tier
    monkeypatch.setattr(
        sys,
        "argv",
        ["compare_recall_baseline", "--tier", tier, "--result-dir", str(output), "--repeats", "3"],
    )
    main()
    report = json.loads((output / "b4_repeat_summary.json").read_text())
    assert report["suspected_tasks"] == [expected[0][0]]
    assert not report["confirmation_required"] and not report["baseline_failures"]
    assert set(report["task_variability"]) == {task for group in expected for task in group}
    (output / "runs/run-02/unexpected").mkdir()
    with pytest.raises(ValueError, match=f"expected {tier} Recall tasks"):
        main()


@pytest.mark.parametrize("repeats", [1, 3])  # type: ignore[misc]
def test_invalid_confirmation_stops_before_the_next_round(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, repeats: int
) -> None:
    source, calls = _record_cuda_tier(tmp_path, monkeypatch)
    monkeypatch.setenv("V1_RECALL_REPEATS", str(repeats))
    if repeats == 1:
        set_sid_recall(source, 1, "ad", 0.01)
    metrics = source / "runs/run-02/product/model_product_bw128_bs4_1000.json"
    write_json(metrics, {**json.loads(metrics.read_text()), "commit": "wrong-commit"})

    with pytest.raises(ValueError, match="run 2/product: metrics commit"):
        benchmark.run_recall(tmp_path, device="cuda", tier="merge")
    assert calls == [["ad"], ["product"]] * 2
    output = tmp_path / "results/merge"
    assert not (output / "runs/run-03").exists()
    if repeats == 1:
        report = json.loads((output / "b4_repeat_summary.json").read_text())
        assert report["confirmation_required"] and report["repeat_count"] == 1
    else:
        assert not list(output.glob("b4_*"))


def test_cuda_profile_only_replay(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    source, _ = _record_cuda_tier(tmp_path, monkeypatch)
    check_profile_only_replay(source, monkeypatch, "cuda", "NVIDIA L4")


@pytest.mark.parametrize("tier", ["ready", "merge", "nightly"])  # type: ignore[misc]
def test_subset_budget_with_profile_only_reference(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, tier: str
) -> None:
    shared = read_recall_baseline(REPO_ROOT / "tests/baseline/beam_v1_recall_gpu.json")
    profile, _ = select_hardware_baseline(shared, "NVIDIA L4")
    override = tmp_path / "override.json"
    write_json(override, {"schema_version": 2, "hardware_baselines": {"NVIDIA L4": profile}})
    monkeypatch.setenv("V1_RECALL_BASELINE_FILE", str(override))
    monkeypatch.delenv("VLLM_GR_TEST_MODEL", raising=False)
    monkeypatch.setenv("V1_RECALL_OUTPUT_DIR", str(tmp_path / "results"))
    monkeypatch.setenv("BUILDKITE", "true")
    monkeypatch.setitem(
        sys.modules,
        "huggingface_hub",
        SimpleNamespace(snapshot_download=Mock(return_value="model")),
    )
    monkeypatch.setattr(
        benchmark, "_prepare_inputs", lambda _, groups: (tmp_path, dict.fromkeys(groups, tmp_path))
    )
    monkeypatch.setattr(shutil, "which", lambda _: None)
    monkeypatch.setattr(subprocess, "check_output", lambda *a, **kw: "test-commit\n")
    measure = Mock(side_effect=subprocess.CalledProcessError(1, "measure"))
    monkeypatch.setattr(benchmark, "_run_logged", measure)
    with pytest.raises(subprocess.CalledProcessError):
        benchmark.run_recall(tmp_path, device="cuda", tier=tier)
    command = measure.call_args.args[0]
    assert command[command.index("--prefill-token-budget") + 1] == "22808"


@pytest.mark.parametrize("kind", ["missing", "directory", "invalid-json"])  # type: ignore[misc]
def test_recall_validates_baseline_before_preparing_inputs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, kind: str
) -> None:
    baseline = tmp_path / "baseline.json"
    if kind == "directory":
        baseline.mkdir()
    elif kind == "invalid-json":
        baseline.write_text("{", encoding="utf-8")
    monkeypatch.setenv("V1_RECALL_BASELINE_FILE", str(baseline))
    monkeypatch.setenv("V1_RECALL_OUTPUT_DIR", str(tmp_path / "output"))
    monkeypatch.delenv("V1_RECALL_PREFILL_TOKEN_BUCKETS", raising=False)
    prepare = Mock()
    monkeypatch.setattr(benchmark, "_prepare_inputs", prepare)
    with pytest.raises(ValueError):
        benchmark.run_recall(tmp_path, device="cuda")
    prepare.assert_not_called()


@pytest.mark.parametrize("count", ["0", "2", "-1", "01", "invalid"])  # type: ignore[misc]
def test_recall_rejects_invalid_repeat_counts_before_measurement(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, count: str
) -> None:
    baseline = tmp_path / "baseline.json"
    write_json(baseline, {})
    monkeypatch.setenv("V1_RECALL_BASELINE_FILE", str(baseline))
    monkeypatch.setenv("V1_RECALL_OUTPUT_DIR", str(tmp_path / "output"))
    monkeypatch.setenv("V1_RECALL_REPEATS", count)
    monkeypatch.delenv("V1_RECALL_PREFILL_TOKEN_BUCKETS", raising=False)
    with pytest.raises(pytest.fail.Exception, match="Recall gate requires|positive integer"):
        benchmark.run_recall(tmp_path, device="cuda")


def _assign_devices(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, indices: list[int]) -> None:
    visible = ",".join(map(str, indices))
    mapping = tmp_path / "devices.json"
    devices = []
    for logical, index in enumerate(indices):
        uuid = str(UUID(int=index))
        devices.append(
            {
                "index": index,
                "logical_id": logical,
                "physical_index": str(index + 1),
                "uuid": uuid,
                "actual_uuid": uuid,
            }
        )
    write_json(
        mapping,
        {
            "cuda_device_order": "PCI_BUS_ID",
            "cuda_visible_devices": visible,
            "selection_source": "cuda_driver_uuid",
            "devices": devices,
        },
    )
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", visible)
    monkeypatch.setenv("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
    monkeypatch.setenv(cuda_devices.MAPPING_ENV, str(mapping))
    monkeypatch.setenv("V1_RECALL_PARALLEL_GROUPS", "1")


@pytest.mark.parametrize("indices", [[1], [1, 1], [0, 1, 2]])  # type: ignore[misc]
def test_parallel_requires_two_distinct_devices(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, indices: list[int]
) -> None:
    _assign_devices(tmp_path, monkeypatch, indices)
    with pytest.raises(cuda_devices.DeviceError):
        benchmark._parallel_cuda_envs(tmp_path)


def test_parallel_cuda_worker_device_mapping(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from vllm.platforms.interface import Platform

    # Exercise vLLM's actual rank conversions without importing CUDA or querying NVML.
    connected = Mock(return_value=True)

    class NvmlCudaPlatform(Platform):  # type: ignore[misc]
        device_control_env_var = "CUDA_VISIBLE_DEVICES"
        is_fully_connected = connected

    _assign_devices(tmp_path, monkeypatch, [5, 2])
    monkeypatch.setitem(sys.modules, "cuda_devices", cuda_devices)
    monkeypatch.setattr(sys, "meta_path", sys.meta_path.copy())
    hook = runpy.run_path(str(REPO_ROOT / "tools/ci/sitecustomize.py"))
    hook["install"](SimpleNamespace(NvmlCudaPlatform=NvmlCudaPlatform))
    children = benchmark._parallel_cuda_envs(tmp_path)
    assert children.keys() == {"sid2pid", "sid2iid"}
    for env in children.values():
        with patch.dict(os.environ, env):
            (gpu,) = cuda_devices.verified_devices()
            assert NvmlCudaPlatform.logical_device_id_to_visible_device_id(0) == 0
            assert NvmlCudaPlatform.visible_device_id_to_physical_device_id(0) == int(
                gpu["physical_index"]
            )
            with pytest.raises(cuda_devices.DeviceError):
                NvmlCudaPlatform.device_control_id_to_physical_device_id("99")

    # Custom all-reduce passes the gathered physical IDs straight to NVLink.
    physical = [NvmlCudaPlatform.visible_device_id_to_physical_device_id(i) for i in (0, 1)]
    assert physical == [6, 3]
    assert NvmlCudaPlatform.is_fully_connected(physical)
    connected.assert_called_once_with([6, 3])
    with pytest.raises(cuda_devices.DeviceError):
        NvmlCudaPlatform.is_fully_connected([5, 2])


def test_parallel_groups_reload_their_own_prefix_calibration(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _assign_devices(tmp_path, monkeypatch, [5, 2])
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "shared"))
    # Same-model GPUs have the same calibration key even with distinct UUIDs.
    device = {"name": "NVIDIA L4", "sm_count": 58, "cuda": "13.0"}
    geometry = {"heads": 16, "dim": 128}
    expected = {}
    for group, env in benchmark._parallel_cuda_envs(tmp_path).items():
        with patch.dict(os.environ, env):
            options = recall_gr_config(
                beam_width=128,
                batch_sizes=[4],
                buckets=[12288],
                artifact=tmp_path / f"{group}.safetensors",
                artifact_digest="sha256:" + "a" * 64,
                tokenizer_digest="sha256:" + "b" * 64,
            )
            settings = gr_config_from_mapping({"gr": options}).deployment
        calibration = policy.PrefixCalibration(float(env["CUDA_VISIBLE_DEVICES"]), 1.0, 1.0, 1.0)
        policy.store_calibration(device, geometry, calibration, settings=settings)
        expected[group] = (settings, calibration)

    assert expected.keys() == {"sid2pid", "sid2iid"}
    for settings, calibration in expected.values():
        assert policy.load_calibration(device, geometry, settings=settings) == calibration
    assert not policy.calibration_path().exists()


@pytest.mark.parametrize(  # type: ignore[misc]
    "outcome",
    ["passed", "recovered", "regression", "explicit-three", "legacy-stats", "worker-error"],
)
@pytest.mark.parametrize("memory", [None, "0.6"])  # type: ignore[misc]
@pytest.mark.parametrize("parallel", [False, True])  # type: ignore[misc]
def test_recall_case_preserves_measurements_and_confirmation_policy(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    outcome: str,
    memory: str | None,
    parallel: bool,
) -> None:
    monkeypatch.delenv("V1_RECALL_PARALLEL_GROUPS", raising=False)
    if parallel:
        _assign_devices(tmp_path, monkeypatch, [5, 2])
    barrier = Barrier(2, timeout=10)
    recorded = tmp_path / "recorded"
    recorded.mkdir()
    make_repeated_results(recorded, monkeypatch, native_v2=outcome != "legacy-stats")
    candidate, results, _, _ = summarize(recorded, 3)
    candidate["source_ci"] = {"calibration_repeats": 3}
    candidate["calibration_sid_recall32"] = {
        task: [run["tasks"][task]["recall@32"] for run in results["runs"]] for task in TASKS
    }
    baseline = tmp_path / "accepted.json"
    write_json(baseline, candidate)
    if outcome in ("recovered", "regression"):
        for run in (1, 2, 3) if outcome == "regression" else (1, 2):
            set_sid_recall(recorded, run, "video", 0.038)
    output = tmp_path / "output"
    monkeypatch.setenv("V1_RECALL_OUTPUT_DIR", str(output))
    monkeypatch.setenv("V1_RECALL_BASELINE_FILE", str(baseline))
    monkeypatch.setenv("V1_RECALL_REPEATS", "3" if outcome == "explicit-three" else "1")
    monkeypatch.delenv("V1_RECALL_PREFILL_TOKEN_BUCKETS", raising=False)
    monkeypatch.setenv("VLLM_GR_TEST_MODEL", "OpenOneRec/OneRec-1.7B")
    monkeypatch.setenv("V1_RECALL_MODEL_REVISION", "cc4d0b5b7294ecf75e40be1c77fa6b7d284bb84b")
    monkeypatch.setenv("VLLM_USE_V2_MODEL_RUNNER", "0")
    monkeypatch.setenv("VLLM_ENABLE_V1_MULTIPROCESSING", "1")
    monkeypatch.setenv("V1_RECALL_PREFIX_CALIBRATION_PATH", str(tmp_path / "inherited.yaml"))
    if memory is None:
        monkeypatch.delenv("V1_RECALL_GPU_MEMORY_UTILIZATION", raising=False)
    else:
        monkeypatch.setenv("V1_RECALL_GPU_MEMORY_UTILIZATION", memory)
    snapshot = Mock(return_value=str(tmp_path / "model-snapshot"))
    monkeypatch.setitem(sys.modules, "huggingface_hub", SimpleNamespace(snapshot_download=snapshot))
    monkeypatch.setattr(
        benchmark,
        "_prepare_inputs",
        lambda _, groups: (tmp_path / "dataset", {key: tmp_path / key for key in groups}),
    )
    monkeypatch.setattr(subprocess, "check_output", lambda *_args, **_kwargs: "test-commit\n")
    monkeypatch.setattr(shutil, "which", lambda _: None)
    calls: list[tuple[list[str], dict[str, str]]] = []

    def measure(command: list[str], env: dict[str, str], log: Path) -> None:
        calls.append((command, env.copy()))
        if parallel:
            barrier.wait()
        if outcome == "worker-error" and log.parent.name == "sid2iid":
            raise subprocess.CalledProcessError(2, command)
        run_dir = Path(command[command.index("--result-dir") + 1])
        tasks = command[command.index("--task-types") + 1 : command.index("--num-prompts")]
        for task in tasks:
            source = recorded / "runs" / run_dir.name / task
            destination = run_dir / task
            destination.mkdir()
            for path in source.iterdir():
                shutil.copyfile(path, destination / path.name)
        log.write_text(
            "Beam attention: requested prefill=auto, effective prefill FA3, decode FA2\n",
            encoding="utf-8",
        )

    monkeypatch.setattr(benchmark, "_run_logged", measure)
    if outcome == "worker-error":
        with pytest.raises(subprocess.CalledProcessError):
            benchmark.run_recall(tmp_path, device="cuda")
        assert len(calls) == 2
        assert not (output / "b4_repeat_summary.json").exists()
        return
    if outcome == "regression":
        with pytest.raises(AssertionError, match="Recall gate failed.*video"):
            benchmark.run_recall(tmp_path, device="cuda")
    elif outcome == "legacy-stats":
        with pytest.raises(ValueError, match="requires native ModelRunner V2"):
            benchmark.run_recall(tmp_path, device="cuda")
        assert len(calls) == 2
        assert not list(output.glob("b4_*"))
        return
    else:
        benchmark.run_recall(tmp_path, device="cuda")
    repeats = 1 if outcome == "passed" else 3
    assert len(calls) == repeats * 2
    if parallel:
        # Completion order can differ, but no repeat can start before both groups join.
        assert os.environ["CUDA_VISIBLE_DEVICES"] == "5,2"
        for i in range(0, len(calls), 2):
            assert calls[i][1]["VLLM_CACHE_ROOT"] != calls[i + 1][1]["VLLM_CACHE_ROOT"]
            calls[i : i + 2] = sorted(calls[i : i + 2], key=lambda call: "product" in call[0])
    for number in range(1, repeats + 1):
        timing_file = output / "runs" / f"run-{number:02d}" / "group_timing.json"
        timing = json.loads(timing_file.read_text(encoding="utf-8"))
        assert timing["parallel"] is parallel
        assert timing["group_devices"] == ({"sid2pid": "5", "sid2iid": "2"} if parallel else {})
        assert timing["allocated_device_minutes"] == pytest.approx(
            timing["wall_seconds"] * (2 if parallel else 1) / 60
        )
        assert timing["group_device_minutes"] == pytest.approx(
            sum(timing["group_seconds"].values()) / 60
        )
    for index, (command, env) in enumerate(calls):
        assert command[:3] == [sys.executable, "-m", "benchmarks.beam_search.measure_onerec_recall"]
        tasks = command[command.index("--task-types") + 1 : command.index("--num-prompts")]
        assert tasks == (
            ["video", "ad", "label_cond", "interactive"] if index % 2 == 0 else ["product"]
        )
        assert command[command.index("--num-prompts") + 1] == "1000"
        assert command[command.index("--batch-size") + 1] == "4"
        assert command[command.index("--n") + 1] == "128"
        if parallel:
            group = "sid2pid" if index % 2 == 0 else "sid2iid"
            assert Path(env["V1_RECALL_PREFIX_CALIBRATION_PATH"]) == (
                tmp_path / group / "prefix_calibration.yaml"
            )
            expected = 5 if index % 2 == 0 else 2
            with patch.dict(os.environ, env):
                (gpu,) = cuda_devices.verified_devices()
            assert gpu["index"] == expected and gpu["logical_id"] == 0
            assert gpu["physical_index"] == str(expected + 1)
            assert gpu["uuid"] == str(UUID(int=expected))
        else:
            assert "V1_RECALL_PREFIX_CALIBRATION_PATH" not in env
        assert "VLLM_USE_V2_MODEL_RUNNER" not in env
        assert env["VLLM_ENABLE_V1_MULTIPROCESSING"] == "0"
        artifact = Path(command[command.index("--constraint-artifact") + 1])
        assert artifact.is_relative_to(tmp_path)
        assert not artifact.is_relative_to(output)
        assert artifact.suffix == ".safetensors"
        assert ("--gpu-memory-utilization" in command) is (memory is not None)
        if memory is not None:
            assert command[command.index("--gpu-memory-utilization") + 1] == memory
    assert os.environ["VLLM_USE_V2_MODEL_RUNNER"] == "0"
    report = json.loads((output / "b4_repeat_summary.json").read_text(encoding="utf-8"))
    assert report["repeat_count"] == repeats
    assert not report["confirmation_required"]
    assert bool(report["baseline_failures"]) is (outcome == "regression")
    assert (output / "b4_baseline_candidate.json").is_file()
    assert (output / "b4_repeat_summary.md").is_file()
    assert len(list(output.glob("runs/run-*/groups/*/run.log"))) == repeats * 2
    assert len(list(output.glob("runs/run-*/groups/*/attention_diagnostics.json"))) == repeats * 2
    snapshot.assert_called_once_with(
        repo_id="OpenOneRec/OneRec-1.7B",
        revision="cc4d0b5b7294ecf75e40be1c77fa6b7d284bb84b",
        ignore_patterns=[".gitattributes", "LICENSE", "README.md", "assets/*.png"],
    )


@pytest.mark.parametrize("status", [0, 3])  # type: ignore[misc]
def test_measurement_subprocess_keeps_its_output_on_failure(tmp_path: Path, status: int) -> None:
    log = tmp_path / "measurement.log"
    command = [sys.executable, "-c", f"print('measurement evidence'); raise SystemExit({status})"]
    if status:
        with pytest.raises(subprocess.CalledProcessError) as failure:
            benchmark._run_logged(command, dict(os.environ), log)
        assert failure.value.returncode == status
    else:
        benchmark._run_logged(command, dict(os.environ), log)
    assert "measurement evidence" in log.read_text(encoding="utf-8")
