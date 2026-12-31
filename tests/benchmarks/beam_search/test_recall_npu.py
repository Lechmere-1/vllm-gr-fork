# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Host checks for the Ascend V2 Recall gate."""

import json
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import pytest

from benchmarks.beam_search import compare_recall_baseline
from benchmarks.beam_search.compare_recall_baseline import (
    RECALL_SAMPLE_IDS,
    TASKS,
    _check_ascend_inputs,
    main,
    read_recall_baseline,
    recall_baseline_path,
    summarize,
    write_summary,
)
from benchmarks.beam_search.measure_onerec_recall import (
    infer_recall_task,
    recall_gr_config,
)
from tests.benchmarks.beam_search.beam_recall import (
    check_profile_only_replay,
    make_repeated_results,
    set_sid_recall,
)
from tests.e2e import beam_recall_gate as gate
from tests.e2e import test_beam_search_recall_npu as ascend
from tests.helpers.baseline import select_hardware_baseline
from tests.helpers.paths import REPO_ROOT
from tests.helpers.result import write_json
from vllm_gr.config import gr_config_from_mapping

pytestmark = [pytest.mark.cpu_test, pytest.mark.l1]

RUNNER = "vllm_ascend_native.worker.model_runner.AscendModelRunner"


def test_ascend_recall_config(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("V1_RECALL_PREFIX_CALIBRATION_PATH", str(tmp_path / "cuda.yaml"))
    options = recall_gr_config(
        beam_width=128,
        batch_sizes=[1, 2, 4],
        buckets=[],
        artifact=tmp_path / "constraints.safetensors",
        artifact_digest="sha256:" + "a" * 64,
        tokenizer_digest="sha256:" + "b" * 64,
        device="npu",
    )
    assert "prefill_token_buckets" not in options
    assert "prefix_calibration_path" not in options
    config = gr_config_from_mapping({"gr": options, "attention-config": {"backend": "CUSTOM"}})
    table = config.constraint_config.table
    assert table is not None and table.backend.value == "platform"
    assert config.deployment.beam_batch_sizes == (1, 2, 4)
    assert config.beam_graph_batch_size == 4
    assert config.beam_graph_widths == (128,)
    assert config.deployment.prefill_graph_enabled is False
    assert config.deployment.beam_width == config.deployment.candidate_width == (128,) * 3


@pytest.mark.parametrize(  # type: ignore[misc]
    "replays,fallbacks", [(2, 0), (1, 0), (2, 1)]
)
def test_ascend_recall_counts_measured_decode_only(
    monkeypatch: pytest.MonkeyPatch, replays: int, fallbacks: int
) -> None:
    before = {"full_dispatches": 10, "fallbacks": 3}
    after = {
        "captured_shapes": [(4, 128)],
        "full_dispatches": 10 + replays,
        "fallbacks": 3 + fallbacks,
    }
    llm = SimpleNamespace(collective_rpc=Mock(side_effect=[[before], [after]]))
    item = {
        "task": "video",
        "batches": [(0, 4)],
        "token_rows": [[1]] * 4,
        "sample_ids": list(range(4)),
        "dataset": {i: {"prompt": "p", "ground_truth": "g"} for i in range(4)},
    }
    monkeypatch.setattr(
        "benchmarks.beam_search.measure_onerec_recall.infer_batch",
        Mock(return_value=[["sid"]] * 4),
    )

    def measure() -> Any:
        return infer_recall_task(
            llm,
            None,
            item,
            SimpleNamespace(beam_width=128),
            4,
            diagnostics_enabled=False,
            device="npu",
        )

    if replays != 2 or fallbacks:
        with pytest.raises(RuntimeError, match="capture/replay failed"):
            measure()
    else:
        runtime = measure()[3]
        assert runtime["stats_api"] == "ascend_v2"
        assert runtime["decode_workers"] == [{"full_dispatches": 2, "expected": 2, "fallbacks": 0}]


@pytest.fixture  # type: ignore[misc]
def recording(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, Any]:
    root = tmp_path / "recorded"
    root.mkdir()
    monkeypatch.delenv("V1_RECALL_BASELINE_FILE", raising=False)
    # Exercise the checked-in schema and the exact floor boundary with mock workers.
    workload = read_recall_baseline(REPO_ROOT / "tests/baseline/beam_v1_recall_npu.json")
    profile, _ = select_hardware_baseline(workload, "Ascend910B3")
    # Mock live workers with the current runner, preserving the recorded calibration.
    provenance = profile["runtime_provenance"]
    provenance["runner_classes"] = [RUNNER]
    provenance["worker_identities"][0]["runner"] = RUNNER
    make_repeated_results(root, monkeypatch, accelerator="Ascend910B3", native_v2=True)
    for path in root.glob("runs/run-0[123]/*/*_bs4_1000.json"):
        metrics = json.loads(path.read_text())
        task = metrics["task"]
        metrics.update(workload["tasks"][task])
        metrics["engine_config"] = metrics["engine_config"] | workload["engine_policy"]
        metrics["effective_max_num_batched_tokens"] = metrics["engine_config"][
            "max_num_batched_tokens"
        ]
        metrics["runtime_provenance"] = profile["runtime_provenance"]
        metrics["recall@32"] = min(profile["calibration_sid_recall32"][task])
        metrics["graph_profile"] = workload["graph_profile"]
        metrics["graph_runtime"] = {
            "stats_api": "ascend_v2",
            "decode_workers": [{"full_dispatches": 500, "expected": 500, "fallbacks": 0}],
            "captured_shapes": [[[4, 128]]],
        }
        write_json(path, metrics)
    return root, workload


@pytest.mark.parametrize(  # type: ignore[misc]
    "error", ["order", "budget", "capture", "missing", "gpu"]
)
def test_ascend_rejects_invalid_evidence(recording: tuple[Path, Any], error: str) -> None:
    root, workload = recording
    path = next((root / "runs/run-01/video").glob("*_bs4_1000.json"))
    if error == "order":
        workload["tasks"]["video"]["sample_ids"].reverse()
    elif error == "budget":
        workload["tasks"]["video"]["engine_config"]["max_num_batched_tokens"] = 12288
    elif error == "missing":
        path.unlink()
    else:
        metrics = json.loads(path.read_text())
        if error == "capture":
            metrics["graph_runtime"]["captured_shapes"] = [[]]
        else:
            metrics["graph_runtime"]["stats_api"] = "native_v2"
        write_json(path, metrics)
    with pytest.raises(ValueError):
        summarize(root, 3, device="npu", workload=workload)


@pytest.mark.parametrize(  # type: ignore[misc]
    "outcome", ["pass", "recover", "regress"]
)
@pytest.mark.parametrize(  # type: ignore[misc]
    "tier,expected",
    [
        ("ready", [["video"]]),
        ("merge", [["ad"], ["product"]]),
        ("nightly", [["label_cond", "interactive"]]),
    ],
)
def test_ascend_recall_gate(
    recording: tuple[Path, Any],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    outcome: str,
    tier: str,
    expected: list[list[str]],
) -> None:
    root, workload = recording
    output = tmp_path / "output"
    monkeypatch.setenv("V1_RECALL_OUTPUT_DIR", str(output))
    # A CUDA experiment requested in the parent environment must not split Ascend.
    monkeypatch.setenv("V1_RECALL_PARALLEL_GROUPS", "1")
    monkeypatch.setenv("VLLM_GR_TEST_MODEL", "OpenOneRec/OneRec-1.7B")
    monkeypatch.setenv("VLLM_USE_V2_MODEL_RUNNER", "0")
    monkeypatch.setenv("V1_RECALL_PREFILL_TOKEN_BUCKETS", "12288 16384 22808")
    monkeypatch.delenv("V1_RECALL_REPEATS", raising=False)
    suspect = expected[-1][-1]
    if outcome in ("recover", "regress"):
        for run in range(1, 4 if outcome == "regress" else 3):
            set_sid_recall(root, run, suspect, 0.01)

    hub = SimpleNamespace(snapshot_download=Mock(return_value=str(tmp_path / "model")))
    monkeypatch.setitem(sys.modules, "huggingface_hub", hub)
    monkeypatch.setattr(subprocess, "check_output", lambda *a, **kw: "test-commit\n")
    monkeypatch.setattr(shutil, "which", lambda _: None)
    triples = {key: tmp_path / key for key in ("sid2pid", "sid2iid")}
    monkeypatch.setattr(gate, "_prepare_inputs", lambda _, groups: (tmp_path, triples))
    calls = []

    def measure(command: list[str], env: dict[str, str], log: Path) -> None:
        assert env["VLLM_GR_TARGET_DEVICE"] == "npu"
        assert "VLLM_USE_V2_MODEL_RUNNER" not in env
        assert command[command.index("--device") + 1] == "npu"
        assert "--prefill-token-buckets" not in command
        assert command[command.index("--num-prompts") + 1] == "1000"
        assert Path(command[command.index("--sample-ids-file") + 1]) == RECALL_SAMPLE_IDS
        tasks = command[command.index("--task-types") + 1 : command.index("--num-prompts")]
        if tasks != ["product"]:
            assert command[command.index("--prefill-token-budget") + 1] == str(
                workload["tasks"][tasks[0]]["engine_config"]["max_num_batched_tokens"]
            )
        calls.append(tasks)
        run = Path(command[command.index("--result-dir") + 1])
        for task in tasks:
            shutil.copytree(root / "runs" / run.name / task, run / task)
        log.write_text("Ascend V2\n")

    monkeypatch.setattr(gate, "_run_logged", measure)
    run_tier = getattr(ascend, f"test_beam_search_recall_npu_{tier}")
    if outcome == "regress":
        with pytest.raises(AssertionError, match=f"Recall gate failed.*{suspect}"):
            run_tier(tmp_path)
    else:
        run_tier(tmp_path)
    repeats = 1 if outcome == "pass" else 3
    assert calls == expected * repeats
    output /= tier
    report = json.loads((output / "b4_repeat_summary.json").read_text())
    assert report["repeat_count"] == repeats
    assert report["tier"] == tier
    calibration = workload["hardware_baselines"]["Ascend910B3"]["calibration_sid_recall32"]
    assert report["baseline_sid_recall32_floors"] == {
        task: min(calibration[task]) for group in expected for task in group
    }
    assert bool(report["baseline_failures"]) == (outcome == "regress")
    assert report["baseline_hardware"] == "Ascend910B3"
    assert report["baseline_file"] == str(recall_baseline_path("npu"))
    assert set(report["nvidia_l4_diagnostic"]) == {task for group in expected for task in group}
    assert "calibration_sid_recall32" not in json.loads(
        (output / "b4_baseline_candidate.json").read_text()
    )


def test_ascend_profile_only_replay(
    recording: tuple[Path, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    check_profile_only_replay(recording[0], monkeypatch, "npu", "Ascend910B3")


def test_l4_gap_does_not_trigger_ascend_confirmation(recording: tuple[Path, Any]) -> None:
    root, _ = recording
    _, report, summary, failures = summarize(root, 1, device="npu")
    diagnostic = report["nvidia_l4_diagnostic"]
    assert diagnostic["interactive"]["delta_pp"] == pytest.approx(-0.27944444)
    assert diagnostic["label_cond"]["delta_pp"] == pytest.approx(0.02)
    assert "| interactive | 21.0472% | -0.2794 |" in summary
    assert not failures and not report["confirmation_required"]


@pytest.mark.parametrize(  # type: ignore[misc]
    "field,value",
    [
        ("missing", None),
        ("sample_ids", None),
        ("batch_size", 8),
        ("beam_width", 64),
        ("temperature", 0.8),
        ("sample_count_per_task", 500),
        ("execution_groups", [["video", "ad", "label_cond"], ["product", "interactive"]]),
    ],
)
def test_ascend_verdict_is_independent_of_l4_reference(
    recording: tuple[Path, Any],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    field: str,
    value: object,
) -> None:
    root, _ = recording
    path = tmp_path / "l4.json"
    if field != "missing":
        l4 = read_recall_baseline(recall_baseline_path("cuda"))
        if field == "sample_ids":
            l4["tasks"]["video"]["sample_ids"].reverse()
        else:
            l4[field] = value
        write_json(path, l4)
    monkeypatch.setattr(compare_recall_baseline, "GPU_RECALL_BASELINE", path)
    _, report, summary, failures = summarize(root, 1, device="npu")
    assert "unavailable" in report["nvidia_l4_diagnostic"]
    assert "Comparison unavailable" in summary
    assert not failures and not report["confirmation_required"]
    if field != "missing":
        assert field in report["nvidia_l4_diagnostic"]["unavailable"]
        assert field in summary
    set_sid_recall(root, 1, "interactive", 0.01)
    _, pending, _, failures = summarize(root, 1, device="npu")
    assert not failures and pending["confirmation_required"]
    _, recovered, _, failures = summarize(root, 3, device="npu")
    assert not failures and not recovered["confirmation_required"]


def test_ascend_reference_preserves_fixed_inputs(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("V1_RECALL_BASELINE_FILE", raising=False)
    assert recall_baseline_path("cuda") == REPO_ROOT / "tests/baseline/beam_v1_recall_gpu.json"
    assert recall_baseline_path("npu") == REPO_ROOT / "tests/baseline/beam_v1_recall_npu.json"
    cuda = read_recall_baseline(recall_baseline_path("cuda"))
    ascend = read_recall_baseline(recall_baseline_path("npu"))
    profile, _ = select_hardware_baseline(ascend, "Ascend910B3")
    _check_ascend_inputs(profile, cuda)


def test_ascend_rejects_cuda_reference(recording: tuple[Path, Any]) -> None:
    root, _ = recording
    with pytest.raises(ValueError, match="No baseline for accelerator"):
        summarize(root, 1, recall_baseline_path("cuda"), device="npu")


def test_ascend_requires_a_reviewed_device_reference(
    recording: tuple[Path, Any], tmp_path: Path
) -> None:
    root, workload = recording
    candidate, _, _, _ = summarize(root, 3, device="npu", workload=workload)
    candidate["runtime_provenance"]["accelerator"] = "NVIDIA L4"
    path = tmp_path / "baseline.json"
    write_json(path, candidate)
    with pytest.raises(ValueError, match="No baseline for accelerator"):
        summarize(root, 1, path, device="npu", workload=workload)


def test_ascend_rejects_metrics_from_a_different_commit(recording: tuple[Path, Any]) -> None:
    root, workload = recording
    path = root / "runs/run-02/ad/model_ad_bw128_bs4_1000.json"
    metrics = json.loads(path.read_text())
    metrics["commit"] = "0" * 40
    write_json(path, metrics)
    with pytest.raises(ValueError, match="run 2/ad: metrics commit .* does not match"):
        write_summary(root, 3, device="npu", workload=workload)
    assert not (root / "b4_baseline_candidate.json").exists()


@pytest.mark.parametrize(  # type: ignore[misc]
    "identity",
    [
        None,
        [{"runner": "other.Runner", "device": "npu:0", "native_v2": True}],
        [
            {
                "runner": RUNNER,
                "device": "cuda:0",
                "native_v2": True,
            }
        ],
        [
            {
                "runner": RUNNER,
                "device": "npu:0",
                "native_v2": False,
            }
        ],
    ],
)
def test_ascend_rejects_worker_identities_that_contradict_the_replay(
    recording: tuple[Path, Any], identity: Any
) -> None:
    root, workload = recording
    path = root / "runs/run-01/video/model_video_bw128_bs4_1000.json"
    metrics = json.loads(path.read_text())
    if identity is None:
        metrics["runtime_provenance"].pop("worker_identities")
    else:
        metrics["runtime_provenance"]["worker_identities"] = identity
    write_json(path, metrics)
    with pytest.raises(ValueError, match="video: Ascend V2 B=4 Decode replay was not verified"):
        summarize(root, 3, device="npu", workload=workload)


@pytest.mark.parametrize("override", [False, True])  # type: ignore[misc]
def test_ascend_cli_uses_native_or_explicit_reference(
    recording: tuple[Path, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch, override: bool
) -> None:
    root, workload = recording
    path = REPO_ROOT / "tests/baseline/beam_v1_recall_npu.json"
    if override:
        candidate, result, _, _ = summarize(root, 3, device="npu", workload=workload)
        candidate["source_ci"] = {"calibration_repeats": 3}
        candidate["calibration_sid_recall32"] = {
            task: [run["tasks"][task]["recall@32"] for run in result["runs"]] for task in TASKS
        }
        path = tmp_path / "custom.json"
        write_json(path, candidate)
        monkeypatch.setenv("V1_RECALL_BASELINE_FILE", str(path))
    monkeypatch.delenv("GITHUB_STEP_SUMMARY", raising=False)
    monkeypatch.setenv("V1_RECALL_PREFILL_TOKEN_BUCKETS", "12288 16384 22808")
    monkeypatch.setattr(
        sys,
        "argv",
        ["compare_recall_baseline", "--device", "npu", "--result-dir", str(root), "--repeats", "1"],
    )
    main()
    report = json.loads((root / "b4_repeat_summary.json").read_text())
    assert report["baseline_hardware"] == "Ascend910B3"
    assert report["baseline_file"] == str(path)
    assert report["repeat_count"] == 1
    assert report["baseline_failures"] == []


def test_ascend_cli_rejects_missing_override(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("V1_RECALL_BASELINE_FILE", str(tmp_path / "missing.json"))
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "compare_recall_baseline",
            "--device",
            "npu",
            "--result-dir",
            str(tmp_path),
            "--repeats",
            "1",
        ],
    )
    with pytest.raises(SystemExit, match="Missing Recall baseline"):
        main()
