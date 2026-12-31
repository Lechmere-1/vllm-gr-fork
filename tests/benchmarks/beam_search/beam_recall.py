# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Build mock fixed-sample Beam Recall results for benchmark unit tests."""

import json
from pathlib import Path
from typing import Any

import pytest

from benchmarks.baseline import select_hardware_baseline
from benchmarks.beam_search import compare_recall_baseline
from benchmarks.beam_search.compare_recall_baseline import TASKS


def make_repeated_results(
    root: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    accelerator: str = "test GPU",
    native_v2: bool = False,
) -> None:
    for name, value in {
        "VLLM_GR_PREFILL_GRAPH_BUCKETS": "16,24,32,48",
        "VLLM_GR_PREFILL_GRAPH_CAPTURE_NUM_REQS": "4",
        "VLLM_GR_PREFILL_GRAPH_KV_BOUND": "8192",
        "VLLM_GR_V1_STARTUP_CAPTURE_BATCH_SIZE": "4",
    }.items():
        monkeypatch.setenv(name, value)
    (root / "commit.txt").write_text("test-commit\n", encoding="utf-8")
    (root / "total_wall_seconds.txt").write_text("1050\n", encoding="utf-8")
    for number in range(1, 11):
        run_dir = root / "runs" / f"run-{number:02d}"
        run_dir.mkdir(parents=True)
        (run_dir / "total_wall_seconds.txt").write_text(f"{100 + number}\n", encoding="utf-8")
        for group, seconds in (("sid2pid", 60), ("sid2iid", 40)):
            group_dir = run_dir / "groups" / group
            group_dir.mkdir(parents=True)
            (group_dir / "wall_seconds.txt").write_text(f"{seconds}\n", encoding="utf-8")
        for task in TASKS:
            task_dir = run_dir / task
            task_dir.mkdir()
            (task_dir / "wall_seconds.txt").write_text("20\n", encoding="utf-8")
            recall = 0.04 + number * 0.00001
            if task == "video" and number == 7:
                recall -= 0.001
            metrics = {
                "task": task,
                "total_samples": 1000,
                "batch_size": 4,
                "beam_width": 128,
                "temperature": 0.6,
                "sample_ids": list(range(1000)),
                "recall@32": recall,
                "pid_recall@32": 0.03 + number * 0.00001,
                "elapsed_time": 10 + number,
                "source_sha256": f"source-{task}",
                "artifact_digest": "artifact",
                "tokenizer_digest": "tokenizer",
                "constraint_workload_digest": "sha256:" + "a" * 64,
                "prompt_workload_digest": "sha256:" + "b" * 64,
                "interactive_tailcut_count": 0,
                "model_revision": "test-revision",
                "commit": "test-commit",
                "engine_config": {
                    "max_model_len": 8192,
                    "max_num_batched_tokens": 10000,
                    "async_scheduling": True,
                    "enable_prefix_caching": True,
                    "enable_chunked_prefill": False,
                    "max_num_seqs": 128,
                    "max_logprobs": 256,
                    "enforce_eager": False,
                    "dtype": "auto",
                    "seed": 0,
                },
                "graph_profile": {
                    "prefill_bucket_grid": "16,24,32,48",
                    "prefill_capture_num_reqs": "4",
                    "prefill_kv_bound": "8192",
                    "v1_startup_capture_batch_size": "4",
                },
                "graph_runtime": {
                    "captures": [[[16, 4]]],
                    "effective_profiles": [
                        {"runner": "MockRunner", "buckets": [16], "kv_bounds": {"16:4": 8192}}
                    ],
                    "dispatches": {"replay:4": 250},
                    "expected_b4_replays": 250,
                },
                "effective_ir_enable_torch_wrap": False,
                "runtime_provenance": {
                    "accelerator": accelerator,
                    "cuda": "test",
                    "torch": "test",
                    "vllm": "test",
                    "python": "test",
                },
                "prefill_graph_buckets": "16,24,32,48",
                "prefill_graph_capture_num_reqs": "4",
                "v1_startup_capture_batch_size": "4",
            }
            if native_v2:
                metrics["batch_counts"] = {"4": 250}
                metrics["graph_runtime"]["stats_api"] = "native_v2"
                metrics["effective_max_num_batched_tokens"] = metrics["engine_config"][
                    "max_num_batched_tokens"
                ]
            (task_dir / f"model_{task}_bw128_bs4_1000.json").write_text(
                json.dumps(metrics), encoding="utf-8"
            )


def install_l4_reference(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, workload: dict[str, Any]
) -> None:
    """Give the CLI and the gate the same fixed inputs and per-task L4 floors."""
    path = tmp_path / "tests/baseline/beam_v1_recall_gpu.json"
    profile = {
        "runtime_provenance": {"accelerator": "NVIDIA L4"},
        "source_ci": {"calibration_repeats": 3},
        "calibration_sid_recall32": {
            task: [workload["tasks"][task]["recall@32"]] * 3 for task in TASKS
        },
        "sid_recall32_floor_overrides": {"label_cond": 0.02},
    }
    reference = {**workload, "schema_version": 2, "hardware_baselines": {"NVIDIA L4": profile}}
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(reference), encoding="utf-8")
    monkeypatch.setattr(compare_recall_baseline, "GPU_RECALL_BASELINE", path)
    monkeypatch.delenv("V1_RECALL_BASELINE_FILE", raising=False)


def check_profile_only_replay(
    root: Path, monkeypatch: pytest.MonkeyPatch, device: str, accelerator: str
) -> None:
    """Replay the same recording with inline and external IDs in a schema 2 override."""
    compare = compare_recall_baseline
    reference = compare.read_recall_baseline(compare.recall_baseline_path(device))
    profile, _ = select_hardware_baseline(reference, accelerator)
    document = {"schema_version": 2, "hardware_baselines": {accelerator: profile}}
    path = root / "override.json"
    monkeypatch.setenv("V1_RECALL_BASELINE_FILE", str(path))
    path.write_text(json.dumps(document), encoding="utf-8")
    _, inline, _, failures = compare.summarize(
        root, 1, compare.recall_baseline_path(device), device=device
    )
    assert not failures and not inline["confirmation_required"]
    samples = {task: data.pop("sample_ids") for task, data in profile["tasks"].items()}
    shared = root / compare.RECALL_SAMPLE_IDS.name
    shared.write_text(json.dumps(samples), encoding="utf-8")
    path.write_text(json.dumps({**document, "sample_ids_file": shared.name}), encoding="utf-8")
    _, expanded, _, failures = compare.summarize(
        root, 1, compare.recall_baseline_path(device), device=device
    )
    assert not failures and not expanded["confirmation_required"]
    assert expanded["baseline_sid_recall32_floors"] == inline["baseline_sid_recall32_floors"]


def set_sid_recall(root: Path, run: int, task: str, recall: float) -> None:
    file = root / "runs" / f"run-{run:02d}" / task / f"model_{task}_bw128_bs4_1000.json"
    metrics = json.loads(file.read_text(encoding="utf-8"))
    metrics["recall@32"] = recall
    file.write_text(json.dumps(metrics), encoding="utf-8")
