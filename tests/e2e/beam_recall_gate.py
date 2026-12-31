# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Run the fixed-sample Beam Recall gate in isolated measurement processes."""

import os
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Literal

import pytest

from benchmarks.beam_search import compare_recall_baseline
from benchmarks.beam_search.compare_recall_baseline import (
    GROUPS,
    RECALL_SAMPLE_IDS,
    read_recall_baseline,
    write_summary,
)
from benchmarks.beam_search.recall_diagnostics import effective_attention
from tests.helpers.datasets import download_datasets
from tests.helpers.paths import REPO_ROOT
from tests.helpers.result import write_json
from tools.ci import cuda_devices

# The trusted manual selector reads this capability from the pinned checkout.
RECALL_GATE_TIERS = 1


def _parallel_cuda_envs(tmp_path: Path) -> dict[str, dict[str, str]]:
    """Narrow a verified allocation to one independent CUDA process per group."""
    if os.environ.get("V1_RECALL_PARALLEL_GROUPS") != "1":
        return {}
    devices = cuda_devices.verified_devices()
    if len(devices) != len(GROUPS):
        raise cuda_devices.DeviceError("Parallel Recall requires exactly two assigned GPUs")
    envs = {}
    for group, gpu in zip(GROUPS, devices, strict=True):
        visible = str(gpu["index"])
        # The CI site hook checks the mapping against the child visibility mask.
        # Each process now sees its assigned device as logical CUDA device zero.
        mapping = tmp_path / f"{group}-mapping.json"
        write_json(
            mapping,
            {
                "selection_source": "cuda_driver_uuid",
                "cuda_device_order": "PCI_BUS_ID",
                "cuda_visible_devices": visible,
                "devices": [{**gpu, "logical_id": 0}],
            },
        )
        envs[group] = {
            "CUDA_VISIBLE_DEVICES": visible,
            cuda_devices.MAPPING_ENV: str(mapping),
            "VLLM_CACHE_ROOT": str(tmp_path / group / "vllm"),
            "TORCHINDUCTOR_CACHE_DIR": str(tmp_path / group / "inductor"),
            "TRITON_CACHE_DIR": str(tmp_path / group / "triton"),
            # Same-model GPUs share a calibration key. Keep each group's file across repeats.
            "V1_RECALL_PREFIX_CALIBRATION_PATH": str(tmp_path / group / "prefix_calibration.yaml"),
        }
    return envs


def _run_logged(command: list[str], env: dict[str, str], log: Path) -> None:
    """Stream one fresh measurement process to the console and its retained log."""
    with log.open("w", encoding="utf-8", buffering=1) as stream:
        with subprocess.Popen(
            command,
            cwd=REPO_ROOT,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
        ) as process:
            assert process.stdout is not None
            for line in process.stdout:
                print(line, end="", flush=True)
                stream.write(line)
            status = process.wait()
    if status:
        raise subprocess.CalledProcessError(status, command)


def _model_snapshot(*, expected: tuple[str, str] | None = None) -> tuple[Path, str]:
    """Resolve the OneRec snapshot shared by sampled and full Recall jobs."""
    model = os.environ.get("VLLM_GR_TEST_MODEL", "OpenOneRec/OneRec-1.7B")
    if Path(model).is_dir():
        pytest.fail("A calibrated Recall gate requires the pinned model snapshot")
    revision = os.environ.get(
        "V1_RECALL_MODEL_REVISION", "cc4d0b5b7294ecf75e40be1c77fa6b7d284bb84b"
    )
    if expected is not None and (model, revision) != expected:
        pytest.fail(f"Full Recall requires {expected[0]}@{expected[1]}, got {model}@{revision}")

    from huggingface_hub import snapshot_download

    # Offline caches can list the entire repository but hold only inference files.
    path = snapshot_download(
        repo_id=model,
        revision=revision,
        ignore_patterns=[".gitattributes", "LICENSE", "README.md", "assets/*.png"],
    )
    return Path(path), revision


def _prepare_inputs(tmp_path: Path, groups: tuple[str, ...]) -> tuple[Path, dict[str, Path]]:
    dataset = download_datasets()
    triples = {}
    for mapping in groups:
        catalog = tmp_path / f"{mapping}_catalog.json"
        subprocess.run(
            [
                sys.executable,
                "benchmarks/open_one_rec/tools/convert_catalog.py",
                "--dataset-path",
                str(dataset),
                "--mapping-file",
                f"{mapping}.json",
                "--output-path",
                str(catalog),
            ],
            cwd=REPO_ROOT,
            check=True,
        )
        subprocess.run(
            [
                sys.executable,
                "tools/constraints/build_constraint_triples.py",
                "--catalog",
                str(catalog),
                "--output",
                str(tmp_path / f"{mapping}_triples.json"),
                "--begin",
                "<|sid_begin|>",
                "--end",
                "<|sid_end|>",
            ],
            cwd=REPO_ROOT,
            check=True,
        )
        triples[mapping] = tmp_path / f"{mapping}_triples.json"
    return dataset, triples


def run_recall(tmp_path: Path, *, device: Literal["cuda", "npu"], tier: str | None = None) -> None:
    if not (output := os.environ.get("V1_RECALL_OUTPUT_DIR", "")):
        pytest.skip("Set V1_RECALL_OUTPUT_DIR to opt in to the Beam Search Recall benchmark")
    npu = device == "npu"
    baseline = compare_recall_baseline.recall_baseline_path(device)
    workload = read_recall_baseline(baseline)
    default = compare_recall_baseline.default_recall_baseline(device)
    if tier is not None and baseline != default:
        # An override can store tasks only inside hardware profiles. The measured
        # accelerator selects the accuracy profile after the fixed workload runs.
        workload = read_recall_baseline(default)
    output_dir = Path(output).resolve()
    if tier is not None:
        output_dir /= tier
    if (output_dir / "runs").exists():
        pytest.fail(
            f"Refusing to mix results with an existing repeat directory: {output_dir / 'runs'}"
        )
    raw_repeats = os.environ.get("V1_RECALL_REPEATS", "1")
    try:
        repeats = int(raw_repeats)
    except ValueError:
        pytest.fail("V1_RECALL_REPEATS must be a positive integer")
    if repeats <= 0 or str(repeats) != raw_repeats:
        pytest.fail("V1_RECALL_REPEATS must be a positive integer")
    if repeats == 2:
        pytest.fail("A configured Recall gate requires one screening run or at least three runs")

    tasks_by_group = compare_recall_baseline.recall_groups(tier)
    groups = tuple(tasks_by_group)
    # Each CI tier owns a single device. Keep local dual-GPU runs opt-in.
    local_dual = not npu and len(groups) == 2 and not (tier and os.environ.get("BUILDKITE"))
    parallel_envs = _parallel_cuda_envs(tmp_path) if local_dual else {}
    model_path, revision = _model_snapshot()
    dataset, triples = _prepare_inputs(tmp_path, groups)
    # Compiled constraint tables stay in pytest's temporary directory, outside
    # the uploaded results tree.
    output_dir.mkdir(parents=True, exist_ok=True)
    artifact_dir = tmp_path / "constraint-artifacts"
    artifact_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "commit.txt").write_text(
        subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, text=True),
        encoding="utf-8",
    )
    # Record the measuring job with the results so that a later offline summary
    # never attributes these measurements to a different Buildkite job.
    write_json(
        output_dir / "source_ci.json",
        {
            "build_url": os.environ.get("BUILDKITE_BUILD_URL"),
            "job_id": os.environ.get("BUILDKITE_JOB_ID"),
        },
    )
    if npu and shutil.which("npu-smi"):
        with (output_dir / "npu.txt").open("w", encoding="utf-8") as stream:
            subprocess.run(["npu-smi", "info"], stdout=stream, check=False)
    if not npu and shutil.which("nvidia-smi"):
        with (output_dir / "gpu.csv").open("w", encoding="utf-8") as stream:
            subprocess.run(
                ["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv"],
                stdout=stream,
                check=False,
            )
    env = {
        **os.environ,
        "VLLM_GR_TARGET_DEVICE": device,
        "VLLM_ENABLE_V1_MULTIPROCESSING": "0",
        "V1_RECALL_DIAGNOSTICS": "1",
    }
    env.pop("VLLM_USE_V2_MODEL_RUNNER", None)
    env.pop("V1_RECALL_PREFIX_CALIBRATION_PATH", None)
    platform_args: list[str] = []
    prefill_buckets: list[str] = []
    if npu:
        platform_args = ["--device", "npu"]
    else:
        env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
        if memory := os.environ.get("V1_RECALL_GPU_MEMORY_UTILIZATION"):
            platform_args.extend(["--gpu-memory-utilization", memory])
        prefill_buckets = os.environ.get("V1_RECALL_PREFILL_TOKEN_BUCKETS", "").split()
        if prefill_buckets:
            platform_args.extend(["--prefill-token-buckets", *prefill_buckets])
    started = time.monotonic()

    def write_seconds(path: Path, start: float) -> None:
        path.write_text(f"{int(time.monotonic() - start)}\n", encoding="utf-8")

    def run_once(number: int) -> None:
        run_dir = output_dir / "runs" / f"run-{number:02d}"
        run_start = time.monotonic()

        def measure(group: str) -> float:
            tasks = tasks_by_group[group]
            budget_args = []
            if tasks != GROUPS[group]:
                # Subsets must use the same graph grid and scheduler capacity as the
                # original mapping. The Ascend reference already includes alignment.
                budget = workload["tasks"][tasks[0]]["engine_config"]["max_num_batched_tokens"]
                budget_args = ["--prefill-token-budget", str(budget)]
            group_dir = run_dir / "groups" / group
            group_dir.mkdir(parents=True)
            group_start = time.monotonic()
            log = group_dir / "run.log"
            _run_logged(
                [
                    sys.executable,
                    "-m",
                    "benchmarks.beam_search.measure_onerec_recall",
                    "--model",
                    str(model_path),
                    "--model-revision",
                    revision,
                    *platform_args,
                    *budget_args,
                    "--dataset-path",
                    str(dataset),
                    "--catalog-path",
                    str(triples[group]),
                    "--constraint-artifact",
                    str(artifact_dir / f"{group}.safetensors"),
                    "--task-types",
                    *tasks,
                    "--num-prompts",
                    "1000",
                    "--sample-ids-file",
                    str(RECALL_SAMPLE_IDS),
                    "--batch-size",
                    "4",
                    "--n",
                    "128",
                    "--temperature",
                    "0.6",
                    "--result-dir",
                    str(run_dir),
                ],
                {**env, **parallel_envs.get(group, {})},
                log,
            )
            if not npu:
                write_json(
                    group_dir / "attention_diagnostics.json",
                    {
                        "effective_attention": effective_attention(
                            log.read_text(encoding="utf-8", errors="replace")
                        )
                    },
                )
            write_seconds(group_dir / "wall_seconds.txt", group_start)
            return time.monotonic() - group_start

        if parallel_envs:
            # Threads only supervise the existing fresh measurement subprocesses.
            # Join both and propagate failures before we summarize or confirm.
            with ThreadPoolExecutor(max_workers=len(groups)) as pool:
                durations = list(pool.map(measure, groups))
        else:
            durations = [measure(group) for group in groups]
        write_seconds(run_dir / "total_wall_seconds.txt", run_start)
        if not npu:
            elapsed = time.monotonic() - run_start
            write_json(
                run_dir / "group_timing.json",
                {
                    "parallel": bool(parallel_envs),
                    "wall_seconds": elapsed,
                    "group_seconds": dict(zip(groups, durations, strict=True)),
                    "group_device_minutes": sum(durations) / 60,
                    "allocated_device_minutes": elapsed * (len(parallel_envs) or 1) / 60,
                    "group_devices": {
                        key: value["CUDA_VISIBLE_DEVICES"] for key, value in parallel_envs.items()
                    },
                },
            )

    number = 0
    while number < repeats:
        number += 1
        run_once(number)
        write_seconds(output_dir / "total_wall_seconds.txt", started)
        # Validate all evidence so far before spending another round on the device.
        result, failures = write_summary(
            output_dir,
            number,
            baseline,
            prefill_bucket_grid=",".join(prefill_buckets) or None,
            device=device,
            tier=tier,
            publish=number == repeats,
        )
        if repeats == 1 and result["confirmation_required"]:
            repeats = 3
    assert not failures, "Recall gate failed: " + "; ".join(failures)
