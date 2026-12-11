# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Nightly GPU matrix covering a superset of dashboard daily_runner.sh defaults.

Each scenario runs in an isolated process using the dashboard's canonical
paired miss/hit driver. See docs/contributing/ci/gpu_offline_matrix.md.
"""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import pytest

from tests.e2e.gpu_offline_artifacts import write_raw
from tests.e2e.gpu_offline_scenarios import (
    DEFAULT_SCENARIO_SPECS,
    parse_scenario_spec,
    scenario_slug,
)
from tests.helpers.paths import REPO_ROOT
from tools.AB_Tests.revisions import OPENONEREC_RECIF_REVISION

pytestmark = [
    pytest.mark.l4,
    pytest.mark.gpu_test,
    pytest.mark.model_test,
    pytest.mark.slow,
    pytest.mark.timeout(6600),
]

MODEL = "OpenOneRec/OneRec-1.7B"
DATASET_REPO = "OpenOneRec/OpenOneRec-RecIF"
# The dataset revision is imported above from tools/AB_Tests/revisions.py, the
# single source of truth shared with the A/B tools.
ARTIFACT_ROOT = REPO_ROOT / "generated_data" / "benchmark_gpu_e2e"


def _selected_specs() -> list[str]:
    """Return the scenario specs to run (full matrix unless restricted)."""
    raw = os.environ.get("GPU_BENCHMARK_SPECS")
    if raw is not None:
        specs = list(dict.fromkeys(raw.split()))
        for spec in specs:
            parse_scenario_spec(spec)
        return specs
    batch = os.environ.get("GPU_BENCHMARK_BATCH_SIZE")
    if batch is None:
        return list(DEFAULT_SCENARIO_SPECS)
    if batch not in ("1", "2", "4"):
        raise ValueError("GPU_BENCHMARK_BATCH_SIZE must be 1, 2 or 4")
    return [
        spec for spec in DEFAULT_SCENARIO_SPECS if parse_scenario_spec(spec)["batch"] == int(batch)
    ]


def _resolve_model() -> str:
    """Prefer a pre-staged local model path when CI provides one."""
    model_path = os.environ.get("VLLM_GR_TEST_MODEL")
    if not model_path:
        return MODEL
    local_model = Path(model_path).resolve()
    assert (local_model / "config.json").is_file(), f"Model config missing in {local_model}"
    return str(local_model)


def _provision_catalog_triples(work_dir: Path) -> tuple[Path, Path, Path]:
    """Build the video catalog and constraint triples from the pinned dataset."""
    from huggingface_hub import snapshot_download

    from benchmarks.open_one_rec.tools.create_task_catalog import (
        create_task_sid_catalog,
    )
    from tools.constraints.build_constraint_triples import process_catalog

    snapshot = snapshot_download(
        DATASET_REPO,
        repo_type="dataset",
        revision=OPENONEREC_RECIF_REVISION,
        allow_patterns="benchmark_data/video/*",
    )
    dataset = Path(snapshot) / "benchmark_data"
    assert dataset.is_dir(), f"{DATASET_REPO} snapshot has no benchmark_data directory: {snapshot}"

    catalog = work_dir / "video_catalog.json"
    create_task_sid_catalog(
        task_name="video",
        split="test",
        data_dir=str(dataset),
        output_path=str(catalog),
        deduplicate=True,
    )
    assert catalog.is_file(), f"video catalog was not produced at {catalog}"

    triples = work_dir / "video_constraint_triples.json"
    process_catalog(
        str(catalog),
        str(triples),
        begin_token="<|sid_begin|>",
        end_token="<|sid_end|>",
    )
    assert triples.is_file(), f"constraint triples were not produced at {triples}"
    return catalog, triples, dataset


def _scenario_argv(
    *,
    output: Path,
    model: str,
    triples: Path,
    data_dir: Path,
    spec: str,
) -> list[str]:
    """Build the driver CLI argv for one scenario.

    The driver's ``--catalog`` argument is the *triples* document
    (``video_constraint_triples.json``), not the sid-sequence catalog; pass the
    triples produced by ``_provision_catalog_triples`` here.
    """
    parsed = parse_scenario_spec(spec)
    return [
        sys.executable,
        "-m",
        "tests.e2e.run_offline_benchmark_gpu",
        "--output",
        str(output),
        "--model",
        model,
        "--task",
        "video",
        "--catalog",
        str(triples),
        "--constraint-artifact",
        str(triples.parent / "constraint-table-v1.safetensors"),
        "--data-dir",
        str(data_dir),
        "--gpu-memory-utilization",
        "0.9",
        "--num-prompts",
        "100",
        "--warmup-requests",
        "4",
        "--diagnostic-batches",
        "20",
        "--beam-api",
        "v1",
        "--beam-width",
        str(parsed["beam"]),
        "--input-length",
        str(parsed["input"]),
        "--batch-size",
        str(parsed["batch"]),
    ] + (
        [
            "--max-tokens",
            "3",
            "--dynamic-beam-widths",
            "256,512,1024",
            "--per-parent-beam-widths",
            "256,128,64",
            "--result-width",
            "1000",
        ]
        if parsed["customer"]
        else []
    )


def _run_scenario(
    *,
    output: Path,
    model: str,
    triples: Path,
    data_dir: Path,
    spec: str,
) -> dict[str, Any]:
    """Run one scenario in its own driver subprocess and return the raw document.

    The subprocess emits the raw ``vllm-gr.offline.raw.v2`` artifact (without
    ``source``); this parent then injects the Buildkite provenance before
    rewriting the file, keeping the driver CLI provenance-agnostic.
    """
    output.unlink(missing_ok=True)
    timeout = int(os.environ.get("GPU_BENCHMARK_SCENARIO_TIMEOUT", "1500"))
    if timeout <= 0:
        raise ValueError("GPU_BENCHMARK_SCENARIO_TIMEOUT must be positive")
    # Stage outside the upload glob; publish only a complete enriched document.
    staged = triples.parent / scenario_slug(spec) / "raw.json"
    staged.parent.mkdir(parents=True, exist_ok=True)
    staged.unlink(missing_ok=True)
    try:
        with subprocess.Popen(
            _scenario_argv(
                output=staged, model=model, triples=triples, data_dir=data_dir, spec=spec
            ),
            cwd=REPO_ROOT,
            start_new_session=True,
            env=_scenario_env(spec),
        ) as process:
            try:
                returncode = process.wait(timeout=timeout)
                if returncode != 0:
                    raise RuntimeError(f"driver subprocess exited with code {returncode}")
            finally:
                if os.name == "posix":
                    try:
                        os.killpg(process.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                elif process.poll() is None:
                    process.kill()
                process.wait()
        raw = json.loads(staged.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise TypeError("driver artifact must be a JSON object")
        if raw.get("schema_version") != "vllm-gr.offline.raw.v2":
            raise ValueError("driver artifact has an unexpected schema")
        raw["source"] = _source()
        write_raw(output, raw)
        return raw
    except BaseException:
        output.unlink(missing_ok=True)
        raise
    finally:
        staged.unlink(missing_ok=True)


def _scenario_env(spec: str) -> dict[str, str]:
    parsed = parse_scenario_spec(spec)
    return {
        **os.environ,
        "VLLM_ENABLE_V1_MULTIPROCESSING": "0",
        "VLLM_USE_V2_MODEL_RUNNER": "1",
        "VLLM_GR_LIGHTWEIGHT_TIMING": "0",
        "VLLM_GR_LIGHTWEIGHT_TIMING_DIR": "",
        "VLLM_GR_PREFILL_GRAPH_KV_BOUND": "4096",
        "VLLM_GR_PREFILL_GRAPH_CAPTURE_NUM_REQS": str(parsed["batch"]),
    }


def _source() -> dict[str, Any]:
    """Git/Buildkite provenance the dashboard collector indexes on."""
    return {
        "repository": "vllm-gr",
        "branch": os.environ.get("BUILDKITE_BRANCH", ""),
        "git_sha": os.environ.get("BUILDKITE_COMMIT", ""),
        "git_subject": os.environ.get("BUILDKITE_MESSAGE", "").split("\n", 1)[0],
        "build_url": os.environ.get("BUILDKITE_BUILD_URL", ""),
    }


def test_gpu_offline_benchmark_matrix() -> None:
    model = _resolve_model()
    work_dir = Path(os.environ.get("VLLM_GR_BENCHMARK_CONFIG_DIR") or str(ARTIFACT_ROOT)).resolve()
    work_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="gpu-e2e-", dir=work_dir) as temporary:
        _run_matrix(model, Path(temporary))


def _run_matrix(model: str, work_dir: Path) -> None:
    specs = _selected_specs()
    assert specs, "GPU e2e matrix is empty (GPU_BENCHMARK_SPECS?)"
    # Clear the entire upload glob, including scenarios omitted by subset runs.
    outputs = {spec: ARTIFACT_ROOT / scenario_slug(spec) / "vllm-gr-gpu-e2e.json" for spec in specs}
    for output in ARTIFACT_ROOT.rglob("vllm-gr-gpu-e2e.json"):
        output.unlink(missing_ok=True)
    _, triples, data_dir = _provision_catalog_triples(work_dir)
    failures: dict[str, str] = {}
    for spec in specs:
        slug = scenario_slug(spec)
        output = outputs[spec]
        print(f"[gpu-e2e] scenario {spec} -> {output}", flush=True)
        try:
            raw = _run_scenario(
                output=output, model=model, triples=triples, data_dir=data_dir, spec=spec
            )
            print(
                f"[gpu-e2e] ok {slug}: miss p50={raw['distributions']['e2e_ms_miss']['p50']}ms "
                f"hit p50={raw['distributions']['e2e_ms_hit'].get('p50', 'unavailable')}ms",
                flush=True,
            )
        except Exception as exc:  # noqa: BLE001 - run the rest, report all failures
            failures[spec] = f"{type(exc).__name__}: {exc}"
            print(f"[gpu-e2e] FAILED {slug}: {failures[spec]}", flush=True)

    assert not failures, (
        f"GPU e2e matrix completed with {len(failures)} failed scenario(s): {failures}"
    )
