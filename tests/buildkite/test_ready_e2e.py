# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

import runpy
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest
import yaml

from tests.helpers.paths import REPO_ROOT
from tools.pre_commit.check_buildkite_schema import validate

pytestmark = [pytest.mark.cpu_test, pytest.mark.l1]
BUILDKITE = REPO_ROOT / ".buildkite"
CUDA = "ready-l3-gpu-onerec-v1-scheduler"
NPU = "ready-l3-npu-e2e"


@pytest.fixture  # type: ignore[misc]
def uploader(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    monkeypatch.setenv("BUILDKITE_PULL_REQUEST", "42")
    monkeypatch.setenv("BUILDKITE_PULL_REQUEST_BASE_BRANCH", "main")
    monkeypatch.setenv("BUILDKITE_PULL_REQUEST_HEAD_COMMIT", "a" * 40)
    return runpy.run_path(str(BUILDKITE / "common/scripts/upload_pipeline.py"))


@pytest.mark.parametrize(  # type: ignore[misc]
    ("path", "expected"),
    [
        (b"vllm_gr/v1/core/sched/scheduler_patch.py", {"cuda", "npu"}),
        (b"vllm_gr/config/execution.py", {"cuda", "npu"}),
        (b"vllm_gr/patch.py", {"cuda", "npu"}),
        (b"vllm_gr/plugin.py", {"cuda", "npu"}),
        (b"vllm_gr/platforms/interface.py", {"cuda", "npu"}),
        (b"vllm_gr/user_kv.py", {"cuda", "npu"}),
        (b"vllm_gr/engine/startup.py", {"cuda", "npu"}),
        (b"vllm_gr/entrypoints/beam_search/input_processor.py", {"cuda", "npu"}),
        (b"vllm_gr/entrypoints/beam_search/client.py", {"cuda", "npu"}),
        (b"vllm_gr/entrypoints/llm.py", {"cuda", "npu"}),
        (b"vllm_gr/sampling_params.py", {"cuda", "npu"}),
        (b"vllm_gr/v1/engine/core.py", {"cuda", "npu"}),
        (b"vllm_gr/v1/worker/model_runner_common.py", {"cuda", "npu"}),
        (b"vllm_gr/v1/beam/session.py", {"cuda", "npu"}),
        (b"vllm_gr/v1/worker/cuda/v2/model_runner.py", {"cuda"}),
        (b"vllm_gr/ops/cuda/beam_kv_cache.py", {"cuda"}),
        (b"vllm_gr/v1/attention/backends/beam_attn_gpu.py", {"cuda"}),
        (b"vllm_gr/v1/attention/backends/beam_prefix_calibrate.py", {"cuda"}),
        (b"vllm_gr/v1/attention/backends/beam_prefix_policy.py", {"cuda"}),
        (b"vllm_gr/v1/attention/backends/beam_short_suffix.py", {"cuda"}),
        (b"vllm_gr/v1/attention/backends/beam_short_suffix_fa2.py", {"cuda"}),
        (b"vllm_gr/v1/attention/backends/beam_prefix_kernels.py", {"cuda"}),
        (b"vllm_gr/platforms/npu/gr/worker.py", {"npu"}),
        (b"vllm_ascend_native/worker/model_runner.py", {"npu"}),
        (b"vllm_ascend_native/ops/triton/beam_kernel.py", {"npu"}),
        (b"tools/npu/build_xllm_binding.py", {"npu"}),
        (b"vllm_gr/v1/worker/musa/worker.py", set()),
        (b"vllm_gr/engine_extra/startup.py", set()),
        (b"tests/v1/engine/test_engine.py", set()),
        (b"vllm_ascend_native/README.md", set()),
    ],
)
def test_runtime_paths(uploader: dict[str, Any], path: bytes, expected: set[str]) -> None:
    assert uploader["_ready_e2e_platforms"]([path]) == expected


@pytest.mark.parametrize(  # type: ignore[misc]
    ("diff", "expected"),
    [
        (b"M\0tests/test_other.py\0", set()),
        (b"M\0docker/Dockerfile.ci\0", set()),
        (b"M\0docker/Dockerfile.npu.ci\0", set()),
        (b"M\0requirements/common.txt\0", set()),
        (b"M\0tests/baseline/beam_v1_recall_gpu.json\0", set()),
        (b"M\0vllm_gr/config/default_config.yaml\0", {CUDA, NPU}),
        (b"M\0vllm_gr/constraints/table.py\0", {CUDA, NPU}),
        (b"D\0vllm_gr/ops/cuda/a.py\0A\0docs/a.md\0", {CUDA}),
        (b"M\0vllm_gr/platforms/npu/a.py\0M\0vllm_gr/platforms/npu/b.py\0", {NPU}),
        (b"D\0vllm_gr/ops/cuda/a.py\0A\0vllm_ascend_native/ops/a.py\0", {CUDA, NPU}),
        (b"M\0vllm_gr/v1/core/sched/scheduler_patch.py\0", {CUDA, NPU}),
        (b"M\0truncated", {CUDA, NPU}),
    ],
)
def test_bootstrap_upload(
    uploader: dict[str, Any], monkeypatch: pytest.MonkeyPatch, diff: bytes, expected: set[str]
) -> None:
    path = BUILDKITE / "ci-steps.yml"
    monkeypatch.setattr(sys, "argv", ["uploader", "--upload", str(path)])
    outputs = [
        subprocess.CompletedProcess([], 0, stdout=data)
        for data in (b"false\n", b"", b"b" * 40 + b"\n", diff, b"")
    ]
    with patch("subprocess.run", side_effect=outputs) as run:
        assert uploader["main"]() == 0
    assert run.call_args.args[0] == ["buildkite-agent", "pipeline", "upload"]
    steps = yaml.safe_load(run.call_args.kwargs["input"])["steps"]
    baseline = yaml.safe_load(path.read_text())["steps"]
    presets = yaml.safe_load(uploader["HARDWARE_PATH"].read_text())["mirror_hardwares"]
    uploader["expand_steps"](baseline, presets)
    assert [s for s in steps if s.get("key") not in expected] == baseline
    jobs = {s["key"]: s for s in steps if "key" in s}
    assert len(steps) == len(baseline) + len(expected)
    assert jobs.keys() & {CUDA, NPU} == expected
    assert "wait" in steps[-2]
    for key in expected:
        job = jobs[key]
        prefix = "upload-npu-" if key == NPU else "upload-"
        ready, merge = jobs[prefix + "ready-pipeline"], jobs[prefix + "merge-pipeline"]
        condition = f"({ready['if']}) && !({merge['if']})"
        if key == NPU:
            condition += f" && !({jobs['upload-npu-nightly-pipeline']['if']})"
        assert job["if"] == condition
        assert job["depends_on"] == ("npu-image-build" if key == NPU else "cuda-image-build")
        assert job["agents"]["queue"] == ("ascend-a2b3" if key == NPU else "l4-k8s")
        assert "job_diagnostics.py" in job["command"] and "monitor_cpu.py" in job["command"]
        if key == CUDA:
            assert "test_onerec_scheduler_gpu.py" in job["command"]
            assert "results/onerec-v1-scheduler/**/*.json" in job["artifact_paths"]
            assert "VLLM_CI_HF_TOKEN" in job["command"]
        else:
            assert "bash tools/ci/run_native_npu_tests.sh merge" in job["command"]


@pytest.mark.parametrize(  # type: ignore[misc]
    ("labels", "expected"),
    [
        ({"ready"}, {CUDA, NPU}),
        ({"ready", "nightly-test"}, {CUDA}),
        ({"ready", "merge-test"}, set()),
        ({"nightly-test"}, set()),
    ],
)
def test_ready_e2e_labels(uploader: dict[str, Any], labels: set[str], expected: set[str]) -> None:
    steps = yaml.safe_load((BUILDKITE / "ci-steps.yml").read_text())["steps"]
    uploader["add_ready_e2e"](steps, {"cuda", "npu"})
    jobs = {step["key"]: step for step in steps if "key" in step}
    # For a non-draft PR into main, each upload predicate reduces to its label.
    predicates = {
        jobs["upload-ready-pipeline"]["if"]: "ready",
        jobs["upload-merge-pipeline"]["if"]: "merge-test",
        jobs["upload-npu-nightly-pipeline"]["if"]: "nightly-test",
    }
    enabled = set()
    for key in (CUDA, NPU):
        condition = jobs[key]["if"]
        for predicate, label in predicates.items():
            assert f'labels includes "{label}"' in predicate
            condition = condition.replace(f"({predicate})", str(label in labels))
        terms = condition.split(" && ")
        assert set(terms) <= {"True", "False", "!True", "!False"}
        if all(term in {"True", "!False"} for term in terms):
            enabled.add(key)
    assert enabled == expected


def test_unavailable_diff_preserves_both_platforms(uploader: dict[str, Any]) -> None:
    with patch("subprocess.run", side_effect=subprocess.TimeoutExpired("git", 60)):
        assert uploader["select_ci_steps"]() == {"cuda", "npu"}


def test_schema_checks_reused_job_keys(tmp_path: Path) -> None:
    shutil.copytree(BUILDKITE, tmp_path / ".buildkite")
    path = tmp_path / ".buildkite/test-npu-merge.yml"
    path.write_text(path.read_text().replace("l3-npu-e2e", "renamed"))
    assert any("l3-npu-e2e" in error for error in validate(tmp_path))
