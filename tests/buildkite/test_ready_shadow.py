# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Shadow selection is advisory, including when the agent is unavailable."""

import os
import runpy
import subprocess
import sys
from typing import Any
from unittest.mock import patch

import pytest

from tests.helpers.paths import REPO_ROOT

pytestmark = [pytest.mark.cpu_test, pytest.mark.l1]
BUILDKITE = REPO_ROOT / ".buildkite"
CUDA = b"vllm_gr/ops/cuda/gr_prefill_inputs.py"
NPU = b"vllm_ascend_native/ops/xllm/xattention.py"


@pytest.fixture  # type: ignore[misc]
def uploader(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    monkeypatch.setenv("VLLM_GR_READY_SHADOW", "1")
    monkeypatch.setenv("BUILDKITE_STEP_KEY", "select-ci-steps")
    monkeypatch.setenv("BUILDKITE_SOURCE", "webhook")
    monkeypatch.setenv("BUILDKITE_PULL_REQUEST", "42")
    monkeypatch.setenv("BUILDKITE_PULL_REQUEST_BASE_BRANCH", "main")
    monkeypatch.setenv("BUILDKITE_PULL_REQUEST_HEAD_COMMIT", "a" * 40)
    monkeypatch.setenv("BUILDKITE_PULL_REQUEST_LABELS", "ready")
    for key in (
        "BUILDKITE_REBUILT_FROM_BUILD_ID",
        "BUILDKITE_PULL_REQUEST_DRAFT",
        "BUILDKITE_RETRY_COUNT",
        "NIGHTLY",
    ):
        monkeypatch.delenv(key, raising=False)
    return runpy.run_path(str(BUILDKITE / "common/scripts/upload_pipeline.py"))


def test_only_propose_skips_for_unused_platform_jobs(uploader: dict[str, Any]) -> None:
    report = uploader["_ready_shadow_report"]
    cuda = report([CUDA, b"tests/kernels/test_gr_prefill_inputs_gpu.py"], {"cuda"})
    assert "npu-image-build" in cuda and "l2-npu-decode-benchmark" in cuda
    assert "CUDA allowlist" in cuda
    npu = report([NPU], {"npu"})
    assert "`l2-decode-benchmark`" in npu and "NPU allowlist" in npu
    assert "unit-tests" not in npu and "cuda-image-build" not in npu
    assert "Would skip" not in report([CUDA], {"cuda", "npu"})


@pytest.mark.parametrize(  # type: ignore[misc]
    "paths",
    [
        [],
        [CUDA, NPU],
        [NPU, b"tests/conftest.py"],
        [CUDA, b"setup.py"],
        [b"vllm_gr/engine/x.py"],
        [b"vllm_gr/ops/cuda/unknown.py"],
        [b".buildkite/ci-steps.yml"],
        [b"vllm_gr/v1/worker/cuda/graph.py"],
    ],
)
def test_conservative_fallback(uploader: dict[str, Any], paths: list[bytes]) -> None:
    assert "No proposed skips" in uploader["_ready_shadow_report"](paths, set())


@pytest.mark.parametrize(  # type: ignore[misc]
    ("key", "value"),
    [
        ("VLLM_GR_READY_SHADOW", "0"),
        ("BUILDKITE_STEP_KEY", "unit-tests"),
        ("BUILDKITE_SOURCE", "ui"),
        ("BUILDKITE_REBUILT_FROM_BUILD_ID", "original"),
        ("BUILDKITE_RETRY_COUNT", "1"),
        ("BUILDKITE_PULL_REQUEST_DRAFT", "true"),
        ("NIGHTLY", "1"),
        ("BUILDKITE_PULL_REQUEST_LABELS", "ready,merge-test"),
        ("BUILDKITE_PULL_REQUEST_LABELS", "nightly-test,ready"),
        ("BUILDKITE_PULL_REQUEST_LABELS", "ready,high-risk"),
    ],
)
def test_out_of_scope_jobs_are_silent(uploader: dict[str, Any], key: str, value: str) -> None:
    with patch.dict(os.environ, {key: value}), patch("subprocess.run") as agent:
        uploader["_annotate_ready_shadow"]([CUDA], {"cuda"})
        agent.assert_not_called()


@pytest.mark.parametrize(  # type: ignore[misc]
    "diff", [b"M\0" + CUDA + b"\0", b"D\0" + CUDA + b"\0A\0" + NPU + b"\0", b"M\0broken"]
)
def test_shadow_never_changes_upload(
    uploader: dict[str, Any], monkeypatch: pytest.MonkeyPatch, diff: bytes
) -> None:
    monkeypatch.setattr(sys, "argv", ["upload", "--upload", str(BUILDKITE / "ci-steps.yml")])
    uploads = []
    for enabled in ("0", "1"):
        monkeypatch.setenv("VLLM_GR_READY_SHADOW", enabled)
        responses: list[Any] = [
            subprocess.CompletedProcess([], 0, stdout=data)
            for data in (b"false\n", b"", b"b" * 40 + b"\n", diff)
        ]
        if enabled == "1":
            responses.append(subprocess.TimeoutExpired("annotate", 10))
        responses.append(subprocess.CompletedProcess([], 0))
        with patch("subprocess.run", side_effect=responses) as run:
            assert uploader["main"]() == 0
        if enabled == "1":
            annotation = run.call_args_list[-2].args[0]
            assert annotation[:2] == ["buildkite-agent", "annotate"]
            assert ("Would skip" in annotation[2]) == (diff == b"M\0" + CUDA + b"\0")
        assert run.call_args.args[0] == ["buildkite-agent", "pipeline", "upload"]
        uploads.append(run.call_args.kwargs["input"])
    assert uploads[0] == uploads[1]
