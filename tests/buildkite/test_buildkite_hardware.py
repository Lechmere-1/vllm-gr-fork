# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

import runpy
import shlex
from typing import Any, cast

import pytest
import yaml

from tests.helpers.paths import REPO_ROOT

pytestmark = [pytest.mark.cpu_test, pytest.mark.l1]

L4_IMAGE = (
    "${VLLM_GR_CI_IMAGE_REPOSITORY:-public.ecr.aws/q9t5s3a7/vllm-ci-test-repo}"
    ":vllm-gr-${BUILDKITE_COMMIT?}"
)
H100_IMAGE = (
    "${VLLM_GR_CI_IMAGE_REPOSITORY:-936637512419.dkr.ecr.us-west-2.amazonaws.com/"
    "vllm-ci-pull-through-cache/q9t5s3a7/vllm-ci-test-repo}:vllm-gr-${BUILDKITE_COMMIT?}"
)
SCOPED_HF_SECRET = {
    "name": "VLLM_CI_HF_TOKEN",
    "valueFrom": {"secretKeyRef": {"name": "hf-readonly-token", "key": "token"}},
}


@pytest.fixture(scope="module")  # type: ignore[misc]
def uploader() -> dict[str, Any]:
    script = REPO_ROOT / ".buildkite/common/scripts/upload_pipeline.py"
    return runpy.run_path(str(script))


def _presets(uploader: dict[str, Any]) -> dict[str, Any]:
    path = uploader["HARDWARE_PATH"]
    loaded = yaml.safe_load(path.read_text(encoding="utf-8"))
    presets = loaded["mirror_hardwares"]
    assert isinstance(presets, dict)
    return presets


def _pod(preset: dict[str, Any]) -> dict[str, Any]:
    return cast(dict[str, Any], preset["plugins"][0]["kubernetes"]["podSpec"])


def test_hardware_presets_cover_cuda_and_ascend(uploader: dict[str, Any]) -> None:
    assert set(_presets(uploader)) == {"l4_1", "h100_1", "a2b3_npu_1"}


def _assert_cuda_isolation(pod: dict[str, Any]) -> None:
    container = pod["containers"][0]
    assert pod["automountServiceAccountToken"] is False
    assert pod["hostNetwork"] is False
    assert pod["securityContext"] == {"seccompProfile": {"type": "RuntimeDefault"}}
    assert container["securityContext"]["allowPrivilegeEscalation"] is False
    assert container["securityContext"]["capabilities"]["drop"] == ["ALL"]
    assert container["securityContext"]["capabilities"]["add"] == ["IPC_LOCK", "SYS_RESOURCE"]
    assert all("emptyDir" in volume and "hostPath" not in volume for volume in pod["volumes"])
    assert [item for item in container["env"] if "secretKeyRef" in item.get("valueFrom", {})] == [
        SCOPED_HF_SECRET
    ]
    assert all(item.get("name") != "HF_TOKEN" for item in container["env"])


@pytest.mark.parametrize("layered", [False, True])  # type: ignore[misc]
def test_h100_preset_uses_isolated_pool_and_gr_image(
    uploader: dict[str, Any], monkeypatch: pytest.MonkeyPatch, layered: bool
) -> None:
    if layered:
        monkeypatch.setenv("VLLM_GR_CUDA_CI_LAYERED", "1")
    else:
        monkeypatch.delenv("VLLM_GR_CUDA_CI_LAYERED", raising=False)
    step: dict[str, Any] = {"mirror_hardwares": "h100_1", "command": "pytest"}
    uploader["expand_steps"]([step], _presets(uploader))
    pod = _pod(step)
    _assert_cuda_isolation(pod)
    assert step["agents"] == {"queue": "mithril-h100-pool"}
    assert pod["serviceAccountName"] == "h100-job"
    assert pod["nodeSelector"] == {"vllm.ai/ci-pool": "h100-isolated"}
    assert pod["runtimeClassName"] == "nvidia"
    assert pod["imagePullSecrets"] == [{"name": "k8s-ecr-login-renew-docker-secret"}]
    assert [volume["name"] for volume in pod["volumes"]] == ["devshm", "hf-cache"]
    container = pod["containers"][0]
    assert container["resources"]["limits"]["nvidia.com/gpu"] == 1
    assert container["image"] == H100_IMAGE + ("-layered" if layered else "")
    assert step["command"].startswith(uploader["HF_TOKEN_EXPORT"])


def test_l4_preset_uses_isolated_pool_and_scoped_token(uploader: dict[str, Any]) -> None:
    preset = _presets(uploader)["l4_1"]
    pod = _pod(preset)
    container = pod["containers"][0]

    _assert_cuda_isolation(pod)
    assert preset["agents"] == {"queue": "l4-k8s"}
    assert pod["serviceAccountName"] == "l4-job"
    assert pod["nodeSelector"] == {"vllm.ai/ci-pool": "l4-isolated"}
    assert "runtimeClassName" not in pod
    assert "imagePullSecrets" not in pod
    assert container["image"] == L4_IMAGE
    assert container["resources"]["limits"]["nvidia.com/gpu"] == 1
    assert container["resources"]["requests"]["cpu"] == "10"
    assert container["resources"]["requests"]["memory"] == "40Gi"
    assert [volume["name"] for volume in pod["volumes"]] == ["devshm"]
    assert "HF_HOME" not in {item.get("name") for item in container["env"]}


def test_npu_preset_keeps_ascend_queue_without_cuda_isolation(
    uploader: dict[str, Any],
) -> None:
    preset = _presets(uploader)["a2b3_npu_1"]
    pod = _pod(preset)
    rendered = yaml.safe_dump(preset)

    assert preset["agents"] == {"queue": "ascend-a2b3", "resource_class": "npu-1"}
    assert pod["containers"][0]["image"].startswith(
        "${VLLM_GR_CI_IMAGE_REPOSITORY:-public.ecr.aws/q9t5s3a7/vllm-ci-test-repo}:vllm-gr-npu-"
    )
    assert "serviceAccountName" not in pod
    assert "nodeSelector" not in pod
    assert "hf-readonly-token" not in rendered
    assert "hf-token-secret" not in rendered
    assert "VLLM_CI_HF_TOKEN" not in rendered
    assert uploader["_preset_uses_scoped_hf_token"](preset) is False


@pytest.mark.parametrize("field", ["command", "commands"])  # type: ignore[misc]
def test_l4_upload_restores_hf_token_after_buildkite_env_merge(
    uploader: dict[str, Any], field: str
) -> None:
    steps = [
        {
            "group": "CUDA",
            "steps": [
                {
                    "label": "L4",
                    "mirror_hardwares": "l4_1",
                    field: "pytest -sv tests/example",
                    "env": {"PYTHONPATH": "."},
                },
                {
                    "label": "NPU",
                    "mirror_hardwares": "a2b3_npu_1",
                    field: "pytest -sv tests/npu",
                },
            ],
        }
    ]
    uploader["expand_steps"](steps, _presets(uploader))
    expanded = cast(list[dict[str, Any]], steps[0]["steps"])
    l4_step, npu_step = expanded

    assert "mirror_hardwares" not in l4_step
    assert l4_step["env"] == {"PYTHONPATH": "."}
    assert l4_step[field].startswith(uploader["HF_TOKEN_EXPORT"] + "\n")
    diagnostics = shlex.split(l4_step[field].split("\n", 1)[1])
    assert diagnostics[:3] == ["python3", "tools/ci/job_diagnostics.py", "--shell"]
    assert diagnostics[-1] == uploader["_monitor_cpu_command"]("pytest -sv tests/example")
    rendered = yaml.safe_dump(l4_step, sort_keys=False)
    assert "$${VLLM_CI_HF_TOKEN:-}" in rendered
    assert "$${VLLM_CI_HF_TOKEN}" in rendered
    npu_diagnostics = shlex.split(npu_step[field])
    assert npu_diagnostics[-1] == uploader["_monitor_cpu_command"]("pytest -sv tests/npu")
    assert uploader["HF_TOKEN_EXPORT"] not in npu_step[field]


def test_unknown_hardware_preset_is_rejected(uploader: dict[str, Any]) -> None:
    with pytest.raises(ValueError, match="Unknown mirror_hardwares preset"):
        uploader["expand_steps"]([{"mirror_hardwares": "unknown_gpu"}], _presets(uploader))


def test_checked_in_test_pipelines_expand(uploader: dict[str, Any]) -> None:
    presets = _presets(uploader)
    paths = sorted((REPO_ROOT / ".buildkite").glob("test-*.yml"))
    assert [path.name for path in paths]
    for path in paths:
        pipeline = yaml.safe_load(path.read_text(encoding="utf-8"))
        assert isinstance(pipeline, dict)
        steps = pipeline.get("steps")
        assert isinstance(steps, list)
        uploader["expand_steps"](steps, presets)


@pytest.mark.parametrize("preset", ["l4_1", "h100_1", "a2b3_npu_1"])  # type: ignore[misc]
def test_diagnostics_preserve_cpu_monitor_and_artifacts(
    uploader: dict[str, Any], preset: str
) -> None:
    step: dict[str, Any] = {
        "mirror_hardwares": preset,
        "command": "exit 7",
        "artifact_paths": ["results/*.json"],
    }
    uploader["expand_steps"]([step], _presets(uploader))
    command = step["command"].removeprefix(uploader["HF_TOKEN_EXPORT"] + "\n")
    diagnostics = shlex.split(command)
    assert diagnostics[:3] == ["python3", "tools/ci/job_diagnostics.py", "--shell"]
    assert diagnostics[-1] == uploader["_monitor_cpu_command"]("exit 7")
    monitor_line = next(
        line
        for line in diagnostics[-1].splitlines()
        if line.startswith(
            "/opt/vllm-gr-cpu-monitor/bin/python -I .buildkite/common/scripts/monitor_cpu.py"
        )
    )
    monitor = shlex.split(monitor_line)
    assert monitor[:5] == [
        "/opt/vllm-gr-cpu-monitor/bin/python",
        "-I",
        ".buildkite/common/scripts/monitor_cpu.py",
        "--shell",
        "exit 7",
    ]
    assert step["artifact_paths"] == ["results/*.json"]
