# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Exercise the protected comment selector without contacting Buildkite."""

import json
import runpy
import subprocess
from typing import Any
from unittest.mock import patch

import pytest
from jsonschema import Draft7Validator

from tests.helpers.paths import REPO_ROOT
from tools.pre_commit.check_buildkite_schema import SCHEMA

pytestmark = [pytest.mark.cpu_test, pytest.mark.l1]
SHA = "a" * 40
TIERED_GATE = (REPO_ROOT / "tests/e2e/beam_recall_gate.py").read_bytes()


@pytest.fixture  # type: ignore[misc]
def selector() -> dict[str, Any]:
    return runpy.run_path(str(REPO_ROOT / ".buildkite/common/scripts/comment_job.py"))


def payload() -> tuple[dict[str, Any], dict[str, str]]:
    return {
        "repository": {"full_name": "vllm-project/vllm-gr"},
        "action": "created",
        "issue": {"number": 123, "state": "open", "pull_request": {}},
        "comment": {"id": 765, "body": "/ci-cuda unit-tests", "user": {"id": 17}},
        "sender": {"id": 17},
    }, {
        "BUILDKITE_SOURCE": "webhook",
        "BUILDKITE_GITHUB_EVENT": "issue_comment",
        "BUILDKITE_GITHUB_COMMENT_ID": "765",
        "BUILDKITE_PIPELINE_SLUG": "vllm-gr-cuda-comment",
        "BUILDKITE_PULL_REQUEST": "123",
        "BUILDKITE_PULL_REQUEST_BASE_BRANCH": "main",
        "BUILDKITE_COMMIT": SHA,
        "GR_CI_MAINTAINER_IDS": "19 17",
    }


@pytest.mark.parametrize("device", ["cuda", "npu"])  # type: ignore[misc]
def test_all_existing_commands_have_one_platform_image(
    selector: dict[str, Any], device: str
) -> None:
    validator = Draft7Validator(json.loads(SCHEMA.read_text(encoding="utf-8")))
    event, env = payload()
    env["BUILDKITE_PIPELINE_SLUG"] = f"vllm-gr-{device}-comment"
    for tier in ("ready", "merge", "nightly"):
        steps = selector["read"](f"test-{device}-{tier}.yml")["steps"]
        jobs = list(selector["commands"](steps))
        assert jobs
        for original in jobs:
            event["comment"]["body"] = f"/ci-{device} {original['key']}"
            target, selectors = selector["request"](event, env, SHA)
            if any(field in original for field in ("if", "branches", "skip")):
                with pytest.raises(ValueError, match="conditions"):
                    selector["pipeline"](target, selectors, SHA)
                continue
            with patch.object(subprocess, "check_output", return_value=TIERED_GATE):
                result = selector["pipeline"](target, selectors, SHA)
            validator.validate(result)
            image, job = result["steps"]
            assert image["key"] == job["depends_on"] == f"{device}-image-build"
            assert "if" not in image and job["key"] == original["key"]
            assert job["timeout_in_minutes"] == original["timeout_in_minutes"]
            for step in (image, job):
                first = step["command"].splitlines()[0]
                assert first == f"git rev-parse HEAD | grep -Fxq {SHA} || exit 1"
            assert "mirror_hardwares" not in job
            assert job.get("env") == original.get("env")


@pytest.mark.parametrize(  # type: ignore[misc]
    "device,legacy,has_baseline",
    [
        ("cuda", True, False),
        ("cuda", False, False),
        ("npu", True, False),
        ("npu", True, True),
        ("npu", False, False),
    ],
)
def test_manual_recall_uses_the_pinned_gate(
    selector: dict[str, Any], device: str, legacy: bool, has_baseline: bool
) -> None:
    npu = device == "npu"
    key = "npu-decode-benchmark" if npu else "decode-benchmark"
    gate = (
        b'calibrate = npu and os.environ.get("V1_RECALL_NPU_CALIBRATE")\nselected=GROUPS[ group ]'
        if legacy
        else b"RECALL_GATE_TIERS=1  # tiered Recall"
    )
    baseline = b"tests/baseline/beam_v1_recall_npu.json"
    with patch.object(
        subprocess, "check_output", side_effect=[gate, baseline if has_baseline else b""]
    ) as git:
        label = "NPU Decode benchmark" if npu else "Decode benchmark"
        selectors = [key, label, f"nightly/{label} (L4 - label_cond, interactive)"]
        _, job = selector["pipeline"](device, selectors, SHA)["steps"]
    assert job["key"] == key
    assert git.call_args_list[0].args[0] == ["git", "show", f"{SHA}:tests/e2e/beam_recall_gate.py"]
    if npu and legacy:
        git.assert_called_with(["git", "ls-tree", "--name-only", SHA, "--", baseline.decode()])
    else:
        assert git.call_count == 1
    assert job["timeout_in_minutes"] == (360 if legacy else 90)
    assert job["env"].get("V1_RECALL_NPU_CALIBRATE") == (
        "1" if npu and legacy and not has_baseline else None
    )
    assert ("l4 and npu_test" if npu else "l4 and gpu_test") in job["command"]


@pytest.mark.parametrize("device", ["cuda", "npu"])  # type: ignore[misc]
@pytest.mark.parametrize("tier,level", [("ready", "l2"), ("merge", "l3")])  # type: ignore[misc]
@pytest.mark.parametrize("legacy", [True, False])  # type: ignore[misc]
def test_manual_recall_tiers_require_pinned_support(
    selector: dict[str, Any], device: str, tier: str, level: str, legacy: bool
) -> None:
    key = "npu-decode-benchmark" if device == "npu" else "decode-benchmark"
    tier_key = f"{level}-{key}"
    gate = b"# RECALL_GATE_TIERS = 1" if legacy else TIERED_GATE
    with patch.object(subprocess, "check_output", return_value=gate) as git:
        if legacy:
            for name in (tier_key, f"{tier}/{tier_key}"):
                with pytest.raises(ValueError, match=f"Use /ci-{device} {key} for the full gate"):
                    selector["pipeline"](device, [name], SHA)
        else:
            names = [tier_key, f"{tier}/{tier_key}"]
            _, job = selector["pipeline"](device, names, SHA)["steps"]
            assert job["key"] == tier_key
            assert job["timeout_in_minutes"] == 90
            assert "V1_RECALL_NPU_CALIBRATE" not in job.get("env", {})
            marker = "npu_test" if device == "npu" else "gpu_test"
            assert f"{level} and {marker}" in job["command"]
    git.assert_called_once_with(["git", "show", f"{SHA}:tests/e2e/beam_recall_gate.py"])


@pytest.mark.parametrize(  # type: ignore[misc]
    "device,key,label,other",
    [
        ("cuda", "decode-benchmark", "Decode benchmark", "unit-tests"),
        ("npu", "npu-decode-benchmark", "NPU Decode benchmark", "l3-npu-e2e"),
    ],
)
@pytest.mark.parametrize("tiered", [False, True])  # type: ignore[misc]
def test_old_ready_recall_selectors_keep_other_jobs(
    selector: dict[str, Any], device: str, key: str, label: str, other: str, tiered: bool
) -> None:
    event, env = payload()
    env["BUILDKITE_PIPELINE_SLUG"] = f"vllm-gr-{device}-comment"
    event["comment"]["body"] = (
        f"/ci-{device} ready/{key}\n/ci-{device} {other}\n/ci-{device} ready/{label}"
    )
    target, selectors = selector["request"](event, env, SHA)
    gate = TIERED_GATE if tiered else b"# RECALL_GATE_TIERS = 1\nRECALL_GATE_TIERS = 0"
    with patch.object(subprocess, "check_output", return_value=gate) as git:
        image, recall, extra = selector["pipeline"](target, selectors, SHA)["steps"]
    git.assert_called_once_with(["git", "show", f"{SHA}:tests/e2e/beam_recall_gate.py"])
    assert recall["key"] == (f"l2-{key}" if tiered else key)
    assert recall["timeout_in_minutes"] == (90 if tiered else 360)
    assert extra["key"] == other
    assert recall["depends_on"] == extra["depends_on"] == image["key"]


@pytest.mark.parametrize(
    "body",
    [
        "",
        "/ci-npu unit-tests",
        "/ci-cuda",
        "text /ci-cuda unit-tests",
        "/ci-cuda unit-tests\n/ci-npu",
        "/ci-cuda unit-tests\n/ci-other job",
        "/ci-cuda unit-tests\nextra text",
    ],
)  # type: ignore[misc]
def test_reject_bad_comment(selector: dict[str, Any], body: str) -> None:
    event, env = payload()
    event["comment"]["body"] = body
    with pytest.raises(ValueError):
        selector["request"](event, env, SHA)


@pytest.mark.parametrize(
    "field,value",
    [
        ("GR_CI_MAINTAINER_IDS", "117"),
        ("GR_CI_MAINTAINER_IDS", ""),
        ("BUILDKITE_SOURCE", "api"),
        ("BUILDKITE_GITHUB_COMMENT_ID", "766"),
        ("BUILDKITE_GITHUB_COMMENT_ID", ""),
        ("BUILDKITE_GITHUB_EVENT", "pull_request"),
        ("BUILDKITE_PIPELINE_SLUG", "vllm-gr"),
        ("BUILDKITE_PULL_REQUEST", "42"),
        ("BUILDKITE_COMMIT", "b" * 40),
        ("BUILDKITE_PULL_REQUEST_HEAD_COMMIT", "b" * 40),
        ("BUILDKITE_PULL_REQUEST_BASE_BRANCH", "other"),
    ],
)  # type: ignore[misc]
def test_reject_untrusted_or_stale_build(selector: dict[str, Any], field: str, value: str) -> None:
    event, env = payload()
    env[field] = value
    with pytest.raises(ValueError):
        selector["request"](event, env, SHA)


@pytest.mark.parametrize(
    "key",
    ["l3-gpu-system", "npu-decode-benchmark", "unit-tests;echo", "cuda-image-build", "not-a-job"],
)  # type: ignore[misc]
def test_reject_unknown_group_or_other_platform(selector: dict[str, Any], key: str) -> None:
    with pytest.raises(ValueError):
        selector["pipeline"]("cuda", [key], SHA)


@pytest.mark.parametrize(  # type: ignore[misc]
    "body",
    [
        "/ci-npu npu-decode-benchmark\r\n"
        "/ci-cuda l3-gpu-engine-entrypoint-startup\r\n"
        "/ci-cuda unit-tests",
        "/ci-npu NPU Decode benchmark\n"
        "/ci-cuda Engine Entrypoint Startup Test\n"
        "/ci-cuda ready/Unit tests",
    ],
    ids=["keys", "labels"],
)
@pytest.mark.parametrize(  # type: ignore[misc]
    "device,expected",
    [
        ("cuda", ["l3-gpu-engine-entrypoint-startup", "unit-tests"]),
        ("npu", ["npu-decode-benchmark"]),
    ],
)
def test_mixed_comment_shares_one_image_per_platform(
    selector: dict[str, Any], body: str, device: str, expected: list[str]
) -> None:
    event, env = payload()
    env["BUILDKITE_PIPELINE_SLUG"] = f"vllm-gr-{device}-comment"
    event["comment"]["body"] = body
    target, selectors = selector["request"](event, env, SHA)
    with patch.object(subprocess, "check_output", return_value=b""):
        result = selector["pipeline"](target, selectors, SHA)
    Draft7Validator(json.loads(SCHEMA.read_text(encoding="utf-8"))).validate(result)
    image, *jobs = result["steps"]
    assert image["key"] == f"{device}-image-build"
    assert [job["key"] for job in jobs] == expected
    assert all(job["depends_on"] == image["key"] for job in jobs)
    assert all(job["command"].startswith(f"git rev-parse HEAD | grep -Fxq {SHA}") for job in jobs)


@pytest.mark.parametrize(  # type: ignore[misc]
    "device,label,key,other",
    [
        ("cuda", "Ready L3: OneRec V1 Scheduler Test", "l3-gpu-onerec-v1-scheduler", "unit-tests"),
        ("npu", "Ready L3: NPU Native E2E Test", "l3-npu-e2e", "npu-decode-benchmark"),
    ],
)
def test_ready_l3_label_reuses_merge_job(
    selector: dict[str, Any], device: str, label: str, key: str, other: str
) -> None:
    event, env = payload()
    env["BUILDKITE_PIPELINE_SLUG"] = f"vllm-gr-{device}-comment"
    event["comment"]["body"] = (
        f"/ci-{device} {label}\n/ci-{device} {other}\n/ci-{device} {key}\n/ci-{device} ready/{label}"
    )
    target, selectors = selector["request"](event, env, SHA)
    with patch.object(subprocess, "check_output", return_value=b""):
        steps = selector["pipeline"](target, selectors, SHA)["steps"]
    assert [step["key"] for step in steps] == [f"{device}-image-build", key, other]
    assert steps[1]["depends_on"] == steps[0]["key"]
    assert "if" not in steps[1]


def test_labels_and_keys_select_each_job_once(selector: dict[str, Any]) -> None:
    event, env = payload()
    event["comment"]["body"] = (
        "/ci-cuda ready/Unit tests\n\n"
        "/ci-cuda Engine Entrypoint Startup Test\n"
        "/ci-cuda unit-tests\n"
        "/ci-cuda merge/Unit tests\n"
        "/ci-cuda unit-tests"
    )
    device, selectors = selector["request"](event, env, SHA)
    steps = selector["pipeline"](device, selectors, SHA)["steps"]
    assert [step["key"] for step in steps] == [
        "cuda-image-build",
        "unit-tests",
        "l3-gpu-engine-entrypoint-startup",
        "merge-unit-tests",
    ]


@pytest.mark.parametrize(  # type: ignore[misc]
    "device,source,other,target",
    [
        ("cuda", "test-cuda-ready.yml", "unit-tests", "beam-v1-performance"),
        ("npu", "test-npu-merge.yml", "npu-decode-benchmark", "Ready L3: NPU Native E2E Test"),
    ],
)
@pytest.mark.parametrize(  # type: ignore[misc]
    "field,value",
    [
        ("depends_on", "unit-tests"),
        ("if", 'build.env("OPT_IN") == "1"'),
        ("branches", "main"),
        ("skip", "disabled"),
    ],
)
def test_reject_other_prerequisites(
    selector: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
    device: str,
    source: str,
    other: str,
    target: str,
    field: str,
    value: str,
) -> None:
    read = selector["read"]

    def dependency(name: str) -> Any:
        data = read(name)
        if name == source:
            data["steps"][0][field] = value
        return data

    monkeypatch.setitem(selector["pipeline"].__globals__, "read", dependency)
    with pytest.raises(ValueError):
        selector["pipeline"](device, [other, target], SHA)


@pytest.mark.parametrize(  # type: ignore[misc]
    "invalid",
    [
        "Unit tests",
        "ready/unit Tests",
        "Ready L3: Engine Entrypoint Startup Test",
        "unit-tests extra",
        "unit-tests || /ci-npu other",
    ],
)
def test_invalid_selection_prevents_partial_upload(selector: dict[str, Any], invalid: str) -> None:
    event, env = payload()
    event["comment"]["body"] = f"/ci-cuda unit-tests\n/ci-cuda {invalid}"
    with (
        patch.dict("os.environ", env, clear=True),
        patch.object(subprocess, "check_output", side_effect=[json.dumps(event).encode(), SHA]),
        patch.object(subprocess, "run") as upload,
    ):
        with pytest.raises(ValueError, match="Unknown|Ambiguous"):
            selector["main"]()
        upload.assert_not_called()


def test_authorization_precedes_upload(
    selector: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    event, env = payload()
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    monkeypatch.delenv("BUILDKITE_PULL_REQUEST_HEAD_COMMIT", raising=False)
    with (
        patch.object(subprocess, "check_output") as read,
        patch.object(subprocess, "run") as upload,
    ):
        read.side_effect = [json.dumps(event).encode(), SHA]
        selector["main"]()
        upload.assert_called_once()
        assert upload.call_args.args[0] == ["buildkite-agent", "pipeline", "upload"]
        upload.reset_mock()
        monkeypatch.delenv("BUILDKITE_GITHUB_COMMENT_ID")
        read.side_effect = [json.dumps(event).encode(), SHA]
        with pytest.raises(ValueError, match="authorized"):
            selector["main"]()
        upload.assert_not_called()
