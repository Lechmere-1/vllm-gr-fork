# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Render requested commands and one shared image per Buildkite comment pipeline."""

import json
import os
import runpy
import subprocess
from functools import cache
from pathlib import Path

import yaml

DIRECTORY = Path(__file__).resolve().parents[2]
PIPELINES = {"vllm-gr-cuda-comment": "cuda", "vllm-gr-npu-comment": "npu"}

RECALL_LABELS = {
    "decode-benchmark": "Decode benchmark",
    "npu-decode-benchmark": "NPU Decode benchmark",
}


def request(event, env, checkout):
    """Require a Buildkite-trusted comment and a pipeline-configured maintainer ID."""
    device = PIPELINES.get(env.get("BUILDKITE_PIPELINE_SLUG"))
    issue = event["issue"]
    comment = event["comment"]
    actor = event["sender"]["id"]
    if (
        not device
        or env.get("BUILDKITE_SOURCE") != "webhook"
        or env.get("BUILDKITE_GITHUB_EVENT") != "issue_comment"
        or event["action"] != "created"
        or type(comment.get("id")) is not int
        or str(comment["id"]) != env.get("BUILDKITE_GITHUB_COMMENT_ID")
        or event["repository"]["full_name"] != "vllm-project/vllm-gr"
        or not isinstance(issue.get("pull_request"), dict)
        or issue["state"] != "open"
        or str(issue["number"]) != env.get("BUILDKITE_PULL_REQUEST")
        or env.get("BUILDKITE_PULL_REQUEST_BASE_BRANCH") != "main"
        or type(actor) is not int
        or type(comment["user"]["id"]) is not int
        or actor != comment["user"]["id"]
        or str(actor) not in env.get("GR_CI_MAINTAINER_IDS", "").split()
    ):
        raise ValueError("Expected an authorized PR comment on the selected pipeline")

    # GitHub issue_comment has no head SHA. Buildkite pins it when creating the build.
    if (
        len(checkout) != 40
        or any(c not in "0123456789abcdef" for c in checkout)
        or checkout != env.get("BUILDKITE_COMMIT")
        or env.get("BUILDKITE_PULL_REQUEST_HEAD_COMMIT", checkout) != checkout
    ):
        raise ValueError("Build must check out the triggering PR head")
    selectors = []
    for line in comment["body"].strip().splitlines():
        if not line.strip():
            continue
        parts = line.split(maxsplit=1)
        if len(parts) != 2 or parts[0] not in ("/ci-cuda", "/ci-npu"):
            raise ValueError("Expected one /ci-cuda or /ci-npu command per line")
        if parts[0] == f"/ci-{device}":
            selectors.append(parts[1].rstrip())
    if not selectors:
        raise ValueError(f"Expected at least one /ci-{device} command")
    return device, selectors


def read(name):
    return yaml.safe_load((DIRECTORY / name).read_text(encoding="utf-8"))


def commands(steps):
    for step in steps:
        if "group" in step:
            # Never bypass an inherited condition or dependency by extracting a child.
            if step.keys() <= {"key", "group", "steps"}:
                yield from commands(step["steps"])
        elif "command" in step:
            yield step


def select_jobs(device, selectors, uploader):
    """Resolve exact names before changing any dependencies or uploading steps."""
    index = {}
    for tier in ("ready", "merge", "nightly"):
        name = f"test-{device}-{tier}.yml"
        for job in commands(read(name)["steps"]):
            aliases = {job.get("key"), job.get("label")} - {None}
            if job.get("key") in RECALL_LABELS:
                aliases.add(RECALL_LABELS[job["key"]])
            for alias in aliases:
                index.setdefault(alias, []).append((job, name))
                index.setdefault(f"{tier}/{alias}", []).append((job, name))
            if tier == "merge" and job.get("key") == uploader["READY_E2E"][device]:
                # Resolve the displayed Ready label to the same checked Merge source.
                label = uploader["ready_e2e_label"](job["label"])
                index.setdefault(label, []).append((job, name))
                index.setdefault(f"ready/{label}", []).append((job, name))

    selected = []
    for selector in selectors:
        matches = index.get(selector, [])
        if not matches:
            raise ValueError(f"Unknown {device} job: {selector!r}")
        if len(matches) != 1:
            raise ValueError(f"Ambiguous {device} job: {selector!r}. Use a key or tier/name")
        if matches[0] not in selected:
            selected.append(matches[0])
    return selected


def check_dependencies(job, name, bootstrap, image_key):
    # Only replace the normal image -> upload -> test dependency chain.
    (upload,) = [step for step in bootstrap if step.get("key") == job.get("depends_on")]
    if (
        upload.get("depends_on") != image_key
        or upload.get("command", "").split()[-1:] != [f".buildkite/{name}"]
        or any(field in job for field in ("if", "branches", "skip"))
        or not job.get("mirror_hardwares")
    ):
        raise ValueError("Job requires other steps or conditions")


@cache
def legacy_recall_gate(commit):
    """Inspect the pinned checkout as data. Never import a PR's selector or gate."""
    gate = subprocess.check_output(["git", "show", f"{commit}:tests/e2e/beam_recall_gate.py"])
    for line in gate.splitlines():
        if b"".join(line.partition(b"#")[0].split()) == b"RECALL_GATE_TIERS=1":
            return None
    return gate


def apply_legacy_recall_settings(job, commit):
    gate = legacy_recall_gate(commit)
    if gate is None:
        return
    # Only tier-aware gates can use the shorter timeout.
    job["timeout_in_minutes"] = 360
    if job["key"] == "npu-decode-benchmark" and b"V1_RECALL_NPU_CALIBRATE" in gate:
        baseline = "tests/baseline/beam_v1_recall_npu.json"
        if not subprocess.check_output(["git", "ls-tree", "--name-only", commit, "--", baseline]):
            job["env"]["V1_RECALL_NPU_CALIBRATE"] = "1"


def pipeline(device, selectors, commit):
    if device not in PIPELINES.values() or not selectors:
        raise ValueError("Expected a known platform and at least one job")
    bootstrap = read("ci-steps.yml")["steps"]
    image_key = f"{device}-image-build"
    (image,) = [step for step in bootstrap if step.get("key") == image_key]
    # The dedicated pipeline has already authorized this run independently of PR labels.
    image.pop("if", None)
    uploader = runpy.run_path(str(DIRECTORY / "common/scripts/upload_pipeline.py"))
    # Before the split, the Ready job ran the entire L4 gate.
    key = "decode-benchmark" if device == "cuda" else "npu-decode-benchmark"
    old_ready = {f"ready/{key}", f"ready/{RECALL_LABELS[key]}"}
    if old_ready.intersection(selectors):
        ready = f"l2-{key}" if legacy_recall_gate(commit) is None else key
        selectors = [ready if name in old_ready else name for name in selectors]
    jobs = []
    for job, name in select_jobs(device, selectors, uploader):
        check_dependencies(job, name, bootstrap, image_key)
        job["depends_on"] = image_key
        jobs.append(job)
    # A manual run can pair the trusted templates with an older Recall gate.
    for job in jobs:
        if job["key"] in (f"l2-{key}", f"l3-{key}") and legacy_recall_gate(commit) is not None:
            raise ValueError(
                f"{job['key']} requires tiered Recall. "
                f"Use /ci-{device} {key} for the full gate on this checkout."
            )
        if job["key"] == key:
            apply_legacy_recall_settings(job, commit)
    uploader["expand_steps"](jobs, read("common/ci_mirror_hardwares.yml")["mirror_hardwares"])
    # Guard the final shell command before any checkout-provided wrappers run.
    steps = [image, *jobs]
    for step in steps:
        step["command"] = f"git rev-parse HEAD | grep -Fxq {commit} || exit 1\n" + step["command"]
    return {"steps": steps}


def main():
    event = json.loads(
        subprocess.check_output(["buildkite-agent", "meta-data", "get", "buildkite:webhook"])
    )
    checkout = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    device, selectors = request(event, os.environ, checkout)
    rendered = yaml.safe_dump(pipeline(device, selectors, checkout), sort_keys=False)
    subprocess.run(["buildkite-agent", "pipeline", "upload"], input=rendered, text=True, check=True)


if __name__ == "__main__":
    main()
