# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Select and expand Buildkite steps before uploading pipelines."""

from __future__ import annotations

import argparse
import json
import os
import runpy
import shlex
import subprocess
import sys
import urllib.request
from copy import deepcopy
from http.client import HTTPException
from pathlib import Path
from typing import Any

import yaml

HARDWARE_PATH = Path(__file__).resolve().parents[1] / "ci_mirror_hardwares.yml"
CI_STEPS_PATH = HARDWARE_PATH.parents[1] / "ci-steps.yml"
# Scheduled build-level HF_TOKEN values can override a pod env entry with the
# same name. Presets inject the Kubernetes secret under this alias. `$$` survives
# Buildkite upload interpolation so the job shell exports HF_TOKEN afterwards.
HF_TOKEN_ENV = "VLLM_CI_HF_TOKEN"
HF_TOKEN_EXPORT = (
    f'if [ -n "$${{{HF_TOKEN_ENV}:-}}" ]; then export HF_TOKEN="$${{{HF_TOKEN_ENV}}}"; fi'
)
PATCH_INVENTORY_PATHS = {
    b"docs/design/patch_inventory.yaml",
    b"docs/design/runtime_patch_inventory.md",
}
READY_E2E = {"cuda": "l3-gpu-onerec-v1-scheduler", "npu": "l3-npu-e2e"}
CUDA_PATHS = (
    b"vllm_gr/v1/worker/cuda/",
    b"vllm_gr/v1/attention/backends/cuda/",
    b"vllm_gr/ops/cuda/",
    b"vllm_gr/platforms/cuda/",
)
NPU_PATHS = (b"vllm_gr/platforms/npu/", b"vllm_ascend_native/", b"tools/npu/")
SHARED_PATHS = (
    b"vllm_gr/config/",
    b"vllm_gr/engine/",
    b"vllm_gr/entrypoints/beam_search/",
    b"vllm_gr/v1/core/",
    b"vllm_gr/v1/engine/",
    b"vllm_gr/v1/beam/",
    b"vllm_gr/v1/attention/",
    b"vllm_gr/v1/worker/",
    b"vllm_gr/ops/",
    b"vllm_gr/constraints/",
)


def is_documentation(path: bytes) -> bool:
    return (
        path not in PATCH_INVENTORY_PATHS
        and not path.startswith(b"docs/cli/patches/")
        and (path.startswith(b"docs/") or path.endswith(b".md") or path == b"mkdocs.yml")
        and b"\\" not in path
        and not any(byte < 32 or byte == 127 for byte in path)
    )


def _git(*args: str) -> bytes:
    return subprocess.run(["git", *args], check=True, capture_output=True, timeout=60).stdout


def _is_docs_only_main_merge() -> bool:
    env = os.environ
    if (
        env.get("BUILDKITE_BRANCH") != "main"
        or env.get("BUILDKITE_SOURCE") != "webhook"
        or env.get("BUILDKITE_GITHUB_EVENT") != "push"
        or env.get("BUILDKITE_TAG")
        or env.get("BUILDKITE_REBUILT_FROM_BUILD_ID")
        or env.get("NIGHTLY") == "1"
    ):
        return False

    try:
        head, parent = _git("rev-parse", "HEAD", "HEAD^1").decode("ascii").split()
        if head != env.get("BUILDKITE_COMMIT") or not _docs_only(_changed_paths(parent, head)):
            return False

        # A push can contain earlier code commits. Only skip if GitHub confirms
        # that the local diff spans the entire main branch update for a PR merge.
        # This relies on main blocking non-fast-forward updates. Otherwise, a
        # force-push back to an earlier merge could match its old activity record
        # before GitHub reports the rewind.
        url = "https://api.github.com/repos/vllm-project/vllm-gr/activity?ref=refs%2Fheads%2Fmain"
        with urllib.request.urlopen(url, timeout=5) as response:
            events = json.load(response)
        if not isinstance(events, list):
            return False
        matches = [
            event
            for event in events
            if isinstance(event, dict)
            and event.get("ref") == "refs/heads/main"
            and event.get("after") == head
        ]
        return (
            len(matches) == 1
            and matches[0].get("activity_type") == "pr_merge"
            and matches[0].get("before") == parent
        )
    except (OSError, HTTPException, subprocess.SubprocessError, ValueError) as error:
        print(f"Cannot classify main merge, running normal CI: {error}", file=sys.stderr)
        return False


def _ready_e2e_platforms(paths: list[bytes]) -> set[str]:
    """Select additional L3 coverage without filtering any existing Ready jobs."""
    platforms: set[str] = set()
    for path in paths:
        if is_documentation(path) or path.startswith(b"vllm_gr/v1/worker/musa/"):
            continue
        # Match device-specific paths before their shared parent directories.
        if path.startswith(CUDA_PATHS) or path in {
            b"vllm_gr/v1/attention/backends/beam_attn_gpu.py",
            b"vllm_gr/v1/attention/backends/beam_prefix_calibrate.py",
            b"vllm_gr/v1/attention/backends/beam_prefix_kernels.py",
            b"vllm_gr/v1/attention/backends/beam_prefix_policy.py",
            b"vllm_gr/v1/attention/backends/beam_short_suffix.py",
            b"vllm_gr/v1/attention/backends/beam_short_suffix_fa2.py",
            b"vllm_gr/constraints/cuda_backend.py",
            b"vllm_gr/platforms/cuda_family.py",
        }:
            platforms.add("cuda")
        elif path.startswith(NPU_PATHS):
            platforms.add("npu")
        elif path.startswith(SHARED_PATHS) or path in {
            b"vllm_gr/entrypoints/llm.py",
            b"vllm_gr/patch.py",
            b"vllm_gr/plugin.py",
            b"vllm_gr/platforms/__init__.py",
            b"vllm_gr/platforms/compat.py",
            b"vllm_gr/platforms/interface.py",
            b"vllm_gr/sampling_params.py",
            b"vllm_gr/user_kv.py",
            b"vllm_gr/v1/forward_context.py",
        }:
            return set(READY_E2E)
    return platforms


# Keep this trial narrower than the L3 selector. In particular, a shared
# fixture, unknown path or the other side of a move must veto a proposal.
SHADOW_PATHS = {
    "cuda": {
        b"vllm_gr/ops/cuda/gr_prefill_inputs.py",
        b"tests/kernels/test_gr_prefill_inputs_gpu.py",
        b"tests/kernels/test_beam_radix_topk_gpu.py",
        b"tests/kernels/test_rec_constrained_topk_gpu.py",
    },
    "npu": {
        b"vllm_ascend_native/ops/xllm/xattention.py",
        b"tests/ascend/test_npu_xattention.py",
        b"tests/ascend/test_npu_attention.py",
        b"tests/ascend/test_qkv_fusion.py",
    },
}


def _ready_shadow_report(paths: list[bytes], extra: set[str]) -> str:
    heading = "### Ready coverage experiment (shadow only)\n\nAll scheduled jobs still run. "
    changed = set(paths)
    for platform, allowed in SHADOW_PATHS.items():
        if changed and changed <= allowed and extra <= {platform}:
            break
    else:
        return heading + "No proposed skips. The diff is unavailable or outside one allowlist."

    other = "npu" if platform == "cuda" else "cuda"
    source = CI_STEPS_PATH.with_name(f"test-{other}-ready.yml")
    jobs = yaml.safe_load(source.read_text(encoding="utf-8"))["steps"]
    # Propose only reviewed platform-specific jobs. Unknown jobs retain their image.
    reviewed = {
        "npu": {
            "npu-beam-search-performance",
            "l2-npu-decode-benchmark",
            "l2-npu-contract",
            "l2-npu-onerec-parity",
        },
        "cuda": {
            "beam-v1-performance",
            "l2-decode-benchmark",
            "l2-gpu-kernels",
            "l2-gpu-inproc",
            "l2-gpu-constraints",
            "l2-gpu-engine",
            "l2-gpu-ops",
            "l2-gpu-v1-attention",
            "l2-gpu-v1-beam",
            "l2-gpu-sidecar",
            "l2-gpu-system",
        },
    }
    skipped = [job["key"] for job in jobs if job.get("key") in reviewed[other]]
    if other == "npu" and jobs and len(skipped) == len(jobs):
        skipped.append("npu-image-build")
    reason = f"all changed paths are on the {platform.upper()} allowlist"
    lines = [heading + "Keep CPU L1, its CUDA image and all selected L3 jobs.", ""]
    lines.extend(f"- Would skip `{key}` because {reason}." for key in skipped)
    return "\n".join(lines)


def _annotate_ready_shadow(paths: list[bytes], extra: set[str]) -> None:
    env = os.environ
    if (
        env.get("VLLM_GR_READY_SHADOW") != "1"
        or env.get("BUILDKITE_STEP_KEY") != "select-ci-steps"
        or env.get("BUILDKITE_SOURCE") != "webhook"
        or env.get("BUILDKITE_PULL_REQUEST_DRAFT") == "true"
        or env.get("BUILDKITE_PULL_REQUEST_LABELS") != "ready"
        or env.get("BUILDKITE_REBUILT_FROM_BUILD_ID")
        or env.get("BUILDKITE_RETRY_COUNT", "") not in ("", "0")
        or env.get("NIGHTLY") == "1"
    ):
        return
    try:
        report = _ready_shadow_report(paths, extra)
        print(report, file=sys.stderr)
        subprocess.run(
            ["buildkite-agent", "annotate", report, "--style", "info", "--context", "ready-shadow"],
            check=True,
            timeout=10,
        )
    except (
        OSError,
        subprocess.SubprocessError,
        ValueError,
        KeyError,
        TypeError,
        AttributeError,
        yaml.YAMLError,
    ) as error:
        print(f"Ready shadow report unavailable: {error}", file=sys.stderr)


def select_ci_steps() -> set[str] | None:
    """Return extra Ready platforms, or None to skip a verified docs-only build."""
    pr = os.environ.get("BUILDKITE_PULL_REQUEST", "")
    if pr == "false":
        return None if _is_docs_only_main_merge() else set()
    if not pr.isdigit() or os.environ.get("BUILDKITE_PULL_REQUEST_BASE_BRANCH") != "main":
        return set()

    try:
        # Buildkite can check out GitHub's synthetic merge instead of the PR head.
        head = os.environ.get("BUILDKITE_PULL_REQUEST_HEAD_COMMIT") or "HEAD"
        if head != "HEAD" and (
            len(head) != 40 or any(c not in "0123456789abcdef" for c in head.lower())
        ):
            raise ValueError("invalid PR head SHA")
        if _git("rev-parse", "--is-shallow-repository").strip() != b"false":
            raise ValueError("shallow checkout")
        _git("fetch", "--no-tags", "origin", "refs/heads/main")
        bases = _git("merge-base", "--all", "FETCH_HEAD", head).split()
        if len(bases) != 1:
            raise ValueError("no unique PR merge base")
        paths = _changed_paths(bases[0].decode("ascii"), head)
        if _docs_only(paths):
            return None
        platforms = _ready_e2e_platforms(paths)
    except (OSError, subprocess.SubprocessError, ValueError) as error:
        print(f"Cannot classify PR diff, keeping both Ready E2E jobs: {error}", file=sys.stderr)
        paths, platforms = [], set(READY_E2E)
    _annotate_ready_shadow(paths, platforms)
    return platforms


def _changed_paths(base: str, head: str) -> list[bytes]:
    diff = _git(
        "diff", "--no-renames", "--ignore-submodules=none", "--name-status", "-z", base, head, "--"
    )
    # With rename detection disabled, a move must qualify at both paths.
    if not diff.endswith(b"\0"):
        raise ValueError("empty or incomplete diff")
    fields = diff[:-1].split(b"\0")
    if len(fields) % 2 or not all(fields) or any(s not in {b"A", b"D", b"M"} for s in fields[::2]):
        raise ValueError("unexpected diff record")
    return fields[1::2]


def _docs_only(paths: list[bytes]) -> bool:
    return bool(paths) and all(map(is_documentation, paths))


def ready_e2e_label(label: str) -> str:
    return f"Ready L3: {label}"


def add_ready_e2e(steps: list[dict[str, Any]], platforms: set[str]) -> None:
    """Reuse the Merge commands, hardware and artifacts ahead of the summary barrier."""
    uploads = {step["key"]: step for step in steps if "key" in step}
    barrier = next((i for i, step in enumerate(steps) if "wait" in step), None)
    if barrier is None:
        raise ValueError("missing wait before CI summary")
    extra = []
    for platform in sorted(platforms):
        prefix = "upload-npu-" if platform == "npu" else "upload-"
        ready = uploads[prefix + "ready-pipeline"]
        merge = uploads[prefix + "merge-pipeline"]
        key = READY_E2E[platform]
        source = CI_STEPS_PATH.with_name(f"test-{platform}-merge.yml")
        pipeline = yaml.safe_load(source.read_text(encoding="utf-8"))
        matches = [
            job
            for step in pipeline["steps"]
            for job in step.get("steps", [step])
            if job.get("key") == key
        ]
        if len(matches) != 1:
            raise ValueError(f"expected one {key} job in {source.name}")
        job = matches[0]
        # A skipped dependency is satisfied in Buildkite. Gate the job itself,
        # and avoid repeating it when Merge already runs in the same build.
        job["if"] = f"({ready['if']}) && !({merge['if']})"
        if platform == "npu":
            # Native NPU Nightly includes Merge coverage. CUDA Nightly omits the scheduler.
            nightly = uploads["upload-npu-nightly-pipeline"]
            job["if"] += f" && !({nightly['if']})"
        job["depends_on"] = ready["depends_on"]
        job["key"] = f"ready-{key}"
        job["label"] = ready_e2e_label(job["label"])
        extra.append(job)
    steps[barrier:barrier] = extra


def _preset_uses_scoped_hf_token(preset: dict[str, Any]) -> bool:
    plugins = preset.get("plugins")
    if not isinstance(plugins, list):
        return False
    for plugin in plugins:
        if not isinstance(plugin, dict):
            continue
        kubernetes = plugin.get("kubernetes")
        if not isinstance(kubernetes, dict):
            continue
        pod = kubernetes.get("podSpec")
        if not isinstance(pod, dict):
            continue
        containers = pod.get("containers")
        if not isinstance(containers, list):
            continue
        for container in containers:
            if not isinstance(container, dict):
                continue
            env = container.get("env")
            if not isinstance(env, list):
                continue
            for item in env:
                if not isinstance(item, dict) or item.get("name") != HF_TOKEN_ENV:
                    continue
                value_from = item.get("valueFrom")
                if not isinstance(value_from, dict):
                    continue
                secret = value_from.get("secretKeyRef")
                if (
                    isinstance(secret, dict)
                    and secret.get("name") == "hf-readonly-token"
                    and secret.get("key") == "token"
                ):
                    return True
    return False


def _prepend_hf_token_export(step: dict[str, Any]) -> None:
    """Restore HF_TOKEN from the scoped secret after Buildkite merges env."""
    export = HF_TOKEN_EXPORT

    def _join(command: str) -> str:
        if not command:
            return export
        if command.startswith(export):
            return command
        return f"{export}\n{command}"

    if "commands" in step:
        commands = step["commands"]
        if isinstance(commands, str):
            step["commands"] = _join(commands)
            return
        if isinstance(commands, list):
            if not commands or commands[0] != export:
                step["commands"] = [export, *commands]
            return
        raise ValueError("step commands must be a string or list when restoring HF_TOKEN")

    command = step.get("command")
    if command is None:
        return
    if isinstance(command, str):
        step["command"] = _join(command)
        return
    if isinstance(command, list):
        if not command or command[0] != export:
            step["command"] = [export, *command]
        return
    raise ValueError("step command must be a string or list when restoring HF_TOKEN")


def _monitor_cpu(step: dict[str, Any]) -> None:
    """Wrap command containers without replacing existing artifact patterns."""
    field = "commands" if "commands" in step else "command"
    command = step.get(field)
    if command is None:
        return
    if isinstance(command, list):
        command = "\n".join(command)
    if not isinstance(command, str):
        raise TypeError("CPU monitored commands must be strings or lists")
    step[field] = _monitor_cpu_command(command)
    paths = step.get("artifact_paths")
    if paths is None:
        paths = []
    if isinstance(paths, str):
        paths = [paths]
    if not isinstance(paths, list) or not all(isinstance(path, str) for path in paths):
        raise TypeError("artifact_paths must be a string, list of strings, or null")
    # The wrapper uploads exact invocation-scoped monitor results itself.
    # Wildcards here could select earlier attempts or unrelated files.
    step["artifact_paths"] = paths


MONITOR_PYTHON = "/opt/vllm-gr-cpu-monitor/bin/python"
MONITOR_SCRIPT = ".buildkite/common/scripts/monitor_cpu.py"
# Monitors containing this exact line upload their own invocation-scoped results.
MONITOR_SCOPED_UPLOAD_MARKER = "INVOCATION_SCOPED_UPLOADS = True"
# Shared budget for all legacy fixed-name uploads of one invocation.
LEGACY_UPLOAD_BUDGET_SECONDS = 30
_LEGACY_UPLOAD = """\
import os, subprocess, sys, time
job = os.environ.get("BUILDKITE_JOB_ID")
deadline = time.monotonic() + BUDGET
for name in ("cpu.csv", "cpu.png", "summary.json"):
    path = os.path.join("cpu-metrics", job or "", name)
    if not job or not os.path.isfile(path):
        continue
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        print("Resource monitoring: legacy upload budget exhausted", file=sys.stderr)
        break
    try:
        subprocess.run(
            ["buildkite-agent", "artifact", "upload", path], check=False, timeout=remaining
        )
    except (OSError, subprocess.TimeoutExpired) as error:
        print("Resource monitoring: " + str(error), file=sys.stderr)
"""


def _monitor_cpu_command(
    command: str, legacy_upload_budget: float = LEGACY_UPLOAD_BUDGET_SECONDS
) -> str:
    """Wrap a command and keep older monitors' fixed-name CPU artifacts uploadable.

    Comment builds load the selector from trusted ``main`` but run the monitor
    from the PR checkout.  A branch created before the per-invocation output
    directory still writes ``cpu.csv``, ``cpu.png`` and ``summary.json`` under
    ``cpu-metrics/<job>/`` without uploading them itself.  Only when the
    checkout's monitor lacks ``MONITOR_SCOPED_UPLOAD_MARKER``, the shell tail
    uploads those exact legacy files for this job, under one shared timeout so
    a stalled agent cannot hold the job open.  A current monitor uploads its
    own results, so stale fixed-name files from earlier runs are not selected.
    Buildkite interpolates pipeline values at upload time, so the ``$$``
    prefixes keep the references for the job shell to expand at runtime.
    """
    monitor = f"{MONITOR_PYTHON} -I {MONITOR_SCRIPT} --shell {shlex.quote(command)}"
    legacy_upload = _LEGACY_UPLOAD.replace("BUDGET", repr(float(legacy_upload_budget)))
    return (
        "status=0\n"
        "legacy_monitor=0\n"
        "cancelled=0\n"
        # Record TERM/INT received by this wrapper during the marker probe,
        # separate from the probe's own exit code.  Because the traps are
        # non-empty commands, grep inherits default signal dispositions.
        "trap 'cancelled=143' TERM\n"
        "trap 'cancelled=130' INT\n"
        + f"if [ -f {MONITOR_SCRIPT} ]; then\n"
        + "  grep_status=0\n"
        + f"  {{ grep -qxF {shlex.quote(MONITOR_SCOPED_UPLOAD_MARKER)} {MONITOR_SCRIPT}"
        + " || grep_status=$$?; } 2>/dev/null\n"
        + '  if [ "$$cancelled" != 0 ]; then\n'
        + '    exit "$$cancelled"\n'
        + "  fi\n"
        + '  if [ "$$grep_status" = 1 ]; then\n'
        + "    legacy_monitor=1\n"
        + '  elif [ "$$grep_status" != 0 ]; then\n'
        + "    ( trap '' PIPE; echo \"Resource monitoring: could not inspect "
        + MONITOR_SCRIPT
        + ' (grep exit $$grep_status); skipping legacy upload fallback" >&2 ) || true\n'
        + "  fi\n"
        + "fi\n"
        + 'if [ "$$cancelled" != 0 ]; then\n'
        + '  exit "$$cancelled"\n'
        + "fi\n"
        # Keep this shell alive while the monitor forwards a signal and waits
        # for its command.  A trap with a command, unlike an ignored signal, is
        # reset to the default action in the monitor, so cancellation before
        # the monitor installs its handlers still stops it before the command
        # starts.
        + "trap ':' TERM INT\n"
        + monitor
        + " || status=$$?\n"
        + 'if [ "$$legacy_monitor" = 1 ]; then\n'
        + f"  {MONITOR_PYTHON} -I -c {shlex.quote(legacy_upload)} || true\n"
        + "fi\n"
        + "exit $$status\n"
    )


def _diagnose_command(step: dict[str, Any]) -> None:
    field = "commands" if "commands" in step else "command"
    command = step.get(field)
    if command is None:
        return
    if isinstance(command, list):
        command = "\n".join(command)
    step[field] = "python3 tools/ci/job_diagnostics.py --shell " + shlex.quote(command)


def _select_cuda_image(step: dict[str, Any]) -> None:
    """Match the canary tag in build-ci-image.sh without changing the shared preset."""
    if os.environ.get("VLLM_GR_CUDA_CI_LAYERED") == "1":
        step["plugins"] = deepcopy(step["plugins"])
        container = step["plugins"][0]["kubernetes"]["podSpec"]["containers"][0]
        container["image"] += "-layered"


def _configure_kubernetes_job(step: dict[str, Any]) -> None:
    """Apply per-step overrides without changing the hardware preset."""
    step["plugins"] = deepcopy(step["plugins"])
    kubernetes = step["plugins"][0]["kubernetes"]
    if "kubernetes_startup_minutes" in step:
        # The Kubernetes Job clock starts before the Buildkite step timeout.
        startup = step.pop("kubernetes_startup_minutes")
        if type(startup) is not int or startup <= 0:
            raise ValueError("kubernetes_startup_minutes must be a positive integer")
        kubernetes["jobActiveDeadlineSeconds"] = (step["timeout_in_minutes"] + startup) * 60

    if step.pop("kubernetes_distinct_hosts", False):
        # Spread only the parallel jobs of this step within this build.
        labels = {
            "vllm.ai/parallel-build": "${BUILDKITE_BUILD_ID?}",
            "vllm.ai/parallel-step": step["key"],
        }
        kubernetes.setdefault("metadata", {}).setdefault("labels", {}).update(labels)
        affinity = kubernetes["podSpec"].setdefault("affinity", {})
        anti = affinity.setdefault("podAntiAffinity", {})
        anti.setdefault("requiredDuringSchedulingIgnoredDuringExecution", []).append(
            {"labelSelector": {"matchLabels": labels}, "topologyKey": "kubernetes.io/hostname"}
        )


def expand_steps(steps: list[Any], presets: dict[str, dict[str, Any]]) -> None:
    for step in steps:
        if not isinstance(step, dict):
            continue
        if "group" in step:
            expand_steps(step["steps"], presets)
        if "mirror_hardwares" not in step:
            # The CPU parity job uses the CUDA image directly without an L4 preset.
            if step.get("key") == "l1-parity-cpu":
                _select_cuda_image(step)
            continue
        name = step.pop("mirror_hardwares")
        if not isinstance(name, str) or name not in presets:
            raise ValueError(f"Unknown mirror_hardwares preset: {name!r}")
        preset = presets[name]
        conflicts = step.keys() & preset.keys()
        if conflicts:
            raise ValueError(f"Preset {name!r} conflicts with step fields: {sorted(conflicts)}")
        step.update(preset)
        if "kubernetes_startup_minutes" in step or "kubernetes_distinct_hosts" in step:
            _configure_kubernetes_job(step)
        if name in {"l4_1", "h100_1"}:
            _select_cuda_image(step)
        _monitor_cpu(step)
        _diagnose_command(step)
        if _preset_uses_scoped_hf_token(preset):
            _prepend_hf_token_export(step)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pipeline", type=Path)
    parser.add_argument("--upload", action="store_true", help="Upload instead of printing YAML")
    args = parser.parse_args()

    try:
        platforms: set[str] | None = set()
        if args.upload and args.pipeline.resolve() == CI_STEPS_PATH:
            platforms = select_ci_steps()
            if platforms is None:
                print(
                    "Skipping Buildkite CI steps for documentation-only changes.", file=sys.stderr
                )
                return 0
        presets = yaml.safe_load(HARDWARE_PATH.read_text(encoding="utf-8"))["mirror_hardwares"]
        pipeline = yaml.safe_load(args.pipeline.read_text(encoding="utf-8"))
        if platforms:
            add_ready_e2e(pipeline["steps"], platforms)
        if args.upload and args.pipeline.resolve() == CI_STEPS_PATH:
            cache = runpy.run_path(str(Path(__file__).with_name("cuda_cache.py")))
            cache["configure_publisher"](pipeline["steps"])
        expand_steps(pipeline["steps"], presets)
    except (OSError, KeyError, TypeError, ValueError, yaml.YAMLError) as error:
        parser.error(str(error))

    rendered = yaml.safe_dump(pipeline, sort_keys=False)
    if args.upload:
        return subprocess.run(
            ["buildkite-agent", "pipeline", "upload"],
            input=rendered,
            text=True,
            check=False,
        ).returncode
    sys.stdout.write(rendered)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
