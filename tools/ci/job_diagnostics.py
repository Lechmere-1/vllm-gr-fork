# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Preserve per-attempt diagnostics and summarize retries without changing gates."""

import argparse
import json
import os
import signal
import subprocess
import sys
from collections import defaultdict
from pathlib import Path


def agent(*args):
    try:
        return subprocess.run(["buildkite-agent", *args], check=False, timeout=20).returncode
    except (OSError, subprocess.TimeoutExpired) as error:
        print(f"Diagnostic operation unavailable: {error}", file=sys.stderr)
        return 1


def write_record(path, metadata):
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(metadata), encoding="utf-8")
    except OSError as error:
        print(f"Diagnostic record unavailable: {error}", file=sys.stderr)
        return
    agent("artifact", "upload", str(path))


def run_command(command):
    job = os.environ["BUILDKITE_JOB_ID"]
    directory = Path("ci-diagnostics") / job
    metadata = {
        "job": job,
        "step": os.environ.get("BUILDKITE_STEP_KEY", job),
        "retry": int(os.environ.get("BUILDKITE_RETRY_COUNT", "0")),
        "commit": os.environ.get("BUILDKITE_COMMIT"),
        "url": os.environ.get("BUILDKITE_BUILD_URL", "") + "#" + job,
    }
    if shard := os.environ.get("BUILDKITE_PARALLEL_JOB"):
        metadata["parallel_job"] = shard
    # Never persist command output: Buildkite redacts its job log, not artifacts.
    write_record(directory / "started.json", metadata)
    child = None
    pending = []

    def forward(signum, _frame):
        if child is None:
            pending.append(signum)
            return
        try:
            os.killpg(child.pid, signum)
        except ProcessLookupError:
            pass

    handlers = {sig: signal.getsignal(sig) for sig in (signal.SIGTERM, signal.SIGINT)}
    for sig in handlers:
        signal.signal(sig, forward)
    try:
        child = subprocess.Popen(
            ["bash", "-e", "-o", "pipefail", "-c", command],
            start_new_session=True,
        )
        for sig in pending:
            forward(sig, None)
        status = child.wait()
    finally:
        for sig, handler in handlers.items():
            signal.signal(sig, handler)
    status = status if status >= 0 else 128 - status
    metadata.update(
        exit_status=status,
        category="passed" if status == 0 else "command failure; inspect Buildkite job log",
    )
    write_record(directory / "finished.json", metadata)
    return status


def summarize(directory):
    groups = defaultdict(list)
    attempts = {
        p.parent for name in ("started.json", "finished.json") for p in directory.glob(f"*/{name}")
    }
    warnings = []
    for attempt in sorted(attempts):
        data = None
        for name in ("finished.json", "started.json"):
            path = attempt / name
            if not path.exists():
                continue
            try:
                candidate = json.loads(path.read_text(encoding="utf-8"))
                if not isinstance(candidate, dict) or not all(
                    isinstance(candidate.get(k), str) for k in ("step", "url")
                ):
                    raise ValueError("invalid step/url fields")
                if type(candidate.get("retry")) is not int or candidate["retry"] < 0:
                    raise ValueError("invalid retry count")
                if name == "finished.json" and not isinstance(candidate.get("category"), str):
                    raise ValueError("invalid category")
                data = candidate
                data["complete"] = name == "finished.json"
                if name == "started.json":
                    data["category"] = (
                        "incomplete attempt; inspect Buildkite agent/timeout/cancellation reason"
                    )
                break
            except (OSError, ValueError, UnicodeError) as error:
                warnings.append(
                    f"Incomplete evidence: unreadable {path.name} for attempt {attempt.name} ({type(error).__name__})."
                )
        if data is not None:
            # Sibling jobs share a step key, but each has its own retry counter.
            step = data["step"]
            if shard := data.get("parallel_job"):
                step = f"{step} [shard {shard}]"
            groups[step].append(data)
    lines = [
        "### CI attempts and retry outcomes",
        "",
        "Use the redacted Buildkite job log to investigate command failures.",
        "",
    ]
    lines.extend(warnings)
    gaps_found = False
    for step, attempts in sorted(groups.items()):
        attempts.sort(key=lambda item: item["retry"])
        first = next((a for a in attempts if a["complete"] and a["category"] != "passed"), None)
        latest = attempts[-1]
        details = []
        previous = -1
        for attempt in attempts:
            retry = attempt["retry"]
            if retry > previous + 1:
                gaps_found = True
                gap = str(previous + 1) if retry == previous + 2 else f"{previous + 1}-{retry - 1}"
                details.append(f"attempts {gap} unavailable")
            previous = retry
            if not attempt["complete"]:
                details.append(f"[incomplete attempt {retry}]({attempt['url']})")
        if first:
            details.append(f"first failure [{first['category']}]({first['url']})")
        if details or latest["retry"]:
            details.append(f"latest attempt {latest['retry']}: {latest['category']}")
            lines.append(f"- `{step}`: " + "; ".join(details) + ".")
    if not groups:
        lines.append(
            "No diagnostic artifacts were collected. Check image/agent setup and artifact download logs; this is not a passing test result."
        )
    elif (
        not warnings
        and not gaps_found
        and not any(a["category"] != "passed" for attempts in groups.values() for a in attempts)
    ):
        lines.append("All recorded command attempts passed.")
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shell")
    parser.add_argument("--summary", action="store_true")
    args = parser.parse_args()
    if args.summary:
        download = agent("artifact", "download", "ci-diagnostics/*", ".", "--include-retried-jobs")
        report = summarize(Path("ci-diagnostics"))
        if download:
            report += "\nArtifact download failed or was incomplete; inspect the summary job log.\n"
        print(report)
        try:
            Path("ci-attempts.md").write_text(report, encoding="utf-8")
        except OSError as error:
            print(f"Diagnostic report file unavailable: {error}", file=sys.stderr)
        else:
            agent("artifact", "upload", "ci-attempts.md")
        agent("annotate", report, "--style", "info", "--context", "ci-attempts")
        return 0
    if args.shell is None:
        parser.error("provide --shell or --summary")
    return run_command(args.shell)


if __name__ == "__main__":
    sys.exit(main())
