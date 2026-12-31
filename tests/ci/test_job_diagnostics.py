# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Keep failures visible even when a later attempt passes."""

import json
import sys
from pathlib import Path
from typing import Any

import pytest
import yaml

from tests.helpers.paths import REPO_ROOT
from tools.ci.job_diagnostics import summarize

pytestmark = [pytest.mark.cpu_test, pytest.mark.l1]


def test_npu_retries_only_explicit_agent_failures() -> None:
    presets = yaml.safe_load((REPO_ROOT / ".buildkite/common/ci_mirror_hardwares.yml").read_text())[
        "mirror_hardwares"
    ]
    rules = presets["a2b3_npu_1"]["retry"]["automatic"]
    assert rules == [
        {"exit_status": -1, "signal_reason": "none", "limit": 1},
        {"signal_reason": "agent_stop", "limit": 1},
        {"signal_reason": "agent_refused", "limit": 1},
    ]


def test_summary_preserves_first_failure_and_retry_pass(tmp_path: Path) -> None:
    for retry, outcome in [(0, "assertion evidence"), (1, "passed")]:
        directory = tmp_path / str(retry)
        directory.mkdir()
        data = {
            "step": "npu-test",
            "retry": retry,
            "category": outcome,
            "url": "https://buildkite.com/job",
        }
        for name in ("finished",) if retry == 0 else ("started", "finished"):
            (directory / f"{name}.json").write_text(json.dumps(data))
    report = summarize(tmp_path)
    assert "first failure [assertion evidence]" in report
    assert "latest attempt 1: passed" in report


def test_parallel_jobs_keep_separate_retry_histories(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from unittest.mock import Mock

    from tools.ci import job_diagnostics

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("BUILDKITE_STEP_KEY", "full-recall")
    monkeypatch.setenv("BUILDKITE_BUILD_URL", "https://buildkite.com/build")
    monkeypatch.setattr(job_diagnostics, "agent", lambda *args: 0)
    launch = Mock()
    monkeypatch.setattr(job_diagnostics.subprocess, "Popen", launch)
    for shard, retry, status in [(0, 0, 1), (1, 0, 2), (2, 0, 0), (1, 1, 0)]:
        monkeypatch.setenv("BUILDKITE_JOB_ID", f"job-{shard}-{retry}")
        monkeypatch.setenv("BUILDKITE_PARALLEL_JOB", str(shard))
        monkeypatch.setenv("BUILDKITE_RETRY_COUNT", str(retry))
        launch.return_value.wait.return_value = status
        assert job_diagnostics.run_command("test command") == status

    report = summarize(tmp_path / "ci-diagnostics")
    failures = [line for line in report.splitlines() if "first failure" in line]
    assert len(failures) == 2
    assert "full-recall [shard 0]" in failures[0] and "#job-0-0)" in failures[0]
    assert "latest attempt 0: command failure" in failures[0]
    assert "full-recall [shard 1]" in failures[1] and "#job-1-0)" in failures[1]
    assert "latest attempt 1: passed" in failures[1]


def test_missing_finish_is_not_reported_as_success(tmp_path: Path) -> None:
    directory = tmp_path / "lost"
    directory.mkdir()
    (directory / "started.json").write_text(
        json.dumps({"step": "npu", "retry": 0, "url": "https://buildkite.com/job"})
    )
    assert "incomplete attempt" in summarize(tmp_path)


def test_wrapper_preserves_status_without_raw_artifacts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import subprocess

    from tools.ci import job_diagnostics

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("BUILDKITE_JOB_ID", "test-job")
    monkeypatch.setattr(job_diagnostics, "agent", lambda *args: 1)
    original = subprocess.Popen

    uploads: list[tuple[str, ...]] = []

    def upload(*args: str) -> int:
        uploads.append(args)
        return 1

    monkeypatch.setattr(job_diagnostics, "agent", upload)

    def launch(args: list[str], **kwargs: Any) -> subprocess.Popen[str]:
        assert args == ["bash", "-e", "-o", "pipefail", "-c", "test command"]
        return original(
            [sys.executable, "-c", "print('fake-hf-secret'); raise SystemExit(7)"], **kwargs
        )

    monkeypatch.setattr(job_diagnostics.subprocess, "Popen", launch)
    assert job_diagnostics.run_command("test command") == 7
    directory = tmp_path / "ci-diagnostics/test-job"
    finished = json.loads((directory / "finished.json").read_text())
    assert finished["exit_status"] == 7
    assert finished["category"] == "command failure; inspect Buildkite job log"
    assert {p.name for p in directory.iterdir()} == {"started.json", "finished.json"}
    assert all("fake-hf-secret" not in p.read_text() for p in directory.iterdir())
    assert len(uploads) == 2


@pytest.mark.parametrize("failure", ["mkdir", "started.json", "finished.json"])  # type: ignore[misc]
@pytest.mark.parametrize("status", [0, 7])  # type: ignore[misc]
def test_diagnostic_io_failure_preserves_execution(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failure: str, status: int
) -> None:
    import subprocess

    from tools.ci import job_diagnostics

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("BUILDKITE_JOB_ID", "test-job")
    monkeypatch.setattr(job_diagnostics, "agent", lambda *args: 1)
    original = subprocess.Popen
    launched = []

    def launch(args: list[str], **kwargs: Any) -> subprocess.Popen[str]:
        launched.append(args)
        return original([sys.executable, "-c", f"raise SystemExit({status})"], **kwargs)

    write = Path.write_text
    mkdir = Path.mkdir

    def write_text(path: Path, *args: Any, **kwargs: Any) -> int:
        if path.name == failure:
            raise OSError("disk full")
        return write(path, *args, **kwargs)

    def make_directory(path: Path, *args: Any, **kwargs: Any) -> None:
        if failure == "mkdir":
            raise OSError("disk full")
        mkdir(path, *args, **kwargs)

    monkeypatch.setattr(Path, "write_text", write_text)
    monkeypatch.setattr(Path, "mkdir", make_directory)
    monkeypatch.setattr(job_diagnostics.subprocess, "Popen", launch)
    assert job_diagnostics.run_command("test command") == status
    assert len(launched) == 1


@pytest.mark.parametrize("signum", [15, 2])  # type: ignore[misc]
def test_wrapper_forwards_signal_and_restores_handlers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, signum: int
) -> None:
    from tools.ci import job_diagnostics

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("BUILDKITE_JOB_ID", "signal-job")
    monkeypatch.setattr(job_diagnostics, "agent", lambda *args: 1)
    handlers = {}
    forwarded = []
    monkeypatch.setattr(job_diagnostics.signal, "getsignal", lambda sig: f"original-{sig}")
    monkeypatch.setattr(
        job_diagnostics.signal, "signal", lambda sig, handler: handlers.update({sig: handler})
    )
    monkeypatch.setattr(
        job_diagnostics.os, "killpg", lambda pid, sig: forwarded.append((pid, sig)), raising=False
    )

    class Child:
        pid = 123

        def wait(self) -> int:
            handlers[signum](signum, None)
            return -signum

    def launch(*args: Any, **kwargs: Any) -> Child:
        assert kwargs["start_new_session"]
        return Child()

    monkeypatch.setattr(job_diagnostics.subprocess, "Popen", launch)
    assert job_diagnostics.run_command("command") == 128 + signum
    assert forwarded == [(123, signum)]
    assert all(handler == f"original-{sig}" for sig, handler in handlers.items())


@pytest.mark.parametrize("stage", ["started.json", "finished.json"])  # type: ignore[misc]
@pytest.mark.parametrize("status", [0, 7])  # type: ignore[misc]
def test_upload_timeout_preserves_command(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, stage: str, status: int
) -> None:
    import subprocess

    from tools.ci import job_diagnostics

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("BUILDKITE_JOB_ID", "timeout-job")
    calls: list[list[str]] = []

    def run(args: list[str], **kwargs: Any) -> Any:
        assert kwargs["timeout"] == 20
        if args[-1].endswith(stage):
            raise subprocess.TimeoutExpired(args, 20)
        return subprocess.CompletedProcess(args, 0)

    class Child:
        def wait(self) -> int:
            return status

    def launch(args: list[str], **kwargs: Any) -> Child:
        calls.append(args)
        return Child()

    monkeypatch.setattr(job_diagnostics.subprocess, "run", run)
    monkeypatch.setattr(job_diagnostics.subprocess, "Popen", launch)
    assert job_diagnostics.run_command("true") == status
    assert len(calls) == 1


def test_retry_without_first_record(tmp_path: Path) -> None:
    directory = tmp_path / "retry"
    directory.mkdir()
    (directory / "finished.json").write_text(
        json.dumps(
            {"step": "npu", "retry": 1, "category": "passed", "url": "https://buildkite.com/job"}
        )
    )
    report = summarize(tmp_path)
    assert "attempts 0 unavailable" in report and "latest attempt 1: passed" in report
    assert "All recorded command attempts passed" not in report


@pytest.mark.parametrize("bad", ["{", '{"step": 1}'])  # type: ignore[misc]
def test_corrupt_record_falls_back_and_preserves_other_steps(tmp_path: Path, bad: str) -> None:
    for step in ("bad", "good"):
        directory = tmp_path / step
        directory.mkdir()
        record = {
            "step": step,
            "retry": 0,
            "url": "https://buildkite.com/job",
            "category": "command failure",
        }
        (directory / "started.json").write_text(json.dumps(record))
        (directory / "finished.json").write_text(bad if step == "bad" else json.dumps(record))
    report = summarize(tmp_path)
    assert "Incomplete evidence" in report and "`good`" in report and "`bad`" in report


def test_report_write_failure_still_annotates(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from tools.ci import job_diagnostics

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["diagnostics", "--summary"])
    calls: list[tuple[str, ...]] = []

    def agent(*args: str) -> int:
        calls.append(args)
        return 0

    def fail(*args: Any, **kwargs: Any) -> int:
        raise OSError("disk full")

    monkeypatch.setattr(job_diagnostics, "agent", agent)
    monkeypatch.setattr(Path, "write_text", fail)
    assert job_diagnostics.main() == 0
    assert "No diagnostic artifacts" in capsys.readouterr().out
    assert any(args[0] == "annotate" for args in calls)


def test_cuda_retry_policy_is_explicit() -> None:
    presets = yaml.safe_load((REPO_ROOT / ".buildkite/common/ci_mirror_hardwares.yml").read_text())[
        "mirror_hardwares"
    ]
    rules = presets["l4_1"]["retry"]["automatic"]
    assert {"exit_status": -1, "signal_reason": "none", "limit": 1} in rules
    assert {"exit_status": 128, "limit": 1} in rules
    assert not any(
        rule.get("exit_status") == -1 and rule.get("signal_reason") != "none" for rule in rules
    )


def test_summary_upload_best_effort(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import subprocess

    from tools.ci import job_diagnostics

    rendered = subprocess.check_output(
        [sys.executable, ".buildkite/common/scripts/upload_pipeline.py", ".buildkite/ci-steps.yml"],
        cwd=REPO_ROOT,
        text=True,
    )
    step = next(
        s for s in yaml.safe_load(rendered)["steps"] if s.get("key") == "summarize-ci-attempts"
    )
    assert "artifact_paths" not in step
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["diagnostics", "--summary"])
    calls: list[tuple[str, ...]] = []

    def agent(*args: str) -> int:
        calls.append(args)
        return int(args[:2] == ("artifact", "upload"))

    monkeypatch.setattr(job_diagnostics, "agent", agent)
    assert job_diagnostics.main() == 0
    assert calls.count(("artifact", "upload", "ci-attempts.md")) == 1
    assert calls[-1][0] == "annotate"


def test_incomplete_then_failed_then_passed(tmp_path: Path) -> None:
    for retry, status in enumerate((None, 7, 0)):
        directory = tmp_path / str(retry)
        directory.mkdir()
        record = {
            "step": "npu",
            "retry": retry,
            "url": f"https://buildkite.com/job/{retry}",
            "exit_status": status,
            "category": "failed" if status else "passed",
        }
        name = "started.json" if status is None else "finished.json"
        (directory / name).write_text(json.dumps(record))
    report = summarize(tmp_path)
    assert "incomplete attempt 0" in report
    assert "first failure [failed](https://buildkite.com/job/1)" in report
    assert "latest attempt 2: passed" in report


def test_two_passing_attempts_show_retry(tmp_path: Path) -> None:
    for retry in (0, 1):
        directory = tmp_path / str(retry)
        directory.mkdir()
        (directory / "finished.json").write_text(
            json.dumps(
                {
                    "step": "npu",
                    "retry": retry,
                    "url": "https://buildkite.com/job",
                    "category": "passed",
                }
            )
        )
    report = summarize(tmp_path)
    assert "npu" in report and "latest attempt 1: passed" in report
    assert "first failure" not in report
