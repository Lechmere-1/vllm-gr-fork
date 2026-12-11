# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
# mypy: disable-error-code="misc"
"""CPU contracts for GPU nightly workload and artifact orchestration."""

import json
import os
import subprocess
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import pytest

from tests.e2e import test_offline_benchmark_gpu as matrix
from tests.e2e.gpu_offline_scenarios import parse_scenario_spec

pytestmark = [pytest.mark.l1, pytest.mark.cpu_test]


def test_dashboard_workloads_and_customer_schedule(monkeypatch: Any) -> None:
    monkeypatch.delenv("GPU_BENCHMARK_SPECS", raising=False)
    monkeypatch.delenv("GPU_BENCHMARK_BATCH_SIZE", raising=False)
    specs = matrix._selected_specs()
    expected = {
        f"{beam}:{length}:{batch}"
        for batch in (1, 2, 4)
        for beam in (128, 256)
        for length in (128, 512, 1024, 5120, 10240)
    } | {"64:1024:1", "128:2048:1", "128:4096:1", "1024:4096:4:customer"}
    assert len(specs) == len(set(specs)) == 34
    assert set(specs) == expected
    for batch, count in ((1, 13), (2, 10), (4, 11)):
        monkeypatch.setenv("GPU_BENCHMARK_BATCH_SIZE", str(batch))
        selected = matrix._selected_specs()
        assert len(selected) == count
        assert all(parse_scenario_spec(spec)["batch"] == batch for spec in selected)
    for spec in specs:
        argv = matrix._scenario_argv(
            output=Path("out"),
            model="model",
            triples=Path("triples"),
            data_dir=Path("data"),
            spec=spec,
        )
        assert argv[argv.index("--gpu-memory-utilization") + 1] == "0.9"
        assert argv[argv.index("--num-prompts") + 1] == "100"
        assert argv[argv.index("--warmup-requests") + 1] == "4"
        assert argv[argv.index("--diagnostic-batches") + 1] == "20"
        assert "--input-length" in argv
        assert "--synthetic-prompts" not in argv
        if parse_scenario_spec(spec)["customer"]:
            assert argv[argv.index("--dynamic-beam-widths") + 1] == "256,512,1024"
            assert argv[argv.index("--per-parent-beam-widths") + 1] == "256,128,64"
            assert argv[argv.index("--result-width") + 1] == "1000"
            assert argv[argv.index("--max-tokens") + 1] == "3"
        else:
            for flag in (
                "--dynamic-beam-widths",
                "--per-parent-beam-widths",
                "--result-width",
                "--max-tokens",
            ):
                assert flag not in argv
        env = matrix._scenario_env(spec)
        assert env["VLLM_USE_V2_MODEL_RUNNER"] == "1"
        assert env["VLLM_GR_PREFILL_GRAPH_KV_BOUND"] == "4096"
        assert env["VLLM_GR_PREFILL_GRAPH_CAPTURE_NUM_REQS"] == str(
            parse_scenario_spec(spec)["batch"]
        )


@pytest.mark.parametrize("exitcode", [0, 1])
def test_only_successful_driver_artifacts_are_published(
    tmp_path: Any, monkeypatch: Any, exitcode: Any
) -> None:
    monkeypatch.setattr(os, "killpg", lambda *args: None, raising=False)
    output = tmp_path / "published.json"
    output.write_text("stale")

    class Driver:
        pid = 1234

        def __init__(self, argv: Any, **kwargs: Any) -> None:
            staged = Path(argv[argv.index("--output") + 1])
            staged.write_text(json.dumps({"schema_version": "vllm-gr.offline.raw.v2"}))

        def __enter__(self) -> Any:
            return self

        def __exit__(self, *args: object) -> Any:
            pass

        def wait(self, **kwargs: Any) -> Any:
            return exitcode

        def poll(self) -> Any:
            return exitcode

    with patch.object(subprocess, "Popen", Driver):
        kwargs = {
            "output": output,
            "model": "model",
            "triples": tmp_path / "triples",
            "data_dir": tmp_path,
            "spec": "128:1024:1",
        }
        if exitcode:
            with pytest.raises(RuntimeError, match="exited"):
                matrix._run_scenario(**kwargs)
            assert not output.exists()
        else:
            matrix._run_scenario(**kwargs)
            assert "source" in json.loads(output.read_text())


@pytest.mark.parametrize("raw", ["bad", "128:128:8", "128:128:1 bad"])
def test_invalid_subset_is_rejected(monkeypatch: Any, raw: str) -> None:
    monkeypatch.setenv("GPU_BENCHMARK_SPECS", raw)
    with pytest.raises(ValueError, match="unsupported"):
        matrix._selected_specs()


def test_subset_deduplication_and_source(monkeypatch: Any) -> None:
    monkeypatch.setenv("GPU_BENCHMARK_SPECS", "128:128:1 128:128:1 256:512:2")
    assert matrix._selected_specs() == ["128:128:1", "256:512:2"]
    for key, value in {
        "BRANCH": "branch",
        "COMMIT": "sha",
        "MESSAGE": "subject\nbody",
        "BUILD_URL": "url",
    }.items():
        monkeypatch.setenv("BUILDKITE_" + key, value)
    assert matrix._source() == {
        "repository": "vllm-gr",
        "branch": "branch",
        "git_sha": "sha",
        "git_subject": "subject",
        "build_url": "url",
    }


def test_subset_matrix_cleans_stale_files_and_aggregates_failures(
    tmp_path: Any, monkeypatch: Any
) -> None:
    monkeypatch.setattr(matrix, "ARTIFACT_ROOT", tmp_path)
    monkeypatch.setenv("GPU_BENCHMARK_SPECS", "128:128:1 256:512:2")
    stale = tmp_path / "omitted" / "vllm-gr-gpu-e2e.json"
    stale.parent.mkdir()
    stale.write_text("stale")
    seen: list[str] = []

    def run(**kwargs: Any) -> dict[str, Any]:
        assert not stale.exists()
        seen.append(kwargs["spec"])
        if len(seen) == 1:
            raise RuntimeError("first scenario fails")
        return {"distributions": {"e2e_ms_miss": {"p50": 1}, "e2e_ms_hit": {"p50": 1}}}

    monkeypatch.setattr(
        matrix,
        "_provision_catalog_triples",
        lambda work: (work / "catalog", work / "triples", work),
    )
    monkeypatch.setattr(matrix, "_run_scenario", run)
    with pytest.raises(AssertionError, match="1 failed scenario"):
        matrix._run_matrix("model", tmp_path)
    assert seen == ["128:128:1", "256:512:2"]


def test_timeout_kills_process_group_and_discards_partial_json(tmp_path: Any) -> None:
    killed: list[tuple[int, int]] = []

    class Driver:
        pid = 1234

        def __init__(self, argv: Any, **kwargs: Any) -> None:
            Path(argv[argv.index("--output") + 1]).write_text("partial")

        def __enter__(self) -> Any:
            return self

        def __exit__(self, *args: object) -> None:
            pass

        def wait(self, **kwargs: Any) -> int:
            if "timeout" in kwargs:
                raise subprocess.TimeoutExpired("driver", kwargs["timeout"])
            return -9

    output = tmp_path / "result.json"
    with (
        patch.object(subprocess, "Popen", Driver),
        patch.object(
            matrix,
            "os",
            SimpleNamespace(
                name="posix", environ=os.environ, killpg=lambda pid, sig: killed.append((pid, sig))
            ),
        ),
        patch.object(matrix, "signal", SimpleNamespace(SIGKILL=9)),
        pytest.raises(subprocess.TimeoutExpired),
    ):
        matrix._run_scenario(
            output=output,
            model="model",
            triples=tmp_path / "triples",
            data_dir=tmp_path,
            spec="128:128:1",
        )
    assert killed == [(1234, 9)]
    assert not output.exists()
    assert not list(tmp_path.rglob("raw.json"))


def test_atomic_publication_preserves_unicode_and_prior_file_on_failure(tmp_path: Any) -> None:
    from tests.e2e.gpu_offline_artifacts import write_raw

    output = tmp_path / "result.json"
    write_raw(output, {"subject": "\u4e2d\u6587"})
    original = output.read_text(encoding="utf-8")
    assert "\u4e2d\u6587" in original
    with (
        patch("tests.e2e.gpu_offline_artifacts.os.replace", side_effect=OSError("replace fails")),
        pytest.raises(OSError, match="replace fails"),
    ):
        write_raw(output, {"partial": True})
    assert output.read_text(encoding="utf-8") == original
    assert not list(tmp_path.glob("*.tmp"))
