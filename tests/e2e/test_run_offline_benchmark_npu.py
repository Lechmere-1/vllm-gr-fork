# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
# mypy: disable-error-code="misc"
"""Host regressions for nightly selection, measurement and process failures."""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import Mock

import pytest

from tests.e2e import run_offline_benchmark_npu as driver
from tests.e2e import test_npu_offline_benchmark as benchmark
from tests.e2e.npu_offline_scenarios import (
    DEFAULT_SCENARIO_SPECS,
    parse_scenario_spec,
    scenario_slug,
)

pytestmark = [pytest.mark.l1, pytest.mark.cpu_test]


@pytest.mark.parametrize(
    "spec",
    ["1:128", "3:128:128", "1:0:128", "1:128:1", "\uff11:128:128", "1:+2:128", "1:128:128:4"],
)
def test_invalid_specs(spec: str) -> None:
    with pytest.raises(ValueError):
        parse_scenario_spec(spec)


def test_matrix_shards_and_explicit_override(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("NPU_BENCHMARK_SPECS", raising=False)
    monkeypatch.delenv("NPU_BENCHMARK_BATCH_SIZE", raising=False)
    assert len(set(benchmark._selected_specs())) == 30
    combined: list[str] = []
    for batch in (1, 2, 4):
        monkeypatch.setenv("NPU_BENCHMARK_BATCH_SIZE", str(batch))
        shard = benchmark._selected_specs()
        assert len(shard) == 10
        assert all(parse_scenario_spec(spec)["batch"] == batch for spec in shard)
        combined.extend(shard)
    assert combined == list(DEFAULT_SCENARIO_SPECS)
    monkeypatch.setenv("NPU_BENCHMARK_SPECS", " 1:128:128 1:128:128 ")
    assert benchmark._selected_specs() == ["1:128:128"]
    assert scenario_slug(" 1:128:128 ") == "b1-bw128-in128"
    monkeypatch.delenv("NPU_BENCHMARK_SPECS")
    monkeypatch.setenv("NPU_BENCHMARK_BATCH_SIZE", "3")
    with pytest.raises(ValueError):
        benchmark._selected_specs()


@pytest.mark.parametrize("spec", DEFAULT_SCENARIO_SPECS)
def test_cli_matches_benchmark(spec: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("NPU_BENCHMARK_DIAGNOSTIC_BATCHES", raising=False)
    output, triples = tmp_path / "result.json", tmp_path / "triples.json"
    argv = benchmark._scenario_argv(output=output, model="model", triples=triples, spec=spec)
    run = Mock(
        return_value={"distributions": {"e2e_ms_miss": {"p50": 1}, "e2e_ms_hit": {"p50": 2}}}
    )
    monkeypatch.setattr(driver, "run_scenario", run)
    monkeypatch.setattr(sys, "argv", argv[2:])
    assert driver.main() == 0
    args = run.call_args.args[0]
    parsed = parse_scenario_spec(spec)
    assert (args.batch_size, args.beam_width, args.input_length) == (
        parsed["batch"],
        parsed["beam"],
        parsed["input"],
    )
    assert args.catalog == triples
    assert args.diagnostic_prompts == 10
    assert args.constraint_artifact == triples.parent / "constraint-table-v1.safetensors"


@pytest.mark.parametrize(
    "extra",
    [
        ["--generated-steps", "1"],
        ["--generated-steps", "2"],
        ["--beam-width", "0"],
        ["--max-model-len", "128"],
        ["--num-prompts", "3", "--batch-size", "2"],
    ],
)
def test_cli_rejects_before_engine(
    extra: list[str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    argv = benchmark._scenario_argv(
        output=tmp_path / "out", model="model", triples=tmp_path / "triples", spec="1:128:128"
    )
    run = Mock()
    monkeypatch.setattr(driver, "run_scenario", run)
    monkeypatch.setattr(sys, "argv", argv[2:] + extra)
    with pytest.raises(SystemExit) as error:
        driver.main()
    assert error.value.code == 2
    run.assert_not_called()


@pytest.mark.parametrize("failure", ["exit", "timeout", "invalid-json"])
def test_failed_child_removes_artifact(
    failure: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    output = tmp_path / "out.json"
    output.write_text('{"stale": true}')
    process = Mock(pid=1234)
    process.__enter__ = Mock(return_value=process)
    process.__exit__ = Mock(return_value=False)

    def wait(**kwargs: Any) -> int:
        if not kwargs:
            return 0
        assert not output.exists()
        argv = cast(Any, subprocess.Popen).call_args.args[0]
        Path(argv[argv.index("--output") + 1]).write_text("[]")
        if failure == "timeout":
            raise subprocess.TimeoutExpired("driver", 1)
        return 1 if failure == "exit" else 0

    process.wait.side_effect = wait
    monkeypatch.setattr(subprocess, "Popen", Mock(return_value=process))
    kill = Mock()
    monkeypatch.setattr(os, "killpg", kill, raising=False)
    monkeypatch.setattr(signal, "SIGKILL", 9, raising=False)
    monkeypatch.setattr(os, "name", "posix")
    with pytest.raises((RuntimeError, subprocess.TimeoutExpired, ValueError)):
        benchmark._run_scenario(
            output=output, model="model", triples=tmp_path / "triples", spec="1:128:128"
        )
    assert not output.exists()
    kill.assert_called_once_with(1234, 9)


def test_source_subject(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("BUILDKITE_MESSAGE", "subject\n\nbody")
    assert benchmark._source()["git_subject"] == "subject"
    monkeypatch.setenv("BUILDKITE_MESSAGE", "")
    assert benchmark._source()["git_subject"] == ""


def test_preparation_failure_clears_old_results(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(benchmark, "ARTIFACT_ROOT", tmp_path)
    monkeypatch.setenv("NPU_BENCHMARK_SPECS", "1:128:128")
    output = tmp_path / "b1-bw128-in128" / "vllm-gr-npu-e2e.json"
    output.parent.mkdir()
    output.write_text('{"old": true}')
    unselected = tmp_path / "b4-bw128-in512" / output.name
    unselected.parent.mkdir()
    unselected.write_text('{"stale": true}')
    unrelated = tmp_path / "constraint-table-v1.safetensors"
    unrelated.write_bytes(b"keep")
    monkeypatch.setattr(
        benchmark, "_provision_catalog_triples", Mock(side_effect=RuntimeError("download failed"))
    )
    with pytest.raises(RuntimeError, match="download failed"):
        benchmark._run_matrix("model", tmp_path)
    assert not output.exists()
    assert not unselected.exists()
    assert unrelated.read_bytes() == b"keep"


def test_distribution_mean() -> None:
    assert driver.distribution_ms([1.0, 3.0])["mean"] == 2.0


@pytest.mark.parametrize("dynamic", [False, True])
def test_constraint_artifact_reuse_and_identity(
    dynamic: bool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    compiler = Mock()
    save = Mock(return_value="sha256:artifact")
    load = Mock()
    modules: dict[str, dict[str, Any]] = {
        "vllm_gr.constraints.artifact": {
            "save_constraint_table_artifact": save,
            "load_constraint_table_artifact": load,
        },
        "vllm_gr.constraints.artifact_compiler": {"ConstraintTableArtifactCompiler": compiler},
        "vllm_gr.constraints.json_compiler": {"compile_relations_json": lambda rows: rows},
        "vllm_gr.constraints.tokenizer_digest": {
            "compute_tokenizer_digest": lambda tokenizer: "sha256:tokenizer"
        },
    }
    for name, members in modules.items():
        monkeypatch.setitem(sys.modules, name, SimpleNamespace(**members))
    catalog, artifact = tmp_path / "triples.json", tmp_path / "table.safetensors"
    catalog.write_text('{"triples": [{"a": "a", "b": "b", "c": "c"}]}')

    def build() -> tuple[dict[str, Any], dict[str, str]]:
        return driver.build_v1_constraint_config(
            catalog=catalog,
            tokenizer=None,
            model_config=SimpleNamespace(vocab_size=100),
            artifact=artifact,
            beam_width=512 if dynamic else 128,
            candidate_width=256 if dynamic else 128,
            schedule=(
                driver.build_beam_schedule(
                    beam_width=512,
                    generated_steps=3,
                    dynamic_beam_widths=[256, 512, 512],
                    per_parent_beam_widths=[256, 64, 64],
                )
                if dynamic
                else None
            ),
            max_decode_steps=3,
            batch_size=1,
            execution="graph",
            reuse_artifact=True,
        )

    first = build()
    config = first[0]
    assert config["beam_width"] == ([256, 512, 512] if dynamic else [128] * 3)
    assert config["candidate_width"] == ([256, 64, 64] if dynamic else [128] * 3)
    assert config["constraint_table"]["max_top_k"] == (256 if dynamic else 128)
    assert config["decode_graph_widths"] == ([256, 512] if dynamic else [128])
    artifact.touch()  # Mocked saver; the second call must load the existing artifact.
    assert build() == first
    assert compiler.call_count == save.call_count == load.call_count == 1
    assert load.call_args.kwargs["expected_tokenizer_digest"] == "sha256:tokenizer"
    catalog.write_text('{"triples": []}')
    with pytest.raises(ValueError, match="catalog digest mismatch"):
        build()


def test_successful_child_provenance(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    output = tmp_path / "out.json"
    process = Mock(pid=1234)
    process.__enter__ = Mock(return_value=process)
    process.__exit__ = Mock(return_value=False)

    def wait(**kwargs: Any) -> int:
        if kwargs:
            argv = cast(Any, subprocess.Popen).call_args.args[0]
            Path(argv[argv.index("--output") + 1]).write_text(
                '{"schema_version": "vllm-gr.offline.raw.v2"}'
            )
        return 0

    process.wait.side_effect = wait
    monkeypatch.setattr(subprocess, "Popen", Mock(return_value=process))
    monkeypatch.setattr(os, "killpg", Mock(), raising=False)
    monkeypatch.setattr(signal, "SIGKILL", 9, raising=False)
    monkeypatch.setenv("BUILDKITE_COMMIT", "tested-sha")
    monkeypatch.setenv("VLLM_ENABLE_V1_MULTIPROCESSING", "1")
    raw = benchmark._run_scenario(
        output=output, model="model", triples=tmp_path / "triples", spec="1:128:128"
    )
    assert raw["source"]["git_sha"] == "tested-sha"
    child_env = cast(Any, subprocess.Popen).call_args.kwargs["env"]
    assert child_env["VLLM_ENABLE_V1_MULTIPROCESSING"] == "0"
    assert os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] == "1"
    assert json.loads(output.read_text()) == raw


@pytest.mark.parametrize("generated_steps", [1, 3])
def test_v2_diagnostic_and_drain(generated_steps: int, monkeypatch: pytest.MonkeyPatch) -> None:
    class Client:
        def submit_once(self) -> None:
            pass

        def wait_final(self) -> None:
            pass

    class Runner:
        runner = SimpleNamespace(device="npu:0")
        pending: Any = None

        def execute(self, frame: Any) -> None:
            self.pending = (frame.gr_stage_metadata["request"], None, None)

        def sample(self) -> None:
            assert self.pending is not None
            self.pending = None

    events: list[Any] = []

    class Event:
        def __init__(self, **kwargs: Any) -> None:
            events.append(self)

        def record(self, stream: Any) -> None:
            pass

        def synchronize(self) -> None:
            pass

        def elapsed_time(self, other: Any) -> float:
            return 0.0

    for module, member, value in [
        ("vllm_gr.entrypoints.beam_search.client", "BeamSearchClient", Client),
        ("vllm_gr.v1.worker.npu.v2.beam_runner", "AscendBeamExecution", Runner),
    ]:
        monkeypatch.setitem(sys.modules, module, SimpleNamespace(**{member: value}))
    state: list[str] = []
    npu = SimpleNamespace(
        synchronize=lambda: state.append("drain"), current_stream=lambda device=None: 0, Event=Event
    )
    monkeypatch.setattr(driver, "_get_npu", lambda: npu)

    def clock() -> int:
        state.append("clock")
        return len(state) * 1000

    monkeypatch.setattr(time, "perf_counter_ns", clock)

    manager = SimpleNamespace(get_computed_blocks=lambda request, bound: ([], 384, 0))
    llm = SimpleNamespace(
        llm_engine=SimpleNamespace(
            engine_core=SimpleNamespace(
                engine_core=SimpleNamespace(scheduler=SimpleNamespace(kv_cache_manager=manager))
            ),
            vllm_config=SimpleNamespace(cache_config=SimpleNamespace(block_size=128)),
        )
    )

    def call(*args: Any) -> list[Any]:
        manager.get_computed_blocks(
            SimpleNamespace(
                request_id="diagnostic", num_tokens=512, get_max_cache_hit_length=lambda bound: 511
            )
        )
        client, runner = Client(), Runner()
        client.submit_once()
        for kind in ["prefill"] + ["decode"] * (generated_steps - 1):
            stage = SimpleNamespace(kind=SimpleNamespace(value=kind))
            runner.execute(SimpleNamespace(gr_stage_metadata={"request": stage}))
            runner.sample()
        client.wait_final()
        return [SimpleNamespace(sequences=[1])]

    monkeypatch.setattr(driver, "_run_beam_call", call)
    original_execute, original_sample = Runner.execute, Runner.sample
    result = driver.measure_request_diagnostic(
        llm, [{}], SimpleNamespace(max_tokens=generated_steps + 2)
    )
    assert Runner.execute is original_execute and Runner.sample is original_sample
    assert state[:2] == ["drain", "clock"]
    assert state[-2:] == ["drain", "clock"]
    assert len(events) == 4 * generated_steps
    assert result["cache_hit_verified"]
    assert result["cached_tokens"] == [384]
    if generated_steps == 1:
        assert (
            result["decode_ms"]
            == result["decode_gpu_compute_ms"]
            == result["prefill_cpu_lead_ms"]
            == 0
        )
    else:
        assert result["prefill_cpu_lead_ms"] >= 0


def test_import_does_not_set_runner_environment() -> None:
    env = dict(os.environ)
    for key in ("VLLM_ENABLE_V1_MULTIPROCESSING", "VLLM_USE_V2_MODEL_RUNNER"):
        env.pop(key, None)
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import os; from tests.e2e import test_npu_offline_benchmark; "
            "assert 'VLLM_ENABLE_V1_MULTIPROCESSING' not in os.environ; "
            "assert 'VLLM_USE_V2_MODEL_RUNNER' not in os.environ",
        ],
        env=env,
        check=True,
    )


@pytest.mark.parametrize("tokens,expected,available", [(128, 0, False), (512, 384, True)])
def test_cache_lookup_evidence(tokens: int, expected: int, available: bool) -> None:
    request = SimpleNamespace(
        request_id="row0",
        num_tokens=tokens,
        get_max_cache_hit_length=lambda bound: tokens - 1,
    )
    native = Mock(return_value=([], expected, 0))
    manager = SimpleNamespace(get_computed_blocks=native)
    engine = SimpleNamespace(
        engine_core=SimpleNamespace(
            engine_core=SimpleNamespace(scheduler=SimpleNamespace(kv_cache_manager=manager))
        ),
        vllm_config=SimpleNamespace(cache_config=SimpleNamespace(block_size=128)),
    )
    with driver.observe_prefix_cache(SimpleNamespace(llm_engine=engine)) as observed:
        manager.get_computed_blocks(request)
    assert manager.get_computed_blocks is native
    evidence = driver.cache_measurements(observed, 1)
    assert evidence["cached_tokens"] == [expected]
    assert evidence["cache_hit_verified"] is available


@pytest.mark.parametrize("counts", [[0], [128], [384], [384, 0]])
def test_hit_summary_requires_complete_observed_reuse(counts: list[int]) -> None:
    evidence = driver.cache_measurements(
        {str(i): (value, 384) for i, value in enumerate(counts)}, len(counts)
    )
    repeated = dict(e2e_ms=2.0, **evidence)
    cold = dict(
        e2e_ms=3.0,
        **driver.cache_measurements({str(i): (0, 384) for i in range(len(counts))}, len(counts)),
    )
    raw = driver.summarize_cache_samples([cold], [repeated])
    assert raw["repeated"]["e2e_ms"] == [2.0]
    if counts == [384]:
        assert raw["hit"]["available"]
        assert raw["distributions"]["e2e_ms_hit"]["p50"] == 2.0
    else:
        assert raw["hit"]["e2e_ms"] == []
        assert "p50" not in raw["distributions"]["e2e_ms_hit"]


def test_missing_cache_evidence_never_qualifies_hit() -> None:
    with driver.observe_prefix_cache(None) as observed:
        assert observed is None
    assert not driver.cache_measurements(observed, 1)["cache_hit_verified"]
    assert not driver.cache_measurements({"row0": (384, 384)}, 2)["cache_hit_verified"]


def test_unavailable_miss_p50_survives_cli_and_matrix(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    spec = "1:128:128"
    triples = tmp_path / "triples.json"
    output = tmp_path / "raw.json"
    argv = benchmark._scenario_argv(output=output, model="model", triples=triples, spec=spec)
    raw = {
        "distributions": {
            "e2e_ms_miss": {"unavailable": "missing evidence"},
            "e2e_ms_hit": {"p50": 2},
        }
    }
    monkeypatch.setattr(driver, "run_scenario", Mock(return_value=raw))
    monkeypatch.setattr(sys, "argv", argv[2:])
    assert driver.main() == 0
    assert json.loads(capsys.readouterr().out)["e2e_miss_p50_ms"] is None

    monkeypatch.setenv("NPU_BENCHMARK_SPECS", spec)
    monkeypatch.setattr(benchmark, "ARTIFACT_ROOT", tmp_path)
    monkeypatch.setattr(benchmark, "_provision_catalog_triples", Mock(return_value=(None, triples)))
    monkeypatch.setattr(
        benchmark, "_run_scenario", Mock(return_value=json.loads(output.read_text()))
    )
    benchmark._run_matrix("model", tmp_path)
    assert "miss p50 (ms)=unavailable" in capsys.readouterr().out


@pytest.mark.parametrize("counts", [[128, 0, 0], [0, 0, 0, 128]])
def test_observed_cold_reuse_rejects_even_a_partial_batch(counts: list[int]) -> None:
    observed = {f"r{i}": (value, 128) for i, value in enumerate(counts)}
    sample = driver.cache_measurements(observed, 4)
    assert sample["cached_tokens"] == counts
    assert sample["request_ids"] == list(observed)
    with pytest.raises(RuntimeError, match="cold request unexpectedly reused"):
        driver.check_reset_sample(sample)


@pytest.mark.parametrize("counts", [None, [], [0, 0, 0], [0, 0, 0, 0]])
def test_cold_latency_requires_complete_zero_observations(counts: list[int] | None) -> None:
    observed = None if counts is None else {str(i): (value, 128) for i, value in enumerate(counts)}
    cold = driver.check_reset_sample(dict(e2e_ms=2.0, **driver.cache_measurements(observed, 4)))
    complete = dict(
        e2e_ms=4.0, **driver.cache_measurements({str(i): (0, 128) for i in range(4)}, 4)
    )
    hot = dict(e2e_ms=1.0, **driver.cache_measurements({str(i): (128, 128) for i in range(4)}, 4))
    raw = driver.summarize_cache_samples([complete, cold], [hot, hot])
    diag = driver.summarize_diagnostic_samples([complete, cold], [hot, hot], ("e2e_ms",))

    assert raw["after_reset"]["e2e_ms"] == [4.0, 2.0]
    assert raw["after_reset"]["cached_tokens"][-1] == counts
    assert diag["after_reset"][-1] == cold
    for summary in (raw, diag):
        assert summary["distributions"]["e2e_ms_hit"]["p50"] == 1.0
        if counts == [0, 0, 0, 0]:
            assert summary["miss"]["available"]
            assert summary["distributions"]["e2e_ms_miss"]["p50"] == 3.0
        else:
            assert not summary["miss"]["available"]
            assert summary["miss"]["e2e_ms"] == []
            assert "p50" not in summary["distributions"]["e2e_ms_miss"]


@pytest.mark.parametrize("failure", ["replace", "serialize"])
def test_atomic_write_failure_keeps_previous_json(
    failure: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    output = tmp_path / "final.json"
    output.write_text('{"old": true}')
    if failure == "replace":
        monkeypatch.setattr(os, "replace", Mock(side_effect=OSError("replace failed")))
    with pytest.raises((OSError, TypeError)):
        driver.write_raw(output, {"new": object() if failure == "serialize" else True})
    assert json.loads(output.read_text()) == {"old": True}
    assert sorted(p.name for p in tmp_path.iterdir()) == ["final.json"]


@pytest.mark.parametrize("failure", ["write", "replace"])
def test_publication_failure_leaves_no_uploadable_json(
    failure: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    output = tmp_path / "upload" / "vllm-gr-npu-e2e.json"
    triples = tmp_path / "triples"
    process = Mock(pid=1234)
    process.__enter__ = Mock(return_value=process)
    process.__exit__ = Mock(return_value=False)
    staged: list[Path] = []

    def launch(argv: list[str], **kwargs: Any) -> Any:
        path = Path(argv[argv.index("--output") + 1])
        assert path != output
        staged.append(path)
        return process

    def wait(**kwargs: Any) -> int:
        if kwargs:
            assert not output.exists()
            staged[0].write_text('{"schema_version":"vllm-gr.offline.raw.v2"}')
        return 0

    process.wait.side_effect = wait
    monkeypatch.setattr(subprocess, "Popen", launch)
    monkeypatch.setattr(os, "killpg", Mock(), raising=False)
    monkeypatch.setattr(signal, "SIGKILL", 9, raising=False)
    if failure == "write":
        monkeypatch.setattr(benchmark, "write_raw", Mock(side_effect=OSError("write failed")))
    else:
        monkeypatch.setattr(os, "replace", Mock(side_effect=OSError("replace failed")))
    with pytest.raises(OSError):
        benchmark._run_scenario(output=output, model="model", triples=triples, spec="1:128:128")
    assert not output.exists()
    assert not staged[0].exists()
    assert not list(tmp_path.rglob("*.tmp"))


@pytest.mark.parametrize("explicit", [None, "1"])
def test_cli_defaults_are_local_to_invocation(
    explicit: str | None, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for key in ("VLLM_ENABLE_V1_MULTIPROCESSING", "VLLM_USE_V2_MODEL_RUNNER"):
        if explicit is None:
            monkeypatch.delenv(key, raising=False)
        else:
            monkeypatch.setenv(key, explicit)
    argv = benchmark._scenario_argv(
        output=tmp_path / "out", model="model", triples=tmp_path / "triples", spec="1:128:128"
    )
    monkeypatch.setattr(sys, "argv", argv[2:])

    invoked = []

    def run(args: Any) -> Any:
        invoked.append(True)
        assert os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] == "0"
        assert os.environ.get("VLLM_USE_V2_MODEL_RUNNER") == explicit
        raise ValueError("stop before runtime")

    monkeypatch.setattr(driver, "run_scenario", run)
    with pytest.raises(SystemExit):
        driver.main()
    assert bool(invoked) == (explicit is None)


def test_canonical_records_native_cache_counts(monkeypatch: pytest.MonkeyPatch) -> None:
    manager = SimpleNamespace(get_computed_blocks=lambda request, bound: ([], 384, 0))
    llm = SimpleNamespace(
        llm_engine=SimpleNamespace(
            engine_core=SimpleNamespace(
                engine_core=SimpleNamespace(scheduler=SimpleNamespace(kv_cache_manager=manager))
            ),
            vllm_config=SimpleNamespace(cache_config=SimpleNamespace(block_size=128)),
        )
    )
    monkeypatch.setattr(driver, "_get_npu", lambda: SimpleNamespace(synchronize=lambda: None))

    def call(*args: Any) -> list[Any]:
        manager.get_computed_blocks(
            SimpleNamespace(
                request_id="request", num_tokens=512, get_max_cache_hit_length=lambda bound: 511
            )
        )
        return [SimpleNamespace(sequences=[1, 2])]

    monkeypatch.setattr(driver, "_run_beam_call", call)
    result = driver.measure_request_canonical(llm, [{}], SimpleNamespace(max_tokens=5))
    assert result["request_ids"] == ["request"]
    assert result["cached_tokens"] == [384]
    assert result["cache_hit_verified"]


def test_cache_observer_forwards_v034_bound_and_uses_request_limit() -> None:
    original = Mock(return_value=([], 128, 0))
    manager = SimpleNamespace(get_computed_blocks=original)
    request_limit = Mock(return_value=255)
    request = SimpleNamespace(
        request_id="bounded", num_tokens=512, get_max_cache_hit_length=request_limit
    )
    llm = SimpleNamespace(
        llm_engine=SimpleNamespace(
            engine_core=SimpleNamespace(
                engine_core=SimpleNamespace(scheduler=SimpleNamespace(kv_cache_manager=manager))
            ),
            vllm_config=SimpleNamespace(cache_config=SimpleNamespace(block_size=128)),
        )
    )
    with driver.observe_prefix_cache(llm) as observed:
        result = manager.get_computed_blocks(request, 300)
    original.assert_called_once_with(request, 300)
    request_limit.assert_called_once_with(300)
    assert result == ([], 128, 0)
    assert driver.cache_measurements(observed, 1)["cache_hit_verified"]
    assert manager.get_computed_blocks is original


@pytest.mark.parametrize("legacy", ["0", "false", "off", "no", ""])
def test_removed_runner_rejected_before_runtime(
    legacy: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("VLLM_USE_V2_MODEL_RUNNER", legacy)
    argv = benchmark._scenario_argv(
        output=tmp_path / "out", model="model", triples=tmp_path / "triples", spec="1:128:128"
    )
    monkeypatch.setattr(sys, "argv", argv[2:])
    run = Mock()
    monkeypatch.setattr(driver, "run_scenario", run)
    with pytest.raises(SystemExit) as error:
        driver.main()
    assert error.value.code == 2
    run.assert_not_called()
    assert os.environ["VLLM_USE_V2_MODEL_RUNNER"] == legacy


def test_matrix_rejects_obsolete_runner_before_download(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("VLLM_USE_V2_MODEL_RUNNER", "0")
    monkeypatch.setenv("NPU_BENCHMARK_SPECS", "1:128:128")
    monkeypatch.setattr(benchmark, "ARTIFACT_ROOT", tmp_path)
    output = tmp_path / "b1-bw128-in128" / "vllm-gr-npu-e2e.json"
    output.parent.mkdir()
    output.write_text('{"stale":true}')
    prepare = Mock()
    monkeypatch.setattr(benchmark, "_provision_catalog_triples", prepare)
    with pytest.raises(ValueError, match="removed ModelRunner V1"):
        benchmark._run_matrix("model", tmp_path)
    prepare.assert_not_called()
    assert not output.exists()


def test_verified_runner_uses_native_ascend_v2() -> None:
    vendor = type("NPUModelRunner", (), {"__module__": "vllm_ascend.worker.v2.model_runner"})
    gr = type("AscendGRModelRunner", (vendor,), {"__module__": "vllm_gr.v1.worker.npu.v2.runner"})
    info = driver.runner_identity(
        SimpleNamespace(worker=SimpleNamespace(model_runner=gr(), device="npu:0"))
    )
    llm = SimpleNamespace(collective_rpc=Mock(return_value=[info]))
    assert driver.verify_npu_runner(llm) == ["vllm_gr.v1.worker.npu.v2.runner.AscendGRModelRunner"]
    legacy = driver.runner_identity(SimpleNamespace(model_runner=object(), device="npu:0"))
    llm.collective_rpc.return_value = [legacy]
    with pytest.raises(RuntimeError, match="Ascend ModelRunner V2"):
        driver.verify_npu_runner(llm)


@pytest.mark.parametrize("value", ["1", "true", ""])
def test_multiprocessing_rejected(value: str) -> None:
    with pytest.raises(ValueError, match="MULTIPROCESSING=0"):
        driver.validate_runner_environment({"VLLM_ENABLE_V1_MULTIPROCESSING": value})


@pytest.mark.parametrize("verified", [[], [False], [True, False], [True, True]])
def test_diagnostic_hit_requires_all_native_observations(verified: list[bool]) -> None:
    repeated = [{"cache_hit_verified": value, "e2e_ms": 1.0} for value in verified]
    result = driver.summarize_diagnostic_samples(
        [{"e2e_ms": 2.0, "cache_miss_verified": True}], repeated, ("e2e_ms",)
    )
    available = bool(verified) and all(verified)
    assert result["repeated"] == repeated
    assert result["hit"]["available"] == available
    assert result["hit"]["e2e_ms"] == ([1.0] * len(verified) if available else [])
    if not available:
        assert result["distributions"]["e2e_ms_hit"]["available"] is False
        assert "p50" not in result["distributions"]["e2e_ms_hit"]


@pytest.mark.parametrize("batch", [1, 2, 4])
@pytest.mark.parametrize("length", [128, 512, 2048, 4096, 10240])
def test_prefill_capture_budget(batch: int, length: int) -> None:
    buckets = driver.prefill_buckets(batch, length, 16384)
    assert 1 <= len(buckets) <= 2
    assert batch * 128 in buckets
    assert all(tokens <= 8192 for tokens in buckets)
    assert (batch * length in buckets) == (batch * length <= 8192)


@pytest.mark.parametrize(
    "reports",
    [
        [],
        [{}],
        [{"captured_shapes": [[2, 256]], "full_dispatches": 0}],
        [{"captured_shapes": [[1, 256]], "full_dispatches": 1}],
    ],
)
def test_graph_execution_requires_capture_and_replay(reports: Any) -> None:
    schedule = driver.build_beam_schedule(beam_width=256, generated_steps=3)
    with pytest.raises(RuntimeError, match="capture/replay"):
        driver.verify_graph_execution(reports, 2, schedule, 256)


def test_graph_execution_checks_dynamic_widths() -> None:
    schedule = driver.build_beam_schedule(
        beam_width=512,
        generated_steps=3,
        dynamic_beam_widths=[256, 512, 512],
        per_parent_beam_widths=[256, 64, 64],
    )
    reports = [{"captured_shapes": [[2, 256], [2, 512]], "full_dispatches": 1}]
    driver.verify_graph_execution(reports, 2, schedule, 512)
    reports[0]["captured_shapes"] = [[2, 512]]
    with pytest.raises(RuntimeError, match="capture/replay"):
        driver.verify_graph_execution(reports, 2, schedule, 512)
