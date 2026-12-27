# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Device-free regression coverage for the offline NPU graph example."""

import json
import os
import sys
from argparse import Namespace
from contextlib import nullcontext
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import pytest

from examples.offline_inference.beam_search import offline_beam_search as example


def _cli_args(tmp_path: Path) -> list[str]:
    return [
        "example",
        "--model",
        str(tmp_path),
        "--catalog",
        str(tmp_path / "catalog.json"),
        "--prompt",
        str(tmp_path / "prompt.txt"),
        "--constraint-backend",
        "npu",
        "--beam-width",
        "8",
    ]


@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.cpu_test  # type: ignore[misc]
@pytest.mark.parametrize("flag", ["--cot", "--enable-thinking"])  # type: ignore[misc]
def test_npu_thinking_is_per_engine(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, flag: str
) -> None:
    monkeypatch.setattr(sys, "argv", _cli_args(tmp_path) + [flag])
    args = example.parse_args()
    options = example.onerec_engine_kwargs(args)
    assert options["additional_config"] == {"ascend_gr": {"offline_thinking": True}}
    for backend in ("cuda", "other"):
        args.constraint_backend = backend
        assert "additional_config" not in example.onerec_engine_kwargs(args)
    monkeypatch.setattr(sys, "argv", _cli_args(tmp_path))
    assert "additional_config" not in example.onerec_engine_kwargs(example.parse_args())


@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.cpu_test  # type: ignore[misc]
def test_npu_missing_catalog_explains_preparation_before_running(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    (tmp_path / "prompt.txt").write_text("Recommend the next video.", encoding="utf-8")
    monkeypatch.setattr(sys, "argv", _cli_args(tmp_path))

    def unexpected_run(*args: Any, **kwargs: Any) -> None:
        pytest.fail("A missing catalog must not start inference or fall back to unconstrained Beam")

    monkeypatch.setattr(example, "run", unexpected_run)
    monkeypatch.setattr(example, "run_thinking", unexpected_run)
    with pytest.raises(FileNotFoundError) as exc:
        example.main()

    message = str(exc.value)
    assert str(tmp_path / "catalog.json") in message
    assert "not bundled with the repository" in message
    assert "examples/offline_inference/beam_search/README.md" in message
    assert "tools/constraints/build_constraint_triples.py" in message
    assert "--catalog" in message


@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.cpu_test  # type: ignore[misc]
@pytest.mark.parametrize("argument", ["--model", "--prompt"])  # type: ignore[misc]
@pytest.mark.parametrize("mode", [[], ["--enable-thinking"]])  # type: ignore[misc]
def test_missing_input_matching_catalog_reports_the_input(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, argument: str, mode: list[str]
) -> None:
    (tmp_path / "prompt.txt").write_text("Recommend the next video.", encoding="utf-8")
    missing = tmp_path / "catalog.json"
    argv = _cli_args(tmp_path) + mode
    if mode:
        argv[argv.index("--constraint-backend") + 1] = "cuda"
    argv[argv.index(argument) + 1] = str(missing)
    monkeypatch.setattr(sys, "argv", argv)
    with pytest.raises(FileNotFoundError) as exc:
        example.main()
    assert exc.value.args == (missing,)


@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.parametrize(  # type: ignore[misc]
    "options,message",
    [
        (["--dynamic-beam-widths", "8,4"], "one width per generated step"),
        (["--dynamic-beam-widths", "8,4,0"], "each in [1, beam-width]"),
        (["--dynamic-beam-widths", "8,4,9"], "each in [1, beam-width]"),
        (["--dynamic-beam-widths", "8,no,2"], "comma-separated integers"),
        (["--dynamic-beam-widths", "8,4,2", "--result-width", "3"], "last-stage-width"),
        (["--result-width", "0"], "last-stage-width"),
        (["--constraint-backend", "cuda", "--dynamic-beam-widths", "8,4,2"], "NPU backend"),
        (["--constraint-backend", "cuda", "--result-width", "2"], "NPU backend"),
        (["--enable-thinking", "--cot"], "separate modes"),
        (["--enable-thinking", "--profile-dir", "out"], "unsupported for NPU thinking"),
        (["--cot", "--profile-dir", "out"], "unsupported for NPU thinking"),
        (["--cot", "--cot-max-tokens", "0"], "must be positive"),
    ],
)
def test_beam_cli_rejects_invalid_options(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
    options: list[str],
    message: str,
) -> None:
    monkeypatch.setattr(sys, "argv", _cli_args(tmp_path) + options)
    with pytest.raises(SystemExit) as exc:
        example.parse_args()
    assert exc.value.code == 2
    assert message in capsys.readouterr().err


@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.parametrize("steps", [1, 2])  # type: ignore[misc]
@pytest.mark.parametrize(  # type: ignore[misc]
    "backend,mode", [("npu", []), ("npu", ["--cot"]), ("cuda", []), ("cuda", ["--cot"])]
)
def test_constrained_example_rejects_incomplete_sid_at_cli(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
    backend: str,
    steps: int,
    mode: list[str],
) -> None:
    options = ["--constraint-backend", backend, "--generated-steps", str(steps)]
    monkeypatch.setattr(sys, "argv", _cli_args(tmp_path) + options + mode)
    with pytest.raises(SystemExit) as exc:
        example.parse_args()
    assert exc.value.code == 2
    assert "requires --generated-steps 3" in capsys.readouterr().err

    if backend == "cuda" and not mode:
        monkeypatch.setattr(sys, "argv", _cli_args(tmp_path) + options + ["--enable-thinking"])
        assert example.parse_args().generated_steps == steps


@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.parametrize(  # type: ignore[misc]
    "batch_size,beam_width,model_len,widths,expected",
    [
        (4, 128, 256, None, 512),
        (4, 128, 256, "32,96,128", 384),
        (4, 128, 256, "64,32,128", 256),
        (1, 256, 128, "32,64,256", 256),
    ],
)
def test_npu_cot_short_prompt_reserves_decode_rows(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    batch_size: int,
    beam_width: int,
    model_len: int,
    widths: str | None,
    expected: int,
) -> None:
    argv = _cli_args(tmp_path) + [
        "--cot",
        "--cot-max-tokens",
        "16",
        "--cot-on-limit",
        "truncate",
        "--batch-size",
        str(batch_size),
        "--max-model-len",
        str(model_len),
    ]
    argv[argv.index("--beam-width") + 1] = str(beam_width)
    if widths is not None:
        argv.extend(["--dynamic-beam-widths", widths])
    monkeypatch.setattr(sys, "argv", argv)
    monkeypatch.setattr(example, "make_cot_prompt", lambda *args: list(range(24)))
    tokenizer = SimpleNamespace(encode=lambda *a, **kw: [5, 5])

    class EngineCreated(Exception):
        pass

    def make_llm(**kwargs: Any) -> None:
        assert kwargs["max_num_batched_tokens"] == expected
        assert kwargs["max_num_seqs"] == max(batch_size, beam_width)
        raise EngineCreated

    modules: dict[str, dict[str, Any]] = {
        "vllm.inputs": {"tokens_input": dict},
        "transformers": {
            "AutoTokenizer": SimpleNamespace(from_pretrained=lambda *a, **k: tokenizer)
        },
        "vllm_gr.entrypoints.gr": {"GRLLM": make_llm},
        "vllm_gr.sampling_params": {"BeamSearchParams": SimpleNamespace},
        "vllm_gr.constraints.artifact_builder": {
            "build_single_trie_artifact": lambda *paths: ("artifact", "tokenizer")
        },
    }
    for name, attributes in modules.items():
        module = ModuleType(name)
        module.__dict__.update(attributes)
        monkeypatch.setitem(sys.modules, name, module)
    with pytest.raises(EngineCreated):
        example.run(example.parse_args(), tmp_path / "unused.safetensors")


@pytest.mark.parametrize("with_catalog", [True, False])  # type: ignore[misc]
@pytest.mark.parametrize("fallback_after_warmup", [False, True])  # type: ignore[misc]
@pytest.mark.parametrize(  # type: ignore[misc]
    "widths,graph_widths", [([8, 4, 2], [4, 8]), ([2, 4, 8], [2, 4])]
)
def test_dynamic_beam_example_wires_graphs_and_benchmark(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    widths: list[int],
    graph_widths: list[int],
    with_catalog: bool,
    fallback_after_warmup: bool,
) -> None:
    output_path = tmp_path / "benchmark.json"
    cli_args = _cli_args(tmp_path)
    if with_catalog:
        (tmp_path / "prompt.txt").write_text("A custom prompt.", encoding="utf-8")
    else:
        index = cli_args.index("--catalog")
        del cli_args[index : index + 2]
        index = cli_args.index("--prompt")
        del cli_args[index : index + 2]
    monkeypatch.setattr(
        sys,
        "argv",
        cli_args
        + [
            "--dynamic-beam-widths",
            ",".join(str(width) for width in widths),
            "--result-width",
            "2",
            "--execution",
            "graph",
            "--batch-size",
            "2",
            "--repeat",
            "1",
            "--warmup-runs",
            "1",
            "--output-json",
            str(output_path),
        ],
    )
    args = example.parse_args()
    engine_kwargs: dict[str, Any] = {}
    params_kwargs: dict[str, Any] = {}
    sequence = SimpleNamespace(
        tokens=[1, 2, 3, 4, 5], cum_logprob=-1.0, finish_reason="length", stop_reason=None
    )
    outputs = [SimpleNamespace(sequences=[sequence, sequence]) for _ in range(2)]
    graph_shapes = [[2, width] for width in graph_widths]
    full_dispatches = 0
    calls = 0

    def beam_search(prompts: list[Any], params: Any, *, output_mode: str) -> list[Any]:
        nonlocal calls, full_dispatches
        calls += 1
        if calls == 1 or not fallback_after_warmup:
            full_dispatches += 2
        assert output_mode == "full"
        assert len(prompts) == 2
        assert params.dynamic_beam_widths == widths and params.result_width == 2
        return outputs

    def encode(text: str, *, add_special_tokens: bool) -> list[int]:
        assert not add_special_tokens
        if text == "\n":
            return [1]
        assert text == ("A custom prompt." if with_catalog else "Recommend the next video.")
        return [11, 12]

    llm = SimpleNamespace(
        get_tokenizer=lambda: SimpleNamespace(encode=encode, convert_ids_to_tokens=lambda ids: ids),
        beam_search=beam_search,
        collective_rpc=lambda name: [
            {
                "captured_shapes": graph_shapes,
                "full_dispatches": full_dispatches,
                "replays": {"TND": calls},
                "fallbacks": 2 * calls - full_dispatches,
            }
        ],
    )

    def make_llm(**kwargs: Any) -> Any:
        engine_kwargs.update(kwargs)
        return nullcontext(llm)

    def make_params(**kwargs: Any) -> Any:
        params_kwargs.update(kwargs)
        return SimpleNamespace(**kwargs)

    modules: dict[str, dict[str, Any]] = {
        "vllm.inputs": {"tokens_input": lambda ids, **kw: dict(prompt_token_ids=ids, **kw)},
        "vllm_gr.entrypoints.gr": {"GRLLM": make_llm},
        "vllm_gr.sampling_params": {"BeamSearchParams": make_params},
    }
    for name, attributes in modules.items():
        module = ModuleType(name)
        module.__dict__.update(attributes)
        monkeypatch.setitem(sys.modules, name, module)
    artifact_path = tmp_path / "unused.safetensors"
    artifact_builds = []

    def build_single_trie_artifact(*paths: Path) -> tuple[str, str]:
        artifact_builds.append(paths)
        return "artifact", "tokenizer"

    monkeypatch.setitem(
        sys.modules,
        "vllm_gr.constraints.artifact_builder",
        SimpleNamespace(build_single_trie_artifact=build_single_trie_artifact),
    )

    if fallback_after_warmup:
        with pytest.raises(RuntimeError, match="expected 2 FULL dispatches, observed 0"):
            example.run(args, artifact_path if with_catalog else None)
        assert calls == 2
        return
    example.run(args, artifact_path if with_catalog else None)

    assert params_kwargs["beam_width"] == 8
    assert params_kwargs["dynamic_beam_widths"] == widths
    assert params_kwargs["result_width"] == 2
    assert "compilation_config" not in engine_kwargs
    config = engine_kwargs["gr"]
    assert config["beam_width"] == config["candidate_width"] == [8, 8, 8]
    assert config["decode_graph_widths"] == graph_widths
    assert config["decode_graph_batch_size"] == 2
    report = json.loads(output_path.read_text())
    assert config["constraint_mode"] == ("table" if with_catalog else "none")
    if with_catalog:
        assert config["constraint_table"]["backend"] == "platform"
        assert artifact_builds == [(tmp_path, tmp_path / "catalog.json", artifact_path)]
        assert report["catalog"] == str(tmp_path / "catalog.json")
        assert report["prompt"] == str(tmp_path / "prompt.txt")
    else:
        assert not artifact_builds
        assert config["constraint_table"] is None
        assert report["catalog"] is None
        assert report["prompt"] is None
    assert report["dynamic_beam_widths"] == widths and report["result_width"] == 2
    assert report["runs"][0]["returned_beams"] == 4
    assert report["npu_beam_graph"]["measured"]["full_dispatches"] == 2
    assert report["npu_beam_graph"]["measured"]["TND"] == 1
    assert report["npu_beam_graph"]["full_dispatches"] == 4
    assert report["npu_beam_graph"]["captured_shapes"] == graph_shapes


@pytest.mark.parametrize(  # type: ignore[misc]
    "steps,captured,dispatches,fallback_counters,fails",
    [
        (1, True, 0, (1, None), False),
        (1, False, 0, (None, 1), False),
        (1, False, 0, (1, 1), False),
        (2, True, 1, (1, 1), False),
        (3, True, 2, (1, 1), False),
        (3, True, 2, (1, 2), True),
        (3, True, 2, (1, None), True),
        (3, True, 2, (None, 1), True),
        (3, True, 1, (1, 1), True),
        (3, True, 3, (1, 1), True),
        (2, True, 0, (1, 1), True),
        (2, False, 1, (1, 1), True),
    ],
)
def test_npu_graph_example_requires_replay_only_for_decode(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
    steps: int,
    captured: bool,
    dispatches: int,
    fallback_counters: tuple[int | None, int | None],
    fails: bool,
) -> None:
    import sys

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "example",
            "--model",
            str(tmp_path),
            "--catalog",
            str(tmp_path / "catalog.json"),
            "--prompt",
            str(tmp_path / "prompt.txt"),
            "--constraint-backend",
            "npu",
            "--execution",
            "graph",
            "--batch-size",
            "2",
        ],
    )
    args = example.parse_args()
    # Test replay accounting with synthetic outputs independently of SID CLI admission.
    args.generated_steps = steps
    sequence = SimpleNamespace(
        tokens=[1, 2, 3, 4, 5], cum_logprob=-1.0, finish_reason="length", stop_reason=None
    )
    outputs = [SimpleNamespace(sequences=[sequence]) for _ in range(args.batch_size)]
    stats: dict[str, Any] = {
        "captured_shapes": [[2, 128]] if captured else [],
        "full_dispatches": dispatches,
    }
    # A warmup fallback must not disqualify measured replays.
    baseline = {**stats, "full_dispatches": 0}
    before, after = fallback_counters
    if before is not None:
        baseline["fallbacks"] = before
    if after is not None:
        stats["fallbacks"] = after
    snapshots = iter([baseline, stats])
    llm = SimpleNamespace(
        get_tokenizer=lambda: SimpleNamespace(convert_ids_to_tokens=lambda ids: ids),
        beam_search=lambda prompts, params, *, output_mode: outputs,
        collective_rpc=lambda name: [next(snapshots)],
    )
    modules: dict[str, dict[str, Any]] = {
        "vllm.inputs": {"tokens_input": lambda ids, **kw: dict(prompt_token_ids=ids, **kw)},
        "vllm_gr.entrypoints.gr": {"GRLLM": lambda **kw: nullcontext(llm)},
        "vllm_gr.sampling_params": {"BeamSearchParams": lambda **kw: SimpleNamespace(**kw)},
    }
    for name, attributes in modules.items():
        module = ModuleType(name)
        module.__dict__.update(attributes)
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.setitem(
        sys.modules,
        "vllm_gr.constraints.artifact_builder",
        SimpleNamespace(build_single_trie_artifact=lambda *args: ("artifact", "tokenizer")),
    )
    monkeypatch.setattr(example, "make_prompt", lambda *args: [11, 12])
    if fails:
        with pytest.raises(RuntimeError) as exc:
            example.run(args, tmp_path / "unused.safetensors")
        if None in fallback_counters:
            assert "fallback counter missing" in str(exc.value)
        elif before != after:
            assert "fallback count changed by +1 over 1 measured run(s)" in str(exc.value)
        elif captured:
            expected = steps - 1
            assert str(exc.value) == (
                "NPU Beam Decode replay mismatch over 1 measured run(s): "
                f"expected {expected} FULL dispatches, observed {dispatches} "
                f"(delta {dispatches - expected:+d})"
            )
        else:
            assert str(exc.value) == "NPU Beam Decode graph missing captured shapes: [(2, 128)]"
    else:
        example.run(args, tmp_path / "unused.safetensors")
        output = capsys.readouterr().out
        graph = next(
            json.loads(line)["npu_beam_graph"]
            for line in output.splitlines()
            if line.startswith('{"npu_beam_graph":')
        )
        assert graph["measured"]["fallbacks"] == (None if None in fallback_counters else 0)
        assert "request=0 returned_beams=1" in output and "request=1 returned_beams=1" in output


@pytest.mark.l1  # type: ignore[misc]
def test_npu_profile_snapshots_after_warmup_before_profiler(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events: list[str] = []
    llm = SimpleNamespace(
        start_profile=lambda name: events.append("start"),
        stop_profile=lambda: events.append("stop"),
    )
    args = Namespace(
        profile_dir="profile",
        profile_warmup_runs=2,
        profile_runs=2,
        execution="graph",
        batch_size=1,
        beam_width=128,
    )

    def execute_batch(*args: Any) -> list[Any]:
        events.append("beam")
        return []

    monkeypatch.setattr(example, "execute_beam_batch", execute_batch)
    _, measured_runs = example.run_beam_search(
        llm, args, [], None, start_measurement=lambda: events.append("snapshot")
    )
    assert events == ["beam", "beam", "snapshot", "start", "beam", "beam", "stop"]
    assert measured_runs == 2


@pytest.mark.parametrize(  # type: ignore[misc]
    "backend,override,expected",
    [
        ("cuda", None, None),
        ("cuda", "", ""),
        ("cuda", "0", "0"),
        ("npu", None, None),
        ("npu", "1", "1"),
    ],
)
def test_offline_example_selects_model_runner(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    backend: str,
    override: str | None,
    expected: str | None,
) -> None:
    key = "VLLM_USE_V2_MODEL_RUNNER"
    monkeypatch.setenv(key, "0")
    if override is None:
        monkeypatch.delenv(key)
    else:
        monkeypatch.setenv(key, override)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "example",
            "--model",
            str(tmp_path),
            "--constraint-backend",
            backend,
        ],
    )
    monkeypatch.setattr(example, "run", lambda args: None)

    example.main()

    assert os.environ.get(key) == expected


@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.parametrize("length", [2, 1100])  # type: ignore[misc]
def test_quickstart_submits_prompt_at_natural_length(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, length: int
) -> None:
    prompt = tmp_path / "prompt.txt"
    text = "A custom prompt."
    prompt.write_text(text, encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["example", "--model", str(tmp_path), "--prompt", str(prompt)])
    monkeypatch.setenv("VLLM_USE_V2_MODEL_RUNNER", "1")
    tokens = list(range(length))
    submitted: list[list[int]] = []

    def encode(value: str, *, add_special_tokens: bool) -> list[int]:
        assert not add_special_tokens
        assert value in (text, "\n")
        return tokens if value == text else [42]

    def beam_search(prompts: list[dict[str, Any]], *args: Any, **kwargs: Any) -> list[Any]:
        submitted.extend(prompt["prompt_token_ids"] for prompt in prompts)
        return [SimpleNamespace(sequences=[])]

    tokenizer = SimpleNamespace(encode=encode)
    llm = SimpleNamespace(get_tokenizer=lambda: tokenizer, beam_search=beam_search)
    modules: dict[str, dict[str, Any]] = {
        "transformers": {
            "AutoTokenizer": SimpleNamespace(from_pretrained=lambda *a, **k: tokenizer)
        },
        "vllm.inputs": {"tokens_input": lambda ids, **kw: dict(prompt_token_ids=ids, **kw)},
        "vllm_gr.entrypoints.gr": {"GRLLM": lambda **kwargs: nullcontext(llm)},
        "vllm_gr.sampling_params": {"BeamSearchParams": SimpleNamespace},
    }
    for name, attributes in modules.items():
        module = ModuleType(name)
        module.__dict__.update(attributes)
        monkeypatch.setitem(sys.modules, name, module)

    example.main(quickstart=True)
    example.main()

    assert submitted[0] == tokens
    assert submitted[1] == ([42] * max(0, 1023 - length) + tokens[-1023:])


pytestmark = pytest.mark.cpu_test
