# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""CPU regression tests for comparing recorded Ascend beams."""

import os
import shutil
import subprocess
import sys
from contextlib import nullcontext
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import regex as re

import tests.e2e
from tests.e2e import run_onerec_scores_npu as recorder
from tests.e2e.compare_onerec_scores_npu import compare, compare_cases
from tests.helpers.paths import REPO_ROOT
from tests.helpers.result import read_json, write_json

pytestmark = [pytest.mark.cpu_test, pytest.mark.l1]


@pytest.mark.parametrize("flag", ["-O", "-OO", "PYTHONOPTIMIZE"])  # type: ignore[misc]
def test_recorder_rejects_disabled_assertions(tmp_path: Path, flag: str) -> None:
    env = os.environ.copy()
    env.pop("PYTHONOPTIMIZE", None)
    cmd = [sys.executable]
    if flag == "PYTHONOPTIMIZE":
        env[flag] = "1"
    else:
        cmd.append(flag)
    output = tmp_path / "recordings"
    result = subprocess.run(
        [*cmd, "-m", "tests.e2e.run_onerec_scores_npu", "user-kv", str(output)],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode != 0
    assert "OneRec score recording requires Python assertions" in result.stderr
    assert not output.exists()


@pytest.mark.parametrize("managed,reported", [(False, None), (True, 0), (True, 128)])  # type: ignore[misc]
def test_user_kv_recording_distinguishes_native_hit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, managed: bool, reported: int | None
) -> None:
    # Warm and reuse read the same physical page. Only the worker metadata
    # distinguishes native prefix caching from successful User KV reuse.
    from vllm_gr.user_kv import UserKVRef, history_token_digest

    trace = [
        (0, False, None),
        (0, True, 0),
        (128, False, None),
        (128, managed, reported),
        (0, True, 0),
    ]
    refs: list[UserKVRef | None] = []
    events: list[dict[str, Any]] = []

    def rpc(method: str, **kwargs: Any) -> list[Any]:
        if method == "get_gr_beam_graph_runtime_stats":
            return [dict(full_dispatches=2 * len(refs), fallbacks=0)]
        return [events] if method == "onerec_npu_trace_stop" else []

    def run_case(
        llm: Any, tokenizer: Any, prompts: list[list[int]], *args: Any, **kwargs: Any
    ) -> list[Any]:
        cached, active, hit = trace[len(refs)]
        refs.append(kwargs["user_kv_ref"])
        query = 256 - cached
        tokens = [*prompts[0], 999]
        events[:] = [
            dict(stage=i, enforce_eager=False, runtime_mode="FULL", previous_beams=[[[1, -0.1]]])
            for i in range(3)
        ]
        events[0].update(
            actual_tokens=query,
            padded_tokens=query,
            computed_tokens=cached,
            user_kv_managed=active,
            user_kv_cached_tokens=hit,
            positions=list(range(cached, 256)),
            input_ids=tokens[cached:],
            attention=dict(
                block_size=128, block_table=[[1, 2]], seq_lens=[256], query_start_loc=[0, query]
            ),
            prefill_layout="TND",
            gr_prefill_replay_delta={str(query): 1},
        )
        return [
            SimpleNamespace(
                sequences=[SimpleNamespace(tokens=tokens + [1, 2, 3, 4], cum_logprob=-1.0)]
            )
        ]

    tokenizer = SimpleNamespace(convert_tokens_to_ids=lambda _: 999)
    api = SimpleNamespace(
        _GRAPH_TEST_WORKER="test",
        _run_case=run_case,
        _onerec_setup=lambda *args, **kwargs: (
            tokenizer,
            set(),
            {"constraint_table": {"digests": {}}},
            {"model": "test", "dtype": "float16"},
        ),
    )
    engine = SimpleNamespace(collective_rpc=rpc, reset_prefix_cache=lambda: True)
    monkeypatch.setattr(tests.e2e, "test_onerec_public_api_npu", api, raising=False)
    monkeypatch.setattr(recorder, "version", lambda _: "test")
    for module, stub in {
        "torch_npu": SimpleNamespace(npu=SimpleNamespace(get_device_name=lambda _: "test")),
        "torch_npu.utils": SimpleNamespace(get_cann_version=lambda _: "test"),
        "tests.helpers.onerec_npu": SimpleNamespace(
            BEGIN_TOKEN="begin", prompt_tokens=lambda _, n: list(range(n))
        ),
        "vllm_gr.entrypoints.gr": SimpleNamespace(GRLLM=lambda **kwargs: nullcontext(engine)),
    }.items():
        monkeypatch.setitem(sys.modules, module, stub)

    path = tmp_path / "user-kv" / "scores.json"
    if not managed or reported != 128:
        with pytest.raises(AssertionError, match="reuse"):
            recorder.record("user-kv", tmp_path)
        assert len(refs) == 4  # Native warm was accepted.
        assert not path.exists()
    else:
        recorder.record("user-kv", tmp_path)
        digest = history_token_digest(range(128))
        assert refs == [
            None,
            UserKVRef("a", "v1", 128, digest, "populate"),
            None,
            UserKVRef("a", "v1", 128, digest, "reuse"),
            UserKVRef("b", "v1", 128, digest, "reuse"),
        ]
        cases = read_json(path)["cases"]
        assert cases["reuse"]["cached_tokens"] == 128
        for name, evidence in zip(
            ("cold", "populate", "warm", "reuse", "miss"), trace, strict=True
        ):
            case = cases[name]
            assert (
                case["computed_tokens"],
                case["user_kv_managed"],
                case["user_kv_cached_tokens"],
            ) == evidence


def test_documented_recording_loop_propagates_failure(tmp_path: Path) -> None:
    bash = os.environ.get("TEST_BASH") or "bash"
    if not shutil.which(bash):
        pytest.skip("The documented recording loop requires Bash")
    doc = (REPO_ROOT / "docs/contributing/ci/local_runner.md").read_text(encoding="utf-8")
    loop = re.search(r"^for mode in eager graph user-kv; do\n.*?^done$", doc, re.M | re.S)
    assert loop is not None
    # Simulate a failed second recording before the comparison can use stale data.
    script = (
        """
out=recordings
python() {
    echo "$3"
    if [ "$3" = graph ]; then return 7; fi
}
"""
        + loop.group()
        + "\necho compare\n"
    )
    result = subprocess.run(
        [bash, "-c", script], cwd=tmp_path, capture_output=True, text=True, timeout=10
    )
    assert result.returncode == 7, result.stderr
    assert result.stdout.splitlines() == ["eager", "graph"]


def _case(batch: int = 1, width: int = 2) -> dict[str, Any]:
    return {
        "prompt_sha256": [str(i) for i in range(batch)],
        "stages": [
            [[[i] * step + [-float(i)] for i in range(width)] for _ in range(batch)]
            for step in (1, 2, 3)
        ],
    }


def test_scores_follow_prefixes_not_ranks() -> None:
    ref = _case(2)
    new = _case()
    new["stages"][0][0].reverse()
    new["stages"][1][0][0][-1] -= 0.125
    new["stages"][2][0] = [[1, 1, 1, -1.0], [0, 0, 2, -2.0]]
    (row,) = compare_cases(ref, new, width=2, cross_batch=True)
    assert row["first_change"] == "SB"
    assert row["first_set_change"] == "SC"
    assert row["stages"]["SB"]["max_abs_delta"] == 0.125
    final = row["stages"]["SC"]
    assert final["overlap"] == 1 and final["same_rank"] == 0
    assert not final["top1"] and not final["scores_close"]
    assert final["max_abs_delta"] == 0.0


def test_disjoint_beams_have_no_score_delta() -> None:
    ref, new = _case(), _case()
    for stage in new["stages"]:
        for beam in stage[0]:
            beam[0] += 2
    (row,) = compare_cases(ref, new, width=2)
    assert row["first_change"] == "SA"
    assert row["stages"]["SA"]["max_abs_delta"] is None


@pytest.mark.parametrize("stage", ["SB", "SC"])  # type: ignore[misc]
def test_missing_parent_identifies_prompt_and_stage(stage: str) -> None:
    new = _case(2)
    # A replacement parent exists for prompt 0 only. Do not share it with prompt 1.
    new["stages"][0 if stage == "SB" else 1][1][0][-2] = 9
    with pytest.raises(ValueError, match=f"Missing parent for prompt 1 at {stage}"):
        compare_cases(_case(2), new, width=2)


def test_bad_beam_rejected() -> None:
    for row in ([1, 0.0], [0, float("nan")], [0, 0, -1], [1.5, 0.0]):
        new = _case()
        new["stages"][0][0][0] = row
        with pytest.raises(ValueError):
            compare_cases(_case(), new, width=2)


def test_score_tolerance_does_not_hide_small_deltas() -> None:
    new = _case()
    new["stages"][2][0][0][-1] = -0.00001
    (row,) = compare_cases(_case(), new, width=2)
    assert row["first_change"] == "SC"
    assert row["first_set_change"] is None
    final = row["stages"]["SC"]
    assert final["scores_close"]
    assert final["largest_change"] == {"prefix": [0, 0, 0], "left": 0.0, "right": -0.00001}


def test_missing_beam_rejected() -> None:
    new = _case()
    new["stages"][1][0].pop()
    with pytest.raises(ValueError, match="Expected 2 beams"):
        compare_cases(_case(), new, width=2)


def test_reordered_ties_are_reported() -> None:
    old = _case()
    old["stages"][2][0][1][-1] = 0.0
    new = deepcopy(old)
    new["stages"][2][0].reverse()
    (row,) = compare_cases(old, new, width=2)
    assert row["first_change"] == "SC" and row["first_set_change"] is None
    final = row["stages"]["SC"]
    assert final["scores_close"] and final["same_rank"] == 0


def test_missing_or_unrelated_prompts_rejected() -> None:
    new = _case(2)
    new["prompt_sha256"].reverse()
    with pytest.raises(ValueError, match="different prompts"):
        compare_cases(_case(2), new, width=2)
    new["stages"][1].pop()
    with pytest.raises(ValueError, match="Incomplete"):
        compare_cases(_case(2), new, width=2)


def _write(root: Path, version: str) -> None:
    for mode in ("eager", "graph", "user-kv"):
        cases = {}
        user = mode == "user-kv"
        for name in (
            ("cold", "populate", "warm", "reuse", "miss") if user else ("first", "single", "last")
        ):
            cached = 128 if name in ("warm", "reuse") else 0
            case = _case(1 if user or name == "single" else 2, 8)
            case.update(
                cached_tokens=cached,
                query_tokens=(256 if user else 128) - cached,
                prefill_layout=None if mode == "eager" else "TND",
                full_dispatches=0 if mode == "eager" else 2,
                fallbacks=0,
            )
            if user:
                managed = name in ("populate", "reuse", "miss")
                case.update(
                    computed_tokens=cached,
                    user_kv_managed=managed,
                    user_kv_cached_tokens=cached if managed else None,
                )
            if name == "populate":
                case["prompt_sha256"] = ["seed"]
            if name in ("warm", "reuse", "single"):
                case["stages"][-1][0][0][-1] -= 0.04
            cases[name] = case
        write_json(
            root / mode / "scores.json",
            dict(
                mode=mode,
                device="NPU",
                model="OneRec",
                versions={"vllm": version},
                cann="test",
                dtype="float16",
                digests={"artifact": "a", "tokenizer": "b"},
                cases=cases,
            ),
        )


def test_version_and_shape_scores_are_isolated_from_same_shape_checks(tmp_path: Path) -> None:
    a, b = tmp_path / "a", tmp_path / "b"
    _write(a, "old")
    _write(b, "new")
    path = b / "user-kv" / "scores.json"
    doc = read_json(path)
    doc["cases"]["populate"]["stages"][0][0][0][-1] -= 0.25
    write_json(path, doc)
    report = compare(a, b)
    assert not report["failures"]
    groups = report["comparisons"]
    assert groups["version/user-kv/populate"]["rows"][0]["first_change"] == "SA"
    for key in ("candidate/apc", "candidate/graph/batch"):
        assert groups[key]["rows"][0]["first_change"] == "SC"
    doc["cases"]["reuse"]["stages"][-1][0][0][-1] -= 0.01
    write_json(path, doc)
    assert compare(a, b)["failures"] == ["candidate/user-hit[0]"]
    for name in ("reuse", "warm"):
        doc["cases"][name]["stages"][-1][0][0] = [0, 0, 8, -0.04]
    write_json(path, doc)
    assert compare(a, b)["failures"] == ["candidate/apc[0]"]


def test_missing_or_mismatched_controls_fail_closed(tmp_path: Path) -> None:
    _write(tmp_path, "test")
    path = tmp_path / "user-kv" / "scores.json"
    doc = read_json(path)
    for field, value in (
        ("cached_tokens", 0),
        ("fallbacks", 1),
        ("query_tokens", 256),
        ("full_dispatches", 1),
    ):
        bad = deepcopy(doc)
        bad["cases"]["warm"][field] = value
        write_json(path, bad)
        with pytest.raises(ValueError, match="evidence"):
            compare(tmp_path, tmp_path)
    doc["cases"].pop("warm")
    write_json(path, doc)
    with pytest.raises(ValueError, match="incomplete"):
        compare(tmp_path, tmp_path)


@pytest.mark.parametrize(  # type: ignore[misc]
    "name,changes",
    [
        ("reuse", {"user_kv_managed": False, "user_kv_cached_tokens": None}),
        ("reuse", {"computed_tokens": 0}),
        ("reuse", {"user_kv_cached_tokens": 0}),
        ("warm", {"user_kv_managed": True, "user_kv_cached_tokens": 128}),
        ("populate", {"user_kv_managed": False}),
        ("miss", {"user_kv_cached_tokens": 128}),
    ],
)
def test_invalid_user_kv_evidence_rejected(
    tmp_path: Path, name: str, changes: dict[str, Any]
) -> None:
    _write(tmp_path, "test")
    path = tmp_path / "user-kv" / "scores.json"
    doc = read_json(path)
    doc["cases"][name].update(changes)
    write_json(path, doc)
    with pytest.raises(ValueError, match=f"User KV evidence: user-kv/{name}"):
        compare(tmp_path, tmp_path)


def test_legacy_user_kv_recording_requires_new_evidence(tmp_path: Path) -> None:
    _write(tmp_path, "test")
    path = tmp_path / "user-kv" / "scores.json"
    doc = read_json(path)
    for case in doc["cases"].values():
        for key in ("computed_tokens", "user_kv_managed", "user_kv_cached_tokens"):
            del case[key]
    write_json(path, doc)
    with pytest.raises(ValueError, match="User KV evidence"):
        compare(tmp_path, tmp_path)


def test_different_catalog_is_not_a_version_comparison(tmp_path: Path) -> None:
    a, b = tmp_path / "a", tmp_path / "b"
    _write(a, "old")
    _write(b, "new")
    for path in b.glob("*/scores.json"):
        doc = read_json(path)
        doc["digests"]["artifact"] = "different"
        write_json(path, doc)
    with pytest.raises(ValueError, match="Different digests"):
        compare(a, b)
