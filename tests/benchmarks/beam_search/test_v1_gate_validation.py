# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import pytest

from benchmarks.beam_search.measure_latency import validate_online_response
from benchmarks.beam_search.measure_onerec_recall import (
    RECALL_PREFILL_BUCKETS,
    batch_ranges,
    graph_delta,
    infer_batch,
    infer_recall_task,
    recall_gr_config,
    recall_prefill_buckets,
    recall_runtime_prefill_buckets,
    select_source_ids,
)
from benchmarks.beam_search.recall_diagnostics import (
    effective_attention,
    model_file_manifest,
    prefix_environment,
    prompt_workload_digest,
    token_digest,
)
from benchmarks.open_one_rec.tools.convert_catalog import process_json
from tests.helpers.baseline import get_baseline_path

VALID = ["<|sid_begin|>", "<s_a_1>", "<s_b_2>", "<s_c_3>", "<|sid_end|>"]


class Tokenizer:
    def convert_ids_to_tokens(self, tokens: list[int]) -> list[str]:
        return [VALID[token - 1] if 1 <= token <= 5 else "<invalid>" for token in tokens]

    def batch_decode(self, rows: list[list[int]], **_kwargs: Any) -> list[str]:
        return ["".join(self.convert_ids_to_tokens(row)) for row in rows]


def test_online_requires_complete_sid_and_consistent_usage() -> None:
    valid = "".join(VALID)
    body: dict[str, Any] = {
        "choices": [{"text": valid}, {"text": valid}],
        "usage": {"prompt_tokens": 1023, "completion_tokens": 10, "total_tokens": 1033},
    }
    validate_online_response(body, index=0, beam_width=2, prompt_tokens=1023)
    for bad in ("", valid[: -len(VALID[-1])], valid.replace("<s_b_2>", "<s_c_2>")):
        body["choices"][1]["text"] = bad
        with pytest.raises(RuntimeError, match="SID output"):
            validate_online_response(body, index=0, beam_width=2, prompt_tokens=1023)
    body["choices"][1]["text"] = valid
    body["usage"]["completion_tokens"] = 0
    with pytest.raises(RuntimeError, match="token usage"):
        validate_online_response(body, index=0, beam_width=2, prompt_tokens=1023)


def test_recall_rejects_malformed_or_truncated_beam_after_rank_32() -> None:
    output = SimpleNamespace(
        prompt_token_ids=(99,),
        sequences=[SimpleNamespace(token_ids=tuple(range(1, 6))) for _ in range(33)],
    )
    llm = SimpleNamespace(beam_search=lambda *_args, **_kwargs: [output])
    params = SimpleNamespace(beam_width=33)
    assert len(infer_batch(llm, Tokenizer(), [[99]], params)[0]) == 33
    spaced = Mock(wraps=Tokenizer())
    spaced.batch_decode.return_value = [" ".join(VALID)] * params.beam_width
    with pytest.raises(RuntimeError, match="malformed SID"):
        infer_batch(llm, spaced, [[99]], params)
    for suffix in ([1, 2, 3, 4], [1, 2, 4, 4, 5], [1, 2, 3, 4, 3]):
        output.sequences[-1].token_ids = tuple(suffix)
        with pytest.raises(RuntimeError, match="SID"):
            infer_batch(llm, Tokenizer(), [[99]], params)


@pytest.mark.l1  # type: ignore[misc]
def test_recall_uses_ordered_source_ids() -> None:
    fixed = {"video": [7, 0, 5, 2], "ad": [3, 1, 2, 0]}
    assert select_source_ids("video", 8, 4, fixed) == [7, 0, 5, 2]
    assert select_source_ids("ad", 4, 4, fixed) == [3, 1, 2, 0]
    assert select_source_ids("ad", 4, None, None) == [0, 1, 2, 3]
    with pytest.raises(ValueError, match="requested 3 samples"):
        select_source_ids("video", 8, 3, fixed)
    with pytest.raises(ValueError, match="outside the source dataset"):
        select_source_ids("video", 7, 4, fixed)


@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.parametrize("count", [1, 3])  # type: ignore[misc]
def test_recall_rejects_wrong_decoded_count(count: int) -> None:
    beam = SimpleNamespace(token_ids=(1, 2, 3, 4, 5), cumulative_logprob=-1.0)
    output = SimpleNamespace(prompt_token_ids=(99,), sequences=[beam, beam])
    llm = SimpleNamespace(beam_search=Mock(return_value=[output]))
    tokenizer = Mock(wraps=Tokenizer())
    tokenizer.batch_decode.return_value = ["".join(VALID)] * count
    details: list[Any] = []
    with pytest.raises(RuntimeError, match=f"expected 2 decoded beams, got {count}"):
        infer_batch(llm, tokenizer, [[99]], SimpleNamespace(beam_width=2), diagnostics=details)
    assert not details


@pytest.mark.l1  # type: ignore[misc]
def test_recall_diagnostics_record_scores_without_changing_predictions() -> None:
    output = SimpleNamespace(
        prompt_token_ids=(99,),
        sequences=[
            SimpleNamespace(token_ids=tuple(range(1, 6)), cumulative_logprob=-0.25),
            SimpleNamespace(token_ids=tuple(range(1, 6)), cumulative_logprob=-0.75),
        ],
    )
    llm = SimpleNamespace(beam_search=lambda *_args, **_kwargs: [output])
    params = SimpleNamespace(beam_width=2)
    with pytest.raises(RuntimeError, match="prompt/order mismatch"):
        infer_batch(llm, Tokenizer(), [[98]], params)
    original = infer_batch(llm, Tokenizer(), [[99]], params)
    details: list[Any] = []
    assert infer_batch(llm, Tokenizer(), [[99]], params, diagnostics=details) == original
    assert details == [
        [
            {"token_ids": [1, 2, 3, 4, 5], "score": -0.25},
            {"token_ids": [1, 2, 3, 4, 5], "score": -0.75},
        ]
    ]
    assert token_digest([99]) != token_digest([98])
    assert token_digest([99]) == token_digest((99,))


@pytest.mark.l1  # type: ignore[misc]
def test_prompt_workload_digest_covers_token_order_and_sid_boundaries() -> None:
    hashes = [token_digest([10, 20]), token_digest([30])]
    expected = prompt_workload_digest(hashes, 1, 5)
    assert expected == prompt_workload_digest(iter(hashes), 1, 5)
    assert expected != prompt_workload_digest(list(reversed(hashes)), 1, 5)
    assert expected != prompt_workload_digest([token_digest([10, 21]), hashes[1]], 1, 5)
    assert expected != prompt_workload_digest(hashes, 2, 5)
    assert expected != prompt_workload_digest(hashes, 1, 6)


@pytest.mark.l1  # type: ignore[misc]
def test_recall_diagnostics_hash_snapshot_and_calibration(
    tmp_path: Path,
) -> None:
    from vllm_gr.config.models import DeploymentOptions

    (tmp_path / "config.json").write_text("{}", encoding="utf-8")
    (tmp_path / "model.safetensors").write_bytes(b"weights")
    before = model_file_manifest(tmp_path)
    (tmp_path / "model.safetensors").write_bytes(b"weights changed")
    after = model_file_manifest(tmp_path)
    assert before["config.json"] == after["config.json"]
    assert before["model.safetensors"]["sha256"] != after["model.safetensors"]["sha256"]
    calibration = tmp_path / "prefix.yaml"
    settings = DeploymentOptions(prefix_calibration_path=str(calibration))
    assert prefix_environment(settings)["prefix_calibration_file_sha256_at_observation"] is None
    calibration.write_text("calibration", encoding="utf-8")
    assert prefix_environment(settings)["prefix_calibration_file_sha256_at_observation"] is not None


@pytest.mark.l1  # type: ignore[misc]
def test_recall_diagnostics_extract_effective_attention_version() -> None:
    log = """startup
Beam attention: requested prefill=auto, effective prefill FA3, decode FA2
Beam attention: requested prefill=auto, effective prefill FA3, decode FA2
"""
    assert effective_attention(log) == [
        {"requested_prefill": "auto", "prefill_fa": 3, "decode_fa": 2}
    ]
    assert effective_attention("no attention log") == []


@pytest.mark.parametrize("catalog", [{}, {"bad": 1}, {"549755813888": 1}])  # type: ignore[misc]
def test_catalog_rejects_invalid_or_empty_input_without_overwriting_output(
    tmp_path: Path, catalog: dict[str, int]
) -> None:
    source = tmp_path / "source.json"
    output = tmp_path / "catalog.json"
    source.write_text(json.dumps(catalog), encoding="utf-8")
    output.write_text("existing", encoding="utf-8")
    with pytest.raises(ValueError):
        process_json(str(source), str(output))
    assert output.read_text(encoding="utf-8") == "existing"


def test_recall_graph_gate_requires_every_b4_batch_to_replay() -> None:
    missing_shapes = {"gr_prefill_dispatches": {"replay:4": 2}}
    with pytest.raises(RuntimeError, match="native V2"):
        graph_delta([missing_shapes], [missing_shapes], 2)

    v2: dict[str, Any] = {
        "runner": "CudaGRModelRunnerV2",
        "prefill_graph_captured_shapes": [(4, 16)],
        "prefill_graph_captured_buckets": [16],
        "prefill_graph_full_dispatches": 3,
        "prefill_graph_piecewise_dispatches": 1,
        "prefill_graph_none_dispatches": 0,
    }
    later = {**v2, "prefill_graph_full_dispatches": 5}
    graph = graph_delta([v2], [later], 2)
    assert graph["stats_api"] == "native_v2"
    assert graph["captures"] == [[[16, 4]]]
    assert graph["dispatches"]["replay:4"] == 2
    for mode in ("piecewise", "none"):
        field = f"prefill_graph_{mode}_dispatches"
        with pytest.raises(RuntimeError, match="zero fallbacks"):
            graph_delta([v2], [{**later, field: v2[field] + 1}], 2)
    with pytest.raises(RuntimeError, match="per worker"):
        graph_delta([v2, v2], [later, v2], 2)


@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.parametrize("count", [4, 5, 6, 7])  # type: ignore[misc]
@pytest.mark.parametrize("tail_mode", ["full", "piecewise", "none"])  # type: ignore[misc]
def test_recall_counts_tail_predictions_but_gates_only_b4(
    monkeypatch: pytest.MonkeyPatch, count: int, tail_mode: str
) -> None:
    from benchmarks.beam_search import measure_onerec_recall

    stats: dict[str, Any] = {
        "runner": "CudaGRModelRunnerV2",
        "prefill_graph_captured_shapes": [(4, 16)],
        "prefill_graph_captured_buckets": [16],
        "prefill_graph_full_dispatches": 0,
        "prefill_graph_piecewise_dispatches": 0,
        "prefill_graph_none_dispatches": 0,
    }
    batch_sizes: list[int] = []

    def predict(
        _llm: Any, _tokenizer: Any, rows: list[list[int]], _params: Any, *, diagnostics: list[Any]
    ) -> list[list[str]]:
        size = len(rows)
        batch_sizes.append(size)
        mode = "full" if size == 4 else tail_mode
        stats[f"prefill_graph_{mode}_dispatches"] += 1
        diagnostics.extend([[] for _ in rows])
        return [[f"prediction-{row[0]}"] for row in rows]

    monkeypatch.setattr(measure_onerec_recall, "infer_batch", predict)
    engine = SimpleNamespace(collective_rpc=lambda _method: [dict(stats)])
    llm = SimpleNamespace(llm_engine=engine)
    item = {
        "task": "video",
        "batches": list(batch_ranges(count, 4)),
        "sample_ids": list(range(count)),
        "token_rows": [[i] for i in range(count)],
        "dataset": {
            i: {"prompt": f"prompt-{i}", "ground_truth": f"truth-{i}"} for i in range(count)
        },
    }

    samples, diagnostics, _, graph = infer_recall_task(
        llm, None, item, None, 4, diagnostics_enabled=True
    )
    assert batch_sizes == {4: [4], 5: [4, 1], 6: [4, 2], 7: [4, 2, 1]}[count]
    assert list(samples) == list(range(count))
    assert [sample["generations"] for sample in samples.values()] == [
        [f"prediction-{i}"] for i in range(count)
    ]
    assert [sample["sample_id"] for sample in diagnostics] == [str(i) for i in range(count)]
    assert graph["expected_b4_replays"] == 1
    assert graph["dispatches"] == {
        "replay:4": 1,
        "fallback:4:piecewise": 0,
        "fallback:4:none": 0,
    }


@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.parametrize("count", [1, 2, 3])  # type: ignore[misc]
def test_recall_rejects_tail_only_before_inference(count: int) -> None:
    llm = Mock()
    item = {"batches": list(batch_ranges(count, 4))}
    with pytest.raises(ValueError, match="at least one full B=4 batch"):
        infer_recall_task(llm, None, item, None, 4, diagnostics_enabled=False)
    llm.llm_engine.collective_rpc.assert_not_called()
    llm.beam_search.assert_not_called()


@pytest.mark.l1  # type: ignore[misc]
def test_recall_rejects_full_batch_after_tail() -> None:
    llm = Mock()
    item = {"batches": [(0, 4), (4, 5), (5, 9)]}
    with pytest.raises(ValueError, match="full batches before tail batches"):
        infer_recall_task(llm, None, item, None, 4, diagnostics_enabled=False)
    llm.llm_engine.collective_rpc.assert_not_called()
    llm.beam_search.assert_not_called()


@pytest.mark.l1  # type: ignore[misc]
def test_recall_gr_config_preserves_calibrated_b4_capture(tmp_path: Path) -> None:
    from vllm_gr.config import gr_config_from_mapping

    baseline_path = get_baseline_path("beam_v1_recall_gpu.json")
    profile = json.loads(baseline_path.read_text(encoding="utf-8"))["graph_profile"]
    assert ",".join(map(str, RECALL_PREFILL_BUCKETS)) == profile["prefill_bucket_grid"]
    token_budget = 22808
    buckets = recall_prefill_buckets(token_budget)
    assert buckets[-2:] == [22528, 23040]
    assert recall_runtime_prefill_buckets(buckets, token_budget) == [*buckets[:-1], token_budget]
    assert recall_runtime_prefill_buckets([16, 4352], 8192) == [16, 4352]
    artifact = tmp_path / "catalog.safetensors"
    options = recall_gr_config(
        beam_width=128,
        batch_sizes=[1, 2, 4],
        buckets=buckets,
        artifact=artifact,
        artifact_digest="sha256:" + "a" * 64,
        tokenizer_digest="sha256:" + "b" * 64,
    )
    config = gr_config_from_mapping({"gr": options, "attention-config": {"backend": "CUSTOM"}})
    assert config.deployment.beam_batch_sizes == (1, 2, 4)
    assert config.deployment.candidate_width == config.deployment.beam_width == (128, 128, 128)
    assert str(config.deployment.prefill_kv_bound) == profile["prefill_kv_bound"]
    assert config.deployment.prefill_token_buckets == tuple(buckets)
    assert config.deployment.prefill_token_buckets[-1] >= token_budget
    assert config.constraint_config.table is not None
    assert config.constraint_config.table.path == str(artifact)
    assert config.constraint_config.table.max_top_k == 128


pytestmark = pytest.mark.cpu_test
