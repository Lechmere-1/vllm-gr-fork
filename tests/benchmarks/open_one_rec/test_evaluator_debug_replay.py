# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""The recommendation debug report must describe the predictions used to score the run."""

import json
import random
from pathlib import Path
from typing import Any, NoReturn
from unittest.mock import Mock

import pandas as pd
import pytest

from benchmarks.open_one_rec.open_one_rec_loader import DataLoaderWrapper
from benchmarks.open_one_rec.tasks.recommendation.evaluator import (
    RecommendationEvaluator,
)
from benchmarks.open_one_rec.tasks.recommendation.utils import (
    extract_id_from_generation,
)
from benchmarks.open_one_rec.tasks.recommendation.utils_by_pid import encode_sid

pytestmark = [pytest.mark.cpu_test, pytest.mark.l1]

_FIRST = "<|sid_begin|><s_a_1><s_b_2><s_c_3><|sid_end|>"
_SECOND = "<|sid_begin|><s_a_1><s_b_2><s_c_4><|sid_end|>"


@pytest.mark.parametrize(  # type: ignore[misc]
    "strategy", ["random", "most_popular_after_downsampling"]
)
def test_pid_debug_reports_scored_predictions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, strategy: str
) -> None:
    mapping = {
        encode_sid(1, 2, last): [{"pid": pid, "count_after_downsample": 1} for pid in (42, 43)]
        for last in (3, 4)
    }
    (tmp_path / "sid2pid.json").write_text(json.dumps(mapping), encoding="utf-8")
    samples = {
        str(i): {"generations": [_FIRST, _SECOND], "metadata": {"answer_pid": [42]}}
        for i in range(4)
    }
    config = {
        "name": "video",
        "evaluation_config": {
            "evaluation_mode": "pid",
            "k_values": [1, 2],
            "sid_to_pid_strategy": strategy,
        },
    }
    draws: list[int] = []

    def choose(values: list[int]) -> int:
        # Alternate hits and misses every two draws (one sample).
        winner = values[(len(draws) // 2) % len(values)]
        draws.append(winner)
        return winner

    monkeypatch.setattr(random, "choice", choose)

    kwargs: dict[str, Any] = {
        "predictions_dir": str(tmp_path),
        "data_dir": str(tmp_path),
        "task_config": config,
        "overwrite": True,
    }
    plain = RecommendationEvaluator(samples, debug=False, **kwargs).evaluate()
    expected_draws = draws.copy()
    draws.clear()
    metrics, predictions = RecommendationEvaluator(samples, debug=True, **kwargs).evaluate()

    assert metrics["pid_pass@1"] == 0.5
    assert (metrics, predictions) == plain
    assert draws == expected_draws
    debug = json.loads((tmp_path / "debug_pid.json").read_text(encoding="utf-8"))
    rows = debug["passed_samples"] + debug["failed_samples"]
    assert len(rows) == len(samples)
    for row in rows:
        assert row["top_10_generations"] == predictions[row["sample_id"]]["pid_generations"]


@pytest.mark.parametrize("iids", ["[19]", [19]], ids=["json", "list"])  # type: ignore[misc]
def test_pid_debug_preserves_answer_iid_fallback(tmp_path: Path, iids: str | list[int]) -> None:
    source = tmp_path / "product" / "product_test.parquet"
    source.parent.mkdir()
    row = {
        "messages": json.dumps([{"role": "user", "content": "recommend"}]),
        "metadata": {"answer": _FIRST, "answer_pid": None, "answer_iid": iids},
    }
    pd.DataFrame([row, row]).to_parquet(source, index=False)
    tokenizer = Mock()
    tokenizer.apply_chat_template.return_value = "prompt"
    samples = DataLoaderWrapper(tokenizer=tokenizer, data_dir=str(tmp_path)).load_data("product")
    samples["0"]["generations"] = []
    samples["1"]["generations"] = [_FIRST]
    mapping = {encode_sid(1, 2, 3): [{"iid": 19, "count": 1}]}
    (tmp_path / "sid2iid.json").write_text(json.dumps(mapping), encoding="utf-8")
    kwargs: dict[str, Any] = {
        "predictions_dir": str(tmp_path),
        "data_dir": str(tmp_path),
        "task_config": {
            "name": "product",
            "evaluation_config": {
                "evaluation_mode": "pid",
                "k_values": [1],
                "sid_to_pid_strategy": "most_popular_originally",
            },
        },
        "overwrite": True,
    }
    plain = RecommendationEvaluator(samples, debug=False, **kwargs).evaluate()
    metrics, predictions = RecommendationEvaluator(samples, debug=True, **kwargs).evaluate()
    assert (metrics, predictions) == plain
    assert metrics["pid_pass@1"] == 0.5
    debug = json.loads((tmp_path / "debug_pid.json").read_text(encoding="utf-8"))
    assert debug["no_generation_samples"] == [{"sample_id": "0", "ground_truth": [19]}]
    (passed,) = debug["passed_samples"]
    assert passed["ground_truth_pids"] == [19]


@pytest.mark.parametrize(  # type: ignore[misc]
    "label", ["invalid", "NaN", "[NaN]", "[true]", "[19.0]", "19"]
)
def test_empty_product_debug_preserves_unparsable_labels(tmp_path: Path, label: str) -> None:
    (tmp_path / "sid2iid.json").write_text("{}", encoding="utf-8")
    samples = {"empty": {"generations": [], "metadata": {"answer_pid": label}}}
    config = {"name": "product", "evaluation_config": {"evaluation_mode": "pid", "k_values": [1]}}
    metrics, _ = RecommendationEvaluator(
        samples,
        debug=True,
        predictions_dir=str(tmp_path),
        data_dir=str(tmp_path),
        task_config=config,
    ).evaluate()
    assert metrics["pid_pass@1"] == 0.0

    def reject_constant(value: str) -> NoReturn:
        raise ValueError(f"Nonstandard JSON constant: {value}")

    debug = json.loads(
        (tmp_path / "debug_pid.json").read_text(encoding="utf-8"), parse_constant=reject_constant
    )
    assert debug["no_generation_samples"] == [{"sample_id": "empty", "ground_truth": label}]


def test_scored_product_still_rejects_malformed_labels(tmp_path: Path) -> None:
    (tmp_path / "sid2iid.json").write_text("{}", encoding="utf-8")
    samples = {"s": {"generations": [_FIRST], "metadata": {"answer_pid": "invalid"}}}
    config = {"name": "product", "evaluation_config": {"evaluation_mode": "pid", "k_values": [1]}}
    with pytest.raises(json.JSONDecodeError):
        RecommendationEvaluator(samples, data_dir=str(tmp_path), task_config=config).evaluate()


def test_sid_debug_uses_the_ranked_unique_generations(tmp_path: Path) -> None:
    samples = {
        "sample": {
            "generations": [_FIRST, _SECOND, _SECOND],
            "logprobs": [-2.0, -1.0, -3.0],
            "ground_truth": _SECOND,
        }
    }
    config = {
        "name": "video",
        "evaluation_config": {
            "evaluation_mode": "sid",
            "k_values": [1],
            "select_k": "top_k_by_logprobs",
        },
    }
    metrics, _ = RecommendationEvaluator(
        samples, debug=True, predictions_dir=str(tmp_path), task_config=config
    ).evaluate()
    assert metrics["pass@1"] == 1.0
    report = json.loads((tmp_path / "debug.json").read_text(encoding="utf-8"))
    (row,) = report["passed_samples"]
    assert row["top_10_generations"] == [extract_id_from_generation(x) for x in (_SECOND, _FIRST)]
