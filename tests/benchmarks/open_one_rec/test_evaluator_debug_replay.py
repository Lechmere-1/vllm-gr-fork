# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""The recommendation debug report must describe the predictions used to score the run."""

import json
import random
from pathlib import Path
from typing import Any

import pytest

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


def test_pid_debug_preserves_answer_iid_fallback(tmp_path: Path) -> None:
    mapping = {encode_sid(1, 2, 3): [{"iid": 19, "count": 1}]}
    (tmp_path / "sid2iid.json").write_text(json.dumps(mapping), encoding="utf-8")
    metadata = {"answer_pid": None, "answer_iid": "[19]"}
    samples = {
        "s": {"generations": [_FIRST], "metadata": metadata},
        "empty": {"generations": [], "metadata": metadata},
    }
    config = {
        "name": "product",
        "evaluation_config": {
            "evaluation_mode": "pid",
            "k_values": [1],
            "sid_to_pid_strategy": "most_popular_originally",
        },
    }
    evaluator = RecommendationEvaluator(
        samples,
        debug=True,
        predictions_dir=str(tmp_path),
        data_dir=str(tmp_path),
        task_config=config,
    )
    metrics, _ = evaluator.evaluate()
    assert metrics["pid_pass@1"] == 0.5
    debug = json.loads((tmp_path / "debug_pid.json").read_text(encoding="utf-8"))
    (row,) = debug["passed_samples"]
    assert row["ground_truth_pids"] == [19]
    assert debug["no_generation_samples"] == [{"sample_id": "empty", "ground_truth": [19]}]


def test_empty_product_debug_preserves_unparsable_labels(tmp_path: Path) -> None:
    (tmp_path / "sid2iid.json").write_text("{}", encoding="utf-8")
    samples = {"empty": {"generations": [], "metadata": {"answer_pid": "invalid"}}}
    config = {"name": "product", "evaluation_config": {"evaluation_mode": "pid", "k_values": [1]}}
    metrics, _ = RecommendationEvaluator(
        samples,
        debug=True,
        predictions_dir=str(tmp_path),
        data_dir=str(tmp_path),
        task_config=config,
    ).evaluate()
    assert metrics["pid_pass@1"] == 0.0
    debug = json.loads((tmp_path / "debug_pid.json").read_text(encoding="utf-8"))
    assert debug["no_generation_samples"] == [{"sample_id": "empty", "ground_truth": "invalid"}]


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
