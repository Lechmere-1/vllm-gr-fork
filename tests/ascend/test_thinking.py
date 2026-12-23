# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Ordinary generation must stay separate from Beam on the native runner."""

from types import SimpleNamespace

import pytest
import torch

pytestmark = [pytest.mark.l1, pytest.mark.cpu_test]


@pytest.mark.parametrize("temperature", [0.0, 0.6])  # type: ignore[misc]
def test_thinking_decodes_by_request_then_releases(temperature: float) -> None:
    from vllm import SamplingParams

    from vllm_gr.platforms.npu.model_runner import AscendModelRunner

    cfg = SimpleNamespace(additional_config={"ascend_gr": {"offline_thinking": True}})
    runner = AscendModelRunner(cfg, torch.device("cpu"))
    runner._weights_valid = True
    params = SamplingParams(temperature=temperature, top_p=0.95, top_k=1, seed=22)
    frame = SimpleNamespace(
        scheduled_new_reqs=[SimpleNamespace(req_id=i, sampling_params=params) for i in ("a", "b")],
        scheduled_spec_decode_tokens={},
        finished_req_ids=set(),
        total_num_scheduled_tokens=2,
    )
    seen: list[dict[str, int]] = []

    def step(frame: SimpleNamespace, *, decode_token_ids: dict[str, int]) -> SimpleNamespace:
        seen.append(dict(decode_token_ids))
        return SimpleNamespace(
            req_ids=("a", "b") if len(seen) == 1 else ("b", "a"),
            logits=torch.tensor([[0.0, 1.0, 4.0], [5.0, 0.0, 1.0]]),
        )

    runner.execute_step = step
    assert runner.execute_model(frame) is None
    with pytest.raises(RuntimeError, match="requires sampling"):
        runner.execute_model(frame)
    assert runner.sample_tokens().sampled_token_ids == [[2], [0]]
    frame.scheduled_new_reqs = []
    runner.execute_model(frame)
    assert runner.sample_tokens().req_ids == ["b", "a"]
    assert seen == [{}, {"a": 2, "b": 0}]
    assert runner.thinking.tokens == {"a": 0, "b": 2}
    frame.finished_req_ids = {"a", "b"}
    frame.total_num_scheduled_tokens = 0
    runner.execute_model(frame)
    assert not runner.thinking.rows and not runner.thinking.tokens


def test_beam_cleanup_is_not_a_thinking_step() -> None:
    from vllm_gr.platforms.npu.thinking import ThinkingSession

    calls: list[set[str]] = []
    runner = SimpleNamespace(beam_execution=SimpleNamespace(cancel_finished=calls.append))
    frame = SimpleNamespace(total_num_scheduled_tokens=0, finished_req_ids={"finished"})
    assert ThinkingSession().execute(runner, frame).req_ids == []
    assert calls == [{"finished"}]


def test_unsupported_sampling_fails_before_forward() -> None:
    from vllm import SamplingParams

    from vllm_gr.platforms.npu.thinking import ThinkingSession

    runner = SimpleNamespace(beam_execution=None)
    req = SimpleNamespace(req_id="a", sampling_params=SamplingParams(logprobs=1))
    frame = SimpleNamespace(
        total_num_scheduled_tokens=1, scheduled_spec_decode_tokens={}, scheduled_new_reqs=[req]
    )
    with pytest.raises(NotImplementedError, match="Offline thinking"):
        ThinkingSession().execute(runner, frame)
