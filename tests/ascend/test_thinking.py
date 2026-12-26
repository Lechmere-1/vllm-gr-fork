# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Ordinary generation must stay separate from Beam on the native runner."""

from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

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
        preempted_req_ids=set(),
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


@pytest.mark.parametrize("cached_prefix", [0, 128])  # type: ignore[misc]
def test_thinking_preemption_preserves_seeded_output(cached_prefix: int) -> None:
    from vllm import SamplingParams

    from vllm_gr.platforms.npu.model_runner import AscendModelRunner

    prompt = list(range(128))

    def new(rid: str, blocks: list[int], history: list[int], start: int = 0) -> SimpleNamespace:
        return SimpleNamespace(
            req_id=rid,
            sampling_params=SamplingParams(temperature=1.0, seed=22),
            prompt_token_ids=prompt,
            prefill_token_ids=prompt + history,
            block_ids=(blocks,),
            num_computed_tokens=start,
            replay_start=0,
        )

    def run(preempt: bool) -> list[int]:
        cfg = SimpleNamespace(additional_config={"ascend_gr": {"offline_thinking": True}})
        runner = AscendModelRunner(cfg, torch.device("cpu"))
        runner._weights_valid = True
        runner.kv_cache = SimpleNamespace(block_size=128, num_blocks=6)
        output: list[int] = []

        def step(frame: SimpleNamespace, *, decode_token_ids: dict[str, int]) -> SimpleNamespace:
            runner.requests, batch = runner.prepare_inputs(frame, decode_token_ids=decode_token_ids)
            if frame.scheduled_new_reqs and output:
                assert batch.token_ids == tuple(prompt[cached_prefix:] + output)
                assert batch.positions == tuple(range(cached_prefix, 129))
                assert batch.block_tables == ((3, 4),)
            return SimpleNamespace(
                req_ids=batch.req_ids, logits=torch.zeros(len(batch.req_ids), 64)
            )

        runner.execute_step = step

        def advance(
            new_reqs: tuple[SimpleNamespace, ...] = (),
            cached: tuple[str, ...] = (),
            finished: tuple[str, ...] = (),
            evicted: tuple[str, ...] = (),
        ) -> None:
            counts = {r.req_id: len(r.prefill_token_ids) - r.num_computed_tokens for r in new_reqs}
            counts.update(dict.fromkeys(cached, 1))
            frame = SimpleNamespace(
                scheduled_new_reqs=new_reqs,
                scheduled_cached_reqs=SimpleNamespace(
                    req_ids=cached,
                    new_block_ids=[None] * len(cached),
                    num_computed_tokens=[runner.requests[r].computed_tokens for r in cached],
                ),
                scheduled_spec_decode_tokens={},
                num_scheduled_tokens=counts,
                total_num_scheduled_tokens=sum(counts.values()),
                finished_req_ids=set(finished),
                preempted_req_ids=set(evicted),
            )
            runner.execute_model(frame)
            if "b" in counts:
                result = runner.sample_tokens()
                output.append(result.sampled_token_ids[result.req_ids.index("b")][0])
            elif counts:
                runner.sample_tokens()

        advance((new("a", [0, 1], []), new("b", [2, 5], [])))
        if preempt:
            advance(cached=("a",), evicted=("b",))
            assert "b" not in runner.requests and "b" not in runner.thinking.tokens
            advance((new("b", [3, 4], output, cached_prefix),), finished=("a",))
        else:
            advance(cached=("a", "b"))
        advance(cached=("b",), finished=() if preempt else ("a",))
        advance(finished=("b",))
        assert not runner.requests and not runner.thinking.rows and not runner.thinking.preempted
        return output

    assert run(preempt=True) == run(preempt=False)


def test_beam_cleanup_is_not_a_thinking_step() -> None:
    from vllm_gr.platforms.npu.thinking import ThinkingSession

    calls: list[set[str]] = []
    runner = SimpleNamespace(beam_execution=SimpleNamespace(cancel_finished=calls.append))
    frame = SimpleNamespace(total_num_scheduled_tokens=0, finished_req_ids={"finished"})
    assert ThinkingSession().execute(runner, frame).req_ids == []
    assert calls == [{"finished"}]


@pytest.mark.parametrize(  # type: ignore[misc]
    "options",
    [
        {"logprobs": 1},
        {"prompt_logprobs": 1},
        {"logprob_token_ids": [1]},
        {"prompt_logprob_token_ids": [[1]]},
    ],
)
def test_unsupported_sampling_fails_before_forward(options: dict[str, Any]) -> None:
    from vllm import SamplingParams

    from vllm_gr.platforms.npu.thinking import ThinkingSession

    runner = SimpleNamespace(beam_execution=None, execute_step=Mock())
    req = SimpleNamespace(req_id="a", sampling_params=SamplingParams(**options))
    frame = SimpleNamespace(
        total_num_scheduled_tokens=1, scheduled_spec_decode_tokens={}, scheduled_new_reqs=[req]
    )
    with pytest.raises(NotImplementedError, match="Offline thinking"):
        ThinkingSession().execute(runner, frame)
    runner.execute_step.assert_not_called()
