# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Single-rank full-vocabulary sampling for the offline thinking example."""

from __future__ import annotations

from collections import deque
from typing import TYPE_CHECKING

import torch
from vllm.v1.outputs import ModelRunnerOutput

from vllm_gr.platforms.errors import GRDeviceRequestError

from .admission import validate_ordinary_request

if TYPE_CHECKING:
    from vllm import SamplingParams


class _SeededSampler:
    """Keep only draws the scheduler can still discard on a forced reset."""

    def __init__(self, seed: int, max_in_flight: int):
        self.generator = torch.Generator().manual_seed(seed)
        self.draws = 0
        self.history: deque[torch.Tensor] = deque(maxlen=max_in_flight)

    def resume(self, committed: int) -> None:
        # Normal preemption preserves all draws. A reset may discard the tail.
        if not 0 <= self.draws - committed <= len(self.history):
            raise RuntimeError("Thinking RNG state does not match the resumed request")
        while self.draws > committed:
            self.generator.set_state(self.history.pop())
            self.draws -= 1

    def before_draw(self) -> torch.Generator:
        self.history.append(self.generator.get_state())
        self.draws += 1
        return self.generator


class ThinkingSession:
    def __init__(self, max_in_flight: int = 1):
        self.max_in_flight = max_in_flight
        self.rows: dict[str, tuple[SamplingParams, _SeededSampler | None]] = {}
        self.tokens: dict[str, int] = {}
        self.preempted: set[str] = set()
        self.pending = None

    def release_requests(self, runner, frame):
        for rid in frame.preempted_req_ids or ():
            if rid in self.rows:
                # vLLM frees the blocks and re-sends the full token history.
                # The next sample must continue the same per-request RNG stream.
                self.preempted.add(rid)
                self.tokens.pop(rid, None)
                runner.requests.pop(rid, None)
        for rid in frame.finished_req_ids:
            self.preempted.discard(rid)
            if self.rows.pop(rid, None) is not None:
                self.tokens.pop(rid, None)
                runner.requests.pop(rid, None)

    def execute(self, runner, frame):
        if self.pending is not None:
            raise RuntimeError("Thinking requires sampling before the next step")
        if not frame.total_num_scheduled_tokens:
            if runner.beam_execution is not None:
                runner.beam_execution.cancel_finished(frame.finished_req_ids)
            return ModelRunnerOutput(req_ids=[])
        if runner.beam_execution is not None:
            runner.beam_execution.assert_drained()
        if frame.scheduled_spec_decode_tokens:
            raise NotImplementedError("Offline thinking does not support speculative decoding")
        new = {}
        for req in frame.scheduled_new_reqs:
            try:
                validate_ordinary_request(req)
            except GRDeviceRequestError as exc:
                raise NotImplementedError(str(exc)) from exc
            params = req.sampling_params
            sampler = None
            if req.req_id in self.preempted:
                sampler = self.rows[req.req_id][1]
                if sampler is not None:
                    sampler.resume(len(req.prefill_token_ids) - len(req.prompt_token_ids))
            elif params.temperature != 0 and params.seed is not None:
                sampler = _SeededSampler(params.seed, self.max_in_flight)
            new[req.req_id] = (params, sampler)
        # No stage projection: ordinary generation must see the full LM head.
        self.pending = runner.execute_step(
            frame, decode_token_ids=self.tokens, resumed_req_ids=self.preempted
        )
        self.rows.update(new)
        self.preempted.difference_update(new)

    def sample(self, grammar_output):
        if grammar_output is not None:
            raise NotImplementedError("Offline thinking does not support structured outputs")
        step = self.pending
        self.pending = None
        assert step is not None and step.logits is not None
        rows = [self.rows[rid] for rid in step.req_ids]
        if all(p.temperature == 0 for p, _ in rows):
            ids = step.logits.argmax(dim=-1).tolist()
        else:
            ids = [
                _sample(row, p, sampler)
                for row, (p, sampler) in zip(step.logits.float().cpu(), rows, strict=True)
            ]
        self.tokens.update(zip(step.req_ids, ids, strict=True))
        return ModelRunnerOutput(req_ids=list(step.req_ids), sampled_token_ids=[[i] for i in ids])


class ThinkingStageAdapter:
    """Keep ordinary sampling state local to one runner, delegating Beam to GR."""

    def __init__(self, beam_adapter, max_in_flight: int):
        self.beam_adapter = beam_adapter
        self.thinking = ThinkingSession(max_in_flight)

    def initialize(self, runner):
        return self.beam_adapter.initialize(runner)

    def graph_status(self, runner):
        return self.beam_adapter.graph_status(runner)

    def execute_model(self, runner, scheduler_output):
        from vllm_gr.v1.worker.gr_execution import classify_frame

        self.thinking.release_requests(runner, scheduler_output)
        if classify_frame(scheduler_output) == "ordinary":
            return self.thinking.execute(runner, scheduler_output)
        if self.thinking.pending is not None:
            raise RuntimeError("Thinking must finish sampling before Beam")
        return self.beam_adapter.execute_model(runner, scheduler_output)

    def sample_tokens(self, runner, grammar_output):
        if self.thinking.pending is not None:
            return self.thinking.sample(grammar_output)
        return self.beam_adapter.sample_tokens(runner, grammar_output)


def _sample(row, params, sampler):
    from vllm.v1.sample.ops.topk_topp_sampler import apply_top_k_top_p_pytorch

    if params.temperature == 0:
        return int(row.argmax())
    k = torch.tensor([params.top_k]) if 0 < params.top_k < row.numel() else None
    p = torch.tensor([params.top_p]) if params.top_p < 1 else None
    # Rows are already on the CPU, so top-k alone can skip the full vocabulary sort.
    filtered = apply_top_k_top_p_pytorch(
        row[None, :] / params.temperature, k, p, allow_cpu_sync=True
    )
    generator = sampler.before_draw() if sampler is not None else None
    return int(torch.multinomial(filtered.softmax(-1), 1, generator=generator).item())
