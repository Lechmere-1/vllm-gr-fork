# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Single-rank full-vocabulary sampling for the offline thinking example."""

from __future__ import annotations

import torch
from vllm.v1.outputs import ModelRunnerOutput


class ThinkingSession:
    def __init__(self):
        self.rows = {}
        self.tokens = {}
        self.pending = None

    def discard(self, runner, finished):
        for rid in finished:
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
            params = req.sampling_params
            if (
                params is None
                or params.n != 1
                or params.logprobs is not None
                or params.prompt_logprobs is not None
                or params.min_tokens
                or params.presence_penalty
                or params.frequency_penalty
                or params.repetition_penalty != 1
                or params.min_p
                or params.logit_bias
                or params.allowed_token_ids is not None
                or params.bad_words
                or params.structured_outputs is not None
            ):
                raise NotImplementedError(
                    "Offline thinking supports temperature, top-k and top-p sampling"
                )
            generator = None if params.seed is None else torch.Generator().manual_seed(params.seed)
            new[req.req_id] = (params, generator)
        # No stage projection: ordinary generation must see the full LM head.
        self.pending = runner.execute_step(frame, decode_token_ids=self.tokens)
        self.rows.update(new)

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
                _sample(row, p, rng)
                for row, (p, rng) in zip(step.logits.float().cpu(), rows, strict=True)
            ]
        self.tokens.update(zip(step.req_ids, ids, strict=True))
        return ModelRunnerOutput(req_ids=list(step.req_ids), sampled_token_ids=[[i] for i in ids])


def _sample(row, params, generator):
    from vllm.v1.sample.ops.topk_topp_sampler import apply_top_k_top_p_pytorch

    if params.temperature == 0:
        return int(row.argmax())
    k = torch.tensor([params.top_k]) if 0 < params.top_k < row.numel() else None
    p = torch.tensor([params.top_p]) if params.top_p < 1 else None
    filtered = apply_top_k_top_p_pytorch(row[None, :] / params.temperature, k, p)
    return int(torch.multinomial(filtered.softmax(-1), 1, generator=generator).item())
