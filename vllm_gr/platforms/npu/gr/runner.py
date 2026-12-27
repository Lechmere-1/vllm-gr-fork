# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Adapt GR scheduler frames and keep sampling paired with the owning stage."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Protocol

from . import output
from .beam.runner import AscendBeamExecution
from .config import resolve_options
from .sid_vocab import parse_sid_vocab

if TYPE_CHECKING:
    from vllm_ascend_native.worker.model_runner import BeamSession


class GRRunner(Protocol):
    """State used by the GR adapter on the worker's single native runner."""

    vllm_config: Any

    @property
    def beam_execution(self) -> BeamSession | None: ...
    @property
    def model_config(self) -> Any: ...
    def get_model(self) -> Any: ...
    def initialize_beam(self, settings, options, *, output_handler, sid_token_ids): ...
    def empty_output(self): ...
    def graph_status(self): ...


def initialize(runner: GRRunner) -> None:
    """Resolve model-dependent options before allocating Beam resources."""
    from vllm_gr.config import GRConfig
    from vllm_gr.v1.worker.runner import initialize_gr_attention

    gr = GRConfig.from_vllm_config(runner.vllm_config)
    if gr.beam_max_width is not None:
        options = resolve_options(runner.vllm_config, model=runner.get_model())
        sid_token_ids = None
        if gr.beam_sid_stage_vocab:
            from vllm.tokenizers import get_tokenizer

            model = runner.model_config
            tokenizer = get_tokenizer(
                model.tokenizer,
                tokenizer_mode=model.tokenizer_mode,
                trust_remote_code=model.trust_remote_code,
                revision=model.tokenizer_revision,
            )
            sid_token_ids = parse_sid_vocab(tokenizer.get_vocab(), model.get_vocab_size())
        runner.initialize_beam(gr, options, output_handler=output, sid_token_ids=sid_token_ids)
    initialize_gr_attention(runner)


def execute_model(runner: GRRunner, scheduler_output):
    from vllm_gr.v1.worker.gr_execution import classify_frame
    from vllm_gr.v1.worker.runner import require_gr_runner

    execution = runner.beam_execution
    if not isinstance(execution, AscendBeamExecution):
        raise NotImplementedError("Ascend GR does not implement ordinary LLM sampling")
    require_gr_runner(runner)
    kind = classify_frame(scheduler_output)
    if kind == "retirement":
        return execution.retire(scheduler_output)
    if kind == "beam":
        if execution.pending_stage_sample is not False:
            raise RuntimeError("GR sampling must consume the preceding stage")
        try:
            result = execution.execute(scheduler_output)
        except Exception as error:
            execution.pending_stage_sample = error
            raise
        if result is None:
            execution.pending_stage_sample = True
        return result
    if scheduler_output.total_num_scheduled_tokens:
        raise NotImplementedError("Ascend GR does not execute ordinary LLM requests")
    execution.cancel_finished(scheduler_output.finished_req_ids)
    return runner.empty_output()


def sample_tokens(runner: GRRunner, grammar_output):
    execution = runner.beam_execution
    if not isinstance(execution, AscendBeamExecution) or execution.pending_stage_sample is False:
        raise RuntimeError("No pending GR sampling stage")
    pending = execution.pending_stage_sample
    execution.pending_stage_sample = False
    if isinstance(pending, Exception):
        raise pending
    if grammar_output is not None:
        raise NotImplementedError("Ascend GR does not support structured outputs")
    return execution.sample()


def graph_status(runner: GRRunner):
    status = runner.graph_status()
    shapes = status.get("decode_shapes", [])
    return {
        "full_dispatches": 0,
        "fallbacks": 0,
        **status,
        "captured": shapes,
        "captured_shapes": shapes,
        "fallback": {},
    }
