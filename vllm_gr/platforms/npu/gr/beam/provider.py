# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Translate GR settings and bind a single Beam session to the native runner."""

from __future__ import annotations

from collections.abc import Callable
from functools import partial
from typing import TYPE_CHECKING

from vllm_gr.v1.worker.model_runner_contracts import UserKVGraphReplayRejected

from ..options import beam_capacity, candidate_capacity

replay_error: type[Exception] = UserKVGraphReplayRejected

if TYPE_CHECKING:
    from .runner import SuffixMemoryBudget


def close_attention(runner):
    from vllm_gr.v1.worker.runner import close_gr_attention

    close_gr_attention(runner)


def prepare_warmup(runner) -> Callable[[], None]:
    from .warmup import reserve_exclusion_index, warmup_beam_ops

    return partial(warmup_beam_ops, runner, index=reserve_exclusion_index(runner))


def initialize_beam(runner, gr, options, *, output_handler, sid_token_ids):
    from vllm_gr.config.models import runtime_constraint_table
    from vllm_gr.constraints.loader import load_constraint_backend
    from vllm_gr.v1.worker.hot_update import versioned_constraint_table

    from .runner import AscendBeamExecution, prepare_constraint_backend

    assert gr.beam_max_width is not None
    model = runner.vllm_config.model_config
    batch, rows = beam_capacity(gr, runner.vllm_config.scheduler_config)
    table = runtime_constraint_table(gr)
    versioned_table = None
    if table is not None and table.enabled:
        from .warmup import validate_constraint_activation

        # The runner owns the raw backend for cleanup if preparation fails.
        runner.constraint_backend = load_constraint_backend(
            table,
            device=runner.device,
            vocab_size=model.get_vocab_size(),
            dtype=model.dtype,
            max_rows=rows,
        )
        # Keep the startup bound across reloads, including after a narrower Trie.
        max_refill_degree = (
            runner.constraint_backend.info.table_metadata.max_prefix2_degree
            if getattr(gr, "enable_sid_exclusions", False) and runner.constraint_backend is not None
            else None
        )
        versioned_table = versioned_constraint_table(
            runner,
            runner.constraint_backend,
            prepare_backend=lambda runner, backend: prepare_constraint_backend(
                runner,
                backend,
                stage_lm_head=bool(options.get("stage_lm_head")),
                max_refill_degree=max_refill_degree,
            ),
            validate_activation=validate_constraint_activation,
        )
        runner.constraint_backend = versioned_table
    runner.beam_execution = AscendBeamExecution(
        runner,
        gr,
        options,
        versioned_table,
        sid_token_ids=sid_token_ids,
        output_handler=output_handler,
    )
    candidate_vocab = None
    if versioned_table is None:
        sid_vocab = runner.beam_execution.sid_vocab
        candidate_vocab = (
            model.get_vocab_size()
            if sid_vocab is None
            else max(ids.numel() for ids in sid_vocab.stage_token_ids)
        )
    runner.initialize_postprocessing_workspace(
        candidate_vocab,
        batch=batch,
        rows=rows,
        width=gr.beam_max_width,
        candidates=candidate_capacity(gr),
        steps=gr.beam_max_decode_steps,
    )
    if not model.enforce_eager:
        from ..graph import build_graph_manager

        runner.graph_manager = build_graph_manager(
            runner, gr, options, constrained=versioned_table is not None
        )


def profile_constraint_prefill(runner, backend) -> None:
    """Check eager Prefill with the incoming and retained weights resident."""
    from vllm_gr.config.models import CONSTRAINT_TABLE_MAX_DECODE_STEPS
    from vllm_gr.v1.beam.admission import beam_execution_batch_limit

    assert runner.beam_execution is not None
    scheduler = runner.vllm_config.scheduler_config
    # Admission reserves the full SID depth and schedules Prefill in one frame.
    prompt_limit = runner.model_config.max_model_len - CONSTRAINT_TABLE_MAX_DECODE_STEPS
    budget = scheduler.max_num_batched_tokens
    scheduled = getattr(scheduler, "max_num_scheduled_tokens", None)
    if scheduled:
        budget = min(budget, scheduled)
    limit = min(beam_execution_batch_limit(scheduler), budget)
    sizes = runner.beam_execution.gr_config.deployment.beam_batch_sizes
    batch = max((size for size in sizes if size <= limit), default=0)
    if not batch or prompt_limit <= 0:
        return
    total = min(budget, prompt_limit * batch)
    projection = backend.stage_projection
    runner._profile_tokens(
        total,
        batch=batch,
        logits_projection=(
            None if projection is None else lambda hidden: projection.compute_logits(hidden, 0)
        ),
    )


def profile_constraint_decode(runner, budget: SuffixMemoryBudget) -> None:
    """Check eager Decode with the suffix bank and any reorder scratch live."""
    from vllm_gr.config.models import CONSTRAINT_TABLE_MAX_DECODE_STEPS

    history = budget.history
    prefix = runner.model_config.max_model_len - CONSTRAINT_TABLE_MAX_DECODE_STEPS
    if prefix < 1:
        return
    graph = runner.graph_manager
    for (stage, batch), profiles in budget.shapes.items():
        if not stage:
            continue
        for profile in profiles:
            width = profile.width
            if graph is not None and graph.decode_bank(batch, width, history) is not None:
                continue
            runner._profile_decode_shape(
                batch, width, history, stage - 1, prefix, profile.selection
            )
