# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Warm the admitted Beam postprocessing shapes before KV memory budgeting."""

from __future__ import annotations

import torch

from vllm_gr.config import resolve_candidate_width
from vllm_gr.config.beam_widths import request_width_schedules, stage_candidate_width
from vllm_gr.constraints.backend import ConstraintMetadata, ConstraintOutput
from vllm_gr.constraints.versioned_table import current_backend
from vllm_gr.v1.beam.admission import beam_execution_batch_limit

from ..beam_state import BeamState, advance_beams
from ..candidates import select_sid_stage_candidates, select_unconstrained_candidates
from .xllm_beam import select_xllm_beams, supports_xllm_beam


def _warmup_shapes(gr, scheduler, workspace):
    deployment = gr.deployment
    budget = scheduler.max_num_batched_tokens
    batches = tuple(
        b
        for b in deployment.beam_batch_sizes
        if b <= min(workspace.max_batch_size, beam_execution_batch_limit(scheduler), budget)
    )
    if not batches:
        return
    schedules = set()
    widths = deployment.beam_width
    dynamic, per_parent = request_width_schedules(widths, deployment.candidate_width)
    steps = gr.beam_max_decode_steps
    if widths is None:
        width = min(gr.beam_max_width, resolve_candidate_width(gr))
        widths = candidates = (width,) * steps
    else:
        candidates = tuple(
            stage_candidate_width(w, gr.beam_candidate_width, per_parent, stage)
            for stage, w in enumerate(widths)
        )
        if dynamic is None and per_parent is None and steps > len(widths):
            schedules.add((widths, candidates))
            widths, candidates = (widths[0],) * steps, (candidates[0],) * steps

    schedules.add((widths, candidates))
    # Clip the validated pair together. This preserves K[0] == W[0] and
    # W[i] <= W[i-1] * K[i] even when the original schedule grows.
    for batch in batches:
        limit = budget // batch
        if max(widths[:-1], default=1) > limit:
            schedules.add(
                (tuple(min(w, limit) for w in widths), tuple(min(k, limit) for k in candidates))
            )

    for batch in batches:
        for widths, candidates in sorted(schedules):
            if batch * max(widths[:-1], default=1) <= budget:
                yield batch, widths, candidates


@torch.inference_mode()
def warmup_beam_ops(runner) -> None:
    execution = runner.beam_execution
    workspace = runner.beam_workspace
    if execution is None or workspace is None:
        return
    gr = execution.gr_config
    scheduler = runner.vllm_config.scheduler_config
    if runner.candidate_workspace is None:
        _profile_constraint_selection(runner, current_backend(execution.constraint_backend))
    for batch, widths, candidate_widths in _warmup_shapes(gr, scheduler, workspace):
        _warmup_shape(runner, batch, widths, candidate_widths)
    runner.synchronize()


def _profile_constraint_selection(runner, backend) -> None:
    # Readiness only checks a few rows. A single root can hold the entire
    # Decode batch, keeping the BF16 logits and their FP32 copy alive together.
    model = runner.vllm_config.model_config
    rows = backend.info.max_rows
    prefixes = torch.zeros((rows, 3), dtype=torch.int32, device=runner.device)
    temperatures = torch.ones(1, dtype=torch.float32, device=runner.device)
    k = resolve_candidate_width(runner.beam_execution.gr_config)
    metadata = ConstraintMetadata(prefixes, temperatures, 0, k)
    # Online Trie replacement can widen the projection or restore the full
    # LM head. Profile that upper bound as well as the active compact path.
    shapes = [(model.get_vocab_size(), model.head_dtype or model.dtype)]
    projection = backend.stage_projection
    if projection is not None:
        shapes.append((projection.vocab_size, projection.dtype))
    for vocab, dtype in shapes:
        logits = torch.zeros((rows, vocab), dtype=dtype, device=runner.device)
        backend.select_for_rows(logits, metadata, (0,) * rows)
        if getattr(runner.beam_execution.gr_config, "enable_sid_exclusions", False):
            backend.profile_exclusions(logits, metadata, runner.beam_workspace.max_batch_size)
        del logits


def _warmup_shape(runner, batch, widths, candidate_widths) -> None:
    execution = runner.beam_execution
    workspace = runner.beam_workspace
    deployment = execution.gr_config.deployment

    model = runner.vllm_config.model_config
    device = runner.device
    dtype = getattr(model, "head_dtype", None) or model.dtype
    sid_vocab = execution.sid_vocab
    projection = execution.projection
    if projection is not None:
        dtype = projection.dtype
    temperatures = torch.ones(1, dtype=torch.float32, device=device)
    state: BeamState | None = None
    for stage, (retained, candidates) in enumerate(zip(widths, candidate_widths, strict=True)):
        input_width = 1 if state is None else state.width
        rows = batch * input_width
        logits = None
        if runner.candidate_workspace is None:
            # The full-capacity constraint selection was profiled once above.
            selected = ConstraintOutput(
                torch.zeros((rows, candidates), dtype=torch.int32, device=device),
                torch.zeros((rows, candidates), dtype=torch.float32, device=device),
                torch.ones((rows, candidates), dtype=torch.bool, device=device),
            )
        else:
            vocab_size = model.get_vocab_size()
            if sid_vocab is not None:
                vocab_size = (
                    sid_vocab.vocab_size if projection is not None else sid_vocab.full_vocab_size
                )
            logits = torch.zeros((rows, vocab_size), dtype=dtype, device=device)
            if sid_vocab is None:
                selected = select_unconstrained_candidates(
                    logits, temperatures, candidates, workspace=runner.candidate_workspace
                )
            else:
                selected = select_sid_stage_candidates(
                    logits,
                    temperatures,
                    candidates,
                    stage,
                    sid_vocab,
                    compact_logits=projection is not None,
                    workspace=runner.candidate_workspace,
                )
        is_last = stage == len(widths) - 1
        if (
            state is not None
            and device.type == "npu"
            and supports_xllm_beam(
                execution.gr_config,
                batch,
                input_width,
                candidates,
                widths,
                deployment.candidate_width if widths == deployment.beam_width else candidate_widths,
                min(deployment.result_width or widths[-1], widths[-1]),
                is_last=is_last,
                suffix_shape=(
                    model.hf_config.num_key_value_heads,
                    len(widths) - 1,
                    model.hf_config.head_dim,
                ),
            )
        ):
            state = select_xllm_beams(
                state,
                selected.token_ids,
                selected.logprobs,
                selected.valid_mask,
                is_last=is_last,
            ).state
        else:
            state, _ = advance_beams(
                state,
                selected.token_ids,
                selected.logprobs,
                selected.valid_mask,
                batch_size=batch,
                output_width=retained,
                workspace=workspace,
            )
        del logits
