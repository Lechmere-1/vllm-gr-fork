# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Warm the admitted Beam postprocessing shapes before KV memory budgeting."""

from __future__ import annotations

import torch

from vllm_ascend_native.beam.state import BeamState, advance_beams
from vllm_ascend_native.ops.xllm.beam import select_xllm_beams, supports_xllm_beam
from vllm_gr.config import resolve_candidate_width
from vllm_gr.config.beam_widths import request_width_schedules, stage_candidate_width
from vllm_gr.config.models import CONSTRAINT_TABLE_MAX_DECODE_STEPS
from vllm_gr.constraints.backend import ConstraintMetadata, ConstraintOutput
from vllm_gr.constraints.versioned_table import current_backend
from vllm_gr.platforms.npu.gr.options import beam_capacity, candidate_capacity
from vllm_gr.v1.beam.admission import beam_execution_batch_limit

from .candidates import select_sid_stage_candidates, select_unconstrained_candidates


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


def reserve_exclusion_index(runner) -> torch.Tensor | None:
    """Mirror the session's dense SID index from the first forward through the final sort."""
    gr = getattr(runner.beam_execution, "gr_config", None)
    if gr is None or not getattr(gr, "enable_sid_exclusions", False):
        return None
    from vllm_gr import config

    batch, _ = beam_capacity(gr, runner.vllm_config.scheduler_config)
    limit = getattr(config, "MAX_EXCLUDED_SIDS_PER_PROMPT", 4096)
    return torch.full((2, batch, limit), -1, dtype=torch.int64, device=runner.device)


@torch.inference_mode()
def warmup_beam_ops(runner, *, index=None) -> None:
    execution = runner.beam_execution
    workspace = runner.beam_workspace
    if execution is None or workspace is None:
        return
    gr = execution.gr_config
    scheduler = runner.vllm_config.scheduler_config
    if runner.candidate_workspace is None:
        _profile_constraint_selection(
            runner, current_backend(execution.constraint_backend), index=index
        )
    for batch, widths, candidate_widths in _warmup_shapes(gr, scheduler, workspace):
        _warmup_shape(runner, batch, widths, candidate_widths)
    runner.synchronize()


@torch.inference_mode()
def validate_constraint_activation(runner, backends) -> None:
    """Check the target and each leased catalog with all projections resident."""
    # A batch pinned to an earlier version can resume dense scoring even
    # when the incoming catalog only needs the smaller tiled workspace.
    # Async output can clear the owner before releasing its table lease.
    # Pin credited buffers through the fence. Temporary forward, reorder and
    # terminal allocations have different lifetimes and must not be added.
    index = reserve_exclusion_index(runner)
    budget = runner.beam_execution.suffix_memory_budget()
    try:
        for backend in backends:
            runner.profile_constraint_prefill(backend)
            _profile_constraint_selection(
                runner, backend, include_full_head=False, budget=budget, index=index
            )
        # All versions share the decoder. Check its transient allocations
        # separately from head projection, sorting and suffix reorder.
        runner.profile_constraint_decode(budget)
        runner.synchronize()
    finally:
        del budget


def _stage_shapes(gr, scheduler, backend, step, k):
    """Return the largest reachable (input rows, batch) for each admitted batch."""
    max_batch, capacity = beam_capacity(gr, scheduler)
    budget = min(capacity, backend.info.max_rows)
    # A projection consumes the preceding winners, never this stage's outputs.
    # Start with one Prefill row per request and allow each step to grow by K.
    return [
        (batch * min(gr.beam_max_width, k**step, budget // batch), batch)
        for batch in gr.deployment.beam_batch_sizes
        if batch <= min(max_batch, budget)
    ]


def _stage_profiles(shapes, budget, step):
    """Keep each projection paired with the storage reachable at that width."""
    if budget is None:
        return {((), ()): shapes}
    profiles: dict[tuple[tuple[int, ...], tuple[int, ...]], list[tuple[int, int]]] = {}
    for rows, batch in shapes:
        pairs = budget.stage_shapes(step, batch) or ((rows // batch, (), ()),)
        for width, selection, resize in pairs:
            profiles.setdefault((selection, resize), []).append((min(rows, batch * width), batch))
    return profiles


def _stage_routes(shapes, roots, *, compact):
    """Group representative request-major routes by their exact projection size."""
    rows, _ = max(shapes)
    routes = {rows: [(0,) * rows]}
    multi = [(count, batch) for count, batch in shapes if batch >= 2]
    if roots < 2 or not multi:
        return routes

    # A single run bypasses concatenation. Exercise two contiguous runs
    # even at B=2, retaining the parts while joining IDs, scores and masks.
    count, batch = max(multi)
    width = count // batch
    split = (batch // 2) * width
    grouped = routes.setdefault(count, [])
    grouped.append((0,) * split + (1,) * (count - split))
    if batch > 2 and (not compact or roots > 2):
        # Full heads keep each run. Compact heads group by distinct root.
        grouped.append(tuple(i % roots for i in range(batch) for _ in range(width)))

    if compact:
        for count, batch in multi:
            if batch < 3:
                continue
            width = count // batch
            # Repeated roots trigger a copy and a sort by root ID. When the
            # larger group runs last, the smaller group's outputs stay live.
            for repeated in (0, 1):
                requests = (repeated,) * (batch - 2) + (1 - repeated, repeated)
                route = tuple(root for root in requests for _ in range(width))
                routes.setdefault(count, []).append(route)
    return routes


def _profile_beam_advance(runner, batch, step, selected):
    """Exercise both decisions without overwriting an in-flight batch's state."""
    rows, k = selected.logprobs.shape
    _, scores, indices = runner.beam_workspace.scores_view(batch, rows // batch, k)
    # As in advance_beams_npu, only transient sort outputs are needed. Do not
    # advance a dummy BeamState into a bank owned by the active session.
    torch.sort(
        selected.logprobs.view(batch, -1),
        dim=1,
        descending=True,
        stable=True,
        out=(scores, indices),
    )
    if step != CONSTRAINT_TABLE_MAX_DECODE_STEPS - 1:
        return

    # The final output need not fit the next Decode's row budget. Read the
    # inactive bank without advancing or writing either bank. Pack after sort
    # with all optional fields, as for a request returning every survivor.
    execution = runner.beam_execution
    gr = execution.gr_config
    result_width = min(gr.beam_max_width, rows // batch * k)
    sequences, totals, history, valid, _ = runner.beam_workspace.output_view(
        execution.beams, batch, result_width, step + 1, selected.token_ids.dtype
    )
    BeamState(sequences, totals, history, valid).pack(include_parents=True, include_scores=True)
    if runner.device.type != "npu":
        return

    # A request can override the default result width. Find the largest
    # admitted W=K=R even when the row budget clips W to an unaligned size.
    for width in range(min(rows // batch, k), 0, -1):
        if supports_xllm_beam(
            gr.npu_xllm_beam_decision,
            batch,
            width,
            width,
            None,
            None,
            width,
            is_last=True,
            suffix_shape=(),
        ):
            break
    else:
        return

    # Keep the projection and selected candidates live, including masking
    # and parent tracking. xLLM allocates its own output state.
    shape = (batch, width)
    previous = BeamState(
        selected.token_ids.new_zeros((*shape, step)),
        selected.logprobs.new_zeros(shape),
        selected.token_ids.new_zeros((*shape, step), dtype=torch.long),
        selected.valid_mask.new_ones(shape),
    )

    def candidates(tensor):
        return tensor.flatten()[: batch * width * width].view(batch * width, width)

    decision = select_xllm_beams(
        previous,
        candidates(selected.token_ids),
        candidates(selected.logprobs),
        candidates(selected.valid_mask),
        is_last=True,
    )
    decision.state.pack(include_parents=True, include_scores=True)


@torch.inference_mode()
def _profile_constraint_selection(
    runner, backend, *, include_full_head: bool = True, budget=None, index=None
) -> None:
    model = runner.vllm_config.model_config
    scheduler = runner.vllm_config.scheduler_config
    temperatures = torch.ones(1, dtype=torch.float32, device=runner.device)
    gr = runner.beam_execution.gr_config
    k = min(candidate_capacity(gr), backend.info.max_top_k)
    workspace = getattr(runner, "beam_workspace", None)

    def reserve(blocks):
        return [torch.empty(size, dtype=torch.uint8, device=runner.device) for size in blocks]

    def profile_group(step, weight, shapes, selection, resize):
        routes = _stage_routes(
            shapes, backend.info.table_metadata.trie_count, compact=weight is not None
        )
        if workspace is not None:
            # Sort workspace depends on both B and W*K, not just the total rows.
            for count, _ in shapes:
                if count not in routes:
                    routes[count] = [(0,) * count]
        for rows, groups in routes.items():
            reservation = reserve(selection)
            prefixes = torch.zeros((rows, 3), dtype=torch.int32, device=runner.device)
            metadata = ConstraintMetadata(prefixes, temperatures, step, k)
            if weight is None:
                logits = runner.profile_full_logits(rows)
            else:
                # Include the overlap of the linear output with the padded copy.
                hidden = torch.zeros(
                    (rows, weight.shape[1]), dtype=model.dtype, device=runner.device
                )
                logits = projection.compute_logits(hidden, step)
                del hidden
            # Sampling can copy a strided full head. Keep its original storage
            # alongside that copy through selection for every routing pattern.
            contiguous = logits.contiguous()
            if step == CONSTRAINT_TABLE_MAX_DECODE_STEPS - 1 and index is not None:
                # Profile the largest prompt list storage at this reachable
                # row count while both the projection and suffix are live.
                batch = max(b for count, b in shapes if count == rows)
                backend.profile_exclusions(contiguous, metadata, batch, index)
            for roots in groups[:-1]:
                backend.select_for_rows(contiguous, metadata, roots)
            selected = backend.select_for_rows(contiguous, metadata, groups[-1])
            # The temporary contiguous copy dies at selection. The original
            # projection and all three candidate tensors survive the sort.
            del contiguous
            if workspace is not None:
                for count, batch in shapes:
                    if count == rows:
                        _profile_beam_advance(runner, batch, step, selected)
            if resize:
                # The destination overlaps logits and candidates after sorting.
                del reservation
                reservation = reserve(resize)
            if budget is not None and step == 1:
                for count, batch in shapes:
                    if count == rows:
                        width = min(
                            gr.beam_max_width,
                            rows // batch * k,
                            min(scheduler.max_num_batched_tokens, backend.info.max_rows) // batch,
                        )
                        _profile_reorder_indices(runner.device, batch, rows // batch, width)
            del selected, logits, metadata, prefixes, reservation

    def profile(step, weight=None):
        shapes = _stage_shapes(gr, scheduler, backend, step, k)
        for (selection, resize), group in _stage_profiles(shapes, budget, step).items():
            profile_group(step, weight, group, selection, resize)

    # Startup covers a future return to the full head. During activation a
    # resize can require more suffix storage before the final projection.
    projection = backend.stage_projection
    if projection is None or include_full_head:
        last = CONSTRAINT_TABLE_MAX_DECODE_STEPS - 1
        if budget is not None and any(
            budget.stage_shapes(1, batch) != budget.stage_shapes(last, batch)
            for _, batch in _stage_shapes(gr, scheduler, backend, 1, k)
        ):
            profile(1)
        profile(last)
    if projection is not None:
        for step, weight in enumerate(projection.weights):
            profile(step, weight)


def _profile_reorder_indices(device, batch, input_width, output_width):
    """Map isolated parent IDs to suffix rows while both banks are live."""
    parents = torch.zeros((batch, output_width), dtype=torch.long, device=device)
    offsets = torch.arange(batch, dtype=torch.long, device=device)[:, None] * input_width
    return (parents + offsets).reshape(-1)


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
            # Constraint selection was already profiled at full capacity.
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
                execution.gr_config.npu_xllm_beam_decision,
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
