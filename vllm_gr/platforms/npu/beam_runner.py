# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Owned Eager Beam stages; native Scheduler retains logical request accounting."""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, NamedTuple

import numpy as np
import torch

from vllm_gr.config.models import (
    CONSTRAINT_TABLE_MAX_DECODE_STEPS,
    runtime_constraint_table,
)
from vllm_gr.constraints.backend import ConstraintMetadata
from vllm_gr.v1.beam.batch_contracts import (
    BEAM_BATCH_PROTOCOL_VERSION,
    BeamBatchFailure,
    BeamBatchResult,
)
from vllm_gr.v1.beam.dispatch import (
    GR_RETIRE_OUTPUT_ATTR,
    GR_RETIRE_RESULT_ATTR,
    GR_STAGE_OUTPUT_ATTR,
    GRRetireResult,
    GRStageKind,
    validate_dispatch_session,
    validate_dispatch_step,
)
from vllm_gr.v1.beam.execution_batch import BeamBatchExecutionView
from vllm_gr.v1.worker.model_runner_contracts import UserKVGraphReplayRejected
from vllm_gr.v1.worker.outputs import GRModelRunnerOutput

from .admission import beam_capacity as beam_capacity
from .admission import candidate_capacity
from .async_output import AscendAsyncBeamOutput, attach_stage_receipt
from .attention import BeamDecodeMetadata
from .beam.base import BeamStageState, BeamStep
from .beam.qwen3_5 import Qwen35DenseSpec
from .beam_state import PackedSuffixKV, advance_beams
from .candidates import (
    StageProjection,
    build_sid_stage_vocab,
    select_sid_stage_candidates,
    select_unconstrained_candidates,
)
from .ops.xllm_beam import (
    BeamDecision,
    reorder_xllm_suffix,
    select_xllm_beams,
    supports_xllm_beam,
)

if TYPE_CHECKING:
    from vllm_gr.constraints.versioned_table import VersionedConstraintTable
    from vllm_gr.v1.beam.dispatch import GRDispatchSession, GRStageMetadata

    from .beam_state import BeamState
    from .candidates import AscendConstraintBackend


class _SuffixProfile(NamedTuple):
    width: int
    selection: tuple[int, ...]
    resize: tuple[int, ...] = ()

    @property
    def peak(self) -> int:
        return max(sum(self.selection), sum(self.resize))


_SuffixShapes = tuple[_SuffixProfile, ...]


class SuffixMemoryBudget(NamedTuple):
    """Keep the exact allocations credited against a reload's suffix requirement."""

    bank: PackedSuffixKV | None
    scratch: torch.Tensor | None
    shapes: dict[tuple[int, int], _SuffixShapes]
    history: int

    @property
    def missing_bytes(self) -> int:
        return max((p.peak for shapes in self.shapes.values() for p in shapes), default=0)

    def stage_shapes(self, step: int, batch: int) -> _SuffixShapes:
        """Return input widths and individual allocations from widest to narrowest."""
        return self.shapes.get((step, batch), ())

    def stage_missing_bytes(self, step: int, batch: int) -> int:
        return max((p.peak for p in self.stage_shapes(step, batch)), default=0)


def _suffix_shapes(
    required: list[tuple[int, ...]],
    live: int,
    banks: list[tuple[int, ...]],
    resize: list[tuple[int, ...]] | None = None,
) -> _SuffixShapes:
    """Keep narrower projections only when a phase needs more suffix storage."""

    def shortfall(blocks: tuple[int, ...]) -> tuple[int, ...]:
        # Separate blocks keep allocator rounding for KV, offsets and scratch.
        credit = live
        missing = []
        for size in blocks:
            if size > credit:
                missing.append(size - credit)
            credit = max(0, credit - size)
        return tuple(missing)

    profiles = []
    selection_peak = resize_peak = eager_peak = -1
    for width in range(len(required) - 1, 0, -1):
        selection = shortfall(required[width])
        target = shortfall(resize[width]) if resize else ()
        before, after = sum(selection), sum(target)
        # A captured width cannot cover an eager forward. Even if live
        # buffers cover both reservations, retain the eager fallback.
        eager = bool(banks[width])
        covered = not eager or before <= eager_peak
        if covered and before <= selection_peak and after <= resize_peak:
            continue
        if eager:
            eager_peak = max(eager_peak, before)
        selection_peak = max(selection_peak, before)
        resize_peak = max(resize_peak, after)
        profiles.append(_SuffixProfile(width, selection, target if after > before else ()))
    return tuple(profiles)


def prepare_constraint_backend(runner, backend, *, stage_lm_head: bool) -> None:
    """Prepare compact data and projection only for the selected plan."""
    backend.prepare_stage_vocab(stage_lm_head)
    if stage_lm_head and backend.stage_vocab is not None:
        backend.refresh_stage_projection(runner.get_model())


def _retire_bound(runner, frame):
    execution = runner.beam_execution
    metadata = getattr(frame, GR_RETIRE_OUTPUT_ATTR)
    owns_active = (
        execution.session is not None
        and execution.session.session_id == metadata.session_id
        and execution.owner_generation == metadata.owner_generation
    )
    result = execution.retire(frame)
    if owns_active:
        # The native adapter remembers execute exceptions until sample_tokens.
        # Retirement is the completion boundary when no sample follows.
        if isinstance(runner._gr_pending_stage_sample, Exception):
            runner._gr_pending_stage_sample = False
    return result


def _sid_full_logits_width(runner, vocab_size: int) -> int:
    """A full head can retain text padding even when stage projection is unavailable."""
    text = getattr(runner.vllm_config.model_config, "hf_text_config", None)
    if text is None or getattr(text, "unpadded_vocab_size", None) != vocab_size:
        return vocab_size

    from vllm.model_executor.layers.logits_processor import LogitsProcessor

    model = runner.get_model()
    processor = getattr(model, "logits_processor", None)
    if (
        type(processor) is LogitsProcessor
        and not processor.logits_as_input
        and vocab_size < processor.org_vocab_size == text.vocab_size
    ):
        return processor.org_vocab_size
    return vocab_size


class AscendBeamExecution:
    def __init__(
        self,
        runner,
        gr_config,
        options,
        constraint_backend: VersionedConstraintTable | None = None,
        tokenizer=None,
    ):
        self.history: BeamStageState | None = None
        self.runner = runner
        self.gr_config = gr_config
        self.constraint_backend = constraint_backend
        self.stage_lm_head = bool(options.get("stage_lm_head"))
        self.sid_vocab = None
        self._qwen35_sid = gr_config.beam_sid_stage_vocab and isinstance(
            getattr(runner, "model_spec", None), Qwen35DenseSpec
        )
        # Only SID-only projection is session-independent. Table projections
        # belong to their concrete constraint version.
        self.projection: StageProjection | None = None
        if gr_config.beam_sid_stage_vocab:
            if tokenizer is None:
                raise ValueError("SID stage vocabulary requires the model tokenizer")
            vocab_size = runner.vllm_config.model_config.get_vocab_size()
            self.sid_vocab = build_sid_stage_vocab(
                tokenizer,
                vocab_size,
                runner.device,
                full_logits_width=_sid_full_logits_width(runner, vocab_size),
            )
        if constraint_backend is None and self.stage_lm_head:
            if self.sid_vocab is None:
                raise ValueError("Stage LM Head needs an available stage vocabulary")
            self._refresh_sid_projection()
        self.session: GRDispatchSession | None = None
        self.owner_generation: int | None = None
        self.previous: GRStageMetadata | None = None
        self.pending: (
            tuple[GRStageMetadata, BeamBatchExecutionView, torch.Tensor | None, bool] | None
        ) = None
        self.beams: BeamState | None = None
        self.suffix: PackedSuffixKV | None = None
        self._suffix_scratch: torch.Tensor | None = None
        self._temperatures: torch.Tensor | None = None
        self._prefix_lens: torch.Tensor | None = None
        self._decode_positions: tuple[torch.Tensor, ...] = ()
        self._prompt_block_rows = ()
        self._decode_block_table: torch.Tensor | None = None
        self.trie_ids: tuple[int, ...] = ()
        self.request_ids: tuple[str, ...] = ()
        self.last_retirement = None
        self._failed = False
        self._active_version: str | None = None
        self._active_backend: AscendConstraintBackend | None = None
        self._terminal_pending: AscendAsyncBeamOutput | None = None
        self._terminal_copy_stream: torch.Stream | None = None
        self._terminal_host_buffer: torch.Tensor | None = None
        self._terminal_source: torch.Tensor | None = None
        self._rejected_stage: tuple[int, BeamBatchResult] | None = None

    def assert_drained(self):
        if (
            self.session is not None
            or self.pending is not None
            or self._terminal_pending is not None
        ):
            raise RuntimeError("Weight reload requires a drained GR session")

    def refresh_projection_weights(self):
        """Rebuild SID-only rows or the projection for each retained table after reload."""
        self.assert_drained()
        if not self.stage_lm_head:
            return
        if self.constraint_backend is not None:
            for backend in self.constraint_backend.tables.values():
                prepare_constraint_backend(self.runner, backend, stage_lm_head=True)
        elif self.sid_vocab is not None:
            self._refresh_sid_projection()

    def _refresh_sid_projection(self):
        assert self.sid_vocab is not None
        if self.projection is not None:
            self.projection.close()
            self.projection = None
        if self._qwen35_sid:
            from .qwen3_5.sid_projection import build_sid_projection

            self.projection = build_sid_projection(
                self.runner, self.sid_vocab, self.gr_config.beam_max_width
            )
        else:
            self.projection = StageProjection.from_model(self.runner.get_model(), self.sid_vocab)

    def _suffix_constraint(self):
        """Constraint mode active for suffix planning and its per-parent K cap."""
        table = runtime_constraint_table(self.gr_config)
        configured = table is not None and table.enabled
        top_k = table.max_top_k if configured and table is not None else None
        backend = self.constraint_backend
        constrained = configured or backend is not None
        if top_k is None and backend is not None:
            info = getattr(backend, "info", None)
            if info is None:
                tables = getattr(backend, "tables", None)
                if isinstance(tables, Mapping):
                    caps = []
                    for candidate in tables.values():
                        cap = getattr(getattr(candidate, "info", None), "max_top_k", None)
                        if type(cap) is int:
                            caps.append(cap)
                    top_k = min(caps) if caps else None
            else:
                top_k = getattr(info, "max_top_k", None)
                if type(top_k) is not int:
                    top_k = None
        return constrained, top_k

    def _suffix_history_steps(self, *, startup=False):
        """History slots used by Decode for every reachable session."""
        constrained, _ = self._suffix_constraint()
        max_tokens = (
            CONSTRAINT_TABLE_MAX_DECODE_STEPS
            if constrained
            else self.gr_config.beam_max_decode_steps
        )
        steps = max(0, max_tokens - 1)
        graph = getattr(self.runner, "graph_manager", None)
        graph_steps = getattr(graph, "steps", None)
        # Startup precedes capture. Any planned FULL Decode shape makes _decode
        # use graph history for the entire session, including eager fallback widths.
        planned = startup and getattr(graph, "decode_shapes", ())
        if steps and type(graph_steps) is int and (planned or getattr(graph, "decode", None)):
            return max(steps, graph_steps)
        return steps

    def _suffix_bank_row_bytes(self, steps):
        """Bytes of one batch/width suffix bank for every row and width."""
        model = self.runner.vllm_config.model_config
        hf = model.hf_config
        return (
            2
            * hf.num_hidden_layers
            * hf.num_key_value_heads
            * steps
            * hf.head_dim
            * torch.empty((), dtype=model.dtype).element_size()
        )

    def _suffix_requirements(self, steps, captured, live=0):
        """Pair each reachable projection shape with its own suffix allocations."""
        if steps <= 0:
            return {}
        gr = self.gr_config
        scheduler = self.runner.vllm_config.scheduler_config
        max_batch, _ = beam_capacity(gr, scheduler)
        width_limit = gr.beam_max_width or 0
        k = candidate_capacity(gr)
        constrained, top_k = self._suffix_constraint()
        if constrained:
            if top_k is not None:
                k = min(k, top_k)
            max_tokens = CONSTRAINT_TABLE_MAX_DECODE_STEPS
        else:
            max_tokens = gr.beam_max_decode_steps
        if max_tokens < 2:
            return {}
        k = max(1, k)
        row_bytes = self._suffix_bank_row_bytes(steps)
        budget = scheduler.max_num_batched_tokens
        requirements: dict[tuple[int, int], _SuffixShapes] = {}
        for batch in gr.deployment.beam_batch_sizes:
            if batch > max_batch:
                continue
            max_width = min(width_limit, budget // batch)
            if max_width <= 0:
                continue
            source_limit = min(max_width, k)
            target_limit = min(max_width, source_limit * k)
            # Each uncaptured bank owns one int64 offset per request.
            # Same-width scratch only duplicates the KV storage.
            banks: list[tuple[int, ...]] = [()] * (target_limit + 1)
            largest: list[tuple[int, ...]] = [()] * (target_limit + 1)
            for width in range(1, target_limit + 1):
                if not captured(batch, width, steps):
                    banks[width] = (batch * width * row_bytes, batch * 8)
                largest[width] = banks[width] or largest[width - 1]
            requirements[0, batch] = (_SuffixProfile(1, ()),)
            if max_tokens == 2:
                requirements[1, batch] = _suffix_shapes(banks[: source_limit + 1], live, banks)
                continue
            # A resize keeps both banks during reorder, then drops the source.
            # An equal-width reorder retains its scratch through the last step.
            reorder: list[tuple[int, ...]] = [()] * (source_limit + 1)
            terminal = banks.copy()
            for w0 in range(1, source_limit + 1):
                resized = largest[min(target_limit, w0 * k)]
                if resized == banks[w0]:
                    resized = largest[w0 - 1]
                terminal[w0] += (batch * w0 * row_bytes,)
                reorder[w0] = banks[w0] + resized
            requirements[1, batch] = _suffix_shapes(
                terminal[: source_limit + 1], live, banks, reorder
            )
            requirements[2, batch] = _suffix_shapes(terminal, live, banks)
        return requirements

    def suffix_memory_bytes(self):
        """Budget the reachable simultaneous suffix buffers."""
        if getattr(self.runner, "model_spec", None) is not None:
            return 0
        steps = self._suffix_history_steps(startup=True)

        def gathered(batch, width, history):
            return False

        requirements = self._suffix_requirements(steps, gathered)
        return SuffixMemoryBudget(None, None, requirements, steps).missing_bytes

    def suffix_memory_budget(self) -> SuffixMemoryBudget:
        """Pin live suffix buffers while reserving the next session's peak."""
        if getattr(self.runner, "model_spec", None) is not None:
            return SuffixMemoryBudget(None, None, {}, 0)
        bank, scratch = self.suffix, self._suffix_scratch
        live = scratch.nbytes if scratch is not None else 0
        graph = getattr(self.runner, "graph_manager", None)
        if bank is not None:
            persistent = (
                graph is not None
                and graph.decode_bank(bank.batch_size, bank.beam_width, bank.steps) is bank
            )
            if not persistent:
                live += bank.storage.nbytes + bank.batch_size * 8

        def captured(batch, width, history):
            return (
                graph is not None
                and bool(getattr(graph, "decode", None))
                and graph.decode_bank(batch, width, history) is not None
            )

        history = self._suffix_history_steps()
        requirements = self._suffix_requirements(history, captured, live)
        return SuffixMemoryBudget(bank, scratch, requirements, history)

    def execute(self, frame):
        if self._failed:
            raise RuntimeError("Failed GR stage requires retirement")
        if self._terminal_pending is not None:
            raise RuntimeError("GR terminal output must be consumed before a new stage")
        if self.pending is not None:
            raise RuntimeError("GR sample must consume the previous stage")
        session = self.session or validate_dispatch_session(frame)
        (metadata,) = validate_dispatch_step(frame, session, previous=self.previous)
        view = BeamBatchExecutionView.from_stage_metadata(metadata)
        if self.session is None:
            # Record ownership before allocating or enqueuing anything. A
            # failed first stage is still retired by this owner generation.
            self.session = session
            self.owner_generation = metadata.owner_generation
            self.request_ids = view.request_ids
        try:
            if self._rejected_stage is not None:
                self.pending = metadata, view, None, False
                return None
            if metadata.kind is GRStageKind.PREFILL:
                if metadata.session_init is None:
                    raise ValueError("GR Prefill requires session_init")
                if self.constraint_backend is not None:
                    self._active_version, self._active_backend = self.constraint_backend.acquire()
                self.trie_ids = tuple(item.trie_id for item in metadata.session_init.items)
                self._prepare_session_inputs(metadata, view)
            if getattr(self.runner, "model_spec", None) is not None:
                logits, use_xllm = self._hybrid_logits(frame, metadata, view), False
            elif metadata.kind is GRStageKind.PREFILL:
                cached_tokens = metadata.user_kv_cached_tokens
                result = self.runner.execute_step(
                    frame,
                    decode_token_ids={},
                    logits_projection=self._projection(metadata.stage_index),
                    output_request_ids=view.request_ids,
                    prepare_prefix_table=(
                        self._prepare_prefix_table if self._prefix_lens is not None else None
                    ),
                    user_kv_prefill=(
                        (cached_tokens, metadata.num_prompt_tokens)
                        if cached_tokens is not None
                        else None
                    ),
                )
                logits, use_xllm = result.logits, False
            else:
                logits, use_xllm = self._decode(frame, metadata, view)
            self.pending = metadata, view, logits, use_xllm
            return None
        except UserKVGraphReplayRejected as error:
            self._rejected_stage = (
                metadata.dispatch_id,
                BeamBatchResult(
                    BEAM_BATCH_PROTOCOL_VERSION,
                    metadata.session_id,
                    None,
                    BeamBatchFailure("user_kv_replay_rejected", str(error), None),
                ),
            )
            self.pending = metadata, view, None, False
            return None
        except BaseException:
            self._failed = True
            raise

    def _hybrid_logits(self, frame, metadata, view):
        from .qwen3_5.execution import execute_hybrid_step

        decode_inputs = None
        if metadata.kind is GRStageKind.DECODE:
            if self.beams is None or self.beams.width != view.input_width:
                raise RuntimeError("GR Decode has no matching previous device state")
            assert metadata.decode_step is not None
            decode_inputs = (
                self.beams.latest_token_ids.reshape(-1).contiguous(),
                self._decode_positions[metadata.decode_step],
            )
        # Both a table and a tokenizer SID family restrict the stage vocabulary.
        constrained = self._active_backend is not None or self.sid_vocab is not None
        step = BeamStep(metadata, view, constrained, decode_inputs)
        return execute_hybrid_step(
            self.runner, frame, step, logits_projection=self._projection(metadata.stage_index)
        )

    def _prepare_session_inputs(self, metadata, view):
        params = metadata.beam_params
        device = self.runner.device
        if params.max_tokens == 1:
            self._temperatures = torch.tensor(
                [params.temperature], dtype=torch.float32, device=device
            )
            return

        # Prompt lengths and widths are fixed for this session, in logical request order.
        lengths = view.num_prompt_tokens_by_request
        batch = len(lengths)
        widths = params.dynamic_beam_widths or (params.beam_width,) * params.max_tokens
        rows = tuple(batch * width for width in widths[:-1])
        num_positions = sum(rows)

        # One upload: int64 positions, then a float32 temperature and int32 lengths.
        # Round the tail up to a whole int64 and leave any padding zeroed.
        tail_words = (1 + batch + 1) // 2
        host = np.zeros(num_positions + tail_words, dtype=np.int64)
        tail = host[num_positions:].view(np.int32)
        tail.view(np.float32)[0] = params.temperature
        prefix_lens = tail[1 : 1 + batch]
        prefix_lens[:] = lengths

        offset = 0
        for step, count in enumerate(rows):
            positions = host[offset : offset + count].reshape(batch, -1)
            np.add(prefix_lens[:, None], step, out=positions, dtype=np.int64)
            offset += count

        packed = torch.from_numpy(host).to(device)
        device_tail = packed[num_positions:].view(torch.int32)
        self._temperatures = device_tail[:1].view(torch.float32)
        self._prefix_lens = device_tail[1 : 1 + batch]
        self._decode_positions = packed[:num_positions].split(rows)

    def _prepare_prefix_table(self, req_ids, rows, table):
        # Native Prefill uses its own scheduled order. Reuse the same device
        # table directly when it matches the immutable logical Beam order.
        if req_ids == self.request_ids:
            self._prompt_block_rows = rows
            self._decode_block_table = table
        else:
            order = tuple(req_ids.index(rid) for rid in self.request_ids)
            self._prompt_block_rows = tuple(rows[i] for i in order)
            self._decode_block_table = table.index_select(
                0, torch.tensor(order, dtype=torch.long, device=table.device)
            )

    def _refresh_prompt_table(self, rows):
        if rows != self._prompt_block_rows:
            # Native KV updates may change physical prompt blocks.
            max_blocks = max(map(len, rows))
            self._decode_block_table = torch.tensor(
                [row + (0,) * (max_blocks - len(row)) for row in rows],
                dtype=torch.int32,
                device=self.runner.device,
            )
            self._prompt_block_rows = rows
        return self._decode_block_table

    def _projection(self, stage_index):
        if not self.stage_lm_head:
            return None
        projection = (
            self._active_backend.stage_projection
            if self._active_backend is not None
            else self.projection
        )
        if projection is None:
            if self._qwen35_sid:
                # A failed SID projection check retains native full-head scoring.
                return None
            if self._active_backend is not None and self._active_backend.stage_vocab is None:
                # Alignment may leave this table version with no smaller vocabulary.
                return None
            raise RuntimeError("Stage LM Head projection has not been prepared")
        return lambda hidden: projection.compute_logits(hidden, stage_index)

    def _suffix_bank(self, batch, width, steps):
        graph = self.runner.graph_manager
        if graph is not None:
            bank = graph.decode_bank(batch, width, steps)
            if bank is not None:
                return bank
        return PackedSuffixKV.from_cache(
            self.runner.kv_cache.caches, batch, width, steps, self.runner.device
        )

    def _decode(self, frame, metadata, view):
        runner = self.runner
        cache = runner.kv_cache
        if self.beams is None or self.beams.width != view.input_width:
            raise RuntimeError("GR Decode has no matching previous device state")
        # Only logical progress is sent to vLLM. Placeholders never enter
        # model inputs or the paged prompt cache.
        states, _ = runner.prepare_inputs(
            frame, decode_token_ids=dict.fromkeys(view.request_ids, 0)
        )
        cache.apply_scheduler_updates(frame)
        step = metadata.decode_step
        batch, width = view.batch_size, view.input_width
        if self.suffix is None:
            steps = metadata.beam_params.max_tokens - 1
            graph = runner.graph_manager
            # All banks in a session need the same history capacity so a
            # width transition may enter or leave a captured shape.
            if graph is not None and graph.decode and steps <= graph.steps:
                steps = graph.steps
            self.suffix = self._suffix_bank(batch, width, steps)
            self.suffix.reset()
        params = metadata.beam_params
        use_xllm = runner.device.type == "npu" and supports_xllm_beam(
            self.gr_config,
            batch,
            width,
            view.candidate_top_k,
            params.dynamic_beam_widths,
            params.per_parent_beam_widths,
            metadata.output_options.num_return_sequences,
            is_last=metadata.is_last_stage,
            suffix_shape=self.suffix.storage.shape[-3:],
        )
        if (
            not metadata.is_last_stage
            and view.output_width == width
            and not use_xllm
            and self._suffix_scratch is None
        ):
            self._suffix_scratch = self.suffix.new_scratch()
        rows = tuple(
            states[req_id].block_ids[: (prompt_len + cache.block_size - 1) // cache.block_size]
            for req_id, prompt_len in zip(view.request_ids, view.num_prompt_tokens_by_request)
        )
        table = self._refresh_prompt_table(rows)
        attn = BeamDecodeMetadata(
            table,
            self._prefix_lens,
            self.suffix.caches,
            step,
        )
        tokens = self.beams.latest_token_ids.reshape(-1).contiguous()
        positions = self._decode_positions[step]
        logits = runner._forward(
            tokens,
            positions,
            tuple(range(batch * width)),
            attn,
            logits_projection=self._projection(metadata.stage_index),
            require_full_decode=metadata.user_kv_managed,
        )
        runner.requests = states
        return logits, use_xllm

    def sample(self):
        try:
            return self._sample_stage()
        except BaseException:
            if self.session is not None:
                self._failed = True
                self.pending = None
            raise

    def _sample_stage(self):
        if self.pending is None:
            raise RuntimeError("GR sample has no corresponding execute stage")
        metadata, view, logits, use_xllm = self.pending
        self.pending = None
        if self._rejected_stage is not None:
            failed_dispatch, failure = self._rejected_stage
            self.previous = metadata
            return attach_stage_receipt(
                GRModelRunnerOutput.logical(view.request_ids, rejected=True),
                metadata,
                failure if metadata.dispatch_id == failed_dispatch else None,
                rejected=True,
            )
        temperatures = self._temperatures
        assert logits is not None and temperatures is not None
        if self._active_backend is not None:
            prefixes = torch.zeros(
                (view.num_execution_rows, 3), dtype=torch.int32, device=logits.device
            )
            if self.beams is not None:
                prefixes[:, : metadata.stage_index].copy_(
                    self.beams.sequences.reshape(view.num_execution_rows, -1).to(torch.int32)
                )
            candidates = self._active_backend.select_for_rows(
                logits.contiguous(),
                ConstraintMetadata(
                    prefixes, temperatures, metadata.stage_index, view.candidate_top_k
                ),
                view.expand_per_request(self.trie_ids),
            )
        elif self.sid_vocab is not None:
            candidates = select_sid_stage_candidates(
                logits,
                temperatures,
                view.candidate_top_k,
                metadata.stage_index,
                self.sid_vocab,
                compact_logits=self.projection is not None,
                workspace=self.runner.candidate_workspace,
            )
        else:
            candidates = select_unconstrained_candidates(
                logits,
                temperatures,
                view.candidate_top_k,
                workspace=self.runner.candidate_workspace,
            )

        if use_xllm:
            assert self.beams is not None
            decision = select_xllm_beams(
                self.beams,
                candidates.token_ids,
                candidates.logprobs,
                candidates.valid_mask,
                is_last=metadata.is_last_stage,
                track_parents=metadata.output_options.include_parent_beam_indices,
                mask_candidates=self._active_backend is not None,
            )
        else:
            state, parents = advance_beams(
                self.beams,
                candidates.token_ids,
                candidates.logprobs,
                candidates.valid_mask,
                batch_size=view.batch_size,
                output_width=view.output_width,
                workspace=self.runner.beam_workspace,
            )
            decision = BeamDecision(state, parents)
        self.beams = decision.state
        self.previous = metadata
        output = GRModelRunnerOutput.logical(view.request_ids)
        if metadata.is_last_stage:
            return self._terminal(metadata, view, output)
        if self.history is not None:
            self.history.set_parents(self.beams.latest_token_ids, decision.parent_indices)
        elif metadata.kind is GRStageKind.DECODE:
            assert metadata.decode_step is not None
            self._reorder_suffix(view, decision, metadata.decode_step)
        return attach_stage_receipt(output, metadata)

    def _reorder_suffix(self, view, decision: BeamDecision, decode_step: int) -> None:
        assert self.suffix is not None
        if decision.group_prefix_sums is not None:
            reorder_xllm_suffix(
                self.suffix, decision.parent_indices, decision.group_prefix_sums, decode_step
            )
            return
        target = self.suffix
        if view.input_width != view.output_width:
            self._suffix_scratch = None
            target = self._suffix_bank(view.batch_size, view.output_width, self.suffix.steps)
        self.suffix.reorder_to(target, decision.parent_indices, self._suffix_scratch)
        self.suffix = target

    def _pack_terminal(self, metadata):
        options = metadata.output_options
        assert self.beams is not None
        params = metadata.beam_params
        stop_aware = not params.ignore_stop_tokens and bool(params.stop_token_ids)
        result = (
            self.beams
            if stop_aware
            else self.beams.results(min(options.num_return_sequences, self.beams.width))
        )
        packed = result.pack(
            include_parents=options.include_parent_beam_indices,
            include_scores=options.include_cumulative_logprob or stop_aware,
        )
        return packed, result.steps

    def _copy_terminal(self, packed):
        if self._terminal_copy_stream is None:
            self._terminal_copy_stream = torch.npu.Stream(device=packed.device)
        if self._terminal_host_buffer is None or self._terminal_host_buffer.shape != packed.shape:
            self._terminal_host_buffer = torch.empty(
                packed.shape, dtype=torch.int32, device="cpu", pin_memory=True
            )
        stream = self._terminal_copy_stream
        serving = torch.npu.current_stream(packed.device)
        event = torch.npu.Event()
        with torch.npu.stream(stream):
            stream.wait_stream(serving)
            self._terminal_host_buffer.copy_(packed, non_blocking=True)
            event.record(stream)
        return self._terminal_host_buffer, event

    def _terminal(self, metadata, view, output):
        packed, steps = self._pack_terminal(metadata)
        # Retain the source even if enqueue/event recording fails. Explicit
        # retirement then fences the failed stage before freeing its storage.
        self._terminal_source = packed
        payload, event = self._copy_terminal(packed)
        result = AscendAsyncBeamOutput(
            self, output, metadata, view.request_ids, steps, packed, payload, event
        )
        self._terminal_pending = result
        self._terminal_source = None
        return result

    def _complete_terminal(self, output):
        if self._terminal_pending is not output:
            raise RuntimeError("GR terminal output no longer owns its session")
        try:
            self._release_after_fence(
                publish_history=output.history_ready and not output.discard_history
            )
        finally:
            self._terminal_pending = None

    def _release(self):
        # Fence device consumers before returning native request, suffix, or
        # constraint-version resources. A failed fence never reports release.
        terminal = self._terminal_pending
        if terminal is not None:
            terminal.discard_history = True
            terminal.get_output()
            return
        self.runner.synchronize()
        self._release_after_fence()

    def _release_after_fence(self, *, publish_history=False):
        self._terminal_source = None
        for rid in self.request_ids:
            self.runner.requests.pop(rid, None)
        self.request_ids = ()
        self.session = self.previous = self.pending = self.beams = None
        self.owner_generation = None
        self._failed = False
        self._rejected_stage = None
        self.suffix = None
        self._suffix_scratch = None
        self._temperatures = None
        self._prefix_lens = None
        self._decode_positions = ()
        self._prompt_block_rows = ()
        self._decode_block_table = None
        self.trie_ids = ()
        version, self._active_version = self._active_version, None
        self._active_backend = None
        if version is not None:
            assert self.constraint_backend is not None
            try:
                self.constraint_backend.release(version)
            except BaseException:
                if self.history is not None:
                    self.history.finish_user_history(success=False)
                raise
        if self.history is not None:
            self.history.finish_user_history(success=publish_history)

    def retire(self, frame):
        metadata = getattr(frame, GR_RETIRE_OUTPUT_ATTR)
        if frame.total_num_scheduled_tokens or getattr(frame, GR_STAGE_OUTPUT_ATTR, None):
            raise ValueError("Retirement must not contain model work")
        if metadata != self.last_retirement:
            terminal = self._terminal_pending
            if terminal is not None:
                # The consumer may finish concurrently. Validate against the
                # immutable output owner, then drain the same async object.
                if terminal.metadata.session_id != metadata.session_id:
                    raise ValueError("Retirement does not own the active session")
                if terminal.metadata.owner_generation != metadata.owner_generation:
                    raise ValueError("Retirement owner generation changed")
                terminal.discard_history = True
                terminal.get_output()
            elif self.session is not None:
                if self.session.session_id != metadata.session_id:
                    raise ValueError("Retirement does not own the active session")
                if self.owner_generation != metadata.owner_generation:
                    raise ValueError("Retirement owner generation changed")
                if self.pending is not None and not self._failed:
                    raise RuntimeError("Retirement requires a drained GR stage")
                self._release()
            self.last_retirement = metadata
        output = GRModelRunnerOutput.logical()
        setattr(
            output,
            GR_RETIRE_RESULT_ATTR,
            GRRetireResult(
                metadata.session_id, metadata.owner_generation, metadata.retire_id, True
            ),
        )
        return output

    def cancel_finished(self, ids):
        # GR retirement owns the active session, including a failed Prefill.
        if set(ids).intersection(self.request_ids):
            raise RuntimeError("Active Beam resources require a retirement frame")
        for rid in ids:
            self.runner.requests.pop(rid, None)

    def close(self):
        if self.session is not None or self._terminal_pending is not None:
            self._release()
        self.history = None
        self._terminal_host_buffer = None
        self._terminal_copy_stream = None
        if self.projection is not None:
            self.projection.close()
            self.projection = None
