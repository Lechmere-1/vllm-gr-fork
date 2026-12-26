# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Owned Eager Beam stages; native Scheduler retains logical request accounting."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import torch

from vllm_gr.constraints.backend import ConstraintMetadata
from vllm_gr.v1.beam.admission import beam_execution_batch_limit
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

from .async_output import AscendAsyncBeamOutput, attach_stage_receipt
from .attention import BeamDecodeMetadata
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


def beam_capacity(gr, scheduler) -> tuple[int, int]:
    """Size logical Beam state separately from the physical Decode input rows."""
    budget = scheduler.max_num_batched_tokens
    limit = min(beam_execution_batch_limit(scheduler), budget)
    sizes = gr.deployment.beam_batch_sizes
    batch = max((size for size in sizes if size <= limit), default=0)
    if not batch:
        raise ValueError(f"No gr.beam_batch_sizes={list(sizes)} fit the scheduler limit {limit}")
    return batch, min(batch * gr.beam_max_width, budget)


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


class AscendBeamExecution:
    def __init__(
        self,
        runner,
        gr_config,
        options,
        constraint_backend: VersionedConstraintTable | None = None,
        tokenizer=None,
    ):
        self.runner = runner
        self._private_prefix = ()
        self.pending_fill = None
        self._unconfirmed = None
        self.gr_config = gr_config
        self.constraint_backend = constraint_backend
        self.stage_lm_head = bool(options.get("stage_lm_head"))
        self.sid_vocab = None
        # Only SID-only projection is session-independent. Table projections
        # belong to their concrete constraint version.
        self.projection = None
        if gr_config.beam_sid_stage_vocab:
            if tokenizer is None:
                raise ValueError("SID stage vocabulary requires the model tokenizer")
            self.sid_vocab = build_sid_stage_vocab(
                tokenizer, runner.vllm_config.model_config.hf_config.vocab_size, runner.device
            )
        if constraint_backend is None and self.stage_lm_head:
            if self.sid_vocab is None:
                raise ValueError("Stage LM Head needs an available stage vocabulary")
            self.projection = StageProjection.from_model(runner.get_model(), self.sid_vocab)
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
            or self._unconfirmed is not None
        ):
            raise RuntimeError("Weight reload requires a drained GR session")

    def refresh_projection_weights(self):
        """Rebuild derived LM-head rows for every retained table after reload."""
        self.assert_drained()
        if not self.stage_lm_head:
            return
        if self.constraint_backend is not None:
            for backend in self.constraint_backend.tables.values():
                prepare_constraint_backend(self.runner, backend, stage_lm_head=True)
        elif self.sid_vocab is not None:
            projection = StageProjection.from_model(self.runner.get_model(), self.sid_vocab)
            if self.projection is not None:
                self.projection.close()
            self.projection = projection

    def suffix_memory_bytes(self):
        """Budget the active suffix plus a second bank during parent reorder."""
        model = self.runner.vllm_config.model_config
        hf = model.hf_config
        _, rows = beam_capacity(self.gr_config, self.runner.vllm_config.scheduler_config)
        steps = max(0, self.gr_config.beam_max_decode_steps - 1)
        return (
            4
            * hf.num_hidden_layers
            * rows
            * hf.num_key_value_heads
            * steps
            * hf.head_dim
            * torch.empty((), dtype=model.dtype).element_size()
        )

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
            # A missing or malformed receipt can never authorize a late fill.
            self._unconfirmed = None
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
                    user_kv_repeat=metadata.user_kv_repeat,
                    user_kv_repeat_source=metadata.user_kv_repeat_source,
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

    def _prepare_prefix_table(self, req_ids, rows, table, private=()):
        self._private_prefix = private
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
            private = getattr(self, "_private_prefix", ())
            effective = (private + rows[0][len(private) :],) if private else rows
            self._decode_block_table = torch.tensor(
                [row + (0,) * (max_blocks - len(row)) for row in effective],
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
        if metadata.kind is GRStageKind.DECODE:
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
        # A single typed payload preserves exact token IDs and float32 score
        # bits without converting integer metadata through floating point.
        fields = [result.sequences.to(torch.int32)]
        if options.include_parent_beam_indices:
            assert result.parent_history is not None
            fields.append(result.parent_history.to(torch.int32))
        if options.include_cumulative_logprob or stop_aware:
            fields.append(result.scores.view(torch.int32).unsqueeze(-1))
        fields.append(result.valid_mask.to(torch.int32).unsqueeze(-1))
        return torch.cat(fields, dim=-1), result.steps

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
        # Delay the payload allocation until the last stage has consumed all
        # Decode workspaces. The normal terminal fence covers the packing.
        if self.pending_fill is not None:
            self.pending_fill.finish()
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
            fill = self.pending_fill if output.terminal_success and not self._failed else None
            self._release_after_fence()
            if fill is None:
                return False
            # Keep just the packed result, not the private pages or kernel
            # workspace. Formatting a valid result does not prove acceptance.
            m = output.metadata
            owner = (m.session_id, m.owner_generation, m.dispatch_id)
            self._unconfirmed = (owner, fill.store, fill.key, fill.entry)
            return True
        finally:
            # A concurrent retire must drain this owner until release is done.
            self._terminal_pending = None

    def settle_correction(self, session_id, generation, dispatch_id, success):
        pending = self._unconfirmed
        if pending is None or pending[0] != (session_id, generation, dispatch_id):
            return
        self._unconfirmed = None
        if success:
            _, store, key, entry = pending
            store.publish(key, entry)

    def _release(self):
        # Fence device consumers before returning native request, suffix, or
        # constraint-version resources. A failed fence never reports release.
        terminal = self._terminal_pending
        if terminal is not None:
            terminal.get_output()
            return
        self.runner.synchronize()
        self._release_after_fence()

    def _release_after_fence(self):
        self.pending_fill = None
        self._private_prefix = ()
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
            self.constraint_backend.release(version)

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
                terminal.get_output()
            elif self.session is not None:
                if self.session.session_id != metadata.session_id:
                    raise ValueError("Retirement does not own the active session")
                if self.owner_generation != metadata.owner_generation:
                    raise ValueError("Retirement owner generation changed")
                if self.pending is not None and not self._failed:
                    raise RuntimeError("Retirement requires a drained GR stage")
                self._release()
            if self._unconfirmed is not None and self._unconfirmed[0][:2] == (
                metadata.session_id,
                metadata.owner_generation,
            ):
                self._unconfirmed = None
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
        self._unconfirmed = None
        self._terminal_host_buffer = None
        self._terminal_copy_stream = None
        if self.projection is not None:
            self.projection.close()
            self.projection = None
