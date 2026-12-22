# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Owned Eager Beam stages; native Scheduler retains logical request accounting."""

from __future__ import annotations

from typing import Any

import torch
from vllm.v1.outputs import ModelRunnerOutput

from vllm_gr.constraints.backend import ConstraintMetadata
from vllm_gr.platforms.ascend.beam.base import BeamStageState, BeamStep
from vllm_gr.v1.attention.backends.ascend.decode import engine_mode
from vllm_gr.v1.beam.batch_contracts import (
    BEAM_BATCH_PROTOCOL_VERSION,
    BeamBatchFailure,
    BeamBatchResult,
)
from vllm_gr.v1.beam.dispatch import (
    GR_RETIRE_OUTPUT_ATTR,
    GR_RETIRE_RESULT_ATTR,
    GR_STAGE_OUTPUT_ATTR,
    GRDispatchSession,
    GRRetireMetadata,
    GRRetireResult,
    GRStageKind,
    GRStageMetadata,
    validate_dispatch_session,
    validate_dispatch_step,
)
from vllm_gr.v1.beam.execution_batch import BeamBatchExecutionView
from vllm_gr.v1.worker.model_runner_contracts import UserKVGraphReplayRejected

from .async_output import AscendAsyncBeamOutput, attach_stage_receipt
from .beam_state import PackedSuffixKV, advance_beams, advance_beams_xllm
from .candidates import (
    StageProjection,
    build_sid_stage_vocab,
    select_sid_stage_candidates,
    select_unconstrained_candidates,
)


def prepare_constraint_backend(runner, backend, *, stage_lm_head: bool) -> None:
    """Prepare compact data and projection only for the selected plan."""
    if stage_lm_head:
        backend.refresh_stage_projection(runner.get_model())


def _logical_output(ids=(), *, rejected=False):
    return ModelRunnerOutput(
        req_ids=list(ids), sampled_token_ids=[[] if rejected else [0] for _ in ids]
    )


class AscendBeamExecution:
    def __init__(self, runner, gr_config, options, constraint_backend=None, tokenizer=None):
        self.history: BeamStageState | None = None
        self.runner = runner
        self.gr_config = gr_config
        self.constraint_backend = constraint_backend
        self.stage_lm_head = bool(options.get("stage_lm_head"))
        self.sid_vocab = None
        # Only SID-only projection is session-independent. Table projections
        # belong to their concrete constraint version.
        self.projection = None
        if options.get("sid_stage_vocab"):
            if tokenizer is None:
                raise ValueError("SID stage vocabulary requires the model tokenizer")
            self.sid_vocab = build_sid_stage_vocab(
                tokenizer, runner.vllm_config.model_config.hf_config.vocab_size, runner.device
            )
        if constraint_backend is not None:
            from vllm_gr.constraints.versioned_table import VersionedConstraintTable

            if not isinstance(constraint_backend, VersionedConstraintTable):
                prepare_constraint_backend(
                    runner, constraint_backend, stage_lm_head=self.stage_lm_head
                )
        elif self.stage_lm_head:
            if self.sid_vocab is None:
                raise ValueError("Stage LM Head needs an available stage vocabulary")
            self.projection = StageProjection.from_model(runner.get_model(), self.sid_vocab)
        self.session: GRDispatchSession | None = None
        self.owner_generation: int | None = None
        self.previous: GRStageMetadata | None = None
        self.pending: tuple[GRStageMetadata, BeamBatchExecutionView, torch.Tensor | None] | None = (
            None
        )
        self.beams = None
        self.suffix = None
        self._suffix_scratch = None
        self._temperatures: torch.Tensor | None = None
        self._prefix_lens: torch.Tensor | None = None
        self._decode_positions: tuple[torch.Tensor, ...] = ()
        self._decode_step_tensor = None
        self._beam_slots = None
        self._prompt_block_rows = ()
        self._decode_block_table: torch.Tensor | None = None
        self.trie_ids: tuple[int, ...] = ()
        self.request_ids: tuple[str, ...] = ()
        self.last_retirement: GRRetireMetadata | None = None
        self._failed = False
        self._rejected_stage: tuple[int, BeamBatchResult] | None = None
        self._active_version: str | None = None
        self._active_backend: Any | None = None
        self._terminal_pending: AscendAsyncBeamOutput | None = None
        self._terminal_copy_stream: Any | None = None
        self._terminal_host_buffer: torch.Tensor | None = None
        self._terminal_source = None

    def assert_drained(self):
        if (
            self.session is not None
            or self.pending is not None
            or self._terminal_pending is not None
        ):
            raise RuntimeError("Weight reload requires a drained GR session")

    def refresh_projection_weights(self):
        """Rebuild derived LM-head rows for every retained table after reload."""
        from vllm_gr.constraints.versioned_table import VersionedConstraintTable

        self.assert_drained()
        if not self.stage_lm_head:
            return
        if isinstance(self.constraint_backend, VersionedConstraintTable):
            for backend in self.constraint_backend.tables.values():
                prepare_constraint_backend(self.runner, backend, stage_lm_head=True)
        elif self.constraint_backend is not None:
            prepare_constraint_backend(self.runner, self.constraint_backend, stage_lm_head=True)
        elif self.sid_vocab is not None:
            projection = StageProjection.from_model(self.runner.get_model(), self.sid_vocab)
            if self.projection is not None:
                self.projection.close()
            self.projection = projection

    def stage_memory_bytes(self) -> int:
        token_maps = self.sid_vocab.stage_token_ids if self.sid_vocab is not None else ()
        projection_bytes = self.projection.device_memory_bytes if self.projection is not None else 0
        return projection_bytes + sum(ids.numel() * ids.element_size() for ids in token_maps)

    def suffix_memory_bytes(self, batch: int) -> int:
        """Budget the active suffix plus a second bank during parent reorder."""
        config = self.runner.vllm_config
        model = config.model_config
        width = self.gr_config.beam_max_width
        steps = max(0, self.gr_config.beam_max_decode_steps - 1)
        return (
            4
            * model.get_num_layers(config.parallel_config)
            * batch
            * width
            * model.get_num_kv_heads(config.parallel_config)
            * steps
            * model.get_head_size()
            * torch.empty((), dtype=model.dtype).element_size()
        )

    def execute(self, frame):
        from vllm_gr.constraints.versioned_table import (
            VersionedConstraintTable,
            current_backend,
        )

        if self._failed:
            raise RuntimeError("Failed GR stage requires retirement")
        if self._terminal_pending is not None:
            raise RuntimeError("GR terminal output must be consumed before a new stage")
        if self.pending is not None:
            raise RuntimeError("GR sample must consume the previous stage")
        session = self.session
        if session is None:
            backend = current_backend(self.constraint_backend)
            trie_count = backend.info.table_metadata.trie_count if backend is not None else 1
            session = validate_dispatch_session(frame, trie_count=trie_count)
        (metadata,) = validate_dispatch_step(frame, session, previous=self.previous)
        view = BeamBatchExecutionView.from_stage_metadata(metadata)
        if self.session is None:
            # Record ownership before allocating or enqueuing anything. A
            # failed first stage is still retired by this owner generation.
            self.session = session
            self.owner_generation = metadata.owner_generation
            self.request_ids = view.request_ids
        if self._rejected_stage is not None:
            # EngineCore can have already issued work for the same owner.
            # Acknowledge its stages in order without submitting device work.
            self.pending = metadata, view, None
            return
        try:
            if metadata.kind is GRStageKind.PREFILL:
                if metadata.session_init is None:
                    raise ValueError("GR Prefill requires session_init")
                if isinstance(self.constraint_backend, VersionedConstraintTable):
                    self._active_version, self._active_backend = self.constraint_backend.acquire()
                else:
                    self._active_backend = self.constraint_backend
                self.trie_ids = tuple(item.trie_id for item in metadata.session_init.items)
                self._prepare_session_inputs(metadata, view)
                decode_inputs = None
            else:
                if self.beams is None or self.beams.width != view.input_width:
                    raise RuntimeError("GR Decode has no matching previous device state")
                assert metadata.decode_step is not None
                decode_inputs = (
                    self.beams.latest_token_ids.reshape(-1).contiguous(),
                    self._decode_positions[metadata.decode_step],
                )
            output = self.runner.execute_step(
                frame,
                step=BeamStep(metadata, view, self._active_backend is not None, decode_inputs),
                logits_projection=self._projection(metadata.stage_index),
                prepare_prefix_table=self._prepare_prefix_table
                if self._prefix_lens is not None
                else None,
            )
            self.pending = metadata, view, output.logits
            return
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
            self.pending = metadata, view, None
            return
        except BaseException:
            self._failed = True
            raise

    def _prepare_session_inputs(self, metadata, view):
        params = metadata.beam_params
        device = self.runner.device
        self._temperatures = torch.tensor([params.temperature], dtype=torch.float32, device=device)
        if params.max_tokens == 1:
            return
        # The shared stage contract freezes prompt lengths, logical order,
        # temperature and the per-stage width schedule for this session.
        lengths = view.num_prompt_tokens_by_request
        self._prefix_lens = torch.tensor(lengths, dtype=torch.int32, device=device)
        widths = params.dynamic_beam_widths or (params.beam_width,) * params.max_tokens
        positions: list[tuple[int, ...]] = [
            tuple(p + step for p in lengths for _ in range(width))
            for step, width in enumerate(widths[: params.max_tokens - 1])
        ]
        self._decode_positions = torch.tensor(
            tuple(p for stage in positions for p in stage), dtype=torch.long, device=device
        ).split(tuple(map(len, positions)))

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
            return None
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

    def prepare_decode_metadata(self, states, stage: BeamStep):
        runner = self.runner
        cache = runner.kv_cache
        metadata, view = stage.metadata, stage.view
        step = metadata.decode_step
        assert step is not None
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
        if (
            not self.gr_config.npu_xllm_beam_decision
            and not metadata.is_last_stage
            and view.output_width == width
            and self._suffix_scratch is None
        ):
            self._suffix_scratch = self.suffix.new_scratch()
        rows = tuple(
            states[req_id].block_ids[: (prompt_len + cache.block_size - 1) // cache.block_size]
            for req_id, prompt_len in zip(view.request_ids, view.num_prompt_tokens_by_request)
        )
        table = self._refresh_prompt_table(rows)
        step_tensor = beam_slots = None
        if engine_mode(runner.vllm_config) == "xllm":
            if self._decode_step_tensor is None:
                self._decode_step_tensor = torch.empty(1, dtype=torch.int32, device=runner.device)
                self._beam_slots = torch.arange(
                    runner.beam_workspace.max_batch_size, dtype=torch.int32, device=runner.device
                )
            self._decode_step_tensor.fill_(step + 1)
            step_tensor = self._decode_step_tensor
            assert self._beam_slots is not None
            beam_slots = self._beam_slots[:batch]
        from vllm_gr.v1.attention.backends.ascend_v2 import BeamDecodeMetadata

        return BeamDecodeMetadata(
            table,
            self._prefix_lens,
            self.suffix.caches,
            step,
            step_tensor=step_tensor,
            beam_slots=beam_slots,
            prefix_lens_cpu=tuple(view.num_prompt_tokens_by_request),
        )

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
        metadata, view, logits = self.pending
        self.pending = None
        if self._rejected_stage is not None:
            failed_dispatch, failure = self._rejected_stage
            self.previous = metadata
            return attach_stage_receipt(
                _logical_output(view.request_ids, rejected=True),
                metadata,
                failure if metadata.dispatch_id == failed_dispatch else None,
                rejected=True,
            )
        if logits is None:
            raise RuntimeError("GR sampling requires logits for an accepted stage")
        temperatures = self._temperatures
        assert temperatures is not None
        if self._active_backend is not None:
            partition = self.history.partition if self.history is not None else None
            rows = partition.row_slice if partition is not None else slice(None)
            prefixes = torch.zeros((logits.shape[0], 3), dtype=torch.int32, device=logits.device)
            if self.beams is not None:
                prefixes[:, : metadata.stage_index].copy_(
                    self.beams.sequences.reshape(view.num_execution_rows, -1)[rows]
                )
            candidates = self._active_backend.select_for_rows(
                logits.contiguous(),
                ConstraintMetadata(
                    prefixes, temperatures, metadata.stage_index, view.candidate_top_k
                ),
                view.expand_per_request(self.trie_ids)[rows],
            )
            if partition is not None:
                candidates = partition.gather_candidates(candidates)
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

        self.beams = self._advance(metadata, view, candidates)
        self.previous = metadata
        output = _logical_output(view.request_ids)
        if metadata.is_last_stage:
            return self._terminal(metadata, view, output)
        return attach_stage_receipt(output, metadata)

    def _xllm_result_width(self, metadata, view, candidates) -> int | None:
        if (
            self._beam_slots is None
            or not self.gr_config.npu_xllm_beam_decision
            or metadata.kind is not GRStageKind.DECODE
            or engine_mode(self.runner.vllm_config) != "xllm"
            or candidates.token_ids.device.type != "npu"
            or candidates.token_ids.dtype != torch.int32
            or candidates.logprobs.dtype != torch.float32
            or view.per_parent_beam_widths is not None
            or any(width != view.beam_width for width in view.dynamic_beam_widths or ())
            or view.input_width != view.output_width
            or view.input_width % 8
        ):
            return None

        from vllm_gr.ops.npu._xllm_loader import has_op

        if metadata.is_last_stage:
            # Stop-aware packing examines every retained path before truncating.
            result_width = (
                view.output_width
                if self._stop_aware(metadata)
                else min(metadata.output_options.num_return_sequences, view.output_width)
            )
            if (
                result_width % 32 == 0
                and view.candidate_top_k % 8 == 0
                # xLLM copies all candidates into a merge buffer of size 2 * result_width.
                and view.candidate_top_k <= 2 * result_width
                and has_op("beam_search_rec_final_select")
            ):
                return result_width
        elif (
            view.input_width <= 128  # Wider middle-step shapes need device validation.
            and view.candidate_top_k == view.input_width
            and self.suffix is not None
            and self.suffix.storage.dtype == torch.bfloat16
            and has_op("beam_search_group")
            and has_op("select_unshared_kv")
        ):
            storage = self.suffix.storage
            kv_heads, suffix_slots, head_size = storage.shape[-3:]
            buffer_bytes = 95 * 1024  # Pinned select_unshared_kv UB capacity per K/V plane.
            head_bytes = head_size * storage.element_size()
            # The vendor tiler ignores the suffix axis when choosing its head chunk.
            copy_heads = min(kv_heads, buffer_bytes // head_bytes)
            if copy_heads and copy_heads * suffix_slots * head_bytes <= buffer_bytes:
                return view.output_width
        return None

    def _advance(self, metadata, view, candidates):
        result_width = self._xllm_result_width(metadata, view, candidates)
        if result_width is not None:
            assert self.beams is not None and self._beam_slots is not None
            return advance_beams_xllm(
                self.beams,
                candidates.token_ids,
                candidates.logprobs,
                candidates.valid_mask,
                result_width=result_width,
                workspace=self.runner.beam_workspace,
                kv_slots=self._beam_slots[: view.batch_size],
                suffix=None if metadata.is_last_stage else self.suffix,
            )

        beams, parents = advance_beams(
            self.beams,
            candidates.token_ids,
            candidates.logprobs,
            candidates.valid_mask,
            batch_size=view.batch_size,
            output_width=view.output_width,
            workspace=self.runner.beam_workspace,
        )
        if metadata.is_last_stage:
            return beams
        if self.history is not None:
            self.history.set_parents(beams.latest_token_ids, parents)
        elif metadata.kind is GRStageKind.DECODE:
            assert self.suffix is not None
            target = self.suffix
            if view.input_width != view.output_width:
                target = self._suffix_bank(view.batch_size, view.output_width, self.suffix.steps)
                self._suffix_scratch = None
            elif self._suffix_scratch is None:
                # Same-width V2 fallback allocates scratch here after the model forward.
                self._suffix_scratch = self.suffix.new_scratch()
            self.suffix.reorder_to(target, parents, self._suffix_scratch)
            self.suffix = target
        return beams

    @staticmethod
    def _stop_aware(metadata) -> bool:
        params = metadata.beam_params
        return not params.ignore_stop_tokens and bool(params.stop_token_ids)

    def _pack_terminal(self, metadata):
        assert self.beams is not None
        options = metadata.output_options
        stop_aware = self._stop_aware(metadata)
        result = (
            self.beams
            if stop_aware
            else self.beams.results(min(options.num_return_sequences, self.beams.width))
        )
        # A single typed payload preserves exact token IDs and float32 score
        # bits without converting integer metadata through floating point.
        fields = [result.sequences.to(torch.int32)]
        if options.include_parent_beam_indices:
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
        if self.history is not None and self.history.rank != 0:
            self._release()
            return attach_stage_receipt(output, metadata, resources_released=True)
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
        if (
            not isinstance(metadata, GRRetireMetadata)
            or frame.total_num_scheduled_tokens
            or frame.num_scheduled_tokens
            or getattr(frame, GR_STAGE_OUTPUT_ATTR, None)
            or metadata.session_id not in frame.finished_req_ids
        ):
            raise ValueError("Invalid Ascend retirement control frame")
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
        output = _logical_output()
        setattr(
            output,
            GR_RETIRE_RESULT_ATTR,
            GRRetireResult(
                metadata.session_id, metadata.owner_generation, metadata.retire_id, True
            ),
        )
        return output

    def cancel_finished(self, ids):
        # Native finish notifications can arrive while a Beam stage is draining.
        # Only its terminal receipt or retirement may release those requests.
        for rid in set(ids).difference(self.request_ids):
            self.runner.requests.pop(rid, None)

    def close(self):
        if self.session is not None or self._terminal_pending is not None:
            self._release()
        self.sid_vocab = None
        self._terminal_host_buffer = None
        self._terminal_copy_stream = None
        if self.projection is not None:
            self.projection.close()
            self.projection = None
