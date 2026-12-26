# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Native-scheduled Ascend Beam execution with stage-owned Decode state."""

from __future__ import annotations

import os
from contextlib import ExitStack
from dataclasses import dataclass
from time import perf_counter
from typing import TYPE_CHECKING

import numpy as np
import torch
from vllm.logger import init_logger

from vllm_gr.platforms.ascend.beam.base import (
    AscendBeamCapabilities,
    BeamStagePlan,
    BeamStep,
)
from vllm_gr.platforms.ascend.beam.registry import resolve_beam_model
from vllm_gr.v1.attention.backends.ascend_v2 import (
    AscendAttentionMetadata,
    BeamDecodeMetadata,
    create_causal_mask,
)
from vllm_gr.v1.beam.admission import beam_execution_batch_limit
from vllm_gr.v1.worker.model_runner_contracts import UserKVGraphReplayRejected

from .acl_graph import AscendGraphManager
from .beam_runner import AscendBeamExecution
from .beam_state import advance_beams
from .candidates import ProjectedConstraintBackend
from .input_batch import prepare_input_batch
from .kv_cache import BeamKVCache

if TYPE_CHECKING:
    from collections.abc import Mapping

    from vllm.v1.core.sched.output import SchedulerOutput

    from .beam_state import BeamState

logger = init_logger(__name__)

_BULK_UPLOAD_MIN_ELEMENTS = 8192
_NUMPY_INT_DTYPES = {
    torch.int32: np.int32,
    torch.int64: np.int64,
}


@dataclass(frozen=True)
class EagerStepOutput:
    req_ids: tuple[str, ...]
    logits: torch.Tensor | None


class AscendBeamRuntime:
    def __init__(self, native, config):
        self.native = native
        self.gr = config
        self.vllm_config = native.vllm_config
        self.model_spec = resolve_beam_model(self.vllm_config)
        self.capabilities = (
            self.model_spec.capabilities if self.model_spec else AscendBeamCapabilities()
        )
        self.device = native.device
        self.requests = {}
        self.graph_manager = None
        self.kv_budget_source = "unknown"
        self.kv_cache = None
        self.constraint_backend = None
        self.beam_execution = None
        self.hybrid_user_cache = None
        self.beam_workspace = None
        self.candidate_workspace = None
        self._causal_mask = None

    @property
    def requires_beam_kv_allocation(self) -> bool:
        return self.beam_execution is not None and self.capabilities.requires_beam_kv_allocation

    @property
    def model_config(self):
        return self.vllm_config.model_config

    def get_model(self):
        return self.native.get_model()

    def synchronize(self):
        torch.npu.synchronize(self.device)

    def initialize(self):
        if self.gr.beam_max_width is None:
            return

        from vllm_gr.config import resolve_candidate_width
        from vllm_gr.config.models import runtime_constraint_table
        from vllm_gr.ops.npu.beam_kernel import BeamAdvanceWorkspace
        from vllm_gr.ops.npu.candidate_topk import CandidateWorkspace
        from vllm_gr.v1.worker.hot_update import versioned_constraint_table

        gr = self.gr
        model = self.model_config
        if self.capabilities.supports_hybrid_user_kv:
            from .qwen3_5.user_cache import HybridUserCache

            self.hybrid_user_cache = HybridUserCache.from_env()
        deployment = gr.deployment
        options = {
            "stage_lm_head": self._can_project_stage_logits(),
            "sid_stage_vocab": gr.beam_sid_stage_vocab,
            "decode_graph_widths": gr.beam_graph_widths,
            "bsnd_capture_specs": deployment.npu_bsnd_capture_specs,
        }
        scheduler = self.vllm_config.scheduler_config
        batch = beam_execution_batch_limit(scheduler)
        width = gr.beam_max_width
        rows = min(batch * width, scheduler.max_num_batched_tokens)
        table = runtime_constraint_table(gr)
        if table is not None and table.enabled:
            backend = self._load_constraint_backend(
                table,
                device=self.device,
                vocab_size=model.get_vocab_size(),
                dtype=model.dtype,
                max_rows=rows,
            )
            try:
                self.constraint_backend = versioned_constraint_table(
                    self, backend, load_backend=self._load_constraint_backend
                )
            except BaseException:
                backend.close()
                raise
        tokenizer = None
        if gr.beam_sid_stage_vocab:
            from vllm.tokenizers import cached_tokenizer_from_config

            tokenizer = cached_tokenizer_from_config(model)
        elif self.constraint_backend is None:
            options["stage_lm_head"] = False
        self.beam_execution = AscendBeamExecution(
            self, gr, options, self.constraint_backend, tokenizer
        )

        candidates = max(width, resolve_candidate_width(gr))
        self.beam_workspace = BeamAdvanceWorkspace(
            batch, width, candidates, gr.beam_max_decode_steps, self.device
        )
        self.beam_workspace.dynamic_widths = (
            self.capabilities.supports_hybrid_user_kv
            and os.getenv("GR_QWEN3_5_ONELA") == "1"
            and os.getenv("GR_QWEN3_5_XATTENTION") != "1"
            and not model.enforce_eager
            and model.dtype == torch.bfloat16
            and width == 128
            and gr.beam_max_decode_steps == 3
        )
        if self.constraint_backend is None:
            sid_vocab = self.beam_execution.sid_vocab
            candidate_vocab = (
                model.get_vocab_size()
                if sid_vocab is None
                else max(ids.numel() for ids in sid_vocab.stage_token_ids)
            )
            self.candidate_workspace = CandidateWorkspace(
                rows, candidate_vocab, candidates, self.device
            )

        if not model.enforce_eager:
            self.graph_manager = AscendGraphManager(
                self, gr, options, staged=self.capabilities.supports_hybrid_cache
            )

    @torch.inference_mode()
    def warmup_hybrid_graphs(self) -> None:
        from vllm.config import set_current_vllm_config

        from vllm_gr.platforms.ascend.beam.qwen3_5 import Qwen35DenseSpec

        graph = self.graph_manager
        execution = self.beam_execution
        if (
            graph is None
            or execution is None
            or execution.history is not None
            or not isinstance(self.model_spec, Qwen35DenseSpec)
            or not self.capabilities.supports_hybrid_user_kv
            or not self.gr.beam_graph_active
            or not self.gr.deployment.prefill_graph_enabled
            or self.gr.beam_max_width is None
            or self.gr.beam_max_width > 128
            or self.gr.beam_max_decode_steps != 3
            or self.model_config.dtype != torch.bfloat16
            or self.model_config.quantization is not None
            or self.vllm_config.lora_config is not None
            or os.getenv("GR_QWEN3_5_XATTENTION") == "1"
        ):
            return

        from vllm_gr.config.models import DEFAULT_PREFILL_TOKEN_BUCKETS

        from .qwen3_5.bucket_prefill import startup_buckets

        configured = self.gr.deployment.prefill_token_buckets
        # The automatic paged KV budget does not profile hybrid stage graphs.
        # Require an explicit graph list or a fixed KV budget before preallocating.
        if self.kv_budget_source != "explicit" and configured == DEFAULT_PREFILL_TOKEN_BUCKETS:
            return
        limit = min(graph._stage_prefill_limit, self.model_config.max_model_len - graph.steps)
        buckets = startup_buckets(configured, limit)
        if buckets:
            with set_current_vllm_config(self.vllm_config):
                state = self._new_history()
                graph.warmup_hybrid(state, buckets)
                # The captured D1 pointers must stay paired with this state's scratch.
                execution.history = state

    @torch.inference_mode()
    def warmup_beam_advance(self) -> None:
        workspace = self.beam_workspace
        width = self.gr.beam_max_width
        if workspace is None or width is None:
            return

        deployment = self.gr.deployment
        widths = deployment.beam_width
        candidate_widths = deployment.candidate_width
        if (
            widths is None
            or candidate_widths is None
            or (len(set(widths)) == len(set(candidate_widths)) == 1)
        ):
            widths = (width,) * self.gr.beam_max_decode_steps
            scalar = self.gr.beam_candidate_width
            candidate_widths = (scalar,) * len(widths) if scalar is not None else widths
        elif len(set(candidate_widths)) > 1 or max(widths) > max(candidate_widths):
            candidate_widths = tuple(
                min(candidates, retained)
                for candidates, retained in zip(candidate_widths, widths, strict=True)
            )
        if widths[0] > candidate_widths[0]:
            return

        batch = self.gr.beam_graph_batch_size
        if batch > workspace.max_batch_size or (
            batch * width > self.vllm_config.scheduler_config.max_num_batched_tokens
        ):
            batch = 1
        start = perf_counter()
        # Launch the real kernels so Triton also builds and loads the launcher
        # in this process. The temporary state never enters a Beam session.
        state: BeamState | None = None
        for retained, candidates in zip(widths, candidate_widths, strict=True):
            input_width = 1 if state is None else state.width
            shape = (batch * input_width, candidates)
            state, _ = advance_beams(
                state,
                torch.zeros(shape, dtype=workspace.token_dtype, device=self.device),
                torch.zeros(shape, dtype=torch.float32, device=self.device),
                torch.ones(shape, dtype=torch.bool, device=self.device),
                batch_size=batch,
                output_width=retained,
                workspace=workspace,
            )
        self.synchronize()
        logger.info(
            "Ascend GR Beam advance warmup finished in %.2f s (batch=%d, widths=%s, candidates=%s)",
            perf_counter() - start,
            batch,
            widths,
            candidate_widths,
        )

    def _load_constraint_backend(self, table, **kwargs):
        from vllm_gr.constraints.loader import load_constraint_backend

        project = self._can_project_stage_logits()
        backend = load_constraint_backend(
            table, enable_npu_stage_vocab=project, stage_lm_head=project, **kwargs
        )
        assert backend is not None
        try:
            return ProjectedConstraintBackend(backend, self.get_model(), project)
        except BaseException:
            backend.close()
            raise

    def _can_project_stage_logits(self) -> bool:
        if not self.capabilities.supports_stage_projection:
            return False
        from vllm_gr.ops.sliced_logits import uses_direct_qwen_logits

        from .stage_projection import supported_projection_parts

        parts = supported_projection_parts(self.native)
        if parts is None:
            return False
        _, processor = parts
        model = self.get_model()
        return (
            processor is getattr(model, "logits_processor", None)
            and not processor.logits_as_input
            and uses_direct_qwen_logits(model)
        )

    def bind_cache(self, config, caches, physical_blocks):
        self.kv_cache = BeamKVCache(config, caches, physical_blocks)

    def _new_history(self):
        state = self.model_spec.create_state(self.vllm_config)
        if self.hybrid_user_cache is not None:
            state.user_cache = self.hybrid_user_cache
        return state

    def release_cache(self):
        cache = self.hybrid_user_cache
        if cache is not None and cache.pending is not None:
            raise RuntimeError("Cannot rebind KV storage with an unresolved user history")
        if self.graph_manager is not None:
            self.graph_manager.close()
        if self.beam_execution is not None:
            self.beam_execution.history = None
        if cache is not None and cache.entries:
            cache.reset()
        self.kv_cache = None

    def reserved_memory_bytes(self) -> int:
        if self.beam_execution is None:
            return 0
        assert self.beam_workspace is not None
        workspaces = self.beam_workspace.memory_bytes
        if self.candidate_workspace is not None:
            workspaces += self.candidate_workspace.memory_bytes
        tables = (
            sum(backend.device_memory_bytes for backend in self.constraint_backend.tables.values())
            if self.constraint_backend is not None
            else 0
        )
        graphs = (
            self.graph_manager.reserved_bytes(self.native.get_kv_cache_spec())
            if self.graph_manager is not None
            else 0
        )
        return (
            workspaces
            + tables
            + graphs
            + (self.hybrid_user_cache.reservation_bytes if self.hybrid_user_cache else 0)
            + self.beam_execution.stage_memory_bytes()
            + self.beam_execution.suffix_memory_bytes(self.beam_workspace.max_batch_size)
        )

    def startup_plan_factors(self, reserved_bytes: int) -> dict[str, object]:
        assert self.beam_workspace is not None
        graph = self.graph_manager
        return {
            "beam_batch_limit": self.beam_workspace.max_batch_size,
            "reserved_bytes": reserved_bytes,
            "graph": graph.startup_plan_factors() if graph is not None else None,
        }

    def profile_graph_memory(self) -> int:
        if self.graph_manager is None:
            return 0
        return self.graph_manager.profile_graph_bytes(self.native.get_kv_cache_spec())

    def graph_statistics(self):
        graph = self.graph_manager
        status = graph.status() if graph is not None else {}
        shapes = status.get("decode_shapes", [])
        replays = status.get("replays", {})
        decode_fallbacks = status.get("decode_fallbacks", {})
        return {
            **status,
            **(
                {"hybrid_user_kv": self.hybrid_user_cache.stats()} if self.hybrid_user_cache else {}
            ),
            "runner": type(self.native).__name__,
            "beam_graph_enabled": self.gr.beam_graph_enabled,
            "beam_max_width": self.gr.beam_max_width,
            "beam_graph_batch_size": self.gr.beam_graph_batch_size,
            "captured_shapes": shapes,
            "captured_widths": sorted({width for _, width in shapes}),
            "full_dispatches": replays.get("decode", 0),
            "fallbacks": sum(decode_fallbacks.values()),
            "fallback_reasons": decode_fallbacks,
            "gr_prefill_dispatches": {
                **{mode: replays.get(mode, 0) for mode in ("TND", "BSND")},
                **status.get("gr_prefill_dispatches", {}),
            },
        }

    def prepare_inputs(self, scheduler_output, *, decode_token_ids):
        cache = self.kv_cache
        if cache is None:
            raise RuntimeError("Ascend GR KV cache has not been initialized")
        return prepare_input_batch(
            self.requests,
            scheduler_output,
            decode_token_ids,
            block_size=cache.block_size,
            num_blocks=cache.num_blocks,
        )

    def close(self):
        with ExitStack() as cleanup:
            if self.constraint_backend is not None:
                cleanup.callback(self.constraint_backend.close)
            cleanup.callback(self.release_cache)
            if self.hybrid_user_cache is not None:
                cleanup.callback(self.hybrid_user_cache.finish, success=False)
            if self.beam_execution is not None:
                cleanup.callback(self.beam_execution.close)
        self.kv_budget_source = "unknown"
        self.requests.clear()
        self.graph_manager = self.constraint_backend = self.beam_execution = None
        self.hybrid_user_cache = None
        self.beam_workspace = self.candidate_workspace = self._causal_mask = None

    def _mask(self) -> torch.Tensor:
        if self._causal_mask is None:
            self._causal_mask = create_causal_mask(self.device)
        return self._causal_mask

    def _forward_hidden(
        self, input_ids, position_ids, metadata, *, piecewise=None, compile_only=False
    ):
        from vllm.config import CUDAGraphMode
        from vllm_ascend.ascend_forward_context import set_ascend_forward_context

        model = self.get_model()
        if isinstance(metadata, BeamStagePlan):
            metadata.state.bind(position_ids, metadata.parents)
            return metadata.state.forward_hidden(model, input_ids, position_ids)
        assert self.kv_cache is not None
        with set_ascend_forward_context(
            dict.fromkeys(self.kv_cache.caches, metadata),
            self.vllm_config,
            num_tokens=len(input_ids),
            num_actual_tokens=len(input_ids) if piecewise is not None else None,
            model_instance=model,
            aclgraph_runtime_mode=(
                CUDAGraphMode.PIECEWISE if piecewise is not None else CUDAGraphMode.NONE
            ),
            batch_descriptor=piecewise,
            skip_compiled=piecewise is None and not compile_only,
        ):
            return model(
                input_ids=input_ids,
                positions=position_ids,
                intermediate_tensors=None,
                inputs_embeds=None,
            )

    def _upload_ints(self, values: tuple[int, ...], dtype: torch.dtype) -> torch.Tensor:
        np_dtype = _NUMPY_INT_DTYPES.get(dtype)
        if np_dtype is None:
            supported = ", ".join(str(value) for value in _NUMPY_INT_DTYPES)
            raise TypeError("_upload_ints supports %s, got %s" % (supported, dtype))
        if len(values) < _BULK_UPLOAD_MIN_ELEMENTS:
            return torch.tensor(values, dtype=dtype, device=self.device)
        # Stage large vectors in contiguous host memory before copying to NPU.
        host = np.fromiter(values, dtype=np_dtype, count=len(values))
        return torch.from_numpy(host).to(self.device)

    def _forward(
        self,
        token_ids: tuple[int, ...] | torch.Tensor,
        positions: tuple[int, ...] | torch.Tensor,
        logits_indices: tuple[int, ...] | None,
        metadata: AscendAttentionMetadata | BeamDecodeMetadata | BeamStagePlan,
        *,
        logits_projection=None,
        user_kv_prefill_tokens: int | None = None,
        require_full_decode: bool = False,
    ) -> torch.Tensor:
        from vllm.config import set_current_vllm_config

        dtype = torch.int32 if isinstance(metadata, BeamStagePlan) else torch.long
        input_ids = (
            token_ids.to(device=self.device, dtype=dtype)
            if isinstance(token_ids, torch.Tensor)
            else self._upload_ints(token_ids, dtype)
        )
        position_ids = (
            positions.to(device=self.device, dtype=torch.long)
            if isinstance(positions, torch.Tensor)
            else self._upload_ints(positions, torch.long)
        )
        all_rows = logits_indices is None or (
            len(logits_indices) == len(input_ids)
            and all(row == i for i, row in enumerate(logits_indices))
        )
        indices = (
            None if all_rows else torch.tensor(logits_indices, dtype=torch.long, device=self.device)
        )
        with torch.inference_mode(), set_current_vllm_config(self.vllm_config):
            hidden = None
            graph = self.graph_manager
            if (
                graph is not None
                and self.beam_execution is not None
                and self.beam_execution.session is not None
            ):
                hidden = graph.replay(
                    input_ids,
                    position_ids,
                    metadata,
                    user_kv_prefill_tokens=user_kv_prefill_tokens,
                    require_full_decode=require_full_decode,
                )
            if hidden is None:
                if user_kv_prefill_tokens is not None:
                    raise UserKVGraphReplayRejected(
                        "user_kv requires a live exact TND Prefill graph"
                    )
                if require_full_decode:
                    raise UserKVGraphReplayRejected(
                        "user_kv requires a live xllm Beam Decode FULL graph"
                    )
                # An oversized Prefill can use the compiled model with ACL Graph disabled.
                compile_only = (
                    graph is not None
                    and isinstance(metadata, AscendAttentionMetadata)
                    and bool(graph.buckets)
                    and input_ids.numel() > graph.buckets[-1]
                )
                hidden = self._forward_hidden(
                    input_ids, position_ids, metadata, compile_only=compile_only
                )
            selected = hidden if indices is None else hidden.index_select(0, indices)
            logits = (
                self.get_model().compute_logits(selected)
                if logits_projection is None
                else logits_projection(selected)
            )
        if logits is None:
            raise RuntimeError("Ascend model did not produce logits")
        return logits

    def execute_step(
        self,
        scheduler_output: SchedulerOutput,
        *,
        decode_token_ids: Mapping[str, int] | None = None,
        step: BeamStep | None = None,
        logits_projection=None,
        output_request_ids: tuple[str, ...] | None = None,
        prepare_prefix_table=None,
        user_kv_prefill: tuple[int, int] | None = None,
    ) -> EagerStepOutput:
        """Run one scheduled forward. Sampling stays with the Beam session owner."""
        with ExitStack() as stack:
            states = None
            prompt_tokens = None
            require_full_decode = False
            if step is not None and self.model_spec is not None:
                beam = self.beam_execution
                assert beam is not None
                if beam.history is None:
                    if step.decode_inputs is not None:
                        raise RuntimeError("Decode requires a completed Prefill")
                    beam.history = self._new_history()
                metadata = stack.enter_context(
                    beam.history.prepare_stage(
                        scheduler_output, step, model=self.get_model(), upload=self._upload_ints
                    )
                )
                req_ids = step.view.request_ids
                ids, positions, logits_indices = metadata.ids, metadata.positions, None
            else:
                cache = self.kv_cache
                if cache is None:
                    raise RuntimeError("Ascend KV cache has not been initialized")
                if step is not None:
                    output_request_ids = step.view.request_ids
                    cached = step.metadata.user_kv_cached_tokens
                    if step.decode_inputs is not None:
                        # vLLM accounts for one logical token per request.
                        decode_token_ids = dict.fromkeys(output_request_ids, 0)
                    elif cached is not None:
                        user_kv_prefill = (cached, step.metadata.num_prompt_tokens)
                states, batch = self.prepare_inputs(
                    scheduler_output, decode_token_ids=decode_token_ids or {}
                )
                if user_kv_prefill is not None:
                    prompt_tokens = self._validate_user_kv_prefill(cache, batch, user_kv_prefill)
                cache.apply_scheduler_updates(scheduler_output)
                if step is not None and step.decode_inputs is not None:
                    assert self.beam_execution is not None
                    req_ids = step.view.request_ids
                    metadata = self.beam_execution.prepare_decode_metadata(states, step)
                    # Only previous winners reach the model, never the scheduler placeholders.
                    ids, positions = step.decode_inputs
                    logits_indices = tuple(range(step.view.num_execution_rows))
                    require_full_decode = step.metadata.user_kv_managed
                else:
                    if not batch.req_ids:
                        self.requests = states
                        return EagerStepOutput((), None)
                    req_ids, logits_indices, metadata = self._prepare_paged_inputs(
                        batch, output_request_ids, prepare_prefix_table
                    )
                    ids, positions = batch.token_ids, batch.positions
            logits = self._forward(
                ids,
                positions,
                logits_indices,
                metadata,
                logits_projection=logits_projection,
                user_kv_prefill_tokens=prompt_tokens,
                require_full_decode=require_full_decode,
            )
            if isinstance(metadata, BeamStagePlan):
                partition = metadata.state.partition
                rows = metadata.view.num_execution_rows if partition is None else partition.rows
                if logits.shape[0] != rows:
                    raise RuntimeError("Beam rank-local logit shape mismatch")
        if (
            isinstance(metadata, BeamStagePlan)
            and metadata.view.stage_index == 0
            and getattr(self, "hybrid_user_cache", None) is not None
            and self.hybrid_user_cache.all_suffixes
            and self.hybrid_user_cache.pending is not None
            and self.graph_manager is not None
        ):
            with torch.inference_mode():
                self.hybrid_user_cache.extend_pending(
                    self.graph_manager._prefill_groups, ids, positions
                )
        if states is not None:
            self.requests = states
        return EagerStepOutput(req_ids, logits)

    @staticmethod
    def _validate_user_kv_prefill(cache, batch, user_kv_prefill):
        cached_tokens, prompt_tokens = user_kv_prefill
        if (
            not 0 <= cached_tokens < prompt_tokens
            or cached_tokens % cache.block_size
            or batch.query_start_loc != (0, prompt_tokens - cached_tokens)
            or batch.seq_lens != (prompt_tokens,)
        ):
            raise UserKVGraphReplayRejected("user_kv TND Prefill geometry changed before replay")
        return prompt_tokens

    def _prepare_paged_inputs(self, batch, output_request_ids, prepare_prefix_table):
        max_blocks = max(map(len, batch.block_tables))
        block_table = torch.tensor(
            [row + (0,) * (max_blocks - len(row)) for row in batch.block_tables],
            dtype=torch.int32,
            device=self.device,
        )
        if prepare_prefix_table is not None:
            # The native Prefill table is already uploaded and maps the same
            # complete prompt pages that the following Beam Decode consumes.
            prepare_prefix_table(batch.req_ids, batch.block_tables, block_table)
        slots = self._upload_ints(batch.slot_mapping, torch.int32)
        metadata = AscendAttentionMetadata(
            batch.query_start_loc, batch.seq_lens, block_table, slots, self._mask()
        )
        req_ids = batch.req_ids
        logits_indices = batch.logits_indices
        if output_request_ids is not None and output_request_ids != req_ids:
            # Select last hidden rows directly in logical Beam request order,
            # instead of transferring/gathering a second index after forward.
            indices_by_request = dict(zip(req_ids, logits_indices, strict=True))
            logits_indices = tuple(indices_by_request[rid] for rid in output_request_ids)
            req_ids = output_request_ids
        return req_ids, logits_indices, metadata
