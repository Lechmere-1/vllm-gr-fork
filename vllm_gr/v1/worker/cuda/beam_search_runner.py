# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Independent, fixed-width CUDA Beam postprocessing for one active session."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import torch
import triton

from vllm_gr.ops.cuda import beam_state as ops
from vllm_gr.ops.cuda.beam_kv_reorder import (
    _select_kv_gather_kernel,
    _select_kv_gather_vec4_kernel,
    _select_kv_scatter_kernel,
    _select_kv_scatter_vec4_kernel,
    build_vec4_kv_reorder_kwargs,
    can_use_vec4_kv_reorder,
)
from vllm_gr.ops.cuda.beam_radix_topk import beam_radix_topk_out
from vllm_gr.ops.cuda.beam_selection import (
    _group_beam_outputs_kernel,
    _hierarchical_topk_out,
    bootstrap_beam_outputs_out,
)
from vllm_gr.v1.beam.execution_batch import BeamBatchExecutionView
from vllm_gr.v1.beam.session import BeamSearchSession
from vllm_gr.v1.worker.cuda.beam_radix_selection_graph import BeamRadixSelectionGraph
from vllm_gr.v1.worker.cuda.beam_state import BeamSearchState
from vllm_gr.v1.worker.cuda.gpu_postprocess_workspace import BeamPostprocessWorkspace

try:
    from torch._C._dynamo.guards import TensorGuards as _TensorGuards
except ImportError:
    _TensorGuards = None  # type: ignore[assignment,misc]


@dataclass(frozen=True, slots=True)
class _BeamStepViews:
    """Fixed-address tensor views and static launch metadata for one Beam step."""

    batch_size: int
    width: int
    candidate_width: int
    block: int
    candidate_block: int
    seq_extent: int
    seq_block: int
    completed_capacity: int
    kv_capacity: int
    max_decode_steps: int
    beam_scores_batch_stride: int
    stop_batch_stride: int
    seq_batch_stride: int
    history_batch_stride: int
    local_parent_ids: bool
    state: dict[str, torch.Tensor]
    scratch: dict[str, torch.Tensor]
    selected_tokens: torch.Tensor
    selected_parents: torch.Tensor
    selected_scores: torch.Tensor
    selected_flat: torch.Tensor
    next_sequence: torch.Tensor


def _build_batch_scratch_views(
    scratch: ops.BeamStateScratch,
    total_rows: int,
    candidate_width: int,
) -> dict[str, torch.Tensor]:
    """Build fixed-address flattened scratch views once for batched steps."""
    total_candidates = total_rows * candidate_width
    return {
        "parent_scores": scratch.parent_scores.view(-1)[:total_rows],
        "selection_mask": scratch.selection_mask.view(-1)[:total_candidates].view(
            total_rows, candidate_width
        ),
        "terminal_ranks": scratch.terminal_ranks.view(-1)[:total_candidates],
        "finish_reasons": scratch.finish_reasons.view(-1)[:total_candidates],
        "cumulative_scores": scratch.cumulative_scores.view(-1)[:total_candidates],
        "row_counts": scratch.row_counts.view(-1)[:total_rows],
        "row_errors": scratch.row_errors.view(-1)[:total_rows],
        "row_valid_counts": scratch.row_valid_counts.view(-1)[:total_rows],
        "row_offsets": scratch.row_offsets.view(-1)[:total_rows],
        "execute": scratch.execute,
        "reorder": scratch.reorder,
        "next_completed": scratch.next_completed,
    }


def _launch_beam_step(
    views: _BeamStepViews,
    token_ids: torch.Tensor,
    logprobs: torch.Tensor,
    valid_mask: torch.Tensor,
    *,
    rows: int,
    prefill: bool,
    final_decode: bool,
    select_candidates: Callable[
        [torch.Tensor, torch.Tensor, torch.Tensor, int, bool],
        tuple[torch.Tensor, torch.Tensor, int],
    ],
    reorder_kv: Callable[[], None],
) -> None:
    """Shared Beam step launch sequence for single-request and batched paths."""
    batch_size = views.batch_size
    width = views.width
    candidate_width = views.candidate_width
    s = views.state
    w = views.scratch
    ops._prepare_candidates_kernel[(batch_size, rows)](
        token_ids,
        logprobs,
        valid_mask,
        s["beam_scores"],
        s["active_mask"],
        s["num_generated_tokens"],
        s["max_new_tokens_tensor"],
        s["stop_token_ids"],
        s["num_stop_tokens"],
        s["ignore_stop_tokens"],
        w["parent_scores"],
        w["selection_mask"],
        w["terminal_ranks"],
        w["finish_reasons"],
        w["cumulative_scores"],
        w["row_counts"],
        w["row_errors"],
        w["row_valid_counts"],
        views.beam_scores_batch_stride,
        views.stop_batch_stride,
        ROWS=rows,
        WIDTH=width,
        CANDIDATE_WIDTH=candidate_width,
        BLOCK=views.candidate_block,
        PREFILL=prefill,
    )
    ops._validate_step_kernel[(batch_size,)](
        s["is_initialized"],
        s["is_finished"],
        s["error_code"],
        s["num_generated_tokens"],
        s["num_decode_steps"],
        s["max_new_tokens_tensor"],
        s["num_completed"],
        w["row_counts"],
        w["row_errors"],
        w["row_valid_counts"],
        w["row_offsets"],
        w["execute"],
        w["reorder"],
        w["next_completed"],
        ROWS=rows,
        BLOCK=views.block,
        CAPACITY=views.completed_capacity,
        KV_CAPACITY=views.kv_capacity,
        PREFILL=prefill,
        FINAL_DECODE=final_decode,
    )
    if prefill and candidate_width == width:
        bootstrap_beam_outputs_out(
            w["parent_scores"],
            token_ids,
            logprobs,
            w["selection_mask"],
            views.selected_tokens,
            views.selected_parents,
            views.selected_scores,
            views.selected_flat,
            batch_size=batch_size,
            beam_width=width,
            candidate_width=candidate_width,
            compact_input=True,
            reuse_ordered_candidates=True,
            local_parent_ids=views.local_parent_ids,
        )
    elif not final_decode:
        selected_scores, selected_flat, stride = select_candidates(
            w["parent_scores"],
            logprobs,
            w["selection_mask"],
            rows,
            prefill,
        )
        _group_beam_outputs_kernel[(batch_size,)](
            selected_scores,
            selected_flat,
            token_ids,
            views.selected_tokens,
            views.selected_parents,
            views.selected_scores,
            views.selected_flat,
            width,
            candidate_width,
            stride,
            WRITE_FLAT_INDICES=True,
            BLOCK=views.block,
            LOCAL_PARENT_IDS=views.local_parent_ids,
        )
    ops._append_completed_kernel[(batch_size, rows)](
        token_ids,
        w["terminal_ranks"],
        w["finish_reasons"],
        w["cumulative_scores"],
        w["row_offsets"],
        s["num_generated_tokens"],
        w["execute"],
        s["completed_token_ids"],
        s["completed_scores"],
        s["completed_parent_ids"],
        s["completed_lengths"],
        s["completed_finish_reasons"],
        s["completed_tie_break_indices"],
        # This kernel walks the per-parent candidate columns, so its
        # stride is the candidate width K, not the beam width W.
        ROWS=rows,
        WIDTH=candidate_width,
        CAPACITY=views.completed_capacity,
        BLOCK=views.candidate_block,
        PREFILL=prefill,
    )
    if prefill:
        ops._commit_prefill_beams_kernel[(batch_size, width)](
            views.selected_tokens,
            views.selected_parents,
            views.selected_scores,
            views.selected_flat,
            s["sequence"],
            s["beam_scores"],
            s["input_ids"],
            s["parent_ids"],
            s["active_mask"],
            s["sequence_lengths"],
            s["history_token_ids"],
            s["history_parent_ids"],
            w["execute"],
            views.seq_batch_stride,
            views.beam_scores_batch_stride,
            views.history_batch_stride,
            WIDTH=width,
            SEQUENCE_STRIDE=views.seq_extent,
            BLOCK=views.seq_block,
        )
    else:
        if not final_decode:
            ops._stage_sequence_kernel[(batch_size, width)](
                s["sequence"],
                views.selected_tokens,
                views.selected_parents,
                views.selected_flat,
                views.next_sequence,
                s["num_generated_tokens"],
                w["execute"],
                views.seq_batch_stride,
                WIDTH=width,
                SEQUENCE_STRIDE=views.seq_extent,
                OUT_STRIDE=views.max_decode_steps,
                BLOCK=views.seq_block,
                PREFILL=False,
            )
        ops._commit_beams_kernel[(batch_size, width)](
            views.selected_tokens,
            views.selected_parents,
            views.selected_scores,
            views.selected_flat,
            views.next_sequence,
            s["sequence"],
            s["beam_scores"],
            s["input_ids"],
            s["parent_ids"],
            s["active_mask"],
            s["sequence_lengths"],
            s["history_token_ids"],
            s["history_parent_ids"],
            s["num_generated_tokens"],
            w["execute"],
            views.seq_batch_stride,
            views.beam_scores_batch_stride,
            views.history_batch_stride,
            WIDTH=width,
            SEQUENCE_STRIDE=views.seq_extent,
            NEXT_STRIDE=views.max_decode_steps,
            BLOCK=views.seq_block,
            PREFILL=False,
            FINAL_DECODE=final_decode,
        )
        if not final_decode:
            reorder_kv()
    ops._commit_step_kernel[(batch_size,)](
        s["active_mask"],
        s["num_generated_tokens"],
        s["num_decode_steps"],
        s["num_active_beams"],
        s["num_completed"],
        s["is_initialized"],
        s["is_finished"],
        w["next_completed"],
        w["execute"],
        WIDTH=width,
        BLOCK=views.block,
        PREFILL=prefill,
    )


def _bound_resource_tensors(context: Any, workspace: BeamPostprocessWorkspace) -> tuple[Any, ...]:
    return (
        context.decision.sequence,
        context.decision.beam_scores,
        context.decision.group_token_num,
        context.aux_key_buf,
        context.aux_value_buf,
        context.pool_key_ptrs,
        context.pool_value_ptrs,
        workspace.selected_token_ids,
        workspace.selected_parent_ids,
        workspace.selected_scores,
        workspace.selected_flat_indices,
        workspace.next_sequence,
    )


def _live_resource_tensors(context: Any, workspace: BeamPostprocessWorkspace) -> tuple[Any, ...]:
    return (
        *(tensor for pool in context.pools for tensor in (pool.unshared_key, pool.unshared_value)),
        *_bound_resource_tensors(context, workspace),
        workspace.topk_token_ids,
    )


@dataclass(frozen=True, slots=True)
class _BeamResourceValidation:
    workspace: BeamPostprocessWorkspace
    parameters: tuple[int, ...]
    guard: Any
    addresses: tuple[int, ...]
    key: tuple[Any, ...]


class BeamSearchRunner:
    """Enqueue Beam decisions and same-step KV reorder on the current stream.

    The caller has already written this round's Decode KV at the device
    ``state.num_decode_steps`` position. This runner does not run a forward,
    read scheduling metadata, encode results, or allocate a KV pool. Only one
    runner may execute against the shared workspace/context at a time.

    Capture binds this session's KV slot, state row, workspace and fixed
    configuration. Candidate addresses must remain fixed across replay;
    eager callers may supply other tensors with the same validated layout.
    Consumers on another stream must wait on an event recorded after advance.
    """

    def __init__(
        self,
        session: BeamSearchSession,
        state: BeamSearchState,
        workspace: BeamPostprocessWorkspace,
        *,
        state_index: int = 0,
        workspace_index: int = 0,
    ) -> None:
        if isinstance(state_index, bool) or not isinstance(state_index, int):
            raise TypeError("state_index must be an integer")
        if not 0 <= state_index < state.max_batch_size:
            raise ValueError("state_index exceeds state capacity")
        if isinstance(workspace_index, bool) or not isinstance(workspace_index, int):
            raise TypeError("workspace_index must be an integer")
        if not 0 <= workspace_index < workspace.max_batch:
            raise ValueError("workspace_index exceeds workspace capacity")
        context = session.context
        width = state.beam_width
        if state.device.type != "cuda":
            raise ValueError("BeamSearchRunner requires CUDA state")
        if state.decision is not context.decision:
            raise ValueError("state must alias this session's decision buffers")
        if not session.is_active or session.beam_width != width:
            raise ValueError("session must be active with the configured beam width")
        self._resource_key = self.validate_resources(
            context,
            workspace,
            beam_width=width,
            max_new_tokens=state.max_new_tokens,
            kv_slot=session.slot,
        )

        self.session = session
        first = context.pools[0].unshared_key
        layers, aux = len(context.pools), context.aux_key_buf
        self.state = state
        self.workspace = workspace
        self.state_index = state_index
        self.workspace_index = workspace_index
        self._closed = False
        # Construct device views only once. State and workspace rows need not
        # equal the KV slot. Selection/KV scratch still requires exclusive use.
        self._state = {
            name: value[state_index : state_index + 1].view(*value.shape[1:])
            if value.ndim > 1
            else value[state_index : state_index + 1]
            for name, value in vars(state).items()
            if isinstance(value, torch.Tensor)
        }
        if workspace.state_scratch is None:
            workspace.state_scratch = ops.BeamStateScratch.allocate(
                workspace.max_batch,
                width,
                state.device,
                candidate_width=workspace.key.top_k,
            )
        scratch = workspace.state_scratch
        self._scratch = {
            name: getattr(scratch, name)[workspace_index]
            if getattr(scratch, name).ndim > 1
            else getattr(scratch, name)[workspace_index : workspace_index + 1]
            for name in scratch.__dataclass_fields__
        }
        self._selected_tokens = workspace.selected_token_ids[workspace_index]
        self._selected_parents = workspace.selected_parent_ids[workspace_index]
        self._selected_scores = workspace.selected_scores[workspace_index]
        self._selected_flat = workspace.selected_flat_indices[workspace_index]
        self._next_sequence = workspace.next_sequence[workspace_index]
        self._kv_capacity = first.shape[3]
        self._kv_grid = (layers * width * first.shape[2],)
        slot_off = session.slot * first.stride(0) * first.element_size()
        aux_k_addr = aux.data_ptr()
        aux_v_addr = context.aux_value_buf.data_ptr()
        self._kv_pool_addrs = tuple(
            t.data_ptr() for pool in context.pools for t in (pool.unshared_key, pool.unshared_value)
        )
        self._kv_pool_strides = first.stride()
        self._kv_aux_strides = aux.stride()
        self._kv_args = (
            context.pool_key_ptrs,
            context.pool_value_ptrs,
            aux_k_addr,
            aux_v_addr,
            slot_off,
            width,
            self._state["num_decode_steps"],
        )
        self._kv_kwargs = dict(
            H=first.shape[2],
            BLOCK_D=triton.next_power_of_2(first.shape[4]),
            D=first.shape[4],
            stride_pw=first.stride(1),
            stride_ph=first.stride(2),
            stride_ps=first.stride(3),
            stride_al=aux.stride(0),
            stride_aw=aux.stride(1),
            stride_ah=aux.stride(2),
            stride_as=aux.stride(3),
            active_mask=self._state["active_mask"],
            execute=self._scratch["reorder"],
            DEVICE_STEPS=True,
        )
        self._kv_vec4_kwargs: dict[str, Any] | None = None
        self._refresh_kv_vec4(first.shape[4], first.shape[2], slot_off, aux_k_addr, aux_v_addr)
        self._session_reset: tuple[Any, ...] | None = None
        self._scratch_owner = scratch
        candidate_width = workspace.key.top_k
        seq_extent = state.sequence.shape[2]
        self._step_views = _BeamStepViews(
            batch_size=1,
            width=width,
            candidate_width=candidate_width,
            block=triton.next_power_of_2(width),
            candidate_block=triton.next_power_of_2(candidate_width),
            seq_extent=seq_extent,
            seq_block=triton.next_power_of_2(seq_extent),
            completed_capacity=state.completed_capacity,
            kv_capacity=self._kv_capacity,
            max_decode_steps=workspace.max_decode_steps,
            beam_scores_batch_stride=0,
            stop_batch_stride=0,
            seq_batch_stride=0,
            history_batch_stride=0,
            local_parent_ids=False,
            state=self._state,
            scratch=self._scratch,
            selected_tokens=self._selected_tokens,
            selected_parents=self._selected_parents,
            selected_scores=self._selected_scores,
            selected_flat=self._selected_flat,
            next_sequence=self._next_sequence,
        )

    def _refresh_kv_vec4(
        self, head_dim: int, num_heads: int, slot_off: int, aux_k_addr: int, aux_v_addr: int
    ) -> None:
        if can_use_vec4_kv_reorder(
            head_dim,
            slot_off,
            self._kv_pool_strides,
            self._kv_aux_strides,
            aux_k_addr,
            aux_v_addr,
            self._kv_pool_addrs,
        ):
            self._kv_vec4_kwargs = build_vec4_kv_reorder_kwargs(
                head_dim,
                num_heads,
                self._kv_pool_strides,
                self._kv_aux_strides,
                active_mask=self._state["active_mask"],
                execute=self._scratch["reorder"],
                device_steps=True,
            )
        else:
            self._kv_vec4_kwargs = None

    def _reorder_kv(self) -> None:
        if self._kv_vec4_kwargs is not None:
            _select_kv_gather_vec4_kernel[self._kv_grid](
                *self._kv_args, self._state["parent_ids"], **self._kv_vec4_kwargs
            )
            _select_kv_scatter_vec4_kernel[self._kv_grid](*self._kv_args, **self._kv_vec4_kwargs)
        else:
            _select_kv_gather_kernel[self._kv_grid](
                *self._kv_args, self._state["parent_ids"], **self._kv_kwargs
            )
            _select_kv_scatter_kernel[self._kv_grid](*self._kv_args, **self._kv_kwargs)

    def rebind_session(self, session: BeamSearchSession) -> None:
        """Bind an admitted session after release, retaining fixed tensor views.

        The caller must validate resources and compare the returned key before
        any mutation. Registry allocation initializes all host session fields.
        """
        if not self._closed or session.context is not self.session.context:
            raise RuntimeError("Beam rebind requires a released runner on the same context")
        if not session.is_active or session.beam_width != self.state.beam_width:
            raise ValueError("Beam rebind requires an active matching session")
        if session.slot != self.session.slot:
            first = session.context.pools[0].unshared_key
            args = self._kv_args
            slot_off = session.slot * first.stride(0) * first.element_size()
            self._kv_args = (
                *args[:4],
                slot_off,
                *args[5:],
            )
            self._refresh_kv_vec4(first.shape[4], first.shape[2], slot_off, args[2], args[3])
        self.session = session
        self._closed = False

    def reset_for_session(self) -> None:
        """Match state.reset + decision.reset(row) after all consumers drain.

        Keep full initialization, including the -inf completed-score sentinel
        needed by final selection over the entire completed capacity. Decision
        sequence/scores are shared with state and are written only once.
        """
        if not self._closed:
            raise RuntimeError("Session reset requires a released Beam runner")
        plan = self._session_reset
        if plan is None:
            excluded = {
                "sequence",
                "beam_scores",
                "max_new_tokens_tensor",
                "stop_token_ids",
                "num_stop_tokens",
                "ignore_stop_tokens",
            }
            rows = [
                (value, name == "completed_scores")
                for name, value in self._state.items()
                if name not in excluded
            ]
            decision = self.state.decision
            for value in (decision.sequence, decision.beam_scores, decision.group_token_num):
                rows.append((value[self.state_index], False))
            tensors = tuple(value for value, _ in rows)
            sizes = tuple(value.numel() for value in tensors)
            starts = [0]
            for size in sizes:
                starts.append(starts[-1] + triton.cdiv(size, 256))
            plan = (tensors, sizes, tuple(starts), tuple(fill for _, fill in rows))
            self._session_reset = plan
        tensors, sizes, starts, negative_infinity = plan
        ops._reset_session_state_kernel[(starts[-1],)](
            tensors, sizes, starts, negative_infinity, BLOCK=256, num_warps=4
        )

    def initialize_from_prefill(
        self, token_ids: torch.Tensor, logprobs: torch.Tensor, valid_mask: torch.Tensor
    ) -> None:
        """Initialize once from one GPU parent row; generated values stay on GPU."""
        self._advance(token_ids, logprobs, valid_mask, prefill=True)

    def capture_radix_selection(self) -> None:
        """Bind a decode selection graph to the startup workspace row."""
        workspace = self.workspace
        scratch = workspace.radix_scratch
        row = self.workspace_index
        if scratch is not None and row not in workspace.radix_graphs:
            graph = BeamRadixSelectionGraph.capture(
                self._scratch["parent_scores"],
                workspace.topk_scores[row],
                self._scratch["selection_mask"],
                scratch,
            )
            if graph is not None:
                workspace.radix_graphs[row] = graph

    def advance(
        self,
        token_ids: torch.Tensor,
        logprobs: torch.Tensor,
        valid_mask: torch.Tensor,
        *,
        final_decode: bool = False,
    ) -> None:
        """Advance one Decode round, checking the final-stage hint on device."""
        self._advance(token_ids, logprobs, valid_mask, prefill=False, final_decode=final_decode)

    def reset(self) -> None:
        """Reuse this row after the caller has ordered all prior consumers.

        Same-stream consumers need no wait. For another stream, enqueue its
        completion event with current_stream().wait_event(...) before reset.
        Configuration and resource addresses remain unchanged.
        """
        if self._closed:
            raise RuntimeError("Beam runner's session has been released")
        self.state.reset(self.state_index)

    @staticmethod
    def validate_resources(
        context: Any,
        workspace: BeamPostprocessWorkspace,
        *,
        beam_width: int,
        max_new_tokens: int,
        kv_slot: int,
    ) -> tuple[Any, ...]:
        """Check live layouts in C++ and live addresses before reusing a key.

        TensorGuards does not check storage addresses. Inference tensors also
        lack version counters, so neither identity nor versions can replace
        the explicit data_ptr checks. A miss runs the complete validator.
        """
        if _TensorGuards is None:
            return BeamSearchRunner._validate_resources_full(
                context,
                workspace,
                beam_width=beam_width,
                max_new_tokens=max_new_tokens,
                kv_slot=kv_slot,
            )
        parameters = (
            beam_width,
            max_new_tokens,
            kv_slot,
            workspace.key.beam_width,
            workspace.key.top_k,
            workspace.max_batch,
            workspace.max_decode_steps,
        )
        cached: _BeamResourceValidation | None = getattr(context, "_gr_resource_validation", None)
        if cached is not None and cached.workspace is workspace and cached.parameters == parameters:
            tensors = _live_resource_tensors(context, workspace)
            if (
                len(tensors) == len(cached.addresses)
                and cached.guard.check(*tensors)
                and all(t.data_ptr() == address for t, address in zip(tensors, cached.addresses))
            ):
                return cached.key

        key = BeamSearchRunner._validate_resources_full(
            context,
            workspace,
            beam_width=beam_width,
            max_new_tokens=max_new_tokens,
            kv_slot=kv_slot,
        )
        tensors = _live_resource_tensors(context, workspace)
        if all(type(t) is torch.Tensor for t in tensors):
            # Guard constructor signatures vary across PyTorch versions. An
            # unsupported API leaves the full validator as the sole path.
            try:
                guard = _TensorGuards(
                    *tensors,
                    dynamic_dims_sizes=[list(t.shape) for t in tensors],
                    dynamic_dims_strides=[list(t.stride()) for t in tensors],
                )
            except TypeError:
                context._gr_resource_validation = None
            else:
                context._gr_resource_validation = _BeamResourceValidation(
                    workspace, parameters, guard, tuple(t.data_ptr() for t in tensors), key
                )
        return key

    @staticmethod
    def _validate_resources_full(
        context: Any,
        workspace: BeamPostprocessWorkspace,
        *,
        beam_width: int,
        max_new_tokens: int,
        kv_slot: int,
    ) -> tuple[Any, ...]:
        """Validate live storage and return the binding key for cached views.

        This is deliberately a live check: tensors and attention configuration
        have no generation/freeze API. Never treat object identity alone as a
        certificate for captured addresses or tensor layouts.
        """
        width, device = beam_width, context.decision.sequence.device
        # Candidate width K is independent of the beam width W: the workspace
        # key owns it, so require only that the allocated column extent agrees
        # with the key instead of asserting K == W.
        if (
            workspace.key.beam_width != width
            or workspace.key.top_k < 1
            or workspace.topk_token_ids.shape[2] != workspace.key.top_k
            or workspace.max_batch < 1
            or workspace.topk_token_ids.device != device
            or workspace.max_decode_steps < context.decision.sequence.shape[2]
        ):
            raise ValueError("workspace geometry/device does not match Beam state")
        if not context.pools:
            raise ValueError("session must provide at least one KV layer")
        first = context.pools[0].unshared_key
        shape, stride, dtype, pool_device = first.shape, first.stride(), first.dtype, first.device
        if (
            first.ndim != 5
            or first.dtype not in (torch.float16, torch.bfloat16)
            or first.device != device
            or first.shape[1] < width
            or first.shape[3] < max_new_tokens - 1
            or not first.is_contiguous()
            or not 0 <= kv_slot < first.shape[0]
        ):
            raise ValueError("KV pool capacity, dtype, device, or layout is incompatible")
        addresses = []
        for pool in context.pools:
            for tensor in (pool.unshared_key, pool.unshared_value):
                if (
                    tensor.shape != shape
                    or tensor.stride() != stride
                    or tensor.dtype != dtype
                    or tensor.device != pool_device
                ):
                    raise ValueError("all KV layers must have identical layouts")
                addresses.append(tensor.data_ptr())
        layers = len(context.pools)
        aux = context.aux_key_buf
        expected_aux = (layers, first.shape[1], *first.shape[2:])
        for tensor in (aux, context.aux_value_buf):
            if (
                tuple(tensor.shape) != expected_aux
                or not tensor.is_contiguous()
                or tensor.dtype != first.dtype
                or tensor.device != first.device
            ):
                raise ValueError("KV reorder requires compatible per-layer scratch")
        for ptrs in (context.pool_key_ptrs, context.pool_value_ptrs):
            if (
                ptrs is None
                or ptrs.shape != (layers,)
                or ptrs.dtype != torch.int64
                or ptrs.device != first.device
                or not ptrs.is_contiguous()
            ):
                raise ValueError("KV reorder requires persistent layer pointer tables")

        # These tensors back cached views/launch arguments. Include layout and
        # address so a valid replacement rebuilds views instead of using stale
        # ones; malformed replacements above are rejected before state reset.
        bound = _bound_resource_tensors(context, workspace)
        return (
            tuple(addresses),
            shape,
            stride,
            dtype,
            pool_device,
            tuple((t.data_ptr(), t.shape, t.stride(), t.dtype, t.device) for t in bound),
        )

    def end_session(self, consumer_done: torch.Event | None = None) -> None:
        """Release the existing slot only after device work and final consumers.

        This lifecycle boundary is outside graph capture and the steady path.
        Pass the final consumer's event when it ran on another stream.
        """
        if self._closed:
            return
        if torch.cuda.is_initialized() and torch.cuda.is_current_stream_capturing():
            raise RuntimeError("Beam end_session cannot run during CUDA graph capture")
        stream = torch.cuda.current_stream(self.state.device)
        consumer_pending = False
        if consumer_done is not None and not consumer_done.query():
            stream.wait_event(consumer_done)
            consumer_pending = True
        if consumer_pending or not stream.query():
            done = torch.Event()
            done.record(stream)
            done.synchronize()
        self.session.end_session()
        self._closed = True

    def _select_candidates(
        self,
        parent_scores: torch.Tensor,
        logprobs: torch.Tensor,
        selection_mask: torch.Tensor,
        rows: int,
        prefill: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, int]:
        width = self._step_views.width
        candidate_width = self._step_views.candidate_width
        select_inputs = (parent_scores, logprobs, selection_mask)
        radix_scratch = self.workspace.radix_scratch
        if not prefill and radix_scratch is not None:
            graph = self.workspace.radix_graphs.get(self.workspace_index)
            selected = (
                graph.replay(*select_inputs, selection_width=width) if graph is not None else None
            )
            if selected is not None:
                return selected
            return beam_radix_topk_out(
                *select_inputs,
                1,
                rows,
                candidate_width,
                width,
                radix_scratch,
                mask_invalid_indices=True,
            )
        return _hierarchical_topk_out(
            *select_inputs,
            1,
            rows,
            candidate_width,
            width,
            self.workspace.selection_scratch,
            mask_invalid_indices=True,
        )

    def _advance(
        self,
        token_ids: torch.Tensor,
        logprobs: torch.Tensor,
        valid_mask: torch.Tensor,
        *,
        prefill: bool,
        final_decode: bool = False,
        _check_owner: bool = True,
        _validate_inputs: bool = True,
    ) -> None:
        if _check_owner:
            if self._closed:
                raise RuntimeError("Beam runner's session has been released")
            for owner in (
                getattr(self.session.context, "_gr_execution_owner", None),
                self.workspace.execution_owner,
            ):
                owner_beam = getattr(owner, "beam", None)
                if (
                    owner is not None
                    and owner_beam is not self
                    and self not in getattr(owner_beam, "runners", ())
                ):
                    raise RuntimeError("another runner owns the shared Beam execution scratch")
        views = self._step_views
        # Candidate geometry is (rows, K): K is the workspace's column extent.
        rows = 1 if prefill else views.width
        if _validate_inputs:
            candidate_width = views.candidate_width
            for name, tensor, dtype in (
                ("token_ids", token_ids, torch.int32),
                ("logprobs", logprobs, torch.float32),
                ("valid_mask", valid_mask, torch.bool),
            ):
                if (
                    tensor.shape != (rows, candidate_width)
                    or tensor.dtype != dtype
                    or tensor.device != self.state.device
                    or not tensor.is_contiguous()
                ):
                    raise ValueError(
                        f"{name} must be contiguous CUDA {dtype} [{rows}, {candidate_width}]"
                    )
        _launch_beam_step(
            views,
            token_ids,
            logprobs,
            valid_mask,
            rows=rows,
            prefill=prefill,
            final_decode=final_decode,
            select_candidates=self._select_candidates,
            reorder_kv=self._reorder_kv,
        )


@dataclass(frozen=True, slots=True)
class BeamCandidateBatch:
    """Device candidate tensors with immutable request-major row ownership."""

    layout: BeamBatchExecutionView
    token_ids: torch.Tensor
    logprobs: torch.Tensor
    valid_mask: torch.Tensor

    def validate(self, *, prefill: bool, device: torch.device, candidate_width: int) -> None:
        # Rows are Beam rows (batch size, or one row per active Beam); columns
        # are the candidate width K, which is independent of the Beam width.
        rows = self.layout.batch_size if prefill else self.layout.num_execution_rows
        width = candidate_width
        if prefill != (self.layout.kind == "prefill"):
            raise ValueError("candidate stage does not match its batch layout")
        for name, tensor, dtype in (
            ("token_ids", self.token_ids, torch.int32),
            ("logprobs", self.logprobs, torch.float32),
            ("valid_mask", self.valid_mask, torch.bool),
        ):
            if (
                tensor.shape != (rows, width)
                or tensor.dtype != dtype
                or tensor.device != device
                or not tensor.is_contiguous()
            ):
                raise ValueError(f"{name} must be contiguous {dtype} [{rows}, {width}] on {device}")


class BeamBatchSearchRunner:
    """Atomic request-major adapter over existing request-local GPU runners."""

    def __init__(
        self,
        runners: tuple[BeamSearchRunner, ...],
        layout: BeamBatchExecutionView,
    ) -> None:
        if not runners or len(runners) != layout.batch_size:
            raise ValueError("Beam batch runner count must match the execution layout")
        first = runners[0]
        if (
            tuple(runner.state_index for runner in runners) != tuple(range(layout.batch_size))
            or tuple(runner.workspace_index for runner in runners)
            != tuple(range(layout.batch_size))
            or tuple(runner.session.slot for runner in runners) != tuple(range(layout.batch_size))
            or any(runner.state is not first.state for runner in runners)
            or any(runner.workspace is not first.workspace for runner in runners)
            or any(runner.session.context is not first.session.context for runner in runners)
            or first.state.beam_width != layout.beam_width
        ):
            raise ValueError("Beam batch resources do not match request-major row ownership")
        self.runners = runners
        self.layout = layout
        self.state = first.state
        self.workspace = first.workspace
        self.state_index = 0
        self.workspace_index = 0
        self._batch_session_reset: tuple[Any, ...] | None = None
        self._state = {
            name: value
            for name, value in vars(self.state).items()
            if isinstance(value, torch.Tensor)
        }
        batch_size = len(runners)
        self._prefill_step_views: _BeamStepViews | None = None
        self._decode_step_views: _BeamStepViews | None = None
        if batch_size > 1:
            scratch = self.workspace.state_scratch
            assert scratch is not None
            width = self.state.beam_width
            candidate_width = self.workspace.key.top_k
            seq_extent = self.state.sequence.shape[2]
            common = dict(
                batch_size=batch_size,
                width=width,
                candidate_width=candidate_width,
                block=triton.next_power_of_2(width),
                candidate_block=triton.next_power_of_2(candidate_width),
                seq_extent=seq_extent,
                seq_block=triton.next_power_of_2(seq_extent),
                completed_capacity=self.state.completed_capacity,
                kv_capacity=first._kv_capacity,
                max_decode_steps=self.workspace.max_decode_steps,
                beam_scores_batch_stride=self.state.beam_scores.stride(0),
                stop_batch_stride=self.state.stop_token_ids.stride(0),
                seq_batch_stride=self.state.sequence.stride(0),
                history_batch_stride=self.state.history_token_ids.stride(0),
                local_parent_ids=True,
                state=self._state,
                selected_tokens=self.workspace.selected_token_ids,
                selected_parents=self.workspace.selected_parent_ids,
                selected_scores=self.workspace.selected_scores,
                selected_flat=self.workspace.selected_flat_indices,
                next_sequence=self.workspace.next_sequence,
            )
            self._prefill_step_views = _BeamStepViews(
                scratch=_build_batch_scratch_views(scratch, batch_size, candidate_width),
                **common,
            )
            self._decode_step_views = _BeamStepViews(
                scratch=_build_batch_scratch_views(scratch, batch_size * width, candidate_width),
                **common,
            )

    def _assert_execution_owner(self) -> None:
        if any(runner._closed for runner in self.runners):
            raise RuntimeError("Beam runner's session has been released")
        first = self.runners[0]
        for owner in (
            getattr(first.session.context, "_gr_execution_owner", None),
            self.workspace.execution_owner,
        ):
            if owner is not None and getattr(owner, "beam", None) is not self:
                raise RuntimeError("another runner owns the shared Beam execution scratch")

    def _select_candidates_batched(
        self,
        parent_scores: torch.Tensor,
        logprobs: torch.Tensor,
        selection_mask: torch.Tensor,
        rows: int,
        prefill: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, int]:
        return _hierarchical_topk_out(
            parent_scores,
            logprobs,
            selection_mask,
            len(self.runners),
            rows,
            self.workspace.key.top_k,
            self.state.beam_width,
            self.workspace.selection_scratch,
            mask_invalid_indices=True,
        )

    def _reorder_all_kv(self) -> None:
        for runner in self.runners:
            runner._reorder_kv()

    @property
    def session(self) -> BeamSearchSession:
        # Rebind replaces sessions; state/workspace retain their validated storage.
        return self.runners[0].session

    @property
    def sessions(self) -> tuple[BeamSearchSession, ...]:
        return tuple(runner.session for runner in self.runners)

    @property
    def closed(self) -> bool:
        return all(runner._closed for runner in self.runners)

    def assert_layout(self, layout: BeamBatchExecutionView) -> None:
        self.layout.assert_same_logical_batch(layout)
        if layout.batch_size != len(self.runners):
            raise ValueError("Beam batch size changed after resource binding")

    def reset_for_session(self) -> None:
        if not self.closed:
            raise RuntimeError("Session reset requires a released Beam runner")
        batch_size = len(self.runners)
        if batch_size == 1:
            self.runners[0].reset_for_session()
            return
        plan = self._batch_session_reset
        if plan is None:
            excluded = {
                "sequence",
                "beam_scores",
                "max_new_tokens_tensor",
                "stop_token_ids",
                "num_stop_tokens",
                "ignore_stop_tokens",
            }
            rows: list[tuple[torch.Tensor, bool]] = []
            contiguous = True
            for name, value in vars(self.state).items():
                if isinstance(value, torch.Tensor) and name not in excluded:
                    sliced = value[:batch_size]
                    if not sliced.is_contiguous():
                        contiguous = False
                        break
                    rows.append((sliced, name == "completed_scores"))
            decision = self.state.decision
            if contiguous:
                for value in (decision.sequence, decision.beam_scores, decision.group_token_num):
                    sliced = value[:batch_size]
                    if not sliced.is_contiguous():
                        contiguous = False
                        break
                    rows.append((sliced, False))
            if not contiguous:
                for runner in self.runners:
                    runner.reset_for_session()
                return
            tensors = tuple(value for value, _ in rows)
            sizes = tuple(value.numel() for value in tensors)
            starts = [0]
            for size in sizes:
                starts.append(starts[-1] + triton.cdiv(size, 256))
            plan = (tensors, sizes, tuple(starts), tuple(fill for _, fill in rows))
            self._batch_session_reset = plan
        tensors, sizes, starts, negative_infinity = plan
        ops._reset_session_state_kernel[(starts[-1],)](
            tensors, sizes, starts, negative_infinity, BLOCK=256, num_warps=4
        )

    def _advance_batched(
        self,
        candidates: BeamCandidateBatch,
        *,
        prefill: bool,
        final_decode: bool = False,
        _check_owner: bool = True,
    ) -> None:
        if _check_owner:
            self._assert_execution_owner()
        views = self._prefill_step_views if prefill else self._decode_step_views
        assert views is not None
        rows = 1 if prefill else views.width
        total_rows = views.batch_size * rows
        if candidates.token_ids.shape[0] != total_rows:
            raise ValueError(
                f"token_ids must have {total_rows} rows (batch_size * {rows}), "
                f"got {candidates.token_ids.shape[0]}"
            )
        _launch_beam_step(
            views,
            candidates.token_ids,
            candidates.logprobs,
            candidates.valid_mask,
            rows=rows,
            prefill=prefill,
            final_decode=final_decode,
            select_candidates=self._select_candidates_batched,
            reorder_kv=self._reorder_all_kv,
        )

    def initialize_from_prefill(self, candidates: BeamCandidateBatch) -> None:
        candidates.validate(
            prefill=True,
            device=self.state.device,
            candidate_width=self.workspace.key.top_k,
        )
        self.assert_layout(candidates.layout)
        self._assert_execution_owner()
        if len(self.runners) == 1:
            self.runners[0]._advance(
                candidates.token_ids,
                candidates.logprobs,
                candidates.valid_mask,
                prefill=True,
                _check_owner=False,
                _validate_inputs=False,
            )
            return
        if self.workspace.key.top_k == self.state.beam_width:
            self._advance_batched(candidates, prefill=True, _check_owner=False)
            return
        for index, runner in enumerate(self.runners):
            row = slice(index, index + 1)
            runner._advance(
                candidates.token_ids[row],
                candidates.logprobs[row],
                candidates.valid_mask[row],
                prefill=True,
                _check_owner=False,
                _validate_inputs=False,
            )

    def advance(self, candidates: BeamCandidateBatch) -> None:
        candidates.validate(
            prefill=False,
            device=self.state.device,
            candidate_width=self.workspace.key.top_k,
        )
        self.assert_layout(candidates.layout)
        self._assert_execution_owner()
        width = self.state.beam_width
        expected_rows = len(self.runners) * width
        if candidates.token_ids.shape[0] != expected_rows:
            raise ValueError(
                f"token_ids must have {expected_rows} rows (batch_size * beam_width), "
                f"got {candidates.token_ids.shape[0]}"
            )
        final_decode = candidates.layout.stage_index + 1 == self.state.max_new_tokens
        if len(self.runners) == 1:
            self.runners[0]._advance(
                candidates.token_ids,
                candidates.logprobs,
                candidates.valid_mask,
                prefill=False,
                final_decode=final_decode,
                _check_owner=False,
                _validate_inputs=False,
            )
            return
        # Opt-in radix selection uses per-runner batch_size=1 scratch and graphs;
        # keep the per-runner path when radix_scratch is active (unless final_decode
        # skips selection altogether).
        if final_decode or self.workspace.radix_scratch is None:
            self._advance_batched(
                candidates,
                prefill=False,
                final_decode=final_decode,
                _check_owner=False,
            )
            return
        for index, runner in enumerate(self.runners):
            rows = slice(index * width, (index + 1) * width)
            runner._advance(
                candidates.token_ids[rows],
                candidates.logprobs[rows],
                candidates.valid_mask[rows],
                prefill=False,
                final_decode=final_decode,
                _check_owner=False,
                _validate_inputs=False,
            )

    def end_session(self, consumer_done: torch.Event | None = None) -> None:
        if self.closed:
            return
        if torch.cuda.is_initialized() and torch.cuda.is_current_stream_capturing():
            raise RuntimeError("Beam end_session cannot run during CUDA graph capture")
        stream = torch.cuda.current_stream(self.state.device)
        consumer_pending = False
        if consumer_done is not None and not consumer_done.query():
            stream.wait_event(consumer_done)
            consumer_pending = True
        if consumer_pending or not stream.query():
            done = torch.Event()
            done.record(stream)
            done.synchronize()
        for runner in self.runners:
            if not runner._closed:
                runner.session.end_session()
                runner._closed = True
