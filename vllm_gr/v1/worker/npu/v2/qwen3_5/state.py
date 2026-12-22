# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Hybrid attention inputs and parent-indexed history for Ascend Beam stages."""

import os
from contextlib import contextmanager
from types import SimpleNamespace
from typing import TYPE_CHECKING

import torch

from vllm_gr.platforms.ascend.beam.base import BeamStagePlan

from ..parallel.collectives import TensorParallelContext
from ..parallel.partition import BeamPartition
from .beam_state import capture_context, xattention_decode_metadata
from .layout import DENSE_08, Layout
from .user_cache import History, HybridUserCache, LayerPairs, checkpoint_length
from .weights import GDNWeights

if TYPE_CHECKING:
    from .decoder import BeamDecoder


class HybridState:
    xattention_page_size = 128
    xattention_flag = "GR_QWEN3_5_XATTENTION"

    def __init__(
        self, config, layout: Layout = DENSE_08, *, tp: TensorParallelContext | None = None
    ):
        self.tp = tp
        self.rank = tp.layout.rank if tp else 0
        self.partition: BeamPartition | None = None
        self.layout = layout.for_rank(tp.layout) if tp else layout
        self.expected_layers = layout.layers
        self.gdn_weights: dict[str, GDNWeights] = {}
        self.mask = None
        self.prefix_kv: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
        self.suffix_kv: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
        self.gdn: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
        self.prefill_tokens: int | None = None
        self.parents: torch.Tensor | None = None
        self.seen: set[str] = set()
        self.config = config
        self.decoder: BeamDecoder | None = None
        self.user_cache = HybridUserCache()
        self.user_kv_enabled = os.getenv("GR_QWEN3_5_USER_KV") == "1"
        self.initial: History | None = None
        self.capture_length = 0
        self.checkpoint_gdn: LayerPairs = {}

    def set_parents(self, tokens, parents=None):
        if self.prefill_tokens is None:
            raise RuntimeError("Beam parents require a completed Prefill")
        if parents is None:
            parents = torch.zeros_like(tokens, dtype=torch.int64)
        self.parents = parents.reshape(-1).to(dtype=torch.int64, copy=True).clamp_min_(0)

    def _configure_rows(self):
        if self.tp is None:
            self.start, self.rows = 0, self.total_rows
        else:
            self.start, self.rows, self.partition = self.tp.input_rows(
                self.total_rows, prefill=self.prefill
            )

    @contextmanager
    def forward(self, view, is_last, *, initial=None, capture=None):
        self.prefill = view.kind == "prefill"
        self.initial = initial
        self.capture_length = checkpoint_length(capture[0]) if capture else 0
        self.is_last = is_last
        self.step = view.stage_index
        length = view.num_prompt_tokens_by_request[0]
        if self.prefill:
            self.xattention = os.getenv(self.xattention_flag) == "1"
            if self.xattention and (length % self.xattention_page_size or view.beam_width != 128):
                raise ValueError("XAttention 128 requires a page-aligned prompt and Beam128")
            self.prefill_tokens = length
            self.total_rows = length - (initial.length if initial else 0)
            self.gdn.clear()
            self.prefix_kv.clear()
            self.suffix_kv.clear()
            self.parents = None
        else:
            if length != self.prefill_tokens or self.parents is None:
                raise RuntimeError("Decode requires matching Prefill and parent indices")
            self.total_rows = view.input_width
        self.use_xattention = not self.prefill and self.xattention
        self.seen.clear()
        self._configure_rows()
        try:
            yield
            actual = (len(self.seen), len(self.gdn), len(self.prefix_kv))
            if actual != self.expected_layers:
                raise RuntimeError(
                    f"Missing hybrid layers in the Beam graph: got {actual}, expected {self.expected_layers}"
                )
            if self.capture_length:
                if self.checkpoint_gdn.keys() != self.gdn.keys():
                    raise RuntimeError("Incomplete GDN user history")
                saved = {
                    name: (k[: self.capture_length], v[: self.capture_length])
                    for name, (k, v) in self.prefix_kv.items()
                }
                self.user_cache.stage(*capture, length, self.checkpoint_gdn, saved)
        finally:
            self.initial = None
            self.capture_length = 0
            self.checkpoint_gdn.clear()

    def _chunk_metadata(self, rows, device):
        from vllm_ascend.attention.gdn_attn_builder import (
            _build_non_spec_chunked_prefill_metadata,
        )

        starts = torch.tensor([0, rows], dtype=torch.int32, device="cpu")
        return starts.to(device), _build_non_spec_chunked_prefill_metadata(
            SimpleNamespace(vllm_config=self.config), starts, device
        )

    def _initialize_metadata(self, device):
        if self.prefill:
            self.query_start, self.prefill_chunk = self._chunk_metadata(self.total_rows, device)
            if self.capture_length:
                self.checkpoint_start, self.checkpoint_chunk = self._chunk_metadata(
                    self.capture_length, device
                )
            self.mask = torch.triu(
                torch.ones((2048, 2048), dtype=torch.bool, device=device), diagonal=1
            )
        else:
            self.query_start = torch.arange(self.total_rows + 1, dtype=torch.int32, device=device)
            self.slots = self.query_start[:-1]
            length = self.prefill_tokens
            if length is None:
                raise RuntimeError("Decode requires a completed Prefill")
            if self.use_xattention:
                self.xattention_metadata = xattention_decode_metadata(
                    length, self.xattention_page_size, self.step, device
                )

    def _validate_layers(self, layers):
        assert self.tp is not None
        sp = self.tp.policy.flashcomm
        ep = self.tp.policy.ep_size
        if len(layers) != self.expected_layers[0]:
            raise RuntimeError("Missing Qwen3.5 decoder layers")
        for layer in layers:
            moe = layer.mlp.experts.moe_config
            if (
                layer.use_attn_reduce_scatter_for_moe != sp
                or moe.is_sequence_parallel != sp
                or moe.ep_size != ep
            ):
                raise RuntimeError("Qwen3.5 SP/EP layout differs from the requested mode")

    def _selected_hidden(self, hidden):
        if not self.prefill:
            return hidden
        last = hidden[-1:]
        return self.tp.final_prompt_row(last) if self.tp is not None else last

    def forward_hidden(self, model, ids, positions):
        from vllm.forward_context import get_forward_context

        from .decoder import BeamDecoder

        if self.decoder is None:
            self.decoder = BeamDecoder(model, self)
        with capture_context(get_forward_context()):
            hidden = self.decoder.run(ids, positions)
        return self._selected_hidden(hidden)

    @staticmethod
    def _cold_prompt(frame, view, upload):
        """The hybrid history starts from one complete, uncached prompt."""
        (req,) = frame.scheduled_new_reqs
        (length,) = view.num_prompt_tokens_by_request
        if (
            req.req_id != view.request_ids[0]
            or req.num_computed_tokens
            or req.replay_start
            or len(req.prefill_token_ids) != length
            or frame.num_scheduled_tokens[req.req_id] != length
        ):
            raise ValueError("Hybrid Beam requires one complete cold Prefill")
        ids = upload(req.prefill_token_ids, torch.int32)
        return ids, torch.arange(length, device=ids.device)

    def _user_prefill(self, step, prompt_length):
        """Repeat the original full Prefill when the saved shape is incompatible."""
        ref = step.metadata.hybrid_user_kv
        salt = step.metadata.hybrid_cache_salt
        if (
            self.layout != DENSE_08
            or self.tp is not None
            or not self.config.model_config.enforce_eager
            or not self.user_kv_enabled
            or not 0 < ref.history_length < prompt_length
        ):
            raise ValueError("Hybrid user KV requires eager Qwen3.5-0.8B with a nonempty suffix")
        entry = self.user_cache.lookup(ref, salt, prompt_length)
        return entry, (ref, salt) if ref.operation == "populate" else None

    @contextmanager
    def prepare_stage(self, frame, step, *, model, upload):
        view = step.view
        is_last = step.metadata.is_last_stage
        if step.metadata.user_kv_managed:
            raise ValueError("Hybrid Beam does not support user KV")
        if view.batch_size != 1 or not step.constrained:
            raise ValueError("Qwen3.5 requires one constrained request")
        if view.stage_index not in (0, 1, 2) or is_last != (view.stage_index == 2):
            raise ValueError("Expected one Prefill followed by two Decode steps")
        if (
            view.output_width != view.beam_width
            or view.candidate_top_k != view.beam_width
            or any(w != view.beam_width for w in view.dynamic_beam_widths or ())
        ):
            raise ValueError("Qwen3.5 requires a fixed Beam width and matching candidate width")
        initial = None
        capture = None
        if step.decode_inputs is None:
            ids, positions = self._cold_prompt(frame, view, upload)
            if step.metadata.hybrid_user_kv is not None:
                initial, capture = self._user_prefill(step, ids.numel())
                if initial is not None:
                    ids, positions = ids[initial.length :], positions[initial.length :]
        else:
            ids, positions = step.decode_inputs
            ids = ids.to(torch.int32)

        from vllm.config import CUDAGraphMode
        from vllm_ascend.ascend_forward_context import set_ascend_forward_context

        # FlashComm uses the global token count before SP narrows the input rows.
        with (
            set_ascend_forward_context(
                {},
                self.config,
                num_tokens=ids.numel(),
                model_instance=model,
                aclgraph_runtime_mode=CUDAGraphMode.NONE,
                skip_compiled=True,
            ),
            self.forward(view, is_last, initial=initial, capture=capture),
        ):
            if ids.shape[0] != self.total_rows or positions.shape[-1] != self.total_rows:
                raise RuntimeError("Qwen requires unsharded token IDs and positions")
            if self.rows != self.total_rows:
                ids = ids.narrow(0, self.start, self.rows)
            # Decode reuses Prefill addresses, so key all stages by the Decode mode.
            mode = "xattention" if self.xattention else "reference"
            yield BeamStagePlan(view, ids, self.parents, mode, self, positions)

    def bind(self, positions, parents):
        device = positions.device
        self._initialize_metadata(device)
        self.static_slot = torch.zeros(1, dtype=torch.int32, device=device)
        self.has_initial_state = torch.full(
            (1,), self.initial is not None, dtype=torch.bool, device=device
        )
        self.full_pos = positions
        if not self.prefill:
            if parents is None:
                raise RuntimeError("Decode requires parent beam indices")
            self.all_parents = parents
            # Ascend GDN expects the initial offset followed by one length per beam.
            self.decode_lengths = torch.ones_like(self.query_start)
            self.decode_lengths[0].zero_()
        return (
            self.query_start,
            self.static_slot,
            self.has_initial_state,
            self.mask,
            self.prefill_chunk if self.prefill else (self.slots, self.decode_lengths),
            self.xattention_metadata if self.use_xattention else None,
        )

    def finish_user_history(self, *, success: bool) -> None:
        self.user_cache.finish(success=success)

    def snapshot(self):
        return dict(self.gdn), dict(self.prefix_kv), dict(self.suffix_kv), set(self.seen)

    def restore(self, history):
        # Restore references, not device copies. A later stage may mutate the maps.
        gdn, prefix, suffix, seen = history
        self.gdn, self.prefix_kv, self.suffix_kv = dict(gdn), dict(prefix), dict(suffix)
        self.seen = set(seen)
