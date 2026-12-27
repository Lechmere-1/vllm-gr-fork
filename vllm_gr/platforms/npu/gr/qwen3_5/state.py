# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Hybrid attention inputs and parent-indexed history for Ascend Beam stages."""

import os
from contextlib import contextmanager
from typing import TYPE_CHECKING

import torch

from vllm_gr.platforms.npu.gr.beam.base import BeamStagePlan

from .beam_state import capture_context, xattention_decode_metadata
from .layout import DENSE_08, Layout
from .user_cache import History, HybridUserCache, LayerPairs, checkpoint_length
from .weights import GDNWeights

if TYPE_CHECKING:
    from .decoder import BeamDecoder


class HybridState:
    xattention_page_size = 128
    xattention_flag = "GR_QWEN3_5_XATTENTION"

    def __init__(self, config, layout: Layout = DENSE_08):
        self.rank = 0
        self.layout = layout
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
        self.start, self.rows = 0, self.total_rows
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
                self.user_cache.stage(capture[0], capture[1], length, self.checkpoint_gdn, saved)
        finally:
            self.initial = None
            self.capture_length = 0
            self.checkpoint_gdn.clear()

    def _initialize_metadata(self, device):
        if self.prefill:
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

    def _selected_hidden(self, hidden):
        if not self.prefill:
            return hidden
        return hidden[-1:]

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
        entry, capture = self._lookup_user_history(step, prompt_length)
        if capture is None:
            return entry, None

        # Only the recurrent matrices use FP32. The three-row convolution
        # windows and both GQA tensors retain the model's activation dtype.
        length = checkpoint_length(capture[0])
        _, linear, full = self.layout.layers
        recurrent = linear * self.layout.value_dim * 128 * torch.float32.itemsize
        windows = linear * 3 * self.layout.conv_dim
        kv = full * 2 * length * self.layout.kv_heads * 256
        size = recurrent + (windows + kv) * self.config.model_config.dtype.itemsize
        # Keep the full prompt but skip checkpoint export before the forward.
        return entry, capture if size <= self.user_cache.max_bytes else None

    def _lookup_user_history(self, step, prompt_length):
        """Repeat the original full Prefill when the saved shape is incompatible."""
        ref = step.metadata.hybrid_user_kv
        salt = step.metadata.hybrid_cache_salt
        if (
            self.layout != DENSE_08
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
        if step.metadata.user_kv_plan is not None:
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

        from vllm.config import CUDAGraphMode, set_current_vllm_config
        from vllm.forward_context import set_forward_context

        with (
            set_current_vllm_config(self.config),
            set_forward_context(
                {},
                self.config,
                num_tokens=ids.numel(),
                cudagraph_runtime_mode=CUDAGraphMode.NONE,
                skip_compiled=True,
            ),
            self.forward(view, is_last, initial=initial, capture=capture),
        ):
            if ids.shape[0] != self.total_rows or positions.shape[-1] != self.total_rows:
                raise RuntimeError("Qwen requires token IDs and positions for every input row")
            # Decode reuses Prefill addresses, so key all stages by the Decode mode.
            mode = "xattention" if self.xattention else "reference"
            yield BeamStagePlan(view, ids, self.parents, mode, self, positions)

    def bind(self, positions, parents):
        device = positions.device
        self._initialize_metadata(device)
        self.full_pos = positions
        if not self.prefill:
            if parents is None:
                raise RuntimeError("Decode requires parent beam indices")
            self.all_parents = parents
            # Ascend GDN expects the initial offset followed by one length per beam.
            self.decode_lengths = torch.ones_like(self.query_start)
            self.decode_lengths[0].zero_()
        # Pin tensors captured by this graph independently of the next stage.
        if self.prefill:
            return self.mask, self.initial
        return (
            self.slots,
            self.decode_lengths,
            (self.xattention_metadata if self.use_xattention else None),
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
