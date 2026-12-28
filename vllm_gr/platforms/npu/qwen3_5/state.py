# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Hybrid attention inputs and parent-indexed history for Ascend Beam stages."""

import os
from contextlib import contextmanager
from typing import TYPE_CHECKING

import torch

from vllm_gr.platforms.npu.beam.base import BeamStagePlan

from .beam_state import capture_context, xattention_decode_metadata
from .bucket_prefill import BucketPrefill, SuffixBucket
from .layout import DENSE_08, Layout
from .split_decode import SplitDecode
from .user_cache import (
    SUFFIX_CHECKPOINT,
    GraphHistory,
    History,
    HybridCapacityError,
    HybridUserCache,
    LayerPairs,
    checkpoint_length,
)
from .weights import GDNWeights

if TYPE_CHECKING:
    from .decoder import BeamDecoder


class BucketOutputs:
    """One live Decode input bank for mutually exclusive startup buckets."""

    def __init__(self, capacity: int):
        self.capacity = capacity
        self.gdn: LayerPairs = {}
        self.prefix_kv: LayerPairs = {}

    def store(self, gdn: LayerPairs, prefix_kv: LayerPairs) -> None:
        # The dry run allocates the bank outside capture. Each graph retains
        # its own views with the right length, never the request's history.
        for name, (conv, matrix) in gdn.items():
            if name not in self.gdn:
                self.gdn[name] = (torch.empty_like(conv), torch.empty_like(matrix))
            window, state = self.gdn[name]
            window.copy_(conv)
            state.copy_(matrix)
            gdn[name] = (window, state)
        for name, (key, value) in prefix_kv.items():
            rows = key.shape[0]
            if rows > self.capacity or rows != value.shape[0]:
                raise ValueError("Invalid joint Prefill output length")
            if name not in self.prefix_kv:
                self.prefix_kv[name] = (
                    key.new_empty((self.capacity, *key.shape[1:])),
                    value.new_empty((self.capacity, *value.shape[1:])),
                )
            keys, values = self.prefix_kv[name]
            prefix_kv[name] = keys[:rows].copy_(key), values[:rows].copy_(value)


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
        self.initial: History | GraphHistory | None = None
        self.graph_variant: tuple[str, int] | None = None
        self.split_attention = None
        self.decode_scratch: LayerPairs = {}
        self.prefill_bucket: BucketPrefill | None = None
        self.bucket_outputs: BucketOutputs | None = None
        self.capture_length = 0
        self.correction_staging: GraphHistory | None = None
        self.fork = None
        self.checkpoint_gdn: LayerPairs = {}
        self.export_slot: LayerPairs | None = None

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
                if capture[0].operation == "reuse":
                    self.user_cache.stage_correction(
                        capture[0],
                        capture[1],
                        length,
                        self.checkpoint_gdn,
                        saved,
                        staging=self.correction_staging,
                    )
                    return
                plan = None
                config = self.config.model_config
                if (
                    config.dtype == torch.bfloat16
                    and config.quantization is None
                    and self.config.lora_config is None
                    and not (
                        self.user_cache.all_suffixes
                        and capture[0].history_length == SUFFIX_CHECKPOINT
                        and length in self.user_cache.suffix_routes
                    )
                ):
                    from .suffix_projection import plan_projections

                    plan = plan_projections(
                        self.full_pos.device, length, length - self.capture_length
                    )
                try:
                    self.user_cache.stage(
                        capture[0],
                        capture[1],
                        length,
                        self.checkpoint_gdn,
                        saved,
                        projections=plan,
                        owner=(view.session_id, view.owner_generation),
                    )
                except HybridCapacityError:
                    # Finish the forward normally. A missing staged write is reported
                    # to the requesting client by the scheduler's publish check.
                    pass
        finally:
            self.initial = None
            self.correction_staging = None
            self.capture_length = 0
            self.checkpoint_gdn.clear()

    def _initialize_metadata(self, device):
        if self.prefill:
            # FIA only reads this fixed causal mask. Pin one copy per device.
            if self.mask is None or self.mask.device != device:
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
        if not self.prefill or self.prefill_bucket is not None:
            return hidden
        return hidden[-1:]

    def forward_hidden(self, model, ids, positions):
        from vllm.forward_context import get_forward_context

        from .decoder import BeamDecoder

        if self.decoder is None:
            self.decoder = BeamDecoder(model, self)
        with capture_context(get_forward_context()):
            if self.fork is not None:
                start, pair = self.fork.shared, self.fork.pair_shared
                positions = torch.cat((positions, positions[start:], positions[pair:]))
                compact = self.fork.initial_down is not None
                if compact:
                    ids = torch.cat((ids, ids[256:512]))
                else:
                    ids = torch.cat((ids, ids[start:], ids[pair:]))
                self.decoder.export_history(ids, positions, compact=compact)
                return None
            hidden = self.decoder.run(ids, positions)
            if self.prefill_bucket is not None and self.bucket_outputs is not None:
                self.bucket_outputs.store(self.gdn, self.prefix_kv)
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
            or not self.user_kv_enabled
            or not 0 < ref.history_length < prompt_length
        ):
            raise ValueError("Hybrid user KV requires Qwen3.5-0.8B with a nonempty suffix")
        allow_bucket = (
            step.view.beam_width == 128
            and os.getenv(self.xattention_flag) != "1"
            and not self.config.model_config.enforce_eager
        )
        entry = self.user_cache.lookup(ref, salt, prompt_length, allow_bucket=allow_bucket)
        capture = ref.operation == "populate" or (
            entry is None
            and allow_bucket
            and self.user_cache.wants_correction(ref, salt, prompt_length)
        )
        return entry, (ref, salt) if capture else None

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
            self.graph_variant = None
            ids, positions = self._cold_prompt(frame, view, upload)
            if step.metadata.hybrid_user_kv is not None:
                initial, capture = self._user_prefill(step, ids.numel())
                if not self.config.model_config.enforce_eager:
                    if (
                        capture is not None
                        and self.user_cache.fork is not None
                        and view.beam_width == 128
                        and os.getenv(self.xattention_flag) != "1"
                        and capture[0].history_length == SUFFIX_CHECKPOINT
                        and ids.numel() in self.user_cache.suffix_routes
                    ):
                        initial = self.user_cache.stage_joint(
                            capture[0],
                            capture[1],
                            ids,
                            positions,
                            owner=(view.session_id, view.owner_generation),
                        )
                        capture = None
                    if initial is not None:
                        self.graph_variant = ("reuse", initial.length)
                    elif capture is not None and (boundary := checkpoint_length(capture[0])):
                        self.graph_variant = ("populate", boundary)
                if initial is not None:
                    ids, positions = ids[initial.length :], positions[initial.length :]
        else:
            ids, positions = step.decode_inputs
            ids = ids.to(torch.int32)

        with self._model_stage(view, is_last, model, ids, positions, initial, capture) as plan:
            yield plan

    def suffix_staging(self):
        """Use the preceding synthetic Prefill for layer shapes only."""
        return GraphHistory(
            SUFFIX_CHECKPOINT,
            SUFFIX_CHECKPOINT,
            None,
            {name: (torch.zeros_like(c), torch.zeros_like(m)) for name, (c, m) in self.gdn.items()},
            {
                name: (
                    torch.zeros_like(k[:SUFFIX_CHECKPOINT]),
                    torch.zeros_like(v[:SUFFIX_CHECKPOINT]),
                )
                for name, (k, v) in self.prefix_kv.items()
            },
        )

    def warmup_stage(self, model, device, capacity: int, step: int, *, staging=None):
        """Use synthetic model inputs only. No scheduler session or user cache lookup."""
        from vllm_gr.v1.beam.execution_batch import BeamBatchExecutionView

        view = BeamBatchExecutionView(
            session_id="warmup",
            dispatch_id=step,
            stage_index=step,
            kind="decode" if step else "prefill",
            decode_step=step - 1 if step else None,
            owner_generation=0,
            request_ids=("warmup",),
            num_prompt_tokens_by_request=(capacity,),
            beam_width=128,
            produces_output=True,
        )
        offset = 0 if staging is None else staging.length
        rows = view.input_width if step else capacity - offset
        initial = None
        if staging is not None:
            from .suffix_projection import plan_projections

            # Projection order belongs to the padded graph shape, not to the
            # original request that wrote this user's history.
            initial = GraphHistory(
                offset, capacity, plan_projections(device, capacity, rows), staging.gdn, staging.gqa
            )
        ids = torch.zeros(rows, device=device, dtype=torch.int32)
        if step:
            self.set_parents(ids)
            positions = torch.full((rows,), capacity + step - 1, device=device, dtype=torch.long)
        else:
            positions = torch.arange(offset, capacity, device=device)
        return self._model_stage(view, step == 2, model, ids, positions, initial, None)

    @contextmanager
    def _model_stage(self, view, is_last, model, ids, positions, initial, capture):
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
            adaptive = self.layout == DENSE_08 and not self.xattention
            bucket = (
                adaptive
                and view.beam_width == 128
                and self.prefill
                and (
                    capture is None
                    or (
                        self.user_cache.all_suffixes
                        and capture[0].history_length == SUFFIX_CHECKPOINT
                    )
                )
                and self.config is not None
                and self.config.model_config.dtype == torch.bfloat16
                and self.config.model_config.quantization is None
                and self.config.lora_config is None
            )
            yield BeamStagePlan(
                view,
                ids,
                self.parents,
                mode,
                self,
                positions,
                self.graph_variant,
                adaptive_graph=adaptive,
                bind_graph_input=self._bind_graph_input if initial is not None else None,
                split_decode=SplitDecode
                if adaptive and view.beam_width == 128 and not self.prefill
                else None,
                bucket_prefill=(SuffixBucket if initial is not None else BucketPrefill)
                if bucket
                else None,
            )

    def _bind_graph_input(self, slot: GraphHistory | None) -> GraphHistory:
        assert isinstance(self.initial, History)
        self.initial = GraphHistory.prepare(slot, self.initial)
        return self.initial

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

    def snapshot(self, *, include_prefix=True):
        return (
            dict(self.gdn),
            dict(self.prefix_kv) if include_prefix else {},
            dict(self.suffix_kv),
            set(self.seen),
            dict(self.checkpoint_gdn),
        )

    def restore(self, history):
        # Restore references, not device copies. A later stage may mutate the maps.
        gdn, prefix, suffix, seen, checkpoint = history
        self.checkpoint_gdn = dict(checkpoint)
        self.gdn, self.prefix_kv, self.suffix_kv = dict(gdn), dict(prefix), dict(suffix)
        self.seen = set(seen)
