# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Worker-owned ACL Graphs for GR Prefill and Beam Decode only."""

from __future__ import annotations

from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, field
from typing import Any

import torch
from vllm.forward_context import BatchDescriptor
from vllm.utils.math_utils import cdiv

from vllm_gr.logger import init_logger
from vllm_gr.platforms.ascend import ASCEND_KV_BLOCK_SIZE
from vllm_gr.platforms.ascend.beam.base import BeamStagePlan
from vllm_gr.v1.attention.backends.ascend.decode import engine_mode
from vllm_gr.v1.attention.backends.ascend_v2 import (
    AscendAttentionMetadata,
    BeamDecodeMetadata,
)
from vllm_gr.v1.beam.admission import beam_execution_batch_limit
from vllm_gr.v1.worker.tensor_binding import graph_tensor_binding

from .beam_state import PackedSuffixKV

logger = init_logger(__name__)
# Compatibility marker for capture accounting changes outside the plan fields.
_GRAPH_ACCOUNTING_POLICY = "capture-free-memory-delta"


@contextmanager
def _cleanup_on_graph_error(cleanup, *args):
    try:
        yield
    except BaseException as error:
        try:
            cleanup(*args)
        except BaseException as cleanup_error:
            error.add_note(f"Ascend GR graph cleanup also failed: {cleanup_error!r}")
        raise


def padded_tnd_lengths(query_starts, seq_lens, bucket):
    """Extend the final request behind its real query and KV tokens."""
    pad = bucket - query_starts[-1]
    if pad < 0:
        raise ValueError("Prefill exceeds its graph bucket")
    q_ends = list(query_starts[1:])
    kv_lens = list(seq_lens)
    q_ends[-1] += pad
    kv_lens[-1] += pad
    return q_ends, kv_lens


def parse_bsnd_specs(raw, buckets):
    specs = set()
    for item in raw.split(";"):
        if not item.strip():
            continue
        total, batch = map(int, item.split(","))
        if total not in buckets or batch not in (1, 2, 4) or total % batch:
            raise ValueError("BSND requires configured T divisible by B in (1, 2, 4)")
        specs.add((total, batch))
    return tuple(sorted(specs))


@dataclass
class PrefillGraph:
    layout: str
    capacity: int
    batch: int
    ids: torch.Tensor
    positions: torch.Tensor
    slots: torch.Tensor
    scratch_slots: torch.Tensor
    block_table: torch.Tensor
    max_kvlen: int
    graph: object = None
    output: torch.Tensor | None = None
    compact: torch.Tensor | None = None
    capturing: bool = False
    tasks: list = field(default_factory=list)
    workspaces: dict = field(default_factory=dict)
    lses: dict = field(default_factory=dict)
    shared_workspaces: list[torch.Tensor] | None = None
    _last_update_signature: tuple[Any, ...] | None = field(default=None, init=False, repr=False)

    @property
    def ready(self) -> bool:
        return (
            self.graph is not None
            and self.output is not None
            and (self.layout != "BSND" or self.compact is not None)
        )

    def fia(self, kwargs, output):
        """Bind FIA to a fixed workspace; record only host-varying TND tasks."""
        import torch_npu

        q = kwargs["query"]
        k = kwargs["key"]
        key = (
            tuple(q.shape),
            tuple(k.shape),
            q.dtype,
            kwargs["num_query_heads"],
            kwargs["num_key_value_heads"],
            kwargs["softmax_scale"],
        )
        workspace = self.workspaces.get(key)
        if workspace is None:
            ws_kwargs = dict(kwargs)
            if self.layout == "TND":
                ws_kwargs["actual_seq_kvlen"] = [self.max_kvlen] * len(kwargs["actual_seq_qlen"])
            workspace = torch_npu._npu_fused_infer_attention_score_v2_get_max_workspace(**ws_kwargs)
            if self.shared_workspaces is not None:
                for candidate in self.shared_workspaces:
                    if (
                        candidate.dtype == workspace.dtype
                        and candidate.device == workspace.device
                        and candidate.numel() >= workspace.numel()
                    ):
                        workspace = candidate
                        break
                else:
                    # Preserve all buffers already bound to a captured graph.
                    self.shared_workspaces.append(workspace)
            self.workspaces[key] = workspace
        lse = self.lses.get(key)
        if lse is None:
            lse = torch.empty(1, dtype=output.dtype, device=output.device)
            self.lses[key] = lse
        args = dict(kwargs, workspace=workspace, out=[output, lse])
        operation = torch_npu.npu_fused_infer_attention_score_v2.out
        if self.capturing and self.layout == "TND":
            stream = torch.npu.current_stream()
            torch.npu.graph_task_group_begin(stream)
            with _cleanup_on_graph_error(torch.npu.graph_task_group_end, stream):
                operation(**args)
            handle = torch.npu.graph_task_group_end(stream)
            # The graph pool owns its intermediate storage. Keep pointer
            # aliases for the update rather than retaining all layer activations.
            weak = torch_npu._C._weak_ref_tensor
            retained = {
                key: weak(value) if isinstance(value, torch.Tensor) else value
                for key, value in args.items()
            }
            retained["out"] = [weak(output), weak(lse)]
            self.tasks.append((handle, retained))
            self._last_update_signature = None
        else:
            operation(**args)

    def update(self, stream, q_ends, kv_lens, block_table):
        import torch_npu

        serving = torch.npu.current_stream()
        signature = (serving, tuple(q_ends), tuple(kv_lens), graph_tensor_binding(block_table))
        # Replay refreshes the bound block-table storage even when the FIA
        # geometry stays the same. Capturing another task invalidates the key.
        if signature == self._last_update_signature:
            return

        self._last_update_signature = None
        with torch.npu.stream(stream):
            stream.wait_stream(serving)
            for handle, args in self.tasks:
                runtime = dict(
                    args,
                    actual_seq_qlen=q_ends,
                    actual_seq_kvlen=kv_lens,
                    block_table=block_table,
                )
                torch.npu.graph_task_update_begin(stream, handle)
                with _cleanup_on_graph_error(torch.npu.graph_task_update_end, stream):
                    torch_npu.npu_fused_infer_attention_score_v2.out(**runtime)
                torch.npu.graph_task_update_end(stream)
        serving.wait_stream(stream)
        self._last_update_signature = signature


@dataclass
class DecodeGraph:
    ids: torch.Tensor
    positions: torch.Tensor
    metadata: BeamDecodeMetadata
    suffix_bank: PackedSuffixKV
    graph: object = None
    output: torch.Tensor | None = None


@dataclass
class StageGraph:
    """One forward with fixed device addresses shared with the next stage."""

    ids: torch.Tensor
    positions: torch.Tensor
    parents: torch.Tensor | None
    bindings: Any = None
    history: Any = None
    graph: Any = None
    output: torch.Tensor | None = None


@dataclass(frozen=True)
class BeamPiecewiseDescriptor(BatchDescriptor):
    """Separate GR input addresses from the vendor request graph keys."""

    owner: object = field(default_factory=object)


@dataclass
class PiecewiseDecode:
    descriptor: BeamPiecewiseDescriptor
    ids: torch.Tensor
    positions: torch.Tensor
    ready: bool = False


class AscendGraphManager:
    """Capture paged Beam graphs at startup or dependent stages on first use."""

    def __init__(self, runner, gr, options, *, staged=False):
        self.runner = runner
        self.device = runner.device
        self.gr = gr
        config = runner.vllm_config
        max_context = config.model_config.max_model_len
        scheduler = config.scheduler_config
        max_tokens = scheduler.max_num_batched_tokens
        batch_limit = beam_execution_batch_limit(scheduler)
        self.max_batch = min(max(gr.deployment.beam_batch_sizes), batch_limit)
        self.max_kvlen = min(max_context, gr.deployment.prefill_kv_bound or max_context)
        self.steps = max(0, gr.beam_max_decode_steps - 1)
        widths = set(options.get("decode_graph_widths") or ())
        self.decode_mode = engine_mode(config)
        self.stages: dict[int, StageGraph] = {}
        self.stage_key: tuple[int, tuple[int, ...], int, str] | None = None
        self.last_stage = -1
        self.stage_replays: dict[int, int] = {}
        # A dependent Decode graph reads addresses produced by its predecessors.
        # Never reserve a paged suffix bank or dummy capture for these stages.
        if staged:
            if gr.beam_graph_active and not gr.deployment.prefill_graph_enabled:
                raise ValueError("Dependent Decode graphs require Prefill graph replay")
            widths.clear()
        elif gr.beam_graph_active:
            widths.add(gr.beam_max_width)
        self.decode_shapes = tuple(
            (gr.beam_graph_batch_size, width)
            for width in sorted(widths, reverse=True)
            if gr.beam_graph_active
            and self.decode_mode == "xllm"
            and self.steps
            and gr.beam_graph_batch_size <= batch_limit
            and gr.beam_graph_batch_size * width <= max_tokens
        )
        self.piecewise_shape = None if staged else self._piecewise_shape(config, batch_limit)
        self.piecewise: PiecewiseDecode | None = None
        if not staged and gr.deployment.prefill_graph_enabled:
            from vllm_gr.v1.worker.prefill_graph_common import get_default_buckets

            limit = min(max_tokens, self.max_batch * self.max_kvlen)
            configured = get_default_buckets(config)
            tnd_buckets = {min(value, limit) for value in configured}
            legacy_limit = min(max_tokens, max_context)
            legacy_buckets = {min(value, legacy_limit) for value in configured}
            # Smaller captures can still be needed when TND padding must fit one request.
            tnd_buckets.update(bucket for bucket in legacy_buckets if bucket <= limit)
            self.buckets = tuple(sorted(tnd_buckets))
            bsnd_buckets = tnd_buckets | legacy_buckets
            self.bsnd_specs = tuple(
                (tokens, batch)
                for tokens, batch in parse_bsnd_specs(
                    options.get("bsnd_capture_specs", ""), bsnd_buckets
                )
                if batch <= self.max_batch and tokens // batch <= self.max_kvlen
            )
        else:
            self.buckets = ()
            self.bsnd_specs = ()
        self.tnd_workspace_groups = (self.buckets[::-1],) if self.buckets else ()
        self.cols = cdiv(max_context, ASCEND_KV_BLOCK_SIZE)
        # ScatterPaKvCache requires unique, nonnegative slots. Extra pages
        # are private to graph padding and never visible to the scheduler.
        self.extra_blocks = (
            cdiv(max(self.buckets), ASCEND_KV_BLOCK_SIZE) + self.max_batch if self.buckets else 0
        )
        self.decode = {}
        self.prefill = {}
        self.pool = None
        self.capture_stream = None
        self.update_stream = None
        self._profile_cache_restore: ExitStack | None = None
        self.profile_capture_count = 0
        self.replays = {"decode": 0, "piecewise_decode": 0, "TND": 0, "BSND": 0}
        self.decode_fallbacks = {}
        self.last_prefill_replay = None
        self.misses = 0
        self.captured = False
        self._task_update_error = None
        self.prefill_dispatches: dict[str, int] = {}

    def _piecewise_shape(self, config, batch_limit):
        from vllm_gr.ops.sliced_logits import uses_direct_qwen_logits

        gr = self.gr
        batch, width = gr.beam_graph_batch_size, gr.beam_max_width
        compilation = getattr(config, "compilation_config", None)
        if (
            gr.beam_graph_active
            or self.decode_mode != "xllm"
            or not self.steps
            or width is None
            or batch > batch_limit
            or batch * width > config.scheduler_config.max_num_batched_tokens
            or compilation is None
            or compilation.cudagraph_mode is None
            or not compilation.cudagraph_mode.has_piecewise_cudagraphs()
            or not compilation.is_attention_compiled_piecewise()
            or batch * width not in compilation.cudagraph_capture_sizes
            or getattr(config, "lora_config", None) is not None
            or getattr(config, "speculative_config", None) is not None
            or not uses_direct_qwen_logits(self.runner.get_model())
        ):
            return None
        return batch, width

    def reserved_bytes(self, specs):
        # Capture measures the Decode banks. Scheduler KV funds only these private pages.
        return self.extra_blocks * sum(spec.page_size_bytes for spec in specs.values())

    def _has_capture_shapes(self) -> bool:
        return bool(
            self.decode_shapes
            or self.bsnd_specs
            or self.tnd_workspace_groups
            or self.piecewise_shape
        )

    def startup_plan_factors(self) -> dict[str, object]:
        return {
            "tnd_workspace_groups": [list(group) for group in self.tnd_workspace_groups],
            "accounting_policy": _GRAPH_ACCOUNTING_POLICY if self._has_capture_shapes() else None,
            "bsnd_specs": [list(spec) for spec in self.bsnd_specs],
            "decode_mode": self.decode_mode,
            "decode_shapes": [list(shape) for shape in self.decode_shapes],
            "piecewise_shape": list(self.piecewise_shape) if self.piecewise_shape else None,
            "max_batch": self.max_batch,
            "max_kvlen": self.max_kvlen,
            "steps": self.steps,
            "cols": self.cols,
            "extra_blocks": self.extra_blocks,
        }

    def _has_graph_resources(self) -> bool:
        return (
            self.pool is not None
            or self.capture_stream is not None
            or self.update_stream is not None
            or bool(self.decode or self.prefill or self.stages)
            or self.piecewise is not None
            or self._profile_cache_restore is not None
        )

    def _capture_state(self) -> str:
        if self._profile_cache_restore is not None:
            kv = "temporary"
        elif self.runner.kv_cache is not None:
            kv = "bound"
        else:
            kv = "unallocated"
        if self.captured:
            graph = "captured"
        elif self._has_graph_resources():
            graph = "allocated"
        else:
            graph = "empty"
        return f"source={getattr(self.runner, 'kv_budget_source', 'unknown')} kv={kv} graph={graph}"

    def require_startup_kv(self) -> None:
        if self._has_capture_shapes() and (
            self._profile_cache_restore is not None or self.runner.kv_cache is None
        ):
            raise RuntimeError(
                f"Ascend GR graph capture requires persistent KV ({self._capture_state()})"
            )

    @torch.inference_mode()
    def profile_graph_bytes(self, specs):
        """Measure the GR capture cost before allocating scheduler KV."""
        if not self._has_capture_shapes():
            return 0

        if self.runner.kv_cache is not None or self.captured or self._has_graph_resources():
            raise RuntimeError(
                f"Ascend GR graph probe requires unallocated KV ({self._capture_state()})"
            )

        from vllm.v1.kv_cache_interface import KVCacheConfig, KVCacheGroupSpec

        from .kv_cache import BeamKVCache

        first = next(iter(specs.values()))
        config = KVCacheConfig(0, [], [KVCacheGroupSpec(list(specs), first)])
        physical_blocks = max(1, self.extra_blocks)
        caches = {}
        for name, spec in specs.items():
            shape = (physical_blocks, spec.block_size, spec.num_kv_heads, spec.head_size)
            caches[name] = tuple(
                torch.empty(shape, dtype=spec.dtype, device=self.device) for _ in range(2)
            )
        cache = BeamKVCache(config, caches, physical_blocks)
        layers = self.runner.vllm_config.compilation_config.static_forward_context
        restore = ExitStack()
        restore.callback(setattr, self.runner, "kv_cache", None)
        for name in caches:
            restore.callback(setattr, layers[name], "kv_cache", layers[name].kv_cache)
        self._profile_cache_restore = restore
        with _cleanup_on_graph_error(self.close):
            try:
                self.runner.kv_cache = cache
                for name in caches:
                    layers[name].kv_cache = caches[name]
                torch.npu.empty_cache()
                free_before = torch.npu.mem_get_info(self.device)[0]
                self.profile_capture_count += 1
                self._capture_graphs()
                self.runner.synchronize()
                graph_bytes = max(0, free_before - torch.npu.mem_get_info(self.device)[0])
            finally:
                del cache
                caches.clear()
        self.close()
        return graph_bytes

    def _capture_graphs(self):
        self.pool = torch.npu.graph_pool_handle()
        self.capture_stream = torch.npu.Stream(device=self.device)
        self.update_stream = torch.npu.Stream(device=self.device)
        for batch, width in self.decode_shapes:
            self._capture_decode(batch, width)
        self._capture_piecewise_decode()
        self._capture_prefill_graphs()

    @torch.inference_mode()
    def capture_startup(self):
        if self.captured and self._profile_cache_restore is None:
            return bool(self.decode or self.prefill or self.piecewise)
        if self._has_graph_resources():
            self.close()
        if not self._has_capture_shapes():
            self.captured = True
            return False
        self.require_startup_kv()
        with _cleanup_on_graph_error(self.close):
            self._capture_graphs()
        self.captured = True
        return bool(self.decode or self.prefill or self.piecewise)

    def _piecewise_entries(self, descriptor):
        from vllm_ascend.compilation.acl_graph import _acl_graph_wrappers

        return tuple(
            wrapper.concrete_aclgraph_entries
            for wrapper in _acl_graph_wrappers
            if descriptor in wrapper.concrete_aclgraph_entries
        )

    def _capture_piecewise_decode(self):
        if self.piecewise_shape is None:
            return
        from vllm.config import CUDAGraphMode
        from vllm_ascend.compilation.acl_graph import _acl_graph_wrappers

        batch, width = self.piecewise_shape
        rows = batch * width
        cache = self.runner.kv_cache
        bank = PackedSuffixKV.from_cache(cache.caches, batch, width, 1, self.device)
        max_position = self.runner.vllm_config.model_config.max_model_len - self.steps
        prefix = max(1, min(cache.block_size, self.max_kvlen, max_position))
        metadata = BeamDecodeMetadata(
            torch.zeros((batch, 1), dtype=torch.int32, device=self.device),
            torch.full((batch,), prefix, dtype=torch.int32, device=self.device),
            bank.caches,
            0,
            step_tensor=torch.ones(1, dtype=torch.int32, device=self.device),
            beam_slots=torch.arange(batch, dtype=torch.int32, device=self.device),
        )
        entry = PiecewiseDecode(
            BeamPiecewiseDescriptor(rows),
            torch.zeros(rows, dtype=torch.long, device=self.device),
            torch.full((rows,), prefix, dtype=torch.long, device=self.device),
        )
        self.piecewise = entry
        self.runner._forward_hidden(entry.ids, entry.positions, metadata, compile_only=True)
        self.runner.synchronize()
        wrappers = [
            wrapper
            for wrapper in _acl_graph_wrappers
            if wrapper.runtime_mode == CUDAGraphMode.PIECEWISE
        ]
        original_pools = [wrapper.graph_pool for wrapper in wrappers]
        # The temporary budget probe releases every graph it captures. Keep
        # those graphs out of the vendor pool that the native runner uses next.
        pool = torch.npu.graph_pool_handle()
        try:
            for wrapper in wrappers:
                wrapper.graph_pool = pool
            self.runner._forward_hidden(
                entry.ids, entry.positions, metadata, piecewise=entry.descriptor
            )
        finally:
            for wrapper, original in zip(wrappers, original_pools, strict=True):
                wrapper.graph_pool = original
        self.runner.synchronize()
        entries = self._piecewise_entries(entry.descriptor)
        if not entries or any(cache[entry.descriptor].aclgraph is None for cache in entries):
            raise RuntimeError("Ascend GR Decode did not capture the PIECEWISE graph")
        entry.ready = True
        logger.info(
            "Ascend GR captured %d Decode subgraphs for B=%d W=%d", len(entries), batch, width
        )

    def _capture_prefill_graphs(self):
        for total, batch in self.bsnd_specs:
            self._capture_prefill("BSND", total, batch)
        # TND replays use the same serving stream. Start with the largest
        # bucket so later captures can reuse its fixed-address FIA scratch.
        for group in self.tnd_workspace_groups:
            shared_workspaces: list[torch.Tensor] = []
            for total in group:
                self._capture_prefill(
                    "TND", total, min(total, self.max_batch), shared_workspaces=shared_workspaces
                )

    def _capture(self, entry, metadata):
        def forward():
            if isinstance(metadata, BeamStagePlan):
                return metadata.state.forward_hidden(
                    self.runner.get_model(), entry.ids, entry.positions
                )
            return self.runner._forward_hidden(entry.ids, entry.positions, metadata)

        capture_stream = self.capture_stream
        assert capture_stream is not None
        serving = torch.npu.current_stream()
        capture_stream.wait_stream(serving)
        with torch.npu.stream(capture_stream):
            if isinstance(metadata, BeamStagePlan):
                state = metadata.state
                entry.bindings = state.bind(entry.positions, entry.parents)
                history = state.snapshot()
                try:
                    forward()
                    capture_stream.synchronize()
                finally:
                    state.restore(history)
            else:
                for _ in range(2):
                    forward()
                capture_stream.synchronize()
            entry.graph = torch.npu.NPUGraph()
            if isinstance(entry, PrefillGraph):
                entry.capturing = True
            try:
                with torch.npu.graph(entry.graph, pool=self.pool, stream=capture_stream):
                    entry.output = forward()
            finally:
                if isinstance(entry, PrefillGraph):
                    entry.capturing = False
        serving.wait_stream(capture_stream)
        self.runner.synchronize()

    def _capture_decode(self, batch, width):
        cache = self.runner.kv_cache
        rows = batch * width
        bank = PackedSuffixKV.from_cache(cache.caches, batch, width, self.steps, self.device)
        table = torch.zeros((batch, self.cols), dtype=torch.int32, device=self.device)
        prefix = max(1, min(1024, self.runner.vllm_config.model_config.max_model_len - self.steps))
        lengths = torch.full((batch,), prefix, dtype=torch.int32, device=self.device)
        step = torch.ones(1, dtype=torch.int32, device=self.device)
        slots = torch.arange(batch, dtype=torch.int32, device=self.device)
        metadata = BeamDecodeMetadata(
            table, lengths, bank.caches, 0, step_tensor=step, beam_slots=slots
        )
        entry = DecodeGraph(
            torch.zeros(rows, dtype=torch.long, device=self.device),
            torch.full((rows,), prefix, dtype=torch.long, device=self.device),
            metadata,
            bank,
        )
        self.decode[(batch, width)] = entry
        self._capture(entry, metadata)

    def _capture_prefill(
        self, layout, total, batch, *, shared_workspaces: list[torch.Tensor] | None = None
    ):
        cache = self.runner.kv_cache
        scratch_base = cache.num_blocks * cache.block_size
        scratch_slots = torch.arange(
            scratch_base, scratch_base + total, dtype=torch.int32, device=self.device
        )
        table = torch.zeros((self.max_batch, self.cols), dtype=torch.int32, device=self.device)
        entry = PrefillGraph(
            layout,
            total,
            batch,
            torch.zeros(total, dtype=torch.long, device=self.device),
            torch.zeros(total, dtype=torch.long, device=self.device),
            scratch_slots.clone(),
            scratch_slots,
            table,
            self.max_kvlen,
            shared_workspaces=shared_workspaces,
        )
        lengths = [total // batch + (i < total % batch) for i in range(batch)]
        starts = [0]
        for length in lengths:
            starts.append(starts[-1] + length)
        if layout == "TND":
            # Dummy reads are confined to graph-owned scratch pages.
            page = cache.num_blocks
            dummy_slots: list[int] = []
            for i, length in enumerate(lengths):
                pages = (length + cache.block_size - 1) // cache.block_size
                table[i, :pages].copy_(
                    torch.arange(page, page + pages, dtype=torch.int32, device=self.device)
                )
                dummy_slots.extend(range(page * cache.block_size, page * cache.block_size + length))
                page += pages
            entry.slots.copy_(torch.tensor(dummy_slots, dtype=torch.int32, device=self.device))
        metadata = AscendAttentionMetadata(
            tuple(starts),
            tuple(lengths),
            table[:batch],
            entry.slots,
            self.runner._mask(),
            graph_prefill=entry,
        )
        self.prefill[(layout, total, batch if layout == "BSND" else 0)] = entry
        self._capture(entry, metadata)
        if layout == "BSND":
            assert entry.output is not None
            entry.compact = torch.empty_like(entry.output)

    @torch.inference_mode()
    def replay(
        self, ids, positions, metadata, *, user_kv_prefill_tokens=None, require_full_decode=False
    ):
        if self._task_update_error is not None:
            raise RuntimeError(
                "ACL Graph task update failed; restart the worker"
            ) from self._task_update_error
        if isinstance(metadata, BeamStagePlan):
            return self._replay_stage(ids, positions, metadata)
        if isinstance(metadata, BeamDecodeMetadata):
            if require_full_decode:
                if self.decode_mode != "xllm" or metadata.prefix_lens.numel() != 1:
                    return None
                return self._replay_decode(ids, positions, metadata)
            entry = self.piecewise
            if (
                entry is not None
                and entry.ready
                and self.piecewise_shape
                == (
                    metadata.prefix_lens.numel(),
                    ids.numel() // metadata.prefix_lens.numel(),
                )
            ):
                entry.ids.copy_(ids)
                entry.positions.copy_(positions)
                hidden = self.runner._forward_hidden(
                    entry.ids, entry.positions, metadata, piecewise=entry.descriptor
                )
                if not self.replays["piecewise_decode"]:
                    logger.info("Ascend GR is replaying PIECEWISE Decode subgraphs")
                self.replays["piecewise_decode"] += 1
                return hidden
            return self._replay_decode(ids, positions, metadata)
        return self._replay_prefill(
            ids, positions, metadata, user_kv_prefill_tokens=user_kv_prefill_tokens
        )

    @staticmethod
    def _replay_exact(entry, ids, positions):
        """Replay a full-shape forward after its history or page bindings are ready."""
        entry.ids.copy_(ids)
        entry.positions.copy_(positions)
        entry.graph.replay()

    def _replay_stage(self, ids, positions, plan: BeamStagePlan):
        view = plan.view
        step = view.stage_index
        if not (self.gr.beam_graph_active if step else self.gr.deployment.prefill_graph_enabled):
            return None
        key = (
            view.batch_size,
            tuple(view.num_prompt_tokens_by_request),
            view.beam_width,
            plan.decode_mode,
        )
        if step and (key != self.stage_key or self.last_stage != step - 1):
            raise RuntimeError("Decode graph requires its matching preceding Beam stage")
        if key != self.stage_key:
            if self.stages:
                self.close()
            self.stage_key = key

        first = step not in self.stages
        if first:
            with _cleanup_on_graph_error(self.close):
                if self.capture_stream is None:
                    self.capture_stream = torch.npu.Stream(device=self.device)
                # Keep independent pools. Later stages still read earlier outputs.
                parents = plan.parents.clone() if plan.parents is not None else None
                entry = StageGraph(ids.clone(), positions.clone(), parents)
                self.stages[step] = entry
                self._capture(entry, plan)
                entry.history = plan.state.snapshot()
        entry = self.stages[step]
        if entry.parents is not None:
            if plan.parents is None or plan.parents.shape != entry.parents.shape:
                raise RuntimeError("Beam parent indices do not match the captured stage")
            entry.parents.copy_(plan.parents)
        self._replay_exact(entry, ids, positions)
        plan.state.restore(entry.history)
        self.last_stage = step
        self.stage_replays[step] = self.stage_replays.get(step, 0) + 1
        if step:
            self.replays["decode"] += 1
        else:
            self.replays.setdefault("stage_prefill", 0)
            self._record_prefill_replay("stage_prefill", positions.shape[-1], view.batch_size)
        log = logger.info if first else logger.debug
        log(
            "GR_STAGE_GRAPH rank=%d event=replay step=%d global_rows=%d local_rows=%d mode=%s",
            plan.state.rank,
            step,
            positions.shape[-1],
            ids.shape[0],
            plan.decode_mode,
        )
        return entry.output

    def decode_bank(self, batch, width, steps):
        entry = self.decode.get((batch, width))
        if entry is not None and entry.suffix_bank.steps == steps:
            return entry.suffix_bank
        return None

    def _replay_decode(self, ids, positions, metadata):
        batch = metadata.prefix_lens.shape[0]
        width = ids.numel() // batch
        entry = self.decode.get((batch, width))
        if (
            entry is None
            or entry.graph is None
            or entry.output is None
            or metadata.suffix_caches is not entry.suffix_bank.caches
            or metadata.block_table.shape[1] > self.cols
            or not 0 <= metadata.decode_step < self.steps
        ):
            if not self.gr.beam_graph_active:
                reason = "graph_disabled"
            elif self.decode_mode != "xllm":
                reason = "cascade"
            elif entry is None:
                reason = "shape_miss"
            else:
                reason = "binding_miss"
            self.decode_fallbacks[reason] = self.decode_fallbacks.get(reason, 0) + 1
            self.misses += 1
            return None
        target = entry.metadata
        target.block_table.zero_()
        target.block_table[:, : metadata.block_table.shape[1]].copy_(metadata.block_table)
        target.prefix_lens.copy_(metadata.prefix_lens)
        target.step_tensor.fill_(metadata.decode_step + 1)
        # The active Beam bank is already bound to the captured addresses.
        # XAttention writes the current slot directly; no KV staging is needed.
        self._replay_exact(entry, ids, positions)
        self.replays["decode"] += 1
        return entry.output

    def _replay_prefill(self, ids, positions, metadata, *, user_kv_prefill_tokens=None):
        if metadata.block_table is None or metadata.slot_mapping is None:
            return None
        starts = metadata.query_start_loc
        counts = [y - x for x, y in zip(starts, starts[1:])]
        batch = len(counts)
        total = ids.numel()
        if user_kv_prefill_tokens is not None:
            # Managed Prefill uses the exact live TND geometry, including on
            # a cold miss. Never select BSND or extend the last query row.
            cache = self.runner.kv_cache
            pages = (user_kv_prefill_tokens + cache.block_size - 1) // cache.block_size
            if (
                tuple(starts) != (0, total)
                or tuple(metadata.seq_lens) != (user_kv_prefill_tokens,)
                or metadata.block_table.ndim != 2
                or metadata.block_table.shape[0] != 1
                or metadata.block_table.shape[1] < pages
                or metadata.slot_mapping.numel() != total
            ):
                self.misses += 1
                return None
        elif counts == list(metadata.seq_lens):
            for capacity, b in self.bsnd_specs:
                if b == batch and max(counts) <= capacity // batch:
                    entry = self.prefill.get(("BSND", capacity, batch))
                    if entry is not None and entry.ready:
                        return self._replay_bsnd(entry, ids, positions, metadata, counts)
        buckets = (total,) if user_kv_prefill_tokens is not None else self.buckets
        for bucket in buckets:
            if bucket < total:
                continue
            entry = self.prefill.get(("TND", bucket, 0))
            if (
                entry is None
                or entry.graph is None
                or entry.output is None
                or batch > self.max_batch
            ):
                continue
            q_ends, kv_lens = padded_tnd_lengths(starts, metadata.seq_lens, bucket)
            if max(kv_lens) > entry.max_kvlen or metadata.block_table.shape[1] > self.cols:
                continue
            cache = self.runner.kv_cache
            block_size = cache.block_size
            if total < bucket:
                entry.ids[total:].zero_()
                entry.positions[total:].zero_()
                # Route padding before the page boundary to unused scratch slots.
                # Start the remaining writes at the first appended scratch page.
                page_boundary = min(bucket, total + (-metadata.seq_lens[-1] % block_size))
                new_slots = bucket - page_boundary
                entry.slots[total:page_boundary].copy_(
                    entry.scratch_slots[new_slots : bucket - total]
                )
                entry.slots[page_boundary:].copy_(entry.scratch_slots[:new_slots])
            entry.ids[:total].copy_(ids)
            entry.positions[:total].copy_(positions)
            entry.slots[:total].copy_(metadata.slot_mapping)
            table = entry.block_table[:batch]
            cols = metadata.block_table.shape[1]
            table[:, :cols].copy_(metadata.block_table)
            if cols < self.cols:
                table[:, cols:].zero_()
            old_pages = (metadata.seq_lens[-1] + block_size - 1) // block_size
            new_pages = (kv_lens[-1] + block_size - 1) // block_size
            if new_pages > old_pages:
                table[-1, old_pages:new_pages].copy_(
                    torch.arange(
                        cache.num_blocks,
                        cache.num_blocks + new_pages - old_pages,
                        dtype=torch.int32,
                        device=self.device,
                    )
                )
            try:
                entry.update(self.update_stream, q_ends, kv_lens, table)
            except Exception as error:
                # A partially updated task sequence cannot safely fall back or replay.
                self._task_update_error = error
                raise
            entry.graph.replay()
            self._record_prefill_replay("TND", bucket, batch)
            return entry.output[:total]
        self.misses += 1
        return None

    def _replay_bsnd(self, entry, ids, positions, metadata, counts):
        width = entry.capacity // entry.batch
        if all(length == width for length in counts):
            entry.slots.copy_(metadata.slot_mapping)
            self._replay_exact(entry, ids, positions)
            self._record_prefill_replay("BSND", entry.capacity, len(counts))
            return entry.output
        entry.ids.zero_()
        entry.positions.zero_()
        entry.slots.copy_(entry.scratch_slots)
        offset = 0
        for i, length in enumerate(counts):
            dst = slice(i * width, i * width + length)
            src = slice(offset, offset + length)
            entry.ids[dst].copy_(ids[src])
            entry.positions[dst].copy_(positions[src])
            entry.slots[dst].copy_(metadata.slot_mapping[src])
            offset += length
        entry.graph.replay()
        offset = 0
        for i, length in enumerate(counts):
            entry.compact[offset : offset + length].copy_(
                entry.output[i * width : i * width + length]
            )
            offset += length
        self._record_prefill_replay("BSND", entry.capacity, len(counts))
        return entry.compact[:offset]

    def _record_prefill_replay(self, layout: str, bucket: int, batch: int) -> None:
        self.replays[layout] += 1
        self.last_prefill_replay = (layout, bucket)
        key = f"replay:{batch}"
        self.prefill_dispatches[key] = self.prefill_dispatches.get(key, 0) + 1

    def status(self):
        # TND entries are shared across logical batch sizes. BSND is a
        # separate layout and cannot establish an exact TND capture.
        tnd_bounds = {
            (bucket, batch): entry.max_kvlen
            for (layout, bucket, _), entry in self.prefill.items()
            if layout == "TND" and entry.ready
            for batch in range(1, min(bucket, self.max_batch) + 1)
            if (bucket + batch - 1) // batch <= entry.max_kvlen
        }
        decode_shapes = sorted(
            shape
            for shape, entry in self.decode.items()
            if entry.graph is not None and entry.output is not None
        )
        piecewise_shape = (
            self.piecewise_shape if self.piecewise is not None and self.piecewise.ready else None
        )
        prefill_shapes = sorted(shape for shape, entry in self.prefill.items() if entry.ready)
        stage_status: dict[str, Any] = {}
        if self.stages:
            assert self.stage_key is not None
            batch, lengths, width, mode = self.stage_key
            prefill_shapes.append(("stage", sum(lengths), batch))
            if 1 in self.stages:
                decode_shapes.append((batch, width))
            stage_status = {
                "stage_graphs": sorted(self.stages),
                "stage_replays": dict(self.stage_replays),
                "stage_decode_mode": mode,
            }
        return {
            **stage_status,
            "mode": "acl_graph" if decode_shapes or piecewise_shape or prefill_shapes else "eager",
            "decode_shapes": decode_shapes,
            "piecewise_decode_shape": piecewise_shape,
            "prefill_shapes": prefill_shapes,
            "gr_prefill_buckets": sorted({bucket for bucket, _ in tnd_bounds}),
            "gr_prefill_captures": sorted(tnd_bounds),
            "gr_prefill_kv_bounds": {
                f"{bucket}:{batch}": bound for (bucket, batch), bound in tnd_bounds.items()
            },
            "gr_prefill_dispatches": dict(self.prefill_dispatches),
            "replays": dict(self.replays),
            "decode_fallbacks": dict(self.decode_fallbacks),
            "misses": self.misses,
        }

    def _reset_graphs(self):
        with ExitStack() as reset:
            for entry in (*self.decode.values(), *self.prefill.values(), *self.stages.values()):
                if entry.graph is not None:
                    reset.callback(entry.graph.reset)
            if self.piecewise is not None:
                descriptor = self.piecewise.descriptor
                for entries in self._piecewise_entries(descriptor):
                    graph = entries[descriptor].aclgraph
                    if graph is not None:
                        reset.callback(graph.reset)
                    reset.callback(entries.pop, descriptor)

    def close(self):
        if self._has_graph_resources():
            # In-flight work can still reference graphs, streams and profiling KV.
            self.runner.synchronize()
        try:
            self._reset_graphs()
        finally:
            self.piecewise = None
            self.decode.clear()
            self.prefill.clear()
            self.stages.clear()
            self.stage_key = None
            self.last_stage = -1
            self.pool = self.capture_stream = self.update_stream = None
            self.captured = False
            if self._profile_cache_restore is not None:
                restore = self._profile_cache_restore
                self._profile_cache_restore = None
                restore.close()
                torch.npu.empty_cache()
