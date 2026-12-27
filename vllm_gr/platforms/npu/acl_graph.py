# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Worker-owned ACL Graphs for GR Prefill and Beam Decode only."""

from __future__ import annotations

import logging
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import torch

from vllm_gr.config.models import (
    CONSTRAINT_TABLE_MAX_DECODE_STEPS,
    parse_cached_prefill_spec,
    runtime_constraint_table,
)
from vllm_gr.v1.worker.tensor_binding import graph_tensor_binding

from .attention import (
    AscendAttentionMetadata,
    AscendMetadataBuilder,
    BeamDecodeMetadata,
)
from .beam_runner import beam_capacity
from .beam_state import PackedSuffixKV

if TYPE_CHECKING:
    from vllm.v1.kv_cache_interface import KVCacheLayerConfig

    from .kv_cache import PagedKVCache
    from .piecewise_graph import BeamPiecewiseDescriptor

logger = logging.getLogger(__name__)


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
    scratch_slots: torch.Tensor | None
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
    zero_cache: PagedKVCache | None = field(default=None, repr=False)
    repeat_planned: bool = False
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
        # Replay copies live page IDs into the same bound table before this call.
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

    @property
    def ready(self) -> bool:
        return self.graph is not None and self.output is not None


@dataclass
class PiecewiseDecode:
    descriptor: BeamPiecewiseDescriptor
    ids: torch.Tensor
    positions: torch.Tensor
    ready: bool = False


@contextmanager
def super_kernel_scope(enabled):
    if not enabled:
        yield
        return
    begin = getattr(torch.npu, "super_kernel_scope_begin", None)
    end = getattr(torch.npu, "super_kernel_scope_end", None)
    if not callable(begin) or not callable(end):
        raise RuntimeError("The current TorchNPU runtime does not provide SuperKernel capture")
    begin("full_model")
    try:
        yield
    finally:
        end("full_model")


@dataclass(frozen=True, slots=True)
class RepeatRoute:
    anchor: int
    rows: int

    def key(self, full: int, query: int) -> tuple[str, int, int]:
        return ("repeat", self.rows, full - query + self.rows)


class AscendGraphManager:
    """Startup capture, runtime replay-only, with exact Beam geometry."""

    def __init__(self, runner, gr, options, *, constrained=False):
        self.runner = runner
        self.device = runner.device
        self.gr = gr
        self.options = options
        config = runner.vllm_config
        max_context = config.model_config.max_model_len
        scheduler = config.scheduler_config
        max_tokens = scheduler.max_num_batched_tokens
        self.max_batch, _ = beam_capacity(gr, scheduler)
        self.batch_sizes = tuple(b for b in gr.deployment.beam_batch_sizes if b <= self.max_batch)
        self.max_kvlen = min(max_context, gr.deployment.prefill_kv_bound or max_context)
        self.steps = max(0, gr.beam_max_decode_steps - 1)
        self.piecewise_shape = self._piecewise_shape(config)
        self.piecewise: PiecewiseDecode | None = None
        widths = set(gr.beam_graph_widths or ())
        if gr.beam_graph_active:
            widths.add(gr.beam_max_width)
        self.decode_shapes = tuple(
            (batch, width)
            for batch in reversed(self.batch_sizes)
            for width in sorted(widths, reverse=True)
            if gr.beam_graph_active and self.steps and batch * width <= max_tokens
        )
        if gr.deployment.prefill_graph_enabled:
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
                    gr.deployment.npu_bsnd_capture_specs, bsnd_buckets
                )
                if batch in self.batch_sizes and tokens // batch <= self.max_kvlen
            )
        else:
            self.buckets = ()
            self.bsnd_specs = ()
        self.cols = (max_context + 127) // 128
        self.cached_specs = self._cached_prefill_shapes(config)
        # Native ScatterPaKvCache needs a unique, nonnegative slot per row.
        # With masked writes only one private, read-only page is needed for FIA.
        reason = self._zero_page_fallback(config, constrained)
        self.use_zero_page = reason is None
        if self.use_zero_page:
            self.extra_blocks = 1
        else:
            self.extra_blocks = (
                (max(self.buckets) + 127) // 128 + self.max_batch if self.buckets else 0
            )
            for _, lengths in self.cached_specs:
                # Dummy prefixes must also fit when profiling with zero real pages.
                self.extra_blocks = max(self.extra_blocks, sum((n + 127) // 128 for n in lengths))
        logger.info(
            "Ascend Prefill KV padding policy=%s extra_blocks=%d%s",
            "zero_page" if self.use_zero_page else ("scratch" if self.buckets else "none"),
            self.extra_blocks,
            f" reason={reason}" if reason else "",
        )
        self.repeat_shapes = self._repeat_prefill_shapes(config)
        self.decode = {}
        self.prefill = {}
        self.repeat_routes: dict[tuple[int, int], RepeatRoute] = {}
        self.pool = None
        self.capture_stream = None
        self.update_stream = None
        self.replays = {"decode": 0, "TND": 0, "BSND": 0}
        if self.cached_specs:
            self.replays["BNSD"] = 0
        self.last_prefill_replay: tuple[str, int] | None = None
        if self.piecewise_shape is not None:
            self.replays["piecewise_decode"] = 0
        self.misses = 0
        self.decode_fallbacks = 0
        self.captured = False
        self._task_update_error = None
        self._static_kernel_initialized = False
        self._profile_cache_restore: ExitStack | None = None

    def _prefill_limits(self, config):
        scheduler = config.scheduler_config
        budget = scheduler.max_num_batched_tokens
        scheduled = getattr(scheduler, "max_num_scheduled_tokens", None)
        if scheduled is not None:
            budget = min(budget, scheduled)
        # Match Beam admission. The KV bound applies only to Prefill.
        table = runtime_constraint_table(self.gr)
        generation = CONSTRAINT_TABLE_MAX_DECODE_STEPS if table is not None and table.enabled else 1
        return min(self.max_kvlen, config.model_config.max_model_len - generation), budget

    def _repeat_prefill_shapes(self, config):
        # Page planning and capture must agree: every qualified route becomes
        # part of the scheduler's contract across weight reloads.
        user_kv = self.gr.user_kv
        if not user_kv.repeat_prefill_shapes or config.model_config.dtype != torch.bfloat16:
            return ()
        prompt_limit, budget = self._prefill_limits(config)
        return tuple(
            (full, query)
            for full, query in user_kv.repeat_prefill_shapes
            if full in self.buckets
            and query in self.buckets
            and full <= prompt_limit
            and query <= budget
            and (full - query) % 128 == 0
            and (full - query) // 128 <= (user_kv.max_blocks or 0)
        )

    def _cached_prefill_shapes(self, config):
        specs = self.gr.deployment.npu_cached_prefill_specs
        if (
            not specs
            or not self.buckets
            or not config.cache_config.enable_prefix_caching
            or config.model_config.dtype != torch.bfloat16
        ):
            return ()
        prompt_limit, budget = self._prefill_limits(config)
        shapes = set()
        for spec in specs:
            starts, lengths = parse_cached_prefill_spec(spec)
            if (
                len(lengths) not in self.batch_sizes
                or max(lengths) > prompt_limit
                or starts[-1] > budget
            ):
                continue
            bucket = next((b for b in self.buckets if b >= starts[-1]), None)
            # Keep existing TND hits and genuine capacity misses unchanged.
            if bucket is not None and lengths[-1] + bucket - starts[-1] > self.max_kvlen:
                shapes.add((starts, lengths))
        return tuple(sorted(shapes, reverse=True))

    def _zero_page_fallback(self, config, constrained: bool) -> str | None:
        """Explain the first incompatible condition before profiling any bucket."""
        if not self.buckets:
            return "Prefill graphs disabled"
        if not constrained:
            return "unconstrained Beam Search"
        if self.bsnd_specs:
            return "BSND capture enabled"
        # Inspect resolved buckets, including small cache-hit buckets and clamped sizes.
        for n in self.buckets:
            if n % 8 or not 8 <= n <= 81920:
                return (
                    f"TND bucket={n} must be a multiple of 8 in [8, 81920] "
                    f"(gr.prefill_kv_bound={self.gr.deployment.prefill_kv_bound})"
                )

        from vllm import envs

        from vllm_gr.engine.startup import building_offline_llm

        from .soc import is_a2_soc

        if not building_offline_llm() or envs.VLLM_ENABLE_V1_MULTIPROCESSING:
            return "requires in-process offline execution"
        if self.device.type != "npu" or not self.gr.beam_graph_active:
            return "requires NPU Beam graphs"
        if self.gr.user_kv.enabled or getattr(config, "kv_transfer_config", None) is not None:
            return "user KV or KV transfer enabled"
        if (
            self.gr.deployment.prefix_policy != "off"
            or config.cache_config.enable_prefix_caching is not False
        ):
            return "prefix caching enabled"
        if self.options.get("enable_super_kernel") or self.options.get("enable_static_kernel"):
            return "super or static kernel enabled"
        if (
            config.cache_config.cache_dtype not in ("auto", "bfloat16")
            or config.cache_config.block_size != 128
        ):
            return "requires BF16 KV with 128-token pages"
        if config.scheduler_config.enable_chunked_prefill is not False:
            return "chunked Prefill enabled"
        parallel = config.parallel_config
        if (
            parallel.distributed_executor_backend != "uni"
            or parallel.world_size != 1
            or parallel.data_parallel_size != 1
        ):
            return "requires single-rank uni executor"
        if config.lora_config is not None or config.speculative_config is not None:
            return "LoRA or speculative decoding enabled"
        if (
            config.model_config.dtype != torch.bfloat16
            or config.model_config.quantization is not None
        ):
            return "requires unquantized BF16 weights"
        hf = config.model_config.hf_text_config
        if (
            getattr(hf, "model_type", None) != "qwen3"
            or getattr(hf, "hidden_size", None) != 2048
            or getattr(hf, "num_attention_heads", None) != 16
            or getattr(hf, "num_key_value_heads", None) != 8
            or getattr(hf, "head_dim", None) != 128
        ):
            return "unsupported Qwen3 geometry"
        if not is_a2_soc(torch.npu.get_soc_version()):
            return "requires Ascend A2"
        return None

    def _piecewise_shape(self, config):
        compilation = getattr(config, "compilation_config", None)
        mode = getattr(compilation, "cudagraph_mode", None)
        if (
            self.gr.beam_graph_active
            or not self.steps
            or config.model_config.max_model_len <= self.steps
            or compilation is None
            or mode is None
            or not mode.has_piecewise_cudagraphs()
            or not compilation.is_attention_compiled_piecewise()
            or getattr(config, "lora_config", None) is not None
            or getattr(config, "speculative_config", None) is not None
        ):
            return None
        from vllm_gr.models import projection_capabilities

        batch, width = self.gr.beam_graph_batch_size, self.gr.beam_max_width
        if (
            width is None
            or batch not in self.batch_sizes
            or batch * width > config.scheduler_config.max_num_batched_tokens
            or batch * width not in (compilation.cudagraph_capture_sizes or ())
            or not projection_capabilities(self.runner.get_model()).piecewise_capture
        ):
            return None
        return batch, width

    def _has_capture_shapes(self) -> bool:
        return bool(self.decode_shapes or self.bsnd_specs or self.buckets or self.piecewise_shape)

    def startup_plan_factors(self) -> dict[str, object]:
        """Include the resolved graph shapes used by the memory probe."""
        return {
            "decode_shapes": self.decode_shapes,
            "piecewise_shape": self.piecewise_shape,
            "bsnd_specs": self.bsnd_specs,
            "cached_prefill_specs": self.cached_specs,
            "tnd_buckets": self.buckets,
            "max_batch": self.max_batch,
            "max_kvlen": self.max_kvlen,
            "steps": self.steps,
            "cols": self.cols,
            "extra_blocks": self.extra_blocks,
            **({"kv_zero_page": True} if self.use_zero_page else {}),
            "repeat_prefill_shapes": sorted(self.repeat_shapes),
            "options": self.options,
        }

    def _has_graph_resources(self) -> bool:
        return (
            self.pool is not None
            or self.capture_stream is not None
            or self.update_stream is not None
            or bool(self.decode or self.prefill)
            or self.piecewise is not None
            or self._profile_cache_restore is not None
        )

    @torch.inference_mode()
    def reserved_bytes(self, configs: dict[str, KVCacheLayerConfig]) -> int:
        """Budget private KV pages separately from the measured graph allocations."""
        if not self._has_capture_shapes():
            return 0
        if self.runner.kv_cache is not None or self.captured or self._has_graph_resources():
            raise RuntimeError("Ascend graph profiling requires unallocated KV and no live graphs")

        from vllm.v1.kv_cache_interface import KVCacheConfig, KVCacheGroup

        from .kv_cache import PagedKVCache

        if not configs:
            raise ValueError("Ascend graph profiling requires KV layers")
        first = next(iter(configs.values()))
        if any(layer != first for layer in configs.values()):
            raise NotImplementedError("Ascend graph profiling requires homogeneous KV layers")
        group = KVCacheGroup.from_layers(configs)
        config = KVCacheConfig(
            num_blocks=0,
            kv_cache_tensors=[],
            kv_cache_groups=[group],
            kv_cache_layout=self.runner.vllm_config.cache_config.kv_cache_layout,
        )
        # Decode-only profiling needs a dummy page, but persistent KV does not.
        scratch = self.extra_blocks * group.page_size_bytes
        layers = self.runner.vllm_config.compilation_config.static_forward_context
        # Keep temporary bindings alive until close() has synchronized the device.
        restore = self._profile_cache_restore = ExitStack()
        restore.callback(setattr, self.runner, "kv_cache", None)
        with _cleanup_on_graph_error(self.close):
            self.runner.kv_cache = PagedKVCache(
                config, self.device, extra_blocks=max(1, self.extra_blocks)
            )
            for name in configs:
                layer = layers[name]
                restore.callback(layer.bind_kv_cache, layer.kv_cache)
                layer.bind_kv_cache(self.runner.kv_cache.caches[name])
            self.runner.synchronize()
            torch.npu.empty_cache()
            before = torch.npu.mem_get_info(self.device)[0]
            # Includes FULL Decode banks, graph pools and Prefill workspaces.
            self._capture_graphs()
            self.runner.synchronize()
            graph_bytes = max(0, before - torch.npu.mem_get_info(self.device)[0])
        self.close()
        return scratch + graph_bytes

    @property
    def repeat_groups(self):
        return {shape: route.anchor for shape, route in self.repeat_routes.items()}

    @torch.inference_mode()
    def capture_startup(self, *, startup_routes=None):
        if self.captured:
            return bool(self.decode or self.prefill or self.piecewise)
        if self._has_graph_resources():
            self.close()
        if not self._has_capture_shapes():
            self.captured = True
            return False
        if self.runner.kv_cache is None:
            raise RuntimeError("Ascend graph capture requires persistent KV")
        with _cleanup_on_graph_error(self.close):
            self._capture_graphs(startup_routes=startup_routes)
        self.captured = True
        return bool(self.decode or self.prefill or self.piecewise)

    def _capture_graphs(self, *, startup_routes=None):
        self.pool = torch.npu.graph_pool_handle()
        self.capture_stream = torch.npu.Stream(device=self.device)
        self.update_stream = torch.npu.Stream(device=self.device)
        for batch, width in self.decode_shapes:
            self._capture_decode(batch, width)
        self._capture_piecewise_decode()
        for total, batch in self.bsnd_specs:
            self._capture_prefill("BSND", total, batch)
        # TND replays are serialized on the serving stream. Capture the largest
        # bucket first so smaller graphs can reuse its fixed-address FIA scratch.
        shared_workspaces: list[torch.Tensor] = []
        for total in reversed(self.buckets):
            self._capture_prefill(
                "TND", total, min(total, self.max_batch), shared_workspaces=shared_workspaces
            )
        for starts, lengths in self.cached_specs:
            self._capture_cached_prefill(starts, lengths)
        # Only initial capture discovers routes. On reload the scheduler still
        # uses its original shapes and anchors, even when none qualified.
        startup = {(full, query): anchor for full, query, anchor in startup_routes or ()}
        shapes = self.repeat_shapes if startup_routes is None else startup
        anchors: dict[int, int] = {}
        for full, query in sorted(shapes):
            prefix = full - query
            source = startup.get((full, query), anchors.get(prefix))
            route = self._capture_repeat(
                full, query, shared_workspaces, None if source == full else source
            )
            if route is not None:
                anchors.setdefault(prefix, route.anchor)
                self.repeat_routes[full, query] = route
        if shapes:
            self._release_unused_repeat_graphs(shared_workspaces)

    def _release_unused_repeat_graphs(self, shared_workspaces):
        # Several short queries can try the same padded graph. Decide which
        # entries to retire only after every shape has had a chance to use it.
        live = {route.key(*shape) for shape, route in self.repeat_routes.items()}
        unused = [key for key in self.prefill if key[0] == "repeat" and key not in live]
        if not unused:
            return
        # Qualification may still be reading the graph's outputs or scratch.
        self.runner.synchronize()
        for key in unused:
            entry = self.prefill[key]
            if entry.graph is not None:
                entry.graph.reset()
            del self.prefill[key]

        # The capture pool can also retain scratch used only by failed probes.
        bound = {id(ws) for entry in self.prefill.values() for ws in entry.workspaces.values()}
        shared_workspaces[:] = [ws for ws in shared_workspaces if id(ws) in bound]

    def _capture_repeat(self, full, query, shared_workspaces, anchor):
        from .repeat_prefill import RepeatProjections, qualify_repeat_graph

        cache = self.runner.kv_cache
        # A very short query can select a different attention kernel. Try a
        # shared 64-row graph within the final page. Its padding is private.
        prefix = full - query
        pad = (
            query < 64 <= cache.block_size and 64 in self.buckets and prefix + 64 <= self.max_kvlen
        )
        for capacity in (64, query) if pad else (query,):
            length = prefix + capacity
            key = ("repeat", capacity, length)
            entry = self.prefill.get(key)
            if entry is None:
                mode = RepeatProjections(length, capacity)
                with mode:
                    self._capture_prefill(
                        "TND", capacity, 1, shared_workspaces=shared_workspaces, repeat_full=length
                    )
                entry = self.prefill[key]
                entry.repeat_planned = bool(mode.plans)
            # Short queries may revisit the same padded graph. A capture that
            # saw no projections must stay ineligible on every visit.
            if not entry.repeat_planned:
                continue
            group = qualify_repeat_graph(self, full, query, entry, anchor)
            if group is not None:
                return RepeatRoute(group, capacity)
        return None

    def _capture_piecewise_decode(self):
        if self.piecewise_shape is None:
            return
        from .piecewise_graph import BeamPiecewiseDescriptor, capture_piecewise

        batch, width = self.piecewise_shape
        rows = batch * width
        cache = self.runner.kv_cache
        bank = PackedSuffixKV.from_cache(cache.caches, batch, width, 1, self.device)
        # The first Decode position is zero-based. Leave room for all Decode steps.
        max_prefix = self.runner.vllm_config.model_config.max_model_len - self.steps
        prefix = min(cache.block_size, self.max_kvlen, max_prefix)
        metadata = BeamDecodeMetadata(
            torch.zeros((batch, 1), dtype=torch.int32, device=self.device),
            torch.full((batch,), prefix, dtype=torch.int32, device=self.device),
            bank.caches,
            0,
        )
        entry = PiecewiseDecode(
            BeamPiecewiseDescriptor(rows),
            torch.zeros(rows, dtype=torch.long, device=self.device),
            torch.full((rows,), prefix, dtype=torch.long, device=self.device),
        )
        self.piecewise = entry
        self.runner._forward_hidden(entry.ids, entry.positions, metadata, use_compiled=True)
        self.runner.synchronize()
        with capture_piecewise(entry.descriptor, self.pool):
            self.runner._forward_hidden(
                entry.ids, entry.positions, metadata, piecewise=entry.descriptor
            )
        self.runner.synchronize()
        entry.ready = True

    def _capture(self, entry, metadata: AscendAttentionMetadata | BeamDecodeMetadata):
        assert self.capture_stream is not None

        def forward():
            # Use optimized FX fragments for warmup and FULL capture, except
            # for BNSD which must preserve the eager fallback's model path.
            compiled = not (isinstance(entry, PrefillGraph) and entry.layout == "BNSD")
            return self.runner._forward_hidden(
                entry.ids, entry.positions, metadata, use_compiled=compiled
            )

        serving = torch.npu.current_stream()
        self.capture_stream.wait_stream(serving)
        with torch.npu.stream(self.capture_stream):
            self._warm_capture(forward)
            self.capture_stream.synchronize()
            entry.graph = torch.npu.NPUGraph()
            super_kernel = self.options.get("enable_super_kernel", False)
            if super_kernel and not callable(getattr(entry.graph, "super_kernel_optimize", None)):
                raise RuntimeError(
                    "The current TorchNPU runtime does not provide SuperKernel optimization"
                )
            if isinstance(entry, PrefillGraph):
                entry.capturing = True
            try:
                with torch.npu.graph(entry.graph, pool=self.pool, stream=self.capture_stream):
                    with super_kernel_scope(super_kernel):
                        output = forward()
                if super_kernel:
                    from .compilation import SUPER_KERNEL_OPTIONS

                    entry.graph.super_kernel_optimize(optimize_options=SUPER_KERNEL_OPTIONS)
            finally:
                if isinstance(entry, PrefillGraph):
                    entry.capturing = False
        serving.wait_stream(self.capture_stream)
        self.runner.synchronize()
        entry.output = output

    def _warm_capture(self, forward):
        from vllm.config import CompilationMode

        # npugraph_ex handles static kernels for compiled fragments itself.
        compilation = self.runner.vllm_config.compilation_config
        if not self.options.get("enable_static_kernel", False) or (
            compilation.mode == CompilationMode.VLLM_COMPILE
        ):
            for _ in range(2):
                forward()
            return

        import os

        from vllm import envs

        from .compilation import SUPER_KERNEL_OPTIONS, load_static_kernel

        os.environ.setdefault("LOCAL_WORLD_SIZE", "1")
        static_kernel = load_static_kernel()

        if not getattr(static_kernel, "_use_process_isolation", False):
            raise RuntimeError("Static Kernel requires the isolated TorchNPU compilation runtime")
        collected = False

        def collect():
            nonlocal collected
            forward()
            self.runner.synchronize()
            collected = True

        self._static_kernel_initialized = True
        static_kernel.compile_static_kernel(
            collect,
            config={
                "force_eager": True,
                "static_kernel_compile": True,
                "super_kernel_optimize": self.options.get("enable_super_kernel", False),
                "super_kernel_optimize_options": SUPER_KERNEL_OPTIONS,
                "disable_static_kernel_compile_cache": envs.VLLM_DISABLE_COMPILE_CACHE,
            },
        )
        if not collected:
            forward()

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

    def _capture_prefill(self, layout, total, batch, *, shared_workspaces=None, repeat_full=None):
        cache = self.runner.kv_cache
        if self.use_zero_page:
            if layout != "TND" or self.extra_blocks != 1 or cache.block_size != 128:
                raise RuntimeError("Invalid protected TND page layout")
            slots = torch.full((total,), -1, dtype=torch.int32, device=self.device)
            scratch_slots = None
        else:
            scratch_base = cache.num_blocks * cache.block_size
            scratch_slots = torch.arange(
                scratch_base, scratch_base + total, dtype=torch.int32, device=self.device
            )
            slots = scratch_slots.clone()
        table = torch.zeros((self.max_batch, self.cols), dtype=torch.int32, device=self.device)
        entry = PrefillGraph(
            layout,
            total,
            batch,
            torch.zeros(total, dtype=torch.long, device=self.device),
            torch.zeros(total, dtype=torch.long, device=self.device),
            slots,
            scratch_slots,
            table,
            self.max_kvlen,
            shared_workspaces=shared_workspaces,
        )
        lengths = [total // batch + (i < total % batch) for i in range(batch)]
        starts = [0]
        for length in lengths:
            starts.append(starts[-1] + length)
        if self.use_zero_page:
            # Bind the exact owner, including the zero-block profiling cache.
            # PagedKVCache zero-initializes the extra page outside scheduler ownership.
            entry.zero_cache = cache
            table.fill_(cache.num_blocks)
        elif layout == "TND":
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
        metadata = AscendMetadataBuilder.build_native(
            tuple(starts),
            tuple(lengths),
            table[:batch],
            entry.slots,
            self.runner._mask(),
            graph_prefill=entry,
        )
        key = (
            ("repeat", total, repeat_full)
            if repeat_full
            else (layout, total, batch if layout == "BSND" else 0)
        )
        self.prefill[key] = entry
        self._capture(entry, metadata)
        if layout == "BSND":
            entry.compact = torch.empty_like(entry.output)

    def _capture_cached_prefill(self, starts, lengths):
        cache = self.runner.kv_cache
        block = cache.block_size
        page = cache.num_blocks
        batch, total = len(lengths), starts[-1]
        cols = (max(lengths) + block - 1) // block
        table = torch.zeros((batch, cols), dtype=torch.int32, device=self.device)
        slots: list[int] = []
        positions: list[int] = []
        for i, length in enumerate(lengths):
            cached = length - (starts[i + 1] - starts[i])
            pages = (length + block - 1) // block
            table[i, :pages].copy_(
                torch.arange(page, page + pages, dtype=torch.int32, device=self.device)
            )
            positions.extend(range(cached, length))
            slots.extend(range(page * block + cached, page * block + length))
            page += pages
        mapping = torch.tensor(slots, dtype=torch.int32, device=self.device)
        entry = PrefillGraph(
            "BNSD",
            total,
            batch,
            torch.zeros(total, dtype=torch.long, device=self.device),
            torch.tensor(positions, dtype=torch.long, device=self.device),
            mapping,
            mapping,
            table,
            self.max_kvlen,
        )
        # No graph_prefill override: capture the same per-request paged FIA
        # calls as BF16 eager, without padding the projection or final row.
        metadata = AscendMetadataBuilder.build_native(
            starts, lengths, table, mapping, self.runner._mask()
        )
        self.prefill[("BNSD", starts, lengths)] = entry
        self._capture(entry, metadata)

    @torch.inference_mode()
    def replay(self, ids, positions, metadata, *, user_kv_prefill=None, require_full_decode=False):
        if self._task_update_error is not None:
            raise RuntimeError(
                "ACL Graph task update failed; restart the worker"
            ) from self._task_update_error
        if isinstance(metadata, BeamDecodeMetadata):
            if require_full_decode and metadata.prefix_lens.numel() != 1:
                return None
            if not require_full_decode and self.piecewise is not None and self.piecewise.ready:
                batch = metadata.prefix_lens.numel()
                if self.piecewise_shape == (batch, ids.numel() // batch):
                    entry = self.piecewise
                    entry.ids.copy_(ids)
                    entry.positions.copy_(positions)
                    hidden = self.runner._forward_hidden(
                        entry.ids, entry.positions, metadata, piecewise=entry.descriptor
                    )
                    self.replays["piecewise_decode"] += 1
                    return hidden
            hidden = self._replay_decode(ids, positions, metadata)
            if hidden is None and not require_full_decode:
                self.decode_fallbacks += 1
            return hidden
        return self._replay_prefill(ids, positions, metadata, user_kv_prefill=user_kv_prefill)

    def decode_bank(self, batch, width, steps):
        entry = self.decode.get((batch, width))
        if entry is not None and entry.ready and entry.suffix_bank.steps == steps:
            return entry.suffix_bank
        return None

    def _replay_decode(self, ids, positions, metadata):
        batch = metadata.prefix_lens.shape[0]
        width = ids.numel() // batch
        entry = self.decode.get((batch, width))
        if (
            entry is None
            or not entry.ready
            or metadata.suffix_caches is not entry.suffix_bank.caches
            or metadata.block_table.shape[1] > self.cols
            or not 0 <= metadata.decode_step < self.steps
        ):
            self.misses += 1
            return None
        target = entry.metadata
        entry.ids.copy_(ids)
        entry.positions.copy_(positions)
        target.block_table.zero_()
        target.block_table[:, : metadata.block_table.shape[1]].copy_(metadata.block_table)
        target.prefix_lens.copy_(metadata.prefix_lens)
        target.step_tensor.fill_(metadata.decode_step + 1)
        # The active Beam bank is already bound to the captured addresses.
        # XAttention writes the current slot directly; no KV staging is needed.
        entry.graph.replay()
        self.replays["decode"] += 1
        return entry.output

    def _replay_prefill(self, ids, positions, metadata, *, user_kv_prefill=None):
        if metadata.block_table is None or metadata.slot_mapping is None:
            return None
        starts = metadata.query_start_loc
        counts = [y - x for x, y in zip(starts, starts[1:])]
        batch = len(counts)
        total = ids.numel()
        if user_kv_prefill is not None:
            cache = self.runner.kv_cache
            prompt = user_kv_prefill.prompt_tokens
            pages = (prompt + cache.block_size - 1) // cache.block_size
            if (
                tuple(starts) != (0, total)
                or tuple(metadata.seq_lens) != (prompt,)
                or user_kv_prefill.plan.cached_tokens != prompt - total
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
        buckets = (total,) if user_kv_prefill is not None else self.buckets
        for bucket in buckets:
            if bucket < total:
                continue
            repeat = user_kv_prefill is not None and user_kv_prefill.plan.repeat
            if repeat:
                shape = (user_kv_prefill.prompt_tokens, total)
                route = self.repeat_routes.get(shape)
                if route is None:
                    self.misses += 1
                    return None
                bucket = route.rows
                key = route.key(*shape)
            else:
                key = ("TND", bucket, 0)
            entry = self.prefill.get(key)
            if entry is None or not entry.ready or batch > self.max_batch:
                continue
            q_ends, kv_lens = padded_tnd_lengths(starts, metadata.seq_lens, bucket)
            if max(kv_lens) > self.max_kvlen or metadata.block_table.shape[1] > self.cols:
                continue
            cache = self.runner.kv_cache
            block_size = cache.block_size
            protected = entry.zero_cache is not None
            if protected and (
                entry.zero_cache is not cache
                or not metadata.fresh_disjoint
                or user_kv_prefill is not None
                or counts != list(metadata.seq_lens)
                or starts[0] != 0
                or starts[-1] != total
                or metadata.slot_mapping.shape != (total,)
                or metadata.slot_mapping.dtype != torch.int32
                or metadata.block_table.shape[0] != batch
            ):
                continue
            if total < bucket:
                entry.ids[total:].zero_()
                entry.positions[total:].zero_()
                if entry.scratch_slots is None:
                    # Clear stale real slots even when FIA reuses its last task signature.
                    entry.slots[total:].fill_(-1)
                else:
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
            if protected and new_pages > old_pages:
                # Only newly appended logical pages alias the read-only page.
                # Leave the live partial page and right-down causal mask intact.
                table[-1, old_pages:new_pages].fill_(cache.num_blocks)
            elif new_pages > old_pages:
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
            except BaseException as error:
                # A partially updated task sequence cannot safely fall back or replay.
                self._task_update_error = error
                raise
            entry.graph.replay()
            self.replays["TND"] += 1
            if repeat:
                self.replays["repeat"] = self.replays.get("repeat", 0) + 1
            self.last_prefill_replay = ("TND", bucket)
            return entry.output[:total]
        if user_kv_prefill is None:
            entry = self.prefill.get(("BNSD", tuple(starts), tuple(metadata.seq_lens)))
            if (
                entry is not None
                and entry.ready
                and metadata.causal_mask is self.runner._mask()
                and metadata.block_table.shape == entry.block_table.shape
                and ids.shape == entry.ids.shape
                and positions.shape == entry.positions.shape
                and metadata.slot_mapping.shape == entry.slots.shape
            ):
                entry.ids.copy_(ids)
                entry.positions.copy_(positions)
                entry.slots.copy_(metadata.slot_mapping)
                entry.block_table.copy_(metadata.block_table)
                entry.graph.replay()
                self.replays["BNSD"] += 1
                self.last_prefill_replay = ("BNSD", total)
                return entry.output
        self.misses += 1
        return None

    def _replay_bsnd(self, entry, ids, positions, metadata, counts):
        width = entry.capacity // entry.batch
        if all(length == width for length in counts):
            entry.ids.copy_(ids)
            entry.positions.copy_(positions)
            entry.slots.copy_(metadata.slot_mapping)
            entry.graph.replay()
            self.replays["BSND"] += 1
            self.last_prefill_replay = ("BSND", entry.capacity)
            return entry.output
        entry.ids.zero_()
        entry.positions.zero_()
        assert entry.scratch_slots is not None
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
        self.replays["BSND"] += 1
        self.last_prefill_replay = ("BSND", entry.capacity)
        return entry.compact[:offset]

    def status(self):
        # TND entries are shared across logical batch sizes. BSND is a
        # separate layout and cannot establish an exact TND capture.
        tnd_bounds = {
            (bucket, batch): entry.max_kvlen
            for (layout, bucket, _), entry in self.prefill.items()
            if layout == "TND" and entry.ready
            for batch in self.batch_sizes
            if batch <= bucket and (bucket + batch - 1) // batch <= entry.max_kvlen
        }
        decode_shapes = sorted(shape for shape, entry in self.decode.items() if entry.ready)
        piecewise_shape = (
            self.piecewise_shape if self.piecewise is not None and self.piecewise.ready else None
        )
        prefill_shapes = sorted(
            ("BNSD", entry.capacity, entry.batch) if shape[0] == "BNSD" else shape
            for shape, entry in self.prefill.items()
            if entry.ready
        )
        status = {
            "mode": "acl_graph" if decode_shapes or prefill_shapes or piecewise_shape else "eager",
            "decode_shapes": decode_shapes,
            "full_dispatches": self.replays["decode"],
            "fallbacks": self.decode_fallbacks,
            "decode_mode": "xllm",
            "prefill_shapes": prefill_shapes,
            "cached_prefill_shapes": sorted(
                (starts, lengths)
                for (layout, starts, lengths), entry in self.prefill.items()
                if layout == "BNSD" and entry.ready
            ),
            "gr_prefill_captures": sorted(tnd_bounds),
            "user_kv_repeat_shapes": sorted(self.repeat_routes),
            "user_kv_repeat_buckets": sorted(
                (full, query, route.rows) for (full, query), route in self.repeat_routes.items()
            ),
            "user_kv_repeat_groups": sorted(
                (full, query, anchor) for (full, query), anchor in self.repeat_groups.items()
            ),
            "gr_prefill_kv_bounds": {
                f"{bucket}:{batch}": bound for (bucket, batch), bound in tnd_bounds.items()
            },
            "max_kvlen": self.max_kvlen,
            "replays": dict(self.replays),
            "misses": self.misses,
        }
        if self.piecewise is not None and self.piecewise.ready:
            from .piecewise_graph import (
                piecewise_capture_count,
                piecewise_fragment_replays,
            )

            status.update(
                piecewise_decode_shape=self.piecewise_shape,
                piecewise_fragments=piecewise_capture_count(self.piecewise.descriptor),
                piecewise_fragment_replays=piecewise_fragment_replays(self.piecewise.descriptor),
            )
        return status

    def _reset_graphs(self):
        with ExitStack() as cleanup:
            if self._static_kernel_initialized:
                from .compilation import load_static_kernel

                cleanup.callback(load_static_kernel().uninstall_static_kernel)
            for entry in (*self.decode.values(), *self.prefill.values()):
                if entry.graph is not None:
                    cleanup.callback(entry.graph.reset)
            if self.piecewise is not None:
                from .piecewise_graph import release_piecewise

                cleanup.callback(release_piecewise, self.piecewise.descriptor, synchronized=True)

    def close(self):
        if self._has_graph_resources():
            # If synchronization fails, keep all bindings for a later shutdown.
            self.runner.synchronize()
        try:
            self._reset_graphs()
        finally:
            self.piecewise = None
            self.decode.clear()
            self.prefill.clear()
            self.repeat_routes.clear()
            self.pool = self.capture_stream = self.update_stream = None
            self.captured = False
            self._static_kernel_initialized = False
            if self._profile_cache_restore is not None:
                restore, self._profile_cache_restore = self._profile_cache_restore, None
                restore.close()
                torch.npu.empty_cache()
