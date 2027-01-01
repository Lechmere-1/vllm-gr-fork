# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Worker-owned ACL Graphs for GR Prefill and Beam Decode only."""

from __future__ import annotations

import logging
from collections.abc import Callable
from contextlib import ExitStack, contextmanager, nullcontext
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from ..attention.metadata import AscendAttentionMetadata, BeamDecodeMetadata
from ..beam.state import PackedSuffixKV
from ..ops import use_offline_prefill
from . import _cleanup_on_graph_error
from .decode import DecodeGraph, DecodeGraphMixin, PiecewiseDecode
from .prefill import PrefillGraph, PrefillGraphMixin, parse_bsnd_specs

if TYPE_CHECKING:
    from vllm.v1.kv_cache_interface import KVCacheLayerConfig


logger = logging.getLogger(__name__)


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
class GraphSettings:
    max_batch: int
    batch_sizes: tuple[int, ...]
    prefill_kv_bound: int | None
    steps: int
    widths: tuple[int, ...]
    decode_graphs: bool
    width: int | None
    batch: int | None
    prefill_buckets: tuple[int, ...]
    bsnd_specs: str
    cached_specs: tuple[tuple[tuple[int, ...], tuple[int, ...]], ...]
    generation: int
    offline: bool
    offline_beam: bool
    user_kv: bool
    repeat_prefill_shapes: tuple[tuple[int, int], ...]
    user_kv_max_blocks: int
    prefix_caching: bool
    piecewise_supported: Callable[[], bool]


@dataclass(frozen=True, slots=True)
class RepeatRoute:
    anchor: int
    rows: int

    def key(self, full: int, query: int) -> tuple[str, int, int]:
        return ("repeat", self.rows, full - query + self.rows)


class AscendGraphManager(PrefillGraphMixin, DecodeGraphMixin):
    """Startup capture, runtime replay-only, with exact Beam geometry."""

    def __init__(self, runner, settings: GraphSettings, options, *, constrained=False):
        self.runner = runner
        self.device = runner.device
        self.settings = settings
        self.offline_beam = settings.offline_beam
        self.options = options
        config = runner.vllm_config
        max_context = config.model_config.max_model_len
        scheduler = config.scheduler_config
        max_tokens = scheduler.max_num_batched_tokens
        self.max_batch = settings.max_batch
        self.batch_sizes = tuple(b for b in settings.batch_sizes if b <= self.max_batch)
        self.max_kvlen = min(max_context, settings.prefill_kv_bound or max_context)
        self.steps = settings.steps
        self.piecewise_shape = self._piecewise_shape(config)
        self.piecewise: PiecewiseDecode | None = None
        widths = set(settings.widths)
        if settings.decode_graphs:
            assert settings.width is not None
            widths.add(settings.width)
        self.decode_shapes = tuple(
            (batch, width)
            for batch in reversed(self.batch_sizes)
            for width in sorted(widths, reverse=True)
            if settings.decode_graphs and self.steps and batch * width <= max_tokens
        )
        if settings.prefill_buckets:
            limit = min(max_tokens, self.max_batch * self.max_kvlen)
            configured = settings.prefill_buckets
            tnd_buckets = {min(value, limit) for value in configured}
            legacy_limit = min(max_tokens, max_context)
            legacy_buckets = {min(value, legacy_limit) for value in configured}
            # Smaller captures can still be needed when TND padding must fit one request.
            tnd_buckets.update(bucket for bucket in legacy_buckets if bucket <= limit)
            self.buckets = tuple(sorted(tnd_buckets))
            bsnd_buckets = tnd_buckets | legacy_buckets
            self.bsnd_specs = tuple(
                (tokens, batch)
                for tokens, batch in parse_bsnd_specs(settings.bsnd_specs, bsnd_buckets)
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
        self.terminal_layer: str | None = None
        self.decode = {}
        self.prefill = {}
        self.repeat_shapes = self._repeat_prefill_shapes(config)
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
        generation = self.settings.generation
        prompt_limit = min(self.max_kvlen, config.model_config.max_model_len - generation)
        return prompt_limit, budget

    def _repeat_prefill_shapes(self, config):
        # Page planning and capture must agree: every qualified route becomes
        # part of the scheduler's contract across weight reloads.
        shapes = self.settings.repeat_prefill_shapes
        if not shapes or config.model_config.dtype != torch.bfloat16:
            return ()
        prompt_limit, budget = self._prefill_limits(config)
        return tuple(
            (full, query)
            for full, query in shapes
            if full in self.buckets
            and query in self.buckets
            and full <= prompt_limit
            and query <= budget
            and (full - query) % 128 == 0
            and (full - query) // 128 <= self.settings.user_kv_max_blocks
        )

    def _cached_prefill_shapes(self, config):
        specs = self.settings.cached_specs
        if (
            not specs
            or not self.buckets
            or not config.cache_config.enable_prefix_caching
            or config.model_config.dtype != torch.bfloat16
        ):
            return ()
        prompt_limit, budget = self._prefill_limits(config)
        shapes = set()
        for starts, lengths in specs:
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
                    f"(gr.prefill_kv_bound={self.settings.prefill_kv_bound})"
                )

        from vllm import envs

        from ..runtime.soc import is_a2_soc

        if not self.settings.offline or envs.VLLM_ENABLE_V1_MULTIPROCESSING:
            return "requires in-process offline execution"
        if self.device.type != "npu" or not self.settings.decode_graphs:
            return "requires NPU Beam graphs"
        if self.settings.user_kv or getattr(config, "kv_transfer_config", None) is not None:
            return "user KV or KV transfer enabled"
        if self.settings.prefix_caching or config.cache_config.enable_prefix_caching is not False:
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
            self.settings.decode_graphs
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

        batch, width = self.settings.batch, self.settings.width
        if (
            width is None
            or batch not in self.batch_sizes
            or batch * width > config.scheduler_config.max_num_batched_tokens
            or batch * width not in (compilation.cudagraph_capture_sizes or ())
            or not self.settings.piecewise_supported()
        ):
            return None
        return batch, width

    def _has_capture_shapes(self) -> bool:
        return bool(self.decode_shapes or self.bsnd_specs or self.buckets or self.piecewise_shape)

    def startup_plan_factors(self) -> dict[str, object]:
        """Include the resolved graph shapes used by the memory probe."""
        factors: dict[str, object] = {
            "decode_shapes": self.decode_shapes,
            "piecewise_shape": self.piecewise_shape,
            "bsnd_specs": self.bsnd_specs,
            "cached_prefill_specs": self.cached_specs,
            "repeat_prefill_shapes": sorted(self.repeat_shapes),
            "tnd_buckets": self.buckets,
            "max_batch": self.max_batch,
            "max_kvlen": self.max_kvlen,
            "steps": self.steps,
            "cols": self.cols,
            "extra_blocks": self.extra_blocks,
            **({"kv_zero_page": True} if self.use_zero_page else {}),
            **({"terminal_prefill": "a2_tnd_v1"} if self.terminal_layer is not None else {}),
            "options": self.options,
        }
        # The grouped projection may reserve a different graph workspace.
        if getattr(self.runner, "offline_prefill", False):
            factors["offline_prefill"] = "a2_tnd_v2"
            factors["offline_gmm"] = getattr(self.runner, "offline_gmm", False)
        return factors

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

        from ..attention.kv_cache import PagedKVCache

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
        assert cache is not None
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
        from .piecewise import BeamPiecewiseDescriptor, capture_piecewise

        batch, width = self.piecewise_shape
        rows = batch * width
        cache = self.runner.kv_cache
        assert cache is not None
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
            rows = entry.final_rows if isinstance(entry, PrefillGraph) else None
            token = use_offline_prefill.set(
                isinstance(entry, PrefillGraph)
                and entry.layout == "TND"
                and getattr(self.runner, "offline_prefill", False)
            )
            try:
                with rows.capture() if rows is not None else nullcontext():
                    return self.runner._forward_hidden(
                        entry.ids, entry.positions, metadata, use_compiled=compiled
                    )
            finally:
                use_offline_prefill.reset(token)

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
                    from ..compilation.compiler import SUPER_KERNEL_OPTIONS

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

        from ..compilation.compiler import SUPER_KERNEL_OPTIONS, load_static_kernel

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

    @torch.inference_mode()
    def replay(
        self,
        ids,
        positions,
        metadata,
        *,
        user_kv_prefill=None,
        require_full_decode=False,
        prefill_indices=None,
    ):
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
        return self._replay_prefill(
            ids,
            positions,
            metadata,
            user_kv_prefill=user_kv_prefill,
            prefill_indices=prefill_indices,
        )

    def status(self):
        # TND entries are shared across logical batch sizes. BSND is a
        # separate layout and cannot establish an exact TND capture.
        tnd_bounds = {
            (bucket, batch): entry.max_kvlen
            for (layout, bucket, _), entry in self.prefill.items()
            if layout == "TND" and isinstance(bucket, int) and entry.ready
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
            "user_kv_repeat_shapes": sorted(self.repeat_routes),
            "user_kv_repeat_buckets": sorted(
                (full, query, route.rows) for (full, query), route in self.repeat_routes.items()
            ),
            "user_kv_repeat_groups": sorted(
                (full, query, anchor) for (full, query), anchor in self.repeat_groups.items()
            ),
            "gr_prefill_captures": sorted(tnd_bounds),
            "gr_prefill_kv_bounds": {
                f"{bucket}:{batch}": bound for (bucket, batch), bound in tnd_bounds.items()
            },
            "max_kvlen": self.max_kvlen,
            "replays": dict(self.replays),
            "misses": self.misses,
        }
        if self.piecewise is not None and self.piecewise.ready:
            from .piecewise import piecewise_capture_count, piecewise_fragment_replays

            status.update(
                piecewise_decode_shape=self.piecewise_shape,
                piecewise_fragments=piecewise_capture_count(self.piecewise.descriptor),
                piecewise_fragment_replays=piecewise_fragment_replays(self.piecewise.descriptor),
            )
        return status

    def _reset_graphs(self):
        with ExitStack() as cleanup:
            if self._static_kernel_initialized:
                from ..compilation.compiler import load_static_kernel

                cleanup.callback(load_static_kernel().uninstall_static_kernel)
            entries: tuple[DecodeGraph | PrefillGraph, ...] = (
                *self.decode.values(),
                *self.prefill.values(),
            )
            for entry in entries:
                if entry.graph is not None:
                    cleanup.callback(entry.graph.reset)
            if self.piecewise is not None:
                from .piecewise import release_piecewise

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
