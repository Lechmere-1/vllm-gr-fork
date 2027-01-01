# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Shared CUDA workspace initialization, storage identity and load accounting."""

import os
import stat
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import Mock

import pytest
import torch

from tests.helpers.gr_config import table_constraint, worker_config
from vllm_gr.v1.worker.cuda import gpu_postprocess_workspace as workspace_support

pytestmark = [pytest.mark.cpu_test, pytest.mark.l1]


# ---------------------------------------------------------------------------
# Persistent postprocess workspace load hook
# ---------------------------------------------------------------------------


def test_postprocess_workspace_load_wrapper_initializes_after_model_load(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[tuple[str, object]] = []

    def original(runner: Any, marker: Any) -> str:
        calls.append(("load", marker))
        return "loaded"

    def initialize(runner: Any) -> None:
        calls.append(("workspace", runner))

    monkeypatch.setattr(workspace_support, "initialize_beam_postprocess_workspaces", initialize)
    wrapped = workspace_support.make_load_model_with_beam_postprocess_workspace(original)
    runner = SimpleNamespace()

    assert wrapped(runner, "weights") == "loaded"
    assert calls == [("load", "weights"), ("workspace", runner)]
    assert workspace_support.make_load_model_with_beam_postprocess_workspace(wrapped) is wrapped


def test_postprocess_workspace_load_wrapper_accounts_device_memory(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    workspace_pool = SimpleNamespace(device_memory_bytes=37)

    def original(runner: Any) -> str:
        # Native load_model recomputes this value on every model load.
        runner.model_memory_usage = 100
        return "loaded"

    monkeypatch.setattr(
        workspace_support,
        "initialize_beam_postprocess_workspaces",
        lambda runner: workspace_pool,
    )

    wrapped = workspace_support.make_load_model_with_beam_postprocess_workspace(original)
    runner = SimpleNamespace()

    assert wrapped(runner) == "loaded"
    assert runner.model_memory_usage == 137
    # Reusing an existing pool after reload must be accounted once relative
    # to the freshly measured model memory, rather than accumulated twice.
    assert wrapped(runner) == "loaded"
    assert runner.model_memory_usage == 137


def test_postprocess_workspace_initializer_is_noop_off_cuda() -> None:
    runner = SimpleNamespace(device=torch.device("cpu"))
    assert workspace_support.initialize_beam_postprocess_workspaces(runner) is None
    assert not hasattr(runner, "_beam_postprocess_workspaces")


@pytest.mark.parametrize("failure", ["load", "workspace"])  # type: ignore[misc]
def test_load_wrapper_propagates_failure_without_accounting(
    monkeypatch: pytest.MonkeyPatch, failure: str
) -> None:
    from unittest.mock import Mock

    error = RuntimeError(failure)
    initialize = Mock(side_effect=error if failure == "workspace" else None)
    monkeypatch.setattr(workspace_support, "initialize_beam_postprocess_workspaces", initialize)

    def original(runner: Any) -> None:
        if failure == "load":
            raise error

    runner = SimpleNamespace(model_memory_usage=100)
    wrapped = workspace_support.make_load_model_with_beam_postprocess_workspace(original)
    with pytest.raises(RuntimeError) as caught:
        wrapped(runner)
    assert caught.value is error
    assert runner.model_memory_usage == 100
    assert initialize.call_count == (failure == "workspace")


@pytest.mark.parametrize("enable_radix_topk", [False, True])  # type: ignore[misc]
def test_postprocess_workspace_initializer_matches_v1_capacity_and_reuses_storage(
    monkeypatch: pytest.MonkeyPatch, enable_radix_topk: bool
) -> None:
    from unittest.mock import Mock

    from vllm_gr.config import SUPPORTED_BEAM_BATCH_SIZES, GRConfig
    from vllm_gr.v1.worker.cuda.gpu_postprocess_workspace import (
        BeamPostprocessWorkspace,
        BeamPostprocessWorkspaceKey,
    )

    capacity = max(SUPPORTED_BEAM_BATCH_SIZES)
    key = BeamPostprocessWorkspaceKey(4, 4, torch.float16)
    workspace = SimpleNamespace(
        key=key,
        max_batch=capacity,
        max_decode_steps=3,
        device_memory_bytes=0,
        radix_scratch=object() if enable_radix_topk else None,
    )
    allocate = Mock(return_value=workspace)
    monkeypatch.setattr(BeamPostprocessWorkspace, "allocate", allocate)
    runner = SimpleNamespace(
        device=torch.device("cuda"),
        model_config=SimpleNamespace(dtype=torch.float16),
        vllm_config=worker_config(
            GRConfig(
                beam_worker_decision=True,
                beam_max_width=4,
                beam_max_decode_steps=3,
                enable_radix_topk=enable_radix_topk,
            )
        ),
    )

    pool = workspace_support.initialize_beam_postprocess_workspaces(runner)
    assert pool.require(key) is workspace
    allocate.assert_called_once_with(
        max_batch=capacity,
        beam_width=4,
        top_k=4,
        max_decode_steps=3,
        device=runner.device,
        logits_dtype=torch.float16,
        flash_logits_rows=0,
        flash_logits_vocab_size=0,
        enable_radix_topk=enable_radix_topk,
    )
    runner._beam_context = SimpleNamespace(max_batch=capacity)
    assert workspace_support.initialize_beam_postprocess_workspaces(runner) is pool
    assert allocate.call_count == 1

    runner._beam_context.max_batch = capacity - 1
    with pytest.raises(RuntimeError, match="geometry changed"):
        workspace_support.initialize_beam_postprocess_workspaces(runner)
    assert allocate.call_count == 1


def _flash_runner(
    *,
    constrained: bool = False,
    beam_width: int = 64,
    width_schedule: tuple[int, ...] | None = None,
    candidate_schedule: tuple[int, ...] | None = None,
    max_num_seqs: int = 8,
    max_decode_steps: int = 3,
    head_dtype: torch.dtype | None = None,
    **deployment: Any,
) -> Any:
    from vllm_gr.config import GRConfig
    from vllm_gr.config.models import (
        ConstraintConfig,
        ConstraintMode,
        DeploymentOptions,
    )

    deployment_options: dict[str, Any] = {"topk_select": "flash", **deployment}
    if width_schedule is not None:
        deployment_options["beam_width"] = width_schedule
    if candidate_schedule is not None:
        deployment_options["candidate_width"] = candidate_schedule
    config = GRConfig(
        beam_worker_decision=True,
        beam_max_width=beam_width,
        beam_max_decode_steps=max_decode_steps,
        constraint=(
            table_constraint(max_top_k=beam_width)
            if constrained
            else ConstraintConfig(mode=ConstraintMode.NONE)
        ),
        deployment=DeploymentOptions(**deployment_options),
    )
    return SimpleNamespace(
        device=torch.device("cuda"),
        model_config=SimpleNamespace(
            dtype=torch.bfloat16,
            head_dtype=head_dtype,
            get_vocab_size=lambda: 176256,
        ),
        vllm_config=worker_config(
            config, SimpleNamespace(scheduler_config=SimpleNamespace(max_num_seqs=max_num_seqs))
        ),
    )


@pytest.mark.parametrize(
    ("deployment", "rows"),
    [
        ({}, 256),
        ({"topk_select": "i64"}, 0),
        ({"topk_select": "flash_wide"}, 0),
        ({"head_slice": 16384}, 0),
        ({"head_slice": 0}, 256),
    ],
)  # type: ignore[misc]
def test_workspace_reserves_shared_flash_logits_before_kv_cache_sizing(
    monkeypatch: pytest.MonkeyPatch, deployment: dict[str, Any], rows: int
) -> None:
    from vllm_gr.v1.worker.cuda.gpu_postprocess_workspace import (
        BeamPostprocessWorkspace,
    )

    seen: dict[str, Any] = {}

    def allocate(**kwargs: Any) -> Any:
        seen.update(kwargs)
        buffer = torch.empty((kwargs["flash_logits_rows"], 4), dtype=torch.bfloat16)
        return SimpleNamespace(
            key=workspace_support.BeamPostprocessWorkspaceKey(64, 64, torch.bfloat16),
            max_batch=kwargs["max_batch"],
            max_decode_steps=3,
            device_memory_bytes=buffer.numel() * buffer.element_size(),
            flash_logits=buffer if kwargs["flash_logits_rows"] else None,
        )

    monkeypatch.setattr(BeamPostprocessWorkspace, "allocate", allocate)
    runner = _flash_runner(**deployment)
    runner.model_memory_usage = 0
    wrapped = workspace_support.make_load_model_with_beam_postprocess_workspace(
        lambda self: setattr(self, "model_memory_usage", 1000)
    )
    wrapped(runner)

    # Eight prompts at width 64 would need 512 rows, so the buffer covers the
    # largest eligible batch (four prompts, 256 rows) and is sized from the
    # model vocabulary, not from the first request.
    assert seen["flash_logits_rows"] == rows
    assert seen["flash_logits_vocab_size"] == (176256 if rows else 0)
    assert runner.model_memory_usage == 1000 + rows * 4 * 2


@pytest.mark.parametrize(
    ("beam_width", "rows"),
    [
        # Decode of four requests (4 x 64 rows) already covers Prefill.
        (64, 256),
        # No Decode batch fits in 256 rows from width 257 on, but Prefill
        # still selects one row per request, so eight requests need 8 rows.
        (512, 8),
        (1024, 8),
    ],
)  # type: ignore[misc]
def test_workspace_reserves_flash_logits_for_multi_request_prefill(
    monkeypatch: pytest.MonkeyPatch, beam_width: int, rows: int
) -> None:
    from vllm_gr.v1.worker.cuda.gpu_postprocess_workspace import (
        BeamPostprocessWorkspace,
    )

    allocate = Mock(
        return_value=SimpleNamespace(
            key=workspace_support.BeamPostprocessWorkspaceKey(
                beam_width, beam_width, torch.bfloat16
            ),
            max_batch=8,
            max_decode_steps=3,
            device_memory_bytes=0,
        )
    )
    monkeypatch.setattr(BeamPostprocessWorkspace, "allocate", allocate)
    workspace_support.initialize_beam_postprocess_workspaces(_flash_runner(beam_width=beam_width))

    assert allocate.call_args.kwargs["flash_logits_rows"] == rows
    assert allocate.call_args.kwargs["flash_logits_vocab_size"] == 176256


@pytest.mark.parametrize(
    ("beam_width", "settings", "rows"),
    [
        (256, {}, 1024),
        (128, {}, 0),
        (256, {"head_slice": 16384}, 0),
        (256, {"constrained": True}, 0),
        (256, {"max_num_seqs": 2}, 0),
        (256, {"max_num_seqs": 4}, 1024),
        (256, {"max_decode_steps": 1}, 0),
        (256, {"head_dtype": torch.bfloat16}, 1024),
        (256, {"head_dtype": torch.float32}, 0),
        (256, {"head_dtype": torch.float16}, 0),
        (
            768,
            {
                "width_schedule": (256, 256, 768),
                "candidate_schedule": (256, 256, 256),
                "beam_batch_sizes": (1, 2, 4, 8),
            },
            2048,
        ),
    ],
)  # type: ignore[misc]
def test_wide_workspace_eligibility(
    monkeypatch: pytest.MonkeyPatch,
    beam_width: int,
    settings: dict[str, Any],
    rows: int,
) -> None:
    candidate_width = max(settings.get("candidate_schedule", (beam_width,)))
    allocate = Mock(
        return_value=SimpleNamespace(
            key=workspace_support.BeamPostprocessWorkspaceKey(
                beam_width, candidate_width, torch.bfloat16
            ),
            max_batch=8,
            max_decode_steps=3,
            device_memory_bytes=0,
        )
    )
    monkeypatch.setattr(workspace_support.BeamPostprocessWorkspace, "allocate", allocate)
    runner = _flash_runner(beam_width=beam_width, topk_select="flash_wide", **settings)
    workspace_support.initialize_beam_postprocess_workspaces(runner)
    assert allocate.call_args.kwargs["flash_logits_rows"] == rows
    assert allocate.call_args.kwargs["flash_logits_vocab_size"] == (176256 if rows else 0)
    assert allocate.call_args.kwargs["max_batch"] == 8


@pytest.mark.parametrize(  # type: ignore[misc]
    ("head_dtype", "rows"),
    [(None, 256), (torch.bfloat16, 256), (torch.float16, 0), (torch.float32, 0)],
)
def test_shared_flash_workspace_skips_a_different_head_dtype(
    monkeypatch: pytest.MonkeyPatch, head_dtype: torch.dtype | None, rows: int
) -> None:
    allocate = Mock(
        return_value=SimpleNamespace(
            key=workspace_support.BeamPostprocessWorkspaceKey(64, 64, torch.bfloat16),
            max_batch=8,
            max_decode_steps=3,
            device_memory_bytes=0,
        )
    )
    monkeypatch.setattr(workspace_support.BeamPostprocessWorkspace, "allocate", allocate)
    workspace_support.initialize_beam_postprocess_workspaces(_flash_runner(head_dtype=head_dtype))
    assert allocate.call_args.kwargs["flash_logits_rows"] == rows


def test_workspace_does_not_reserve_flash_logits_for_constrained_tables(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from vllm_gr.v1.worker.cuda.gpu_postprocess_workspace import (
        BeamPostprocessWorkspace,
    )

    allocate = Mock(
        return_value=SimpleNamespace(
            key=workspace_support.BeamPostprocessWorkspaceKey(64, 64, torch.bfloat16),
            max_batch=8,
            max_decode_steps=3,
            device_memory_bytes=0,
        )
    )
    monkeypatch.setattr(BeamPostprocessWorkspace, "allocate", allocate)
    runner = _flash_runner(constrained=True)
    workspace_support.initialize_beam_postprocess_workspaces(runner)
    assert allocate.call_args.kwargs["flash_logits_rows"] == 0


@pytest.mark.l1  # type: ignore[misc]
def test_cuda_admission_fixture_supports_unconstrained_head_selection(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import torch

    from tests.kernels import beam_stage_test_utils as builders
    from vllm_gr.v1.worker.cuda.gpu_beam_stage_runner import (
        _get_unconstrained_head_layout,
    )
    from vllm_gr.v1.worker.cuda.gpu_postprocess_workspace import (
        BeamPostprocessWorkspace,
    )

    # Keep the real worker/model metadata while replacing device allocations.
    backend = Mock()
    backend.info.table_metadata.vocab_size = 32
    monkeypatch.setattr(torch.accelerator, "current_device_index", lambda: 0)
    monkeypatch.setattr(builders, "_upload_cuda_backend", lambda *args, **kwargs: (backend, None))
    monkeypatch.setattr(BeamPostprocessWorkspace, "allocate", Mock())
    worker = builders.admission_worker(sliding_windows=())
    worker.model = SimpleNamespace()
    assert _get_unconstrained_head_layout(worker) is None


def test_slice_cache_ignores_bad_or_unusable_hints(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from vllm_gr.v1.worker.cuda import slice_order_cache as storage
    from vllm_gr.v1.worker.cuda.head_projection import SliceOrder

    key = (0, 1024, 256, 4097, 2048)
    name = tmp_path / "0-1024-256-4097-2048.hint"
    # The final one-column slice cannot seed the running Top-K.
    for invalid in ("", "broken", "-2", "2", "3", "1" * 100):
        name.write_text(invalid + "\n")
        assert SliceOrder(key, storage.SliceOrderCache(tmp_path)).order() is None
    name.write_text("0\n")
    cache = storage.SliceOrderCache(tmp_path)
    assert SliceOrder(key, cache).order() == (0, 4096, 2048)
    monkeypatch.setattr(storage.os, "replace", Mock(side_effect=PermissionError))
    cache.save(key, 1)
    cache.drain()
    assert name.read_text() == "0\n"
    assert list(tmp_path.iterdir()) == [name]


@pytest.mark.parametrize(  # type: ignore[misc]
    ("width", "limit", "vocab", "batch_sizes", "eligible"),
    [
        (128, 8, 176384, (1, 2, 4), False),  # Largest allowed batch is 512 rows.
        (128, 8, 176384, (1, 2, 4, 8), True),  # Explicitly allowed eight prompts.
        (128, 4, 176384, (1, 2, 4, 8), False),  # Scheduler limit excludes eight.
        (256, 2, 176384, (1, 2, 4), False),  # The captured size of four cannot be admitted.
        (256, 4, 8192, (1, 2, 4), False),  # A single tile covers the entire vocabulary.
    ],
)
def test_slice_cache_uses_admitted_decode_shapes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    width: int,
    limit: int,
    vocab: int,
    batch_sizes: tuple[int, ...],
    eligible: bool,
) -> None:
    from vllm_gr.v1.worker.cuda import head_projection, slice_order_cache

    runner = _flash_runner(
        beam_width=width,
        topk_select="flash_sliced",
        beam_batch_sizes=batch_sizes,
        max_num_seqs=limit,
    )
    head = SimpleNamespace()
    runner.get_model = lambda: SimpleNamespace(lm_head=head)
    weight = SimpleNamespace(
        shape=(vocab, 16), element_size=lambda: 2, is_cuda=True, device=torch.device("cuda:0")
    )
    probe = Mock()
    monkeypatch.setattr("vllm_gr.ops.cuda.unconstrained_topk_mcap._flash_topk_kernel", probe)
    digest = Mock(return_value="test-model")
    monkeypatch.setattr(head_projection, "unconstrained_head_weight", lambda _: weight)
    monkeypatch.setattr(slice_order_cache, "_weight_digest", digest)
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    monkeypatch.delenv("VLLM_GR_SLICE_ORDER_CACHE", raising=False)

    slice_order_cache.prepare_slice_cache(runner)

    assert probe.call_count == int(eligible)
    assert digest.call_count == int(eligible)
    assert (getattr(head, "_gr_slice_cache", None) is not None) is eligible


@pytest.mark.parametrize(  # type: ignore[misc]
    ("widths", "candidates", "eligible"),
    [
        ((64, 256, 256), (64, 64, 64), True),  # A per-parent override can select K=128.
        ((64, 64, 64), (64, 128, 128), True),  # Scalar K can exceed the beam width.
        ((64, 64, 64), (64, 256, 256), True),
        ((64, 64, 64), (64, 192, 192), False),  # An unsupported scalar is not a range.
        ((64, 64, 64), (64, 512, 512), True),
        ((64, 64, 64), (64, 1024, 1024), False),
        ((64, 64, 64), (64, 64, 64), False),  # Both limits are below 128.
    ],
)
def test_flash_sliced_probe_considers_request_and_configured_widths(
    monkeypatch: pytest.MonkeyPatch,
    widths: tuple[int, ...],
    candidates: tuple[int, ...],
    eligible: bool,
) -> None:
    from vllm_gr.v1.worker.cuda import head_projection, slice_order_cache

    runner = _flash_runner(
        beam_width=max(widths),
        width_schedule=widths,
        candidate_schedule=candidates,
        topk_select="flash_sliced",
        beam_batch_sizes=(8,),
        head_slice_min_rows=512,
    )
    runner.get_model = lambda: SimpleNamespace(lm_head=SimpleNamespace())
    weight = SimpleNamespace(
        shape=(176384, 16), element_size=lambda: 2, is_cuda=True, device=torch.device("cuda:0")
    )
    probe = Mock()
    monkeypatch.setattr("vllm_gr.ops.cuda.unconstrained_topk_mcap._flash_topk_kernel", probe)
    monkeypatch.setattr(head_projection, "unconstrained_head_weight", lambda _: weight)
    monkeypatch.setenv("VLLM_GR_SLICE_ORDER_CACHE", "0")

    slice_order_cache.prepare_slice_cache(runner)

    assert probe.call_count == int(eligible)


def test_flash_sliced_missing_flashinfer_caches_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    from vllm_gr.ops.cuda import unconstrained_topk_mcap as mcap

    capability = Mock(return_value=mcap.FLASH_MIN_SHARED_MEMORY_PER_SM)
    monkeypatch.setattr(mcap, "_shared_memory_per_sm", capability)
    monkeypatch.setitem(sys.modules, "flashinfer", None)
    mcap._flash_topk_kernel.cache_clear()
    try:
        assert mcap._flash_topk_kernel(0) is None
        assert mcap._flash_topk_kernel(0) is None
        capability.assert_called_once_with(0)
    finally:
        mcap._flash_topk_kernel.cache_clear()


def test_slice_cache_cleanup_without_orders(tmp_path: Path) -> None:
    from vllm_gr.v1.worker.cuda.head_projection import close_head_slice_workspace
    from vllm_gr.v1.worker.cuda.slice_order_cache import SliceOrderCache
    from vllm_gr.v1.worker.lm_head_cache import invalidate_slice_orders

    cache = SliceOrderCache(tmp_path)
    head = SimpleNamespace(_gr_slice_cache=cache)
    runner = SimpleNamespace(model=SimpleNamespace(lm_head=head))
    key = (0, 1024, 256, 4096, 2048)
    cache.save(key, 1)
    close_head_slice_workspace(runner)
    assert cache._writer is None
    assert SliceOrderCache(tmp_path).lookup(key) == 1

    cache.save(key, 0)
    invalidate_slice_orders(head)
    assert head._gr_slice_cache is None
    assert cache._writer is None
    assert SliceOrderCache(tmp_path).lookup(key) == 0


def test_slice_cache_tracks_backbone_reload_and_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from vllm.v1.worker.gpu import model_runner as native

    from vllm_gr.v1.worker.cuda import head_projection, slice_order_cache
    from vllm_gr.v1.worker.cuda.slice_order_cache import prepare_slice_cache
    from vllm_gr.v1.worker.cuda.v2.model_runner import CudaGRModelRunnerV2
    from vllm_gr.v1.worker.lm_head_cache import _refresh_head_cache

    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    monkeypatch.delenv("VLLM_GR_SLICE_ORDER_CACHE", raising=False)
    model: Any = torch.nn.Module()
    model.backbone = torch.nn.Linear(4, 4, bias=False)
    model.lm_head = torch.nn.Linear(4, 32768, bias=False)
    monkeypatch.setattr(
        head_projection, "unconstrained_head_weight", lambda _: model.lm_head.weight
    )
    runner = cast(Any, CudaGRModelRunnerV2.__new__(CudaGRModelRunnerV2))
    runner.get_model = lambda: model
    runner._beam_postprocess_workspaces = object()
    runner.vllm_config = _flash_runner(
        beam_width=256, topk_select="flash_sliced", beam_batch_sizes=(4,)
    ).vllm_config
    head = model.lm_head
    key = (0, 1024, 256, 4096, 2048)
    prepare_slice_cache(runner)
    initial = head._gr_slice_cache
    initial.save(key, 1)
    prepare_slice_cache(runner)
    assert initial._writer is None
    assert head_projection.head_slice_order(head, *key).order() == (2048, 0)
    restored = head._gr_slice_cache
    restored.save(key, 0)

    runner.vllm_config.speculative_config = None
    runner.reset_encoder_cache = Mock()
    runner.reset_mm_cache = Mock()
    upstream = Mock()
    digest = Mock(wraps=slice_order_cache._weight_digest)
    monkeypatch.setattr(native.GPUModelRunner, "on_target_weights_replaced", upstream)
    monkeypatch.setattr(slice_order_cache, "_weight_digest", digest)

    def reload(config: Any, target: Any, weights: Any, path: str | None, checkpoint: bool) -> None:
        assert not head._gr_slice_orders and head._gr_slice_cache is None
        if path == "broken":
            raise RuntimeError("partial reload")
        with torch.no_grad():
            model.backbone.weight[-1, -1].add_(1)

    monkeypatch.setattr(native, "reload_weights", reload)
    runner.reload_weights(weights_iterator=iter(()))
    upstream.assert_called_once_with()
    digest.assert_called_once_with(model)
    assert restored._writer is None
    assert head._gr_slice_cache.directory != initial.directory
    assert head_projection.head_slice_order(head, *key).order() is None
    updated = head._gr_slice_cache
    updated.save(key, 1)
    # Native transfer refreshes the head and calls the completion hook directly.
    with torch.no_grad():
        head.weight[0, 0].add_(1)
    _refresh_head_cache(head, head)
    assert updated._writer is None and head._gr_slice_cache is None
    runner.on_target_weights_replaced()
    assert upstream.call_count == digest.call_count == 2
    transferred = getattr(head, "_gr_slice_cache", None)
    assert transferred is not None
    assert transferred.directory not in (initial.directory, updated.directory)
    assert head_projection.head_slice_order(head, *key).order() is None
    transferred.save(key, 1)

    with pytest.raises(RuntimeError, match="partial reload"):
        runner.reload_weights(weights_iterator=iter(()), weights_path="broken")
    assert upstream.call_count == digest.call_count == 2
    assert transferred._writer is None
    assert not head._gr_slice_orders and head._gr_slice_cache is None


def test_weight_digest_logs_the_parameter_that_disables_persistence(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from vllm_gr.v1.worker.cuda import slice_order_cache as storage

    model = torch.nn.Module()
    model.backbone = torch.nn.Linear(4, 4, bias=False)
    model.bad = torch.nn.Parameter(torch.empty(4, 2).t())
    logger = Mock()
    monkeypatch.setattr(storage, "logger", logger)

    assert storage._weight_digest(model) is None
    assert logger.info.called
    assert any("bad" in str(call) for call in logger.info.call_args_list)


@pytest.mark.parametrize("length", [0, 1])  # type: ignore[misc]
def test_slice_cache_skips_unsupported_byte_views(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, length: int
) -> None:
    from vllm_gr.v1.worker.cuda import head_projection, slice_order_cache

    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    monkeypatch.setenv("VLLM_GR_SLICE_ORDER_CACHE", "1")
    runner = _flash_runner(beam_width=256, topk_select="flash_sliced", beam_batch_sizes=(4,))
    model: Any = torch.nn.Module()
    model.scale = torch.nn.Parameter(torch.ones(2)[: 2 * length : 2])
    assert model.scale.is_contiguous() and model.scale.stride() == (2,)
    model.lm_head = torch.nn.Linear(4, 32768, bias=False)
    runner.get_model = lambda: model
    head = model.lm_head
    monkeypatch.setattr(head_projection, "unconstrained_head_weight", lambda _: head.weight)
    previous = head._gr_slice_cache = Mock()
    logger = Mock()
    monkeypatch.setattr(slice_order_cache, "logger", logger)

    slice_order_cache.prepare_slice_cache(runner)

    previous.drain.assert_called_once_with()
    assert head._gr_slice_cache is None
    assert any("scale" in str(call) for call in logger.info.call_args_list)
    plan = head_projection.head_slice_order(head, 0, 1024, 256, 32768, 16384)
    assert plan.cache is None and plan.order() is None


def test_weight_digest_skips_models_above_the_byte_budget(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from vllm_gr.v1.worker.cuda import slice_order_cache as storage

    model = torch.nn.Linear(4, 4, bias=False)
    assert len(storage._weight_digest(model) or "") == 64

    logger = Mock()
    monkeypatch.setattr(storage, "logger", logger)
    monkeypatch.setattr(storage, "MAX_DIGEST_BYTES", 16)
    assert storage._weight_digest(model) is None
    assert logger.info.called


def test_slice_cache_opt_out_keeps_in_memory_calibration(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from vllm_gr.v1.worker.cuda import head_projection, slice_order_cache

    runner = _flash_runner(
        beam_width=128,
        topk_select="flash_sliced",
        beam_batch_sizes=(1, 2, 4, 8),
        max_num_seqs=8,
    )
    head = SimpleNamespace()
    runner.get_model = lambda: SimpleNamespace(lm_head=head)
    weight = torch.empty((176384, 16), device="meta", dtype=torch.bfloat16)
    digest = Mock(return_value="test-model")
    monkeypatch.setattr(head_projection, "unconstrained_head_weight", lambda _: weight)
    monkeypatch.setattr(slice_order_cache, "_weight_digest", digest)
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    monkeypatch.setenv("VLLM_GR_SLICE_ORDER_CACHE", "0")

    slice_order_cache.prepare_slice_cache(runner)

    assert digest.call_count == 0
    assert getattr(head, "_gr_slice_cache", None) is None


def test_slice_cache_hint_files_follow_the_process_umask(tmp_path: Path) -> None:
    from vllm_gr.v1.worker.cuda.slice_order_cache import SliceOrderCache

    cache = SliceOrderCache(tmp_path)
    key = (0, 1024, 256, 4096, 2048)
    previous = os.umask(0o022)
    try:
        cache.save(key, 1)
        cache.drain()
    finally:
        os.umask(previous)
    path = tmp_path / "0-1024-256-4096-2048.hint"
    assert path.read_text() == "1\n"
    assert stat.S_IMODE(path.stat().st_mode) == 0o644


def test_slice_cache_prunes_stale_digest_directories(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from vllm_gr.v1.worker.cuda import head_projection, slice_order_cache

    runner = _flash_runner(
        beam_width=128,
        topk_select="flash_sliced",
        beam_batch_sizes=(1, 2, 4, 8),
        max_num_seqs=8,
    )
    head = SimpleNamespace()
    runner.get_model = lambda: SimpleNamespace(lm_head=head)
    weight = torch.empty((176384, 16), device="meta", dtype=torch.bfloat16)
    current = "a" * 64
    monkeypatch.setattr(head_projection, "unconstrained_head_weight", lambda _: weight)
    monkeypatch.setattr(slice_order_cache, "_weight_digest", lambda _: current)
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    monkeypatch.delenv("VLLM_GR_SLICE_ORDER_CACHE", raising=False)

    root = tmp_path / "vllm_gr" / "slice_orders" / "v1"
    stale = root / ("b" * 64)
    recent = root / ("c" * 64)
    manual = root / "manual"
    current_dir = root / current
    for directory in (stale, recent, manual, current_dir):
        directory.mkdir(parents=True)
    (stale / "old.hint").write_text("0\n")
    expired = time.time() - slice_order_cache.DIGEST_RETENTION_SECONDS - 60
    for directory in (stale, manual):
        os.utime(directory, (expired, expired))

    slice_order_cache.prepare_slice_cache(runner)

    assert not stale.exists()
    assert recent.is_dir() and manual.is_dir() and current_dir.is_dir()
