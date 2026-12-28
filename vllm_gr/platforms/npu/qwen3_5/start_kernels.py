# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Compile the independent parts of joint-graph startup, without launching kernels."""

from __future__ import annotations

import os
from collections.abc import Callable, Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import contextmanager
from typing import Any

import torch

from vllm_gr.logger import init_logger

from ..beam.qwen3_5 import Qwen35DenseSpec
from ..soc import get_vector_core_count

logger = init_logger(__name__)
_Add = Callable[..., None]
_Groups = dict[Any, list[tuple[Any, ...]]]


def _eligible(runner: Any) -> bool:
    from vllm_gr.config.models import DEFAULT_PREFILL_TOKEN_BUCKETS

    from .bucket_prefill import COMMON_PREFILL_BUCKETS, EXTENDED_BUCKETS

    gr = runner.gr
    dep = gr.deployment
    cfg = runner.vllm_config
    model = cfg.model_config
    schedule = (128, 128, 128)
    return (
        isinstance(runner.model_spec, Qwen35DenseSpec)
        and not model.enforce_eager
        and model.dtype == torch.bfloat16
        and model.quantization is None
        and cfg.lora_config is None
        and gr.beam_graph_active
        and dep.prefill_graph_enabled
        and dep.beam_batch_sizes == (1,)
        and dep.beam_width == schedule
        and dep.candidate_width in (None, schedule)
        and gr.beam_max_decode_steps == len(schedule)
        and cfg.cache_config.kv_cache_memory_bytes is not None
        and dep.prefill_token_buckets
        in (DEFAULT_PREFILL_TOKEN_BUCKETS, COMMON_PREFILL_BUCKETS, EXTENDED_BUCKETS)
        and min(model.max_model_len - len(schedule), cfg.scheduler_config.max_num_batched_tokens)
        >= EXTENDED_BUCKETS[-1]
        and os.getenv("GR_QWEN3_5_XATTENTION") != "1"
    )


def _prepare(device: torch.device, cores: int, kernel: Any, calls: list[tuple[Any, ...]]) -> None:
    # One worker per JITFunction, even when multiple shapes share its cache.
    with torch.npu.device(device):
        for args in calls:
            entry = kernel.warmup(*args, grid=(cores,))
            if entry is not None:
                # Resolve the launcher but never invoke it on mock pointers.
                _ = entry.run


def _finish(jobs: list[Future[None]]) -> None:
    for job in jobs:
        try:
            job.result()
        except Exception:
            # Optional hints can be unsupported on another Triton release.
            # A failure in the real readiness check or warmup still propagates.
            logger.warning("Kernel precompile failed, retrying in normal warmup", exc_info=True)


@contextmanager
def precompile_joint(runner: Any) -> Iterator[None]:
    """Overlap joint compilation with catalog validation. Always join before graph capture."""
    if not _eligible(runner):
        yield
        return
    try:
        device = runner.device
        index = device.index if device.index is not None else torch.npu.current_device()
        cores = get_vector_core_count(index)
        groups: _Groups = {}

        def add(kernel: Any, *args: Any) -> None:
            groups.setdefault(kernel, []).append(args)

        k = runner.gr.beam_max_width
        _catalog_signatures(cores, k, runner.model_config.get_vocab_size(), add)
        ready = len(groups)
        _joint_signatures(cores, add)
        _beam_signatures(k, add)
        cpus = (
            len(os.sched_getaffinity(0))
            if hasattr(os, "sched_getaffinity")
            else os.cpu_count() or 1
        )
        pool = ThreadPoolExecutor(max_workers=max(1, min(7, cpus - 1)))
    except Exception:
        logger.warning("Using the normal serial warmup", exc_info=True)
        yield
        return

    # Catalog validation runs on the caller's stream. Drain its JIT functions
    # first. Only independent beam and history kernels may compile concurrently.
    with pool:
        jobs = []
        try:
            for kernel, calls in groups.items():
                jobs.append(pool.submit(_prepare, device, cores, kernel, calls))
        except RuntimeError:
            # submit() can enqueue work before it fails to start a thread.
            # The missing Future cannot fence the catalog on its own.
            pool.shutdown(wait=True, cancel_futures=True)
            logger.warning("Could not start all compiler workers", exc_info=True)
            yield
            return
        _finish(jobs[:ready])
        yield
        _finish(jobs[ready:])


def _joint_signatures(nc: int, add: _Add) -> None:
    from ..ops.qwen35_branch import _fork_mm
    from ..ops.qwen35_fir import _fork_fir
    from ..ops.qwen35_history import (
        _decode_high,
        _exception_counts,
        _pack_high,
        _sparse_words,
    )
    from ..ops.qwen35_joint_norm import _gated_norm, _residual_norm, _unit_vectors
    from ..ops.qwen35_suffix import _ordered_mm

    bf, fp = torch.bfloat16, torch.float32
    i, h, b = torch.int32, torch.int16, torch.int8
    # Match the recurrent and convolution layouts in qwen35_history.warmup.
    # Dtypes stand in for pointers. Non-specialized scalar sizes are examples.
    for f32, word, block, size in ((True, i, 2048, 4096), (False, h, 1024, 6144)):
        add(_decode_high, word, b, i, i, h, word, size, size, 2, block, f32)
        add(_pack_high, word, word, h, b, torch.bool, h, size // 2, 2, 2048, f32)
        add(_exception_counts, b, i, size // 2, 2, block)
        add(_sparse_words, i, i, h, torch.bool, torch.uint8, 256, 1, 256, f32)
    add(_residual_norm, bf, bf, bf, bf, bf, nc, 1e-6)
    add(_gated_norm, bf, bf, fp, bf, nc, 1e-6)
    for query in (True, False):
        add(_unit_vectors, bf, fp, nc, query)
    add(_fork_fir, bf, bf, fp, 8192, nc, 1024, 128, 256, 2048)
    for k, n, bk in ((2048, 1024, 256), (3584, 1024, 512), (1024, 5120, 256), (1024, 1024, 256)):
        add(_fork_mm, bf, bf, bf, i, n, k, 128, 128, bk)
    for k, n in ((2048, 1024), (3584, 1024), (1024, 32)):
        add(_ordered_mm, bf, bf, bf, i, 64, n, k, 32, min(n, 128))


def _beam_signatures(k: int, add: _Add) -> None:
    from ..ops.beam_kernel import _finalize_beams, _prepare_scores

    fp, i = torch.float32, torch.int32
    for step in (1, 2):
        add(
            _prepare_scores,
            fp,
            torch.bool,
            fp,
            torch.bool,
            fp,
            k if step == 1 else k * k,
            k,
            step == 2,
            256,
        )
    for step in (1, 2, 3):
        parent = 1 if step == 1 else k
        add(
            _finalize_beams,
            fp,
            torch.int64,
            i,
            i,
            torch.int64,
            i,
            fp,
            torch.int64,
            torch.bool,
            torch.int64,
            k,
            parent * k,
            parent,
            k,
            k,
            step,
            32,
        )


def _catalog_signatures(nc: int, k: int, width: int, add: _Add) -> None:
    from vllm.triton_utils import triton

    from vllm_gr.constraints.scoring import INVALID_LOGIT

    from ..ops.candidate_topk import _normalizer_sum
    from ..ops.catalog_scoring import _ranking_logits, _score_wide_rows

    bf, fp, i = torch.bfloat16, torch.float32, torch.int32
    tile = 4096
    tiles = triton.cdiv(width, tile)
    for stride in (0, 1):
        add(_normalizer_sum, bf, fp, fp, fp, k, width, width, 1, stride, 1, tiles, tile, nc, False)
        add(
            _score_wide_rows,
            bf,
            fp,
            fp,
            fp,
            i,
            torch.bool,
            fp,
            width,
            width,
            stride,
            k,
            tiles,
            triton.next_power_of_2(tiles),
            k,
            INVALID_LOGIT,
        )
    add(_ranking_logits, bf, fp, width * 2, nc, 8192)
