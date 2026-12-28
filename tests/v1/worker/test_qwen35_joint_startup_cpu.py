# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Check startup synchronization and full coverage without needing an Ascend compiler."""

from collections.abc import Callable
from contextlib import nullcontext
from functools import lru_cache
from threading import get_ident
from types import SimpleNamespace
from typing import Any

import pytest
import torch

from vllm_gr.platforms.npu.qwen3_5 import bucket_prefill as policy
from vllm_gr.platforms.npu.qwen3_5 import start_kernels as startup

pytestmark = [pytest.mark.cpu_test, pytest.mark.l1]


def _runner() -> SimpleNamespace:
    model = SimpleNamespace(
        enforce_eager=False,
        dtype=torch.bfloat16,
        quantization=None,
        max_model_len=2048,
        get_vocab_size=lambda: 65536,
    )
    dep = SimpleNamespace(
        prefill_graph_enabled=True,
        beam_batch_sizes=(1,),
        beam_width=(128,) * 3,
        candidate_width=None,
        prefill_token_buckets=policy.COMMON_PREFILL_BUCKETS,
    )
    cfg = SimpleNamespace(
        model_config=model,
        lora_config=None,
        cache_config=SimpleNamespace(kv_cache_memory_bytes=1 << 32),
        scheduler_config=SimpleNamespace(max_num_batched_tokens=2048),
    )
    gr = SimpleNamespace(
        deployment=dep, beam_graph_active=True, beam_max_decode_steps=3, beam_max_width=128
    )
    return SimpleNamespace(
        device=torch.device("cpu", 0),
        gr=gr,
        vllm_config=cfg,
        model_spec=startup.Qwen35DenseSpec(),
        model_config=model,
    )


def test_precompile_needs_the_admitted_schedule(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GR_QWEN3_5_XATTENTION", raising=False)
    runner = _runner()
    assert startup._eligible(runner)
    runner.gr.deployment.beam_width = (64, 128, 128)
    assert not startup._eligible(runner)
    runner = _runner()
    runner.model_config.enforce_eager = True
    assert not startup._eligible(runner)
    runner = _runner()
    runner.vllm_config.cache_config.kv_cache_memory_bytes = None
    assert not startup._eligible(runner)
    monkeypatch.setenv("GR_QWEN3_5_XATTENTION", "1")
    assert not startup._eligible(_runner())


def test_precompile_fences_and_exceptions(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GR_QWEN3_5_XATTENTION", raising=False)
    runner = _runner()
    bound: list[int] = []
    calls: list[tuple[int, int]] = []

    def bind(device: torch.device) -> Any:
        assert device == runner.device
        bound.append(get_ident())
        return nullcontext()

    class Kernel:
        def warmup(self, shape: int, grid: tuple[int, ...]) -> SimpleNamespace:
            assert grid == (12,)
            calls.append((shape, get_ident()))
            if shape == 4:
                raise RuntimeError("Unsupported precompile signature")
            return SimpleNamespace(run=object())

    first, second = Kernel(), Kernel()

    def catalog(cores: int, width: int, vocab: int, add: Callable[..., None]) -> None:
        assert (cores, width, vocab) == (12, 128, 65536)
        add(first, 1)
        add(first, 2)

    def joint(cores: int, add: Callable[..., None]) -> None:
        add(second, 3)
        add(second, 4)

    monkeypatch.setattr(
        startup, "torch", SimpleNamespace(npu=SimpleNamespace(device=bind), bfloat16=torch.bfloat16)
    )
    monkeypatch.setattr(startup, "get_vector_core_count", lambda _: 12)
    monkeypatch.setattr(startup, "_catalog_signatures", catalog)
    monkeypatch.setattr(startup, "_joint_signatures", joint)
    monkeypatch.setattr(startup, "_beam_signatures", lambda *_: None)
    with startup.precompile_joint(runner):
        assert [s for s, _ in calls if s < 3] == [1, 2]
    assert sorted(s for s, _ in calls) == [1, 2, 3, 4]
    ids = dict(calls)
    assert ids[1] == ids[2] and ids[3] == ids[4]
    assert sorted(bound) == sorted([ids[1], ids[3]])
    assert get_ident() not in bound

    calls.clear()
    with pytest.raises(ValueError, match="Catalog rejected"):
        with startup.precompile_joint(runner):
            raise ValueError("Catalog rejected")
    assert sorted(s for s, _ in calls) == [1, 2, 3, 4]


def test_extended_routes_match_independent_pair_probes(monkeypatch: pytest.MonkeyPatch) -> None:
    device = torch.device("cpu")
    calls: list[int] = []

    @lru_cache(maxsize=6)
    def weights(k: int, n: int, device: torch.device) -> tuple[int, int]:
        return k, k + 1

    def project(x: torch.Tensor, probe: int) -> torch.Tensor:
        m = x.shape[0]
        calls.append(m)
        out = torch.zeros((m, 2), dtype=torch.bfloat16)
        if probe == 1:
            out[0, 0] = int(m > 1082) + int(m > 1120) + int(m > 1200)
        if probe == 4 and m in (1030, 1099, 1180):
            out[-1, 1] = 1
        return out

    monkeypatch.setattr(policy, "SHAPES", ((1, 2), (3, 2)))
    monkeypatch.setattr(policy, "_weights", weights)
    monkeypatch.setattr(policy, "linear", project)
    try:
        policy.compatible_rows.cache_clear()
        independent = {}
        for capacity in reversed(policy.EXTENDED_BUCKETS):
            start = (capacity - 1) // 64 * 64 + 1
            for m in range(start, capacity + 1):
                if m not in independent and policy.compatible_rows(device, m, capacity):
                    independent[m] = capacity
        baseline = len(calls)
        policy.compatible_rows.cache_clear()
        calls.clear()
        result = policy.startup_routes(device, policy.EXTENDED_BUCKETS)
        assert result == independent
        assert not {1030, 1099, 1180}.intersection(result)
        assert result[1025] == 1082 and result[1083] == 1088
        assert len(calls) == 192 * 4 < baseline
        assert weights.cache_info().currsize == 0
    finally:
        policy.compatible_rows.cache_clear()
        weights.cache_clear()


def test_partial_submission_drains_pool_before_readiness(monkeypatch: pytest.MonkeyPatch) -> None:
    from unittest.mock import MagicMock

    monkeypatch.delenv("GR_QWEN3_5_XATTENTION", raising=False)
    pool = MagicMock()
    # submit can fail after enqueueing, so the second job may exist even
    # though the caller never received its Future.
    pool.submit.side_effect = [MagicMock(), RuntimeError("cannot start another thread")]
    monkeypatch.setattr(startup, "ThreadPoolExecutor", lambda **kwargs: pool)
    monkeypatch.setattr(startup, "get_vector_core_count", lambda _: 12)

    def catalog(cores: int, width: int, vocab: int, add: Callable[..., None]) -> None:
        add(object(), 1)
        add(object(), 2)

    monkeypatch.setattr(startup, "_catalog_signatures", catalog)
    monkeypatch.setattr(startup, "_joint_signatures", lambda *_: None)
    monkeypatch.setattr(startup, "_beam_signatures", lambda *_: None)
    with pytest.raises(ValueError, match="Catalog rejected"):
        with startup.precompile_joint(_runner()):
            assert pool.submit.call_count == 2
            pool.shutdown.assert_called_once_with(wait=True, cancel_futures=True)
            raise ValueError("Catalog rejected")
