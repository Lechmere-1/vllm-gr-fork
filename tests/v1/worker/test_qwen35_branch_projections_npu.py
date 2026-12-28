# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Compare the joint graph's BF16 projections with three independent native calls."""

from types import SimpleNamespace

import pytest
import torch
from torch.nn.functional import linear, pad, silu

pytestmark = [pytest.mark.npu_test, pytest.mark.l2]


def _assert_bits(actual: torch.Tensor, expected: list[torch.Tensor]) -> None:
    a, b, c = expected
    packed = torch.cat((a[:1024], b[128:1024], c[256:1024]))
    assert torch.equal(actual.contiguous().view(torch.int16), packed.view(torch.int16))


def _swiglu(x: torch.Tensor) -> torch.Tensor:
    a, b = x.chunk(2, dim=-1)
    return silu(a) * b


def test_branch_projection_orders_match_independent_linear_calls() -> None:
    pytest.importorskip("torch_npu")
    if not torch.npu.is_available():
        pytest.skip("Ascend NPU is unavailable")
    from vllm_gr.platforms.npu.qwen3_5 import projections
    from vllm_gr.platforms.npu.qwen3_5.bucket_prefill import (
        EXTENDED_BUCKETS,
        startup_routes,
        suffix_layout,
    )
    from vllm_gr.platforms.npu.qwen3_5.joint_history import HistoryFork

    device = torch.device("npu")
    rng = torch.Generator().manual_seed(41927)

    def rand(m: int, n: int) -> torch.Tensor:
        return (torch.randn(m, n, generator=rng) * n**-0.5).bfloat16().to(device)

    with torch.inference_mode():
        routes = startup_routes(device, EXTENDED_BUCKETS)
        fork = HistoryFork.calibrate(device, suffix_layout(device, EXTENDED_BUCKETS, routes))
        if fork is None:
            pytest.skip("The native runtime has no compatible joint history layout")
        families = (fork.main_family, *fork.families)
        for k, n in ((1024, 5120), (2048, 1024), (3584, 1024)):
            x, w = rand(2688, k), rand(n, k)
            main, first, second = x.split(fork.sizes)
            inputs = [main, torch.cat((main[:128], first)), torch.cat((main[:256], second))]
            expected = [linear(pad(y, (0, 0, 0, m - 1024)), w) for y, m in zip(inputs, families)]
            _assert_bits(projections._fork_linear(fork, x, w), expected)
            if n == 5120 and fork.final_kv is not None:
                kv = projections.fork_mm(x, w[-1024:], fork.final_kv)
                _assert_bits(kv, [y[:, -1024:] for y in expected])

        # Before the first output projection the three inputs are identical.
        # Keep separate reference outputs as they start to diverge through
        # the MLP, then check the next GDN's exact QKVZ and BA weights.
        norm, out = rand(1024, 2048), rand(1024, 2048)
        expected = [linear(pad(norm, (0, 0, 0, m - 1024)), out) for m in families]
        hidden = projections.first_gdn(fork, norm, out)
        _assert_bits(hidden, expected)
        gate, down = rand(7168, 1024), rand(1024, 3584)
        mlp = SimpleNamespace(
            gate_up_proj=SimpleNamespace(weight=gate),
            down_proj=SimpleNamespace(weight=down),
            act_fn=_swiglu,
        )
        st = SimpleNamespace(fork=fork, seen={"layer0"})
        if fork.initial_down is not None:
            slim = projections.first_gdn(fork, norm, out, compact=True)
            assert slim.shape[0] == 1280
            _assert_bits(projections.expand_first(slim), expected)
            compact_mlp = projections.project_rows(st, slim, mlp)
            residual = rand(1024, 1024)
            narrow = torch.cat((residual, residual[256:512]))
            _assert_bits(projections.expand_first(narrow), [residual] * 3)
        hidden = projections.project_rows(st, hidden, mlp)
        expected = [linear(_swiglu(linear(y, gate)), down) for y in expected]
        _assert_bits(hidden, expected)
        if fork.initial_down is not None:
            _assert_bits(compact_mlp, expected)
        st.seen.add("layer1")
        weights = SimpleNamespace(qkvz=rand(8192, 1024), gates=rand(32, 1024), conv=None)
        st.gdn_weights = {"layer1": weights}
        qkvz, gates, _ = projections.gdn(SimpleNamespace(prefix="layer1"), st, hidden)
        _assert_bits(qkvz, [linear(y, weights.qkvz) for y in expected])
        _assert_bits(gates, [linear(y, weights.gates) for y in expected])
