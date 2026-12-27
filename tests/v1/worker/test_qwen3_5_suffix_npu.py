# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Validate Qwen3.5 suffix projections, attention and shared Decode state on Ascend."""

import weakref
from collections.abc import Callable
from types import SimpleNamespace
from typing import TypeVar

import pytest
import torch
from torch.nn.functional import linear

_Test = TypeVar("_Test", bound=Callable[..., None])
_parametrize: Callable[..., Callable[[_Test], _Test]] = pytest.mark.parametrize
_inference_mode: Callable[[], Callable[[_Test], _Test]] = torch.inference_mode

pytestmark = [pytest.mark.l2, pytest.mark.npu_test]


@_parametrize(("history", "suffix"), [(128, 16), (512, 16), (1024, 1), (1024, 16), (1024, 128)])
def test_dense_suffix_projection_parity(history: int, suffix: int) -> None:
    pytest.importorskip("torch_npu")
    if not torch.npu.is_available():
        pytest.skip("Ascend NPU is unavailable")

    from vllm_gr.platforms.npu.gr.qwen3_5.projections import project_rows
    from vllm_gr.platforms.npu.gr.qwen3_5.suffix_projection import (
        SHAPES,
        plan_projections,
    )

    device = torch.device("npu", torch.npu.current_device())
    dtype = torch.bfloat16
    plan = plan_projections(device, history + suffix, suffix)
    state = SimpleNamespace(initial=SimpleNamespace(length=history, projections=plan))
    gen = torch.Generator().manual_seed(2026)
    for k, n in SHAPES:
        weight = torch.randn(n, k, generator=gen).to(device, dtype)
        x = torch.randn(history + suffix, k, generator=gen).to(device, dtype)
        expected = linear(x, weight)[history:]
        actual = project_rows(state, x[history:], linear, weight)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert plan is plan_projections(device, history + suffix, suffix)


def test_select_releases_uncached_npu_weights(monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("torch_npu")
    if not torch.npu.is_available():
        pytest.skip("Ascend NPU is unavailable")

    from vllm_gr.platforms.npu.gr.qwen3_5 import bucket_prefill as policy

    device = torch.device("npu", torch.npu.current_device())
    weights: list[weakref.ReferenceType[torch.Tensor]] = []

    def track(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        weights.append(weakref.ref(weight))
        return linear(x, weight)

    monkeypatch.setattr(policy, "linear", track)
    policy.compatible_rows.cache_clear()
    policy._weights.cache_clear()
    try:
        selected = policy.BucketPrefill.select(device, 1087, 1088)
        assert weights and all(ref() is None for ref in weights)
        weights.clear()
        assert policy.BucketPrefill.select(device, 1087, 1088) == selected
        assert not weights
    finally:
        policy.compatible_rows.cache_clear()
        policy._weights.cache_clear()


def test_half_tile_fia_query_offset(monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("torch_npu")
    if not torch.npu.is_available():
        pytest.skip("Ascend NPU is unavailable")

    from vllm_gr.platforms.npu.gr.qwen3_5 import gqa

    h, q = 192, 79
    gen = torch.Generator().manual_seed(448)
    device = torch.device("npu")
    query, key, value, gate = [
        torch.randn(h + q, heads, 256, generator=gen).to(device, torch.bfloat16)
        for heads in (8, 2, 2, 8)
    ]
    layer = SimpleNamespace(
        attn=SimpleNamespace(layer_name="test", impl=SimpleNamespace(scale=0.0625)),
        config=SimpleNamespace(rms_norm_eps=1e-6),
        q_norm=torch.nn.Identity(),
        k_norm=torch.nn.Identity(),
        rotary_emb=SimpleNamespace(forward_native=lambda pos, query, key: (query, key)),
        o_proj=None,
    )
    st = SimpleNamespace(
        prefill=True,
        layout=SimpleNamespace(q_heads=8, kv_heads=2),
        seen=set(),
        prefix_kv={},
        mask=torch.ones(2048, 2048, dtype=torch.bool, device=device).triu(1),
    )
    monkeypatch.setattr(gqa.projections, "gqa", lambda layer, state, hidden: hidden)
    monkeypatch.setattr(gqa.projections, "output", lambda layer, state, hidden, output: hidden)

    def run(start: int) -> torch.Tensor:
        st.initial = (
            SimpleNamespace(length=h, gqa={"test": (key[:h], value[:h])}) if start else None
        )
        st.total_rows = h + q - start
        st.full_pos = torch.arange(start, h + q, device=device)
        packed_q = torch.cat((query[start:], gate[start:]), dim=-1).flatten(1)
        packed = torch.cat((packed_q, key[start:].flatten(1), value[start:].flatten(1)), dim=-1)
        return gqa.forward(layer, st, st.full_pos, packed)

    torch.testing.assert_close(run(h), run(0)[h:], atol=0, rtol=0)


@_inference_mode()
def test_d1_graphs_share_reinitialized_history_and_d2_gathers_independently() -> None:
    pytest.importorskip("torch_npu")
    if not torch.npu.is_available():
        pytest.skip("Ascend NPU is unavailable")

    from vllm_gr.platforms.npu.gr.qwen3_5.gdn import _decode_history
    from vllm_gr.platforms.npu.gr.qwen3_5.layout import DENSE_08

    graphs = []
    stream = torch.npu.Stream()
    try:
        with torch.npu.stream(stream):
            st = SimpleNamespace(
                step=1,
                total_rows=128,
                layout=DENSE_08,
                xattention=False,
                config=SimpleNamespace(model_config=SimpleNamespace(enforce_eager=False)),
                decode_scratch={},
                all_parents=torch.zeros(128, dtype=torch.long, device="npu"),
                gdn={},
            )
            sources = [
                (
                    torch.full((1, 3, 32), i, dtype=torch.bfloat16, device="npu"),
                    torch.full((1, 2, 16, 16), -i, dtype=torch.float32, device="npu"),
                )
                for i in (1, 2)
            ]
            for source in sources:
                st.gdn["layer"] = source
                bank = _decode_history(st, "layer")
                stream.synchronize()
                graph = torch.npu.NPUGraph()
                graphs.append(graph)
                with torch.npu.graph(graph, stream=stream):
                    captured = _decode_history(st, "layer")
                assert captured is bank
            # Replay A, B, A with different source addresses. Both graphs
            # must fill the bank retained by the last capture.
            for i in (0, 1, 0):
                for dst in bank:
                    dst.zero_()
                graphs[i].replay()
                for dst, src in zip(bank, sources[i], strict=True):
                    torch.testing.assert_close(dst, src.expand_as(dst), rtol=0, atol=0)

            st.gdn["layer"] = bank
            st.step = 2
            st.all_parents[::2] = 1
            for dst in bank:
                dst[1].fill_(7)
            children = _decode_history(st, "layer")
            for child, parent in zip(children, bank, strict=True):
                assert child.data_ptr() != parent.data_ptr()
                torch.testing.assert_close(
                    child, parent.index_select(0, st.all_parents), rtol=0, atol=0
                )
    finally:
        stream.synchronize()
        for graph in reversed(graphs):
            graph.reset()
