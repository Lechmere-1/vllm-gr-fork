# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Host tests for Qwen3.5 Beam state and shared-prefix attention."""

import os
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from typing import TypeVar
from unittest.mock import Mock

import pytest
import torch

from vllm_gr.platforms.npu.gr.qwen3_5.beam_state import (
    reference_decode,
    select_parents,
    xattention_decode_metadata,
)
from vllm_gr.platforms.npu.gr.qwen3_5.layout import DENSE_08

_Test = TypeVar("_Test", bound=Callable[..., None])
_parametrize: Callable[..., Callable[[_Test], _Test]] = pytest.mark.parametrize

pytestmark = [pytest.mark.cpu_test, pytest.mark.l1]


@_parametrize("n", [1, 128])
@_parametrize("steps", [1, 2])
def test_shared_prefix(n: int, steps: int) -> None:
    rng = torch.Generator().manual_seed(42)
    q = torch.randn(n, 8, 256, generator=rng)
    pk, pv = torch.randn(2, 17, 2, 256, generator=rng)
    k, v = torch.randn(2, n, steps, 2, 256, generator=rng)

    def dense(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        return torch.cat((x.expand(n, -1, -1, -1), y), 1).repeat_interleave(4, 2).transpose(1, 2)

    ref = torch.nn.functional.scaled_dot_product_attention(
        q.unsqueeze(2), dense(pk, k), dense(pv, v), scale=1 / 16
    ).squeeze(2)
    actual = reference_decode(q, pk, pv, k, v, 1 / 16)
    torch.testing.assert_close(actual, ref, rtol=2e-5, atol=2e-6)


@_parametrize("shape", [(3, 6144), (16, 128, 128), (1, 2, 256)])
def test_duplicate_parents(shape: tuple[int, ...]) -> None:
    parents = torch.tensor([2, 2, 0, 1])
    state = torch.randn(4, *shape)
    reordered = select_parents(state, parents)
    torch.testing.assert_close(reordered, torch.stack([state[i] for i in [2, 2, 0, 1]]))
    reordered[0].zero_()
    torch.testing.assert_close(reordered[1], state[2])


@_parametrize("linear", [False, True])
@_parametrize("fail", [False, True])
def test_attention_is_owned_by_each_beam(linear: bool, fail: bool) -> None:
    from vllm_gr.platforms.npu.gr.qwen3_5.beam_state import BeamAttention

    class History:
        def __init__(self, offset: int):
            self.offset = offset

    def compute(layer: torch.nn.Module, state: History, *args: torch.Tensor) -> torch.Tensor:
        if fail and state.offset == 1:
            raise ValueError("stop")
        assert len(args) == (1 if linear else 2)
        return layer(args[-1]) + state.offset

    a, b = History(1), History(2)
    original = torch.nn.Linear(3, 3)
    keys = tuple(original.state_dict())
    left, right = [BeamAttention(original, state, compute) for state in (a, b)]
    ids = torch.arange(2)
    x = torch.ones(2, 3)
    args = (x,) if linear else (ids, x)
    expected = original(x)
    if fail:
        with pytest.raises(ValueError, match="stop"):
            left(*args)
    else:
        torch.testing.assert_close(left(*args), expected + 1)
    torch.testing.assert_close(right(*args), expected + 2)
    assert left.attention.weight is right.attention.weight is original.weight
    assert "forward" not in vars(original) and tuple(original.state_dict()) == keys
    torch.testing.assert_close(original(x), expected)


def test_graph_stage_ownership(monkeypatch: pytest.MonkeyPatch) -> None:
    from vllm_gr.platforms.npu.gr.qwen3_5.state import HybridState

    graph = HybridState(None)
    assert graph.layout.q_heads == 8
    assert graph.layout.kv_heads == 2
    assert graph.layout.k_heads == 16 and graph.layout.v_heads == 16
    assert graph.layout.conv_dim == 6144
    graph.expected_layers = (0, 0, 0)
    monkeypatch.setenv(graph.xattention_flag, "1")
    for step in range(3):
        view = SimpleNamespace(
            kind="decode" if step else "prefill",
            stage_index=step,
            num_prompt_tokens_by_request=(10240,),
            beam_width=128,
            input_width=128 if step else 1,
        )
        with graph.forward(view, step == 2):
            count = 128 if step else 10240
            assert graph.rows == count
            assert graph.start == count - graph.rows
            assert graph.use_xattention == (step > 0)
            hidden = torch.arange(3).view(-1, 1)
            if step:
                assert graph._selected_hidden(hidden) is hidden
            else:
                assert graph._selected_hidden(hidden).item() == 2
        graph.set_parents(torch.zeros(128, dtype=torch.long))
    view.kind, view.stage_index = "prefill", 0
    with graph.forward(view, False):
        assert graph.parents is None
    view.num_prompt_tokens_by_request = (1024,)
    with graph.forward(view, False):
        assert graph.prefill_tokens == graph.total_rows == 1024
    view.num_prompt_tokens_by_request = (1023,)
    with pytest.raises(ValueError, match="page-aligned"), graph.forward(view, False):
        pass
    view.beam_width = 32
    view.num_prompt_tokens_by_request = (1024,)
    with pytest.raises(ValueError, match="Beam128"), graph.forward(view, False):
        pass
    monkeypatch.setenv(graph.xattention_flag, "0")
    with graph.forward(view, False):
        assert not graph.use_xattention


@_parametrize("heads", [8, 16])
def test_reference_attention_groups(heads: int) -> None:
    q = torch.randn(3, heads, 256)
    pk, pv = torch.randn(2, 7, 2, 256)
    k, v = torch.randn(2, 3, 2, 2, 256)
    actual = reference_decode(q, pk, pv, k, v, 1 / 16)

    def expand(p: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
        return torch.cat([p.expand(3, -1, -1, -1), s], 1).repeat_interleave(heads // 2, dim=2)

    logits = torch.einsum("bhd,bthd->bht", q, expand(pk, k)) / 16
    expected = torch.einsum("bht,bthd->bhd", logits.softmax(-1), expand(pv, v))
    torch.testing.assert_close(actual, expected)


def test_capture_rewinds_moe_index_on_failure() -> None:
    from vllm_gr.platforms.npu.gr.qwen3_5.beam_state import capture_context

    ctx = SimpleNamespace(moe_layer_index=7)
    before = vars(ctx).copy()
    with pytest.raises(RuntimeError, match="abort"), capture_context(ctx) as rewind:
        assert vars(ctx) == before
        ctx.moe_layer_index += 40
        rewind()
        assert ctx.moe_layer_index == 7
        ctx.moe_layer_index += 12
        raise RuntimeError("abort")
    assert vars(ctx) == before


def test_gqa_prefill_tracks_layer_and_prefix(monkeypatch: pytest.MonkeyPatch) -> None:
    from importlib.util import module_from_spec, spec_from_file_location

    from vllm_gr.platforms.npu.gr.qwen3_5 import projections

    # Load the NPU-only kernel with CPU stand-ins without caching a fake
    # torch_npu in the real GQA module for subsequent tests.
    tokens = 2
    q = torch.ones(tokens, 8, 256)
    k = torch.full((tokens, 2, 256), 2.0)
    v = torch.full_like(k, 3.0)
    gate = torch.arange(8.0).view(1, 8, 1).expand_as(q)
    packed = torch.cat((torch.cat((q, gate), -1).flatten(1), k.flatten(1), v.flatten(1)), -1)
    fia = Mock(return_value=(q, None))
    monkeypatch.setitem(
        sys.modules, "torch_npu", SimpleNamespace(npu_fused_infer_attention_score_v2=fia)
    )
    spec = spec_from_file_location(
        f"{projections.__package__}._test_gqa", Path(projections.__file__).with_name("gqa.py")
    )
    assert spec is not None and spec.loader is not None
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    state = SimpleNamespace(
        layout=DENSE_08,
        initial=None,
        total_rows=tokens,
        prefill=True,
        full_pos=torch.arange(tokens),
        seen=set(),
        prefix_kv={},
        mask=None,
    )
    layer = SimpleNamespace(
        attn=SimpleNamespace(layer_name="gqa.3", impl=SimpleNamespace(scale=1.0)),
        o_proj=None,
        q_norm=torch.nn.Identity(),
        k_norm=torch.nn.Identity(),
        rotary_emb=SimpleNamespace(forward_native=lambda pos, query, key: (query, key)),
    )
    monkeypatch.setattr(projections, "gqa", lambda layer, st, hidden: hidden)
    monkeypatch.setattr(projections, "output", lambda layer, st, hidden, output: hidden)
    actual = module.forward(layer, state, state.full_pos, packed)
    torch.testing.assert_close(actual, (q * gate.sigmoid()).flatten(1))
    assert state.seen == {"gqa.3"}
    assert state.prefix_kv["gqa.3"][0].shape == (tokens, 2, 256)
    torch.testing.assert_close(state.prefix_kv["gqa.3"][0], k)
    torch.testing.assert_close(state.prefix_kv["gqa.3"][1], v)
    fia.assert_called_once()
    torch.testing.assert_close(fia.call_args.args[0], q)


def test_shared_xattention_pages() -> None:
    device = torch.device("cpu")
    pages, lengths, steps = xattention_decode_metadata(10240, 128, 2, device)
    assert pages.tolist() == [list(range(80))]
    assert lengths.tolist() == [10240]
    assert steps.tolist() == [2]
    with pytest.raises(ValueError, match="page-aligned"):
        xattention_decode_metadata(10239, 128, 1, device)


def _launch_plan(*args: str, eager: str | None = None) -> subprocess.CompletedProcess[str]:
    root = Path(__file__).resolve().parents[3]
    script = root / "benchmarks/qwen/run_qwen3_5.sh"
    env = {"PATH": os.environ["PATH"]}
    if eager is not None:
        env["GR_QWEN3_5_EAGER"] = eager
    return subprocess.run(
        ["bash", str(script), "--plan", *args],
        env=env,
        capture_output=True,
        text=True,
        timeout=10,
        check=False,
    )


@_parametrize(
    "args,eager,expected",
    [
        ((), None, "graph"),
        (("--graph",), "1", "graph"),
        (("--eager",), "0", "eager"),
        ((), "1", "eager"),
        (("--graph", "--eager"), None, None),
        (("--eager", "--graph"), None, None),
        ((), "invalid", None),
        (("--invalid",), None, None),
    ],
)
def test_launcher_execution_mode(
    args: tuple[str, ...], eager: str | None, expected: str | None
) -> None:
    result = _launch_plan(*args, eager=eager)
    if expected is None:
        assert result.returncode == 2 and result.stderr
    else:
        assert result.returncode == 0, result.stderr
        assert f"execution={expected}" in result.stdout.split()


def test_single_device_attention_projections() -> None:
    """Single-card inference requires neither HCCL nor a replicated expert backend."""
    from vllm_gr.platforms.npu.gr.qwen3_5 import projections
    from vllm_gr.platforms.npu.gr.qwen3_5.state import HybridState
    from vllm_gr.platforms.npu.gr.qwen3_5.weights import gdn_weights, gqa_weight

    state = HybridState(None)
    state.prefill = True
    layout = state.layout
    assert layout == DENSE_08
    assert state.rank == 0

    # Real projection dimensions, without allocating the full weights on host.
    def tensor(*shape: int) -> torch.Tensor:
        return torch.empty(*shape, device="meta")

    n = 3
    x = tensor(n, layout.hidden)
    layer = SimpleNamespace(
        prefix="linear.0",
        qkv_proj=SimpleNamespace(weight=tensor(layout.gated_qkv, layout.hidden)),
        o_proj=SimpleNamespace(weight=tensor(layout.hidden, layout.q_heads * 256)),
        in_proj_qkvz=SimpleNamespace(
            weight=tensor(layout.conv_dim + layout.value_dim, layout.hidden)
        ),
        in_proj_ba=SimpleNamespace(weight=tensor(2 * layout.v_heads, layout.hidden)),
        conv1d=SimpleNamespace(weight=tensor(layout.conv_dim, 1, 4), bias=None),
        A_log=tensor(layout.v_heads),
        dt_bias=tensor(layout.v_heads),
        out_proj=SimpleNamespace(weight=tensor(layout.hidden, layout.value_dim)),
        gqa_interleaved_layout=False,
    )
    assert projections.gqa(layer, state, x).shape == (n, 5120)
    qkvz, gates, conv = projections.gdn(layer, state, x)
    assert qkvz.shape == (n, 8192)
    assert gates.shape == (n, 32)
    assert conv.shape == (4, 6144)
    assert (
        projections.output(layer.out_proj, state, tensor(n, layout.value_dim), None).shape
        == x.shape
    )
    state.prefill = False
    assert projections.gdn(layer, state, x)[2] is conv
    weights = gdn_weights(layer, layout)
    assert weights.qkvz is layer.in_proj_qkvz.weight and weights.gates is layer.in_proj_ba.weight
    assert weights.conv.is_contiguous()
    assert gqa_weight(layer, layout) is layer.qkv_proj.weight
    layer.in_proj_ba.weight = tensor(64, layout.hidden)
    with pytest.raises(ValueError, match="gate projection"):
        gdn_weights(layer, layout)
    layer.in_proj_qkvz.weight = tensor(12288, layout.hidden)
    layer.qkv_proj.weight = tensor(9216, layout.hidden)
    with pytest.raises(ValueError, match="GDN"):
        gdn_weights(layer, layout)
    with pytest.raises(ValueError, match="GQA"):
        gqa_weight(layer, layout)
