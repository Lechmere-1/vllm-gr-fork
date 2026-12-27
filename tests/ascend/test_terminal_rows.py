# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Private TND last-MLP capture and sampled-row replay contracts."""

from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import pytest
import torch
import torch.nn.functional as F

from tests.helpers.npu import require_npu


@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.cpu_test  # type: ignore[misc]
def test_final_rows_keep_live_lanes_separate_from_padding() -> None:
    pytest.importorskip("vllm")
    from vllm_ascend_native.ops.final_mlp import TILE, FinalRows

    rows = FinalRows(512, "cpu")
    address = rows.indices.data_ptr()
    for live in ([509, 3, 117, 480], [14], [324, 511]):
        assert rows.stage(torch.tensor(live))
        assert rows.indices.data_ptr() == address
        assert rows.indices[: len(live)].tolist() == live
        assert rows.indices.min() >= 0
        assert rows.indices[len(live) :].min() >= 512
        assert rows.indices.max() < 512 + TILE
        assert rows.indices.unique().numel() == TILE
    assert not rows.stage(None)
    assert not rows.stage(torch.empty(0, dtype=torch.long))
    assert not rows.stage(torch.arange(TILE + 1))
    assert rows.stage(torch.arange(TILE))
    assert rows.indices.tolist() == list(range(TILE))


@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.cpu_test  # type: ignore[misc]
def test_tnd_uses_unpadded_output_positions_across_replays() -> None:
    pytest.importorskip("vllm")
    from vllm_ascend_native.attention.metadata import AscendAttentionMetadata
    from vllm_ascend_native.graph.manager import AscendGraphManager
    from vllm_ascend_native.graph.prefill import PrefillGraph
    from vllm_ascend_native.ops.final_mlp import FinalRows

    manager = AscendGraphManager.__new__(AscendGraphManager)
    manager.replays = {"TND": 0}
    manager.misses = 0
    manager.bsnd_specs = ()
    manager.buckets = (512,)
    manager.max_batch = 2
    manager.max_kvlen = 512
    manager.cols = 4
    manager.update_stream = object()
    manager.device = torch.device("cpu")
    manager.runner = SimpleNamespace(kv_cache=SimpleNamespace(num_blocks=10, block_size=128))
    rows = FinalRows(512, "cpu")
    entry = PrefillGraph(
        "TND",
        512,
        2,
        torch.zeros(512, dtype=torch.long),
        torch.zeros(512, dtype=torch.long),
        torch.zeros(512, dtype=torch.int32),
        torch.arange(1280, 1792, dtype=torch.int32),
        torch.zeros(2, 4, dtype=torch.int32),
        512,
        graph=Mock(),
        output=torch.zeros(512, 1),
        final_rows=rows,
    )
    manager.prefill = {("TND", 512, 0): entry}
    updates = Mock()
    entry.update = updates
    for total, selected in ((510, [509, 127]), (385, [127, 384])):
        meta = AscendAttentionMetadata(
            (0, 128, total),
            (128, total - 128),
            torch.tensor([[1, 0, 0], [2, 3, 4]], dtype=torch.int32),
            torch.arange(128, 128 + total, dtype=torch.int32),
        )
        ids = torch.arange(total)
        result = manager._replay_prefill(ids, ids, meta, prefill_indices=torch.tensor(selected))
        assert result.shape == (total, 1)
        assert rows.indices[:2].tolist() == selected
        assert updates.call_args.args[1] == [128, 512]
    assert manager.replays["TND"] == 2
    assert manager._replay_prefill(ids, ids, meta) is None
    assert manager.misses == 1


@pytest.mark.l2  # type: ignore[misc]
@pytest.mark.npu_test  # type: ignore[misc]
def test_final_mlp_reads_live_ordered_rows_during_graph_replay() -> None:
    require_npu()
    from vllm_ascend_native.ops.final_query import supports_terminal_device

    if torch.npu.get_device_name(0) != "Ascend910B4":
        pytest.skip("Terminal projection sampling is enabled only on Ascend 910B4")
    assert supports_terminal_device(torch.device("npu:0"))

    with torch.inference_mode():
        _check_projection_bits()


def _check_projection_bits() -> None:
    import torch_npu

    from vllm_ascend_native.ops.final_mlp import FinalRows
    from vllm_ascend_native.ops.final_query import VERIFIED_BUCKETS

    hidden, intermediate = 2048, 6144
    rng = torch.Generator().manual_seed(474)

    def values(m: int, n: int) -> torch.Tensor:
        return torch.randn(m, n, generator=rng).mul_(0.02).to("npu", torch.bfloat16)

    gate_up = values(2 * intermediate, hidden)
    down = values(hidden, intermediate)
    wo = values(hidden, hidden)

    def dispatch(a: torch.Tensor) -> torch.Tensor:
        y = torch.ops.vllm.gr_ascend_final_projection(a, wo)
        return torch.ops.vllm.gr_ascend_final_mlp(y, gate_up, down)

    def reference(a: torch.Tensor) -> torch.Tensor:
        return F.linear(torch_npu.npu_swiglu(F.linear(F.linear(a, wo), gate_up), dim=-1), down)

    stream = torch.npu.Stream()
    for capacity in VERIFIED_BUCKETS:
        a = values(capacity, hidden)
        rows = FinalRows(capacity, a.device)
        graph = torch.npu.NPUGraph()
        stream.wait_stream(torch.npu.current_stream())
        with torch.npu.stream(stream):
            with rows.capture():
                dispatch(a)
            stream.synchronize()
            with rows.capture(), torch.npu.graph(graph, stream=stream):
                output = dispatch(a)
        torch.npu.current_stream().wait_stream(stream)
        assert rows.captured
        selections = (
            [capacity - 3, 18, 151, 62, 44, 98, 306, 119],
            [capacity - 1],
            [249, 101, 5, capacity - 5],
        )
        # Exercise large buckets without repeating their dense reference.
        for live in selections if capacity <= 12288 else selections[:1]:
            ids = torch.tensor(live, dtype=torch.long, device=a.device)
            assert rows.stage(ids)
            a.neg_()
            graph.replay()
            torch.testing.assert_close(
                output.index_select(0, ids).cpu().view(torch.int16),
                reference(a).index_select(0, ids).cpu().view(torch.int16),
                rtol=0,
                atol=0,
            )
        # The same compiled dispatch must remain dense outside TND capture.
        if capacity <= 12288:
            torch.testing.assert_close(dispatch(a).cpu(), reference(a).cpu(), rtol=0, atol=0)
        graph.reset()


@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.cpu_test  # type: ignore[misc]
def test_only_verified_tnd_buckets_are_eligible() -> None:
    pytest.importorskip("vllm")
    from vllm_ascend_native.ops.final_query import supports_rows

    for cap in (
        1,
        128,
        512,
        1024,
        2048,
        4096,
        6144,
        8192,
        10239,
        10241,
        14336,
        18432,
        79872,
        83968,
    ):
        assert not supports_rows(cap)
    for cap in (10240, 12288, 16384, 40960, 81920):
        assert supports_rows(cap)


@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.cpu_test  # type: ignore[misc]
@pytest.mark.parametrize("grouped", [False, True])  # type: ignore[misc]
def test_terminal_rewrite_requires_private_unmodified_projections(
    monkeypatch: pytest.MonkeyPatch,
    grouped: bool,
) -> None:
    pytest.importorskip("vllm")
    import vllm.model_executor.custom_op as custom_op
    from vllm.model_executor.layers.linear import (
        MergedColumnParallelLinear,
        RowParallelLinear,
        UnquantizedLinearMethod,
    )
    from vllm.model_executor.layers.utils import default_unquantized_gemm
    from vllm.model_executor.models.qwen3 import (
        Qwen3DecoderLayer,
        Qwen3ForCausalLM,
        Qwen3MLP,
    )

    from vllm_ascend_native import ops
    from vllm_ascend_native.ops.final_mlp import prepare_final_mlp
    from vllm_ascend_native.ops.layers import AscendSiluAndMul

    def grouped_linear(*args: Any) -> None:
        raise AssertionError("Admission must not execute a projection")

    impl = grouped_linear if grouped else default_unquantized_gemm
    if grouped:
        monkeypatch.setattr(
            ops, "long_gemm", SimpleNamespace(_linear=grouped_linear), raising=False
        )

    # Exercise admission on CPU without allocating Qwen3 weights.
    def module(cls: Any = torch.nn.Module) -> Any:
        obj = cls.__new__(cls)
        torch.nn.Module.__init__(obj)
        return obj

    def projection(cls: Any, shape: tuple[int, int]) -> Any:
        layer = module(cls)
        layer.quant_method = UnquantizedLinearMethod.__new__(UnquantizedLinearMethod)
        layer.quant_method._gemm_impl = impl
        layer.weight = SimpleNamespace(
            shape=shape,
            dtype=torch.bfloat16,
            device=SimpleNamespace(type="npu"),
            is_contiguous=lambda: True,
        )
        return layer

    model = module(Qwen3ForCausalLM)
    model.model = module()
    model.model.start_layer, model.model.end_layer = 0, 2
    first, last = module(Qwen3DecoderLayer), module(Qwen3DecoderLayer)
    model.model.layers = torch.nn.ModuleList([first, last])
    first.mlp, last.mlp = module(Qwen3MLP), module(Qwen3MLP)
    last.mlp.gate_up_proj = projection(MergedColumnParallelLinear, (12288, 2048))
    last.mlp.down_proj = projection(RowParallelLinear, (2048, 6144))
    first.self_attn, last.self_attn = module(), module()
    first.self_attn.o_proj = projection(RowParallelLinear, (2048, 2048))
    out = last.self_attn.o_proj = projection(RowParallelLinear, (2048, 2048))
    last.self_attn.attn = SimpleNamespace(layer_name="terminal")
    hf = SimpleNamespace(hidden_act="silu", num_hidden_layers=2)
    config = SimpleNamespace(model_config=SimpleNamespace(hf_config=hf))
    # Exercise vLLM's real native dispatch decision. A configuration with
    # both small and large buckets must not change Decode or dense Prefill.
    disabled = SimpleNamespace(custom_ops=["none"], disabled_custom_ops=set())
    with monkeypatch.context() as patch:
        patch.setattr(custom_op, "get_cached_compilation_config", lambda: disabled)
        act = last.mlp.act_fn = module(AscendSiluAndMul)
        custom_op.CustomOp.__init__(act, compile_native=False)
        assert act._forward_method is act.forward_native
        assert prepare_final_mlp(model, config) is None
        assert out.quant_method._gemm_impl is impl
        assert "forward" not in vars(last.mlp)

    act._forward_method = act.forward_oot

    # A registered subclass can override forward without an instance attribute
    # or a different quantization method. No binding may change on rejection.
    def overridden_forward(self: Any, x: torch.Tensor) -> torch.Tensor:
        return x * 2

    for parent, attr in (
        (last.mlp, "gate_up_proj"),
        (last.mlp, "down_proj"),
        (last.self_attn, "o_proj"),
    ):
        original = getattr(parent, attr)
        subclass = type("CustomLinear", (type(original),), {"forward": overridden_forward})
        custom = projection(subclass, original.weight.shape)
        assert "forward" not in vars(custom)
        with monkeypatch.context() as patch:
            patch.setitem(parent._modules, attr, custom)
            assert prepare_final_mlp(model, config) is None
            assert "forward" not in vars(last.mlp)
            assert last.self_attn.o_proj.quant_method._gemm_impl is impl
        assert getattr(parent, attr) is original

    for target, attr, replacement in (
        (act, "_forward_method", Mock()),
        (out.quant_method, "_gemm_impl", Mock()),
        (first, "mlp", last.mlp),
        (first.self_attn, "o_proj", out),
        (first.self_attn.o_proj, "quant_method", out.quant_method),
        (last.mlp, "forward", Mock()),
        (last.mlp.down_proj, "forward", Mock()),
        (out, "forward", Mock()),
    ):
        with monkeypatch.context() as patch:
            if attr in ("mlp", "o_proj"):
                patch.setitem(target._modules, attr, replacement)
            elif attr == "forward":
                patch.setitem(vars(target), attr, replacement)
            else:
                patch.setattr(target, attr, replacement)
            assert prepare_final_mlp(model, config) is None
        assert "forward" not in vars(last.mlp)
        assert out.quant_method._gemm_impl is impl
    assert prepare_final_mlp(model, config) == "terminal"
    assert "forward" in vars(last.mlp)
    assert out.quant_method._gemm_impl is not impl
    assert first.self_attn.o_proj.quant_method._gemm_impl is impl
