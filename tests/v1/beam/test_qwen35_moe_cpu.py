# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Host checks for the NPU MoE policy without a vendor runtime."""

import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest
import torch

from vllm_gr.config.execution import validate_gr_execution_runtime
from vllm_gr.platforms.ascend.beam.parallel import MoEParallelPolicy
from vllm_gr.platforms.ascend.beam.registry import resolve_beam_model
from vllm_gr.v1.beam.capabilities import BeamCapabilities
from vllm_gr.v1.worker.npu.v2.parallel import collectives
from vllm_gr.v1.worker.npu.v2.parallel.layout import ParallelLayout
from vllm_gr.v1.worker.npu.v2.parallel.partition import BeamPartition
from vllm_gr.v1.worker.npu.v2.qwen3_5.beam_state import (
    xattention_decode_metadata,
)
from vllm_gr.v1.worker.npu.v2.qwen3_5.layout import DENSE_08, MOE_35B
from vllm_gr.v1.worker.npu.v2.qwen3_5.weights import GDNWeights

pytestmark = [pytest.mark.cpu_test, pytest.mark.l1]


@pytest.fixture  # type: ignore[misc]
def config(monkeypatch: pytest.MonkeyPatch) -> NS:
    def capabilities(config: NS) -> BeamCapabilities | None:
        spec = resolve_beam_model(config)
        return spec.capabilities if spec else None

    platform = NS(get_beam_capabilities=capabilities)
    monkeypatch.setattr("vllm_gr.platforms.get_current_gr_platform", lambda **kwargs: platform)

    text = NS(
        model_type="qwen3_5_moe_text",
        hidden_size=2048,
        num_hidden_layers=40,
        num_attention_heads=16,
        num_key_value_heads=2,
        head_dim=256,
        linear_num_key_heads=16,
        linear_num_value_heads=32,
        linear_key_head_dim=128,
        linear_value_head_dim=128,
        linear_conv_kernel_dim=4,
        num_experts=256,
        num_experts_per_tok=8,
    )
    hf = NS(
        model_type="qwen3_5_moe",
        text_config=text,
        gr_qwen35_parallel="tp_sp",
        gr_replicate_experts=True,
    )
    return NS(
        model_config=NS(hf_config=hf, is_hybrid=True),
        scheduler_config=NS(async_scheduling=True),
        parallel_config=NS(tensor_parallel_size=4, prefill_context_parallel_size=1),
        device_config=NS(device_type="npu"),
        cache_config=NS(enable_prefix_caching=False),
    )


@pytest.mark.parametrize(  # type: ignore[misc]
    ("path", "value"),
    [
        ("model_config.hf_config.gr_qwen35_parallel", None),
        ("model_config.hf_config.gr_replicate_experts", "false"),
        ("model_config.hf_config.text_config.num_key_value_heads", 4),
        ("model_config.hf_config.text_config.num_experts", 128),
        ("parallel_config.tensor_parallel_size", 1),
        ("parallel_config.prefill_context_parallel_size", 2),
        ("parallel_config.enable_expert_parallel", True),
        ("cache_config.enable_prefix_caching", True),
        ("device_config.device_type", "cuda"),
    ],
)
def test_reject_incompatible_config(config: NS, path: str, value: object) -> None:
    *keys, attr = path.split(".")
    obj = config
    for key in keys:
        obj = getattr(obj, key)
    setattr(obj, attr, value)
    assert resolve_beam_model(config) is None
    with pytest.raises(ValueError):
        validate_gr_execution_runtime(config)


def test_reject_borrowed_pcp_group(config: NS) -> None:
    config.parallel_config.tensor_parallel_size = 1
    config.parallel_config.prefill_context_parallel_size = 4
    assert resolve_beam_model(config) is None
    with pytest.raises(ValueError, match="TP/PP"):
        validate_gr_execution_runtime(config)


@pytest.mark.parametrize("rank", range(4))  # type: ignore[misc]
def test_partition_and_owner(config: NS, rank: int, monkeypatch: pytest.MonkeyPatch) -> None:
    tp = NS(world_size=4, rank_in_group=rank)
    monkeypatch.setitem(sys.modules, "vllm.distributed", NS(get_tp_group=lambda: tp))
    spec = resolve_beam_model(config)
    graph = spec.create_state(config)
    graph.prefill = False
    graph.total_rows = 128
    graph._configure_rows()
    assert graph.tp.group is graph.partition.group is tp
    assert graph.rows == 32 and graph.start == rank * 32
    assert graph.rank == rank
    torch.testing.assert_close(
        graph.partition.narrow(torch.arange(128)), torch.arange(32) + rank * 32
    )


def test_candidate_gather_keeps_score_bits() -> None:
    gather = Mock(side_effect=lambda x, dim: torch.cat([x] * 4, dim=dim))
    part = BeamPartition(128, NS(world_size=4, rank_in_group=0, all_gather=gather))
    ids = torch.arange(64).reshape(32, 2)
    scores = -ids.float() / 7
    c = NS(token_ids=ids, logprobs=scores, valid_mask=ids % 3 == 0)
    result = part.gather_candidates(c)
    gather.assert_called_once()
    assert gather.call_args.kwargs == {"dim": 0}
    assert gather.call_args.args[0].dtype == torch.int32
    for k, v in vars(c).items():
        assert torch.equal(getattr(result, k), v.repeat(4, 1))


@pytest.mark.parametrize(  # type: ignore[misc]
    "world,pcp,replicated,valid",
    [(1, 1, False, True), (4, 1, False, False), (1, 4, False, False), (1, 1, True, False)],
)
def test_single_moe(config: NS, world: int, pcp: int, replicated: bool, valid: bool) -> None:
    config.model_config.hf_config.gr_qwen35_parallel = "tp"
    config.model_config.hf_config.gr_replicate_experts = replicated
    config.parallel_config.tensor_parallel_size = 1
    config.parallel_config.world_size = world
    config.parallel_config.prefill_context_parallel_size = pcp
    spec = resolve_beam_model(config)
    assert (spec is not None) == valid
    if valid:
        validate_gr_execution_runtime(config)
        graph = spec.create_state(config)
        assert graph.partition is None and graph.rank == 0
        assert graph.layout.layers == (40, 30, 10)
        assert graph.layout.gated_qkv == 9216
        assert graph.layout.conv_dim == 8192
        assert graph.layout.value_dim == 4096


@pytest.mark.parametrize("heads", [8, 16])  # type: ignore[misc]
def test_reference_attention_groups(heads: int) -> None:
    from vllm_gr.v1.worker.npu.v2.qwen3_5.beam_state import reference_decode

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
    from vllm_gr.v1.worker.npu.v2.qwen3_5.beam_state import capture_context

    ctx = NS(moe_layer_index=7)
    before = vars(ctx).copy()
    with pytest.raises(RuntimeError, match="abort"), capture_context(ctx) as rewind:
        assert vars(ctx) == before
        ctx.moe_layer_index += 40
        rewind()
        assert ctx.moe_layer_index == 7
        ctx.moe_layer_index += 12
        raise RuntimeError("abort")
    assert vars(ctx) == before


@pytest.mark.parametrize("fail", [False, True])  # type: ignore[misc]
def test_local_loader_is_scoped_to_one_config(config: NS, fail: bool) -> None:
    from contextlib import nullcontext
    from dataclasses import dataclass

    @dataclass
    class Load:
        load_format: str
        model_loader_extra_config: dict[str, object]

    from vllm_gr.v1.worker.npu.v2.qwen3_5.loader import local_load_config

    original = Load("safetensors", {"num_threads": 4})
    config.load_config = original
    spec = resolve_beam_model(config)
    assert spec is not None
    with (
        pytest.raises(RuntimeError, match="abort") if fail else nullcontext(),
        spec.model_load_context(config),
    ):
        assert config.load_config.load_format == "gr_qwen35_local"
        assert config.load_config.model_loader_extra_config["options"] == {"num_threads": 4}
        assert original.load_format == "safetensors"
        if fail:
            raise RuntimeError("abort")
    assert config.load_config is original
    with pytest.raises(ValueError, match="weight format"):
        local_load_config(Load("unknown", {}))


@pytest.mark.parametrize("invalid", [False, True])  # type: ignore[misc]
def test_local_expert_dispatch_keeps_order_and_releases_shards(
    monkeypatch: pytest.MonkeyPatch, invalid: bool
) -> None:
    from contextlib import nullcontext
    from weakref import ref

    from vllm_gr.v1.worker.npu.v2.qwen3_5 import experts

    class Runner:
        def __init__(self, name: str):
            self.layer_name = name

    names = ["layers.0.mlp.experts", "layers.1.mlp.experts"]
    initial = {name: Runner(name) for name in names}
    old = [ref(value) for value in initial.values()]
    original = NS(static_forward_context=initial, static_all_moe_layers=names.copy())
    local = NS(compilation_config=NS(static_forward_context={}))
    layers = [NS(mlp=NS(experts=value)) for value in initial.values()]
    lm = NS(model=NS(layers=layers), moe_layers=list(initial.values()), config=NS())
    model = NS(language_model=lm, moe_layers=list(initial.values()))

    def build(mlp: NS, config: NS, prefix: str) -> tuple[object, Runner]:
        name = prefix + ".experts"
        if name == names[1]:
            assert old[0]() is None
        runner = Runner(name)
        if not invalid:
            local.compilation_config.static_forward_context[name] = runner
        return object(), runner

    monkeypatch.setattr("vllm.config.set_current_vllm_config", lambda _: nullcontext())
    monkeypatch.setattr(experts, "local_experts", build)
    if invalid:
        with pytest.raises(RuntimeError, match="Missing replicated"):
            experts.install_local_experts(model, original, local)
        assert original.static_forward_context[names[0]] is old[0]()
        return
    experts.install_local_experts(model, original, local)
    assert all(previous() is None for previous in old)
    assert original.static_all_moe_layers == names
    for i, name in enumerate(names):
        assert layers[i].mlp.experts is lm.moe_layers[i] is model.moe_layers[i]
        assert original.static_forward_context[name] is lm.moe_layers[i]


def test_replicated_moe_preserves_rank_local_rows(monkeypatch: pytest.MonkeyPatch) -> None:
    from vllm_gr.v1.worker.npu.v2.qwen3_5 import experts

    class Runner:
        def _maybe_reduce_final_output(self, *args: object) -> torch.Tensor:
            raise AssertionError("Local SP rows must not enter the global TP reduction")

    monkeypatch.setitem(
        sys.modules,
        "vllm_ascend.ops.fused_moe.fused_moe",
        NS(AscendMoERunner=Runner),
    )
    monkeypatch.setitem(
        sys.modules,
        "vllm_ascend.ops.fused_moe.router.router_factory",
        NS(create_ascend_fused_moe_router=Mock()),
    )
    config = NS(tp_size=1, ep_size=1, skip_final_all_reduce=True)

    def factory(**kwargs: object) -> object:
        assert kwargs["tp_size"] == 1 and kwargs["reduce_results"] is False
        cls = kwargs["runner_cls"]
        assert isinstance(cls, type)
        runner = cls()
        runner.moe_config = config
        return runner

    shared = NS(gate_up_proj=NS(tp_size=1), down_proj=NS(tp_size=1))
    create_mlp = Mock(return_value=shared)
    module = NS(FusedMoEFactory=factory, Qwen3NextMLP=create_mlp)
    monkeypatch.setitem(sys.modules, "vllm.model_executor.models.qwen3_next", module)
    mlp = NS(
        gate=object(),
        shared_expert_gate=object(),
        is_sequence_parallel=False,
        is_fused_shared_expert_enabled=False,
        enable_eplb=False,
    )
    text = NS(
        hidden_size=2048,
        num_experts=256,
        num_experts_per_tok=8,
        shared_expert_intermediate_size=512,
        moe_intermediate_size=512,
        hidden_act="silu",
    )
    experts._local_runner_cls.cache_clear()
    try:
        proj, runner = experts.local_experts(mlp, text, "layers.2.mlp")
        assert proj is shared
        assert create_mlp.call_args.kwargs["disable_tp"] is True
        assert create_mlp.call_args.kwargs["prefix"] == "layers.2.mlp.local_mlp"
        states = torch.arange(12).reshape(3, 4)
        assert runner._maybe_reduce_final_output(states, None) is states
        assert torch.equal(runner._maybe_reduce_final_output(states, 3, False), states[:, :3])
        shared.down_proj.tp_size = 4
        with pytest.raises(ValueError, match="shared expert projections"):
            experts.local_experts(mlp, text, "layers.2.mlp")
        shared.down_proj.tp_size = 1
        config.ep_size = 2
        with pytest.raises(ValueError, match="replicated experts"):
            experts.local_experts(mlp, text, "layers.2.mlp")
    finally:
        experts._local_runner_cls.cache_clear()
    assert module.FusedMoEFactory is factory and module.Qwen3NextMLP is create_mlp


@pytest.mark.parametrize("rank", [-1, 4])  # type: ignore[misc]
def test_invalid_partition_rank(rank: int) -> None:
    with pytest.raises(ValueError, match="rank"):
        BeamPartition(128, NS(world_size=4, rank_in_group=rank))


@pytest.mark.parametrize("size", [1, 2, 4, 8])  # type: ignore[misc]
@pytest.mark.parametrize("mode", ["tp", "tp_sp"])  # type: ignore[misc]
def test_parallel_modes(config: NS, size: int, mode: str) -> None:
    hf = config.model_config.hf_config
    hf.gr_qwen35_parallel = mode
    hf.gr_replicate_experts = size > 1
    config.parallel_config.tensor_parallel_size = size
    config.parallel_config.world_size = size
    if size == 1 and mode == "tp_sp":
        assert resolve_beam_model(config) is None
        return
    validate_gr_execution_runtime(config)
    spec = resolve_beam_model(config)
    assert dict(spec.capabilities.parallel_sizes) == {"tensor_parallel_size": size}
    assert spec.parallel.tp_size == size
    assert spec.parallel.sequence_parallel == (mode == "tp_sp")
    for rank in range(size):
        layout = ParallelLayout(size, rank, mode == "tp_sp")
        for n in (10240, 128):
            assert layout.rows(n) == (n // size if mode == "tp_sp" else n)
        assert layout.head_slice(16) == (rank * (16 // size), 16 // size)
        assert layout.head_slice(32) == (rank * (32 // size), 32 // size)
        assert layout.head_slice(2) == (rank * 2 // size, max(1, 2 // size))


@pytest.mark.parametrize("size,mode", [(3, "tp"), (16, "tp_sp"), (2, "sp"), (4, True)])  # type: ignore[misc]
def test_invalid_parallel_mode(config: NS, size: int, mode: str | bool) -> None:
    hf = config.model_config.hf_config
    hf.gr_qwen35_parallel = mode
    config.parallel_config.tensor_parallel_size = size
    assert resolve_beam_model(config) is None
    with pytest.raises(ValueError):
        validate_gr_execution_runtime(config)


@pytest.mark.parametrize("size", [2, 4, 8])  # type: ignore[misc]
@pytest.mark.parametrize("sp", [False, True])  # type: ignore[misc]
def test_decoder_parallel_contract(
    config: NS, size: int, sp: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    hf = config.model_config.hf_config
    hf.gr_qwen35_parallel = "tp_sp" if sp else "tp"
    del hf.gr_replicate_experts
    pc = config.parallel_config
    pc.world_size = pc.tensor_parallel_size = size
    pc.enable_expert_parallel = sp
    validate_gr_execution_runtime(config)
    spec = resolve_beam_model(config)
    group = NS(world_size=size, rank_in_group=size - 1)
    monkeypatch.setitem(sys.modules, "vllm.distributed", NS(get_tp_group=lambda: group))
    with spec.model_load_context(config):
        graph = spec.create_state(config)
    assert not graph.tp.policy.replicated_experts
    assert graph.tp.policy.flashcomm is sp
    assert graph.rank != 0
    for prompt, count in [(True, 10240), (False, 128)]:
        graph.prefill = prompt
        graph.total_rows = count
        graph._configure_rows()
        assert graph.rows == count and graph.start == 0
        assert graph.partition is None
    moe = NS(is_sequence_parallel=sp, ep_size=size if sp else 1)
    layer = NS(use_attn_reduce_scatter_for_moe=sp, mlp=NS(experts=NS(moe_config=moe)))
    graph._validate_layers([layer] * 40)
    layer.use_attn_reduce_scatter_for_moe = not sp
    with pytest.raises(RuntimeError, match="SP/EP"):
        graph._validate_layers([layer] * 40)
    pc.enable_expert_parallel = not sp
    assert resolve_beam_model(config) is None


def test_projections_use_parallel_linears(monkeypatch: pytest.MonkeyPatch) -> None:
    from vllm_gr.v1.worker.npu.v2.qwen3_5 import projections

    x = torch.arange(8).reshape(2, 4)
    layer = NS(
        prefix="linear.0",
        qkv_proj=Mock(return_value=(x, None)),
        in_proj_qkvz=Mock(return_value=(x, None)),
        in_proj_ba=Mock(return_value=(x, None)),
        out_proj=Mock(return_value=(x, None)),
    )
    group = NS(world_size=4, rank_in_group=0)
    monkeypatch.setitem(sys.modules, "vllm.distributed", NS(get_tp_group=lambda: group))
    state = NS(
        tp=collectives.TensorParallelContext(MoEParallelPolicy(4, False)),
        prefill=False,
        gdn_weights={"linear.0": GDNWeights(x, x, x)},
    )
    assert projections.gqa(layer, state, x) is x
    qkvz, ba, conv = projections.gdn(layer, state, x)
    assert qkvz is x and ba is conv is x
    target = torch.empty_like(x)
    assert projections.output(layer.out_proj, state, x, target) is target
    torch.testing.assert_close(target, x)
    for proj in (layer.qkv_proj, layer.in_proj_qkvz, layer.in_proj_ba, layer.out_proj):
        proj.assert_called_once_with(x)


def test_gqa_prefill_tracks_layer_and_prefix(monkeypatch: pytest.MonkeyPatch) -> None:
    from importlib.util import module_from_spec, spec_from_file_location

    from vllm_gr.v1.worker.npu.v2.qwen3_5 import projections

    # Load the NPU-only kernel with CPU stand-ins without caching a fake
    # torch_npu in the real GQA module for subsequent tests.
    tokens = 2
    q = torch.zeros(tokens, 4, 256)
    k = torch.zeros(tokens, 1, 256)
    split = Mock(return_value=(q, k, k, q))
    monkeypatch.setattr(torch.ops.vllm, "triton_split_qkv_rmsnorm_mrope", split, raising=False)
    fia = Mock(return_value=(q, None))
    monkeypatch.setitem(sys.modules, "torch_npu", NS(npu_fused_infer_attention_score_v2=fia))
    spec = spec_from_file_location(
        f"{projections.__package__}._test_gqa", Path(projections.__file__).with_name("gqa.py")
    )
    assert spec is not None and spec.loader is not None
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    group = NS(world_size=4, rank_in_group=0)
    monkeypatch.setitem(sys.modules, "vllm.distributed", NS(get_tp_group=lambda: group))
    tp = collectives.TensorParallelContext(MoEParallelPolicy(4, True))
    state = NS(
        layout=MOE_35B.for_rank(tp.layout),
        tp=tp,
        total_rows=tokens,
        prefill=True,
        full_pos=torch.arange(tokens),
        seen=set(),
        prefix_kv={},
        mask=None,
    )
    x = torch.zeros(tokens, 2048)
    layer = NS(
        config=NS(rms_norm_eps=1e-6),
        attn=NS(layer_name="gqa.3", impl=NS(scale=1.0)),
        qkv_proj=Mock(return_value=(x, None)),
        o_proj=Mock(return_value=(x, None)),
        q_norm=NS(weight=torch.zeros(256)),
        k_norm=NS(weight=torch.zeros(256)),
        rotary_emb=NS(
            cos_sin_cache=x,
            mrope_section=[1, 1, 1],
            mrope_interleaved=False,
            rotary_dim=64,
        ),
    )
    assert module.forward(layer, state, state.full_pos, x) is x
    assert state.seen == {"gqa.3"}
    assert state.prefix_kv["gqa.3"][0].shape == (tokens, 1, 256)
    fia.assert_called_once()


def test_moe_requires_explicit_opt_in(config: NS) -> None:
    del config.model_config.hf_config.gr_qwen35_parallel
    assert resolve_beam_model(config) is None


@pytest.mark.parametrize("size", [2, 4, 8])  # type: ignore[misc]
def test_replica_mapping_matches_unsharded_gqa(size: int) -> None:
    from vllm_gr.v1.worker.npu.v2.qwen3_5.beam_state import reference_decode

    q = torch.randn(3, 16, 16)
    pk, pv = torch.randn(2, 7, 2, 16)
    k, v = torch.randn(2, 3, 2, 2, 16)
    actual = []
    for rank in range(size):
        layout = ParallelLayout(size, rank, True)
        actual.append(
            reference_decode(
                layout.shard(q, 16, 1),
                layout.shard(pk, 2, 1),
                layout.shard(pv, 2, 1),
                layout.shard(k, 2, 2),
                layout.shard(v, 2, 2),
                0.25,
            )
        )
    torch.testing.assert_close(torch.cat(actual, 1), reference_decode(q, pk, pv, k, v, 0.25))


def test_bad_shards() -> None:
    layout = ParallelLayout(8, 1, True)
    with pytest.raises(ValueError, match="row"):
        layout.rows(127)
    with pytest.raises(ValueError, match="Head"):
        layout.head_slice(6)
    with pytest.raises(ValueError, match="Projection"):
        layout.shard(torch.ones(3), 16)


@pytest.mark.parametrize("size", [2, 4, 8])  # type: ignore[misc]
def test_tp_weights_are_not_sharded_twice(size: int) -> None:
    from vllm_gr.v1.worker.npu.v2.qwen3_5.weights import gdn_weights, gqa_weight

    def rows(n: int) -> torch.Tensor:
        return torch.arange(n, dtype=torch.int16)[:, None].expand(n, 2048)

    layer = NS(
        gqa_interleaved_layout=False,
        in_proj_qkvz=NS(weight=rows(12288 // size)),
        in_proj_ba=NS(weight=rows(64 // size)),
        conv1d=NS(weight=torch.arange(8192 // size)[:, None].expand(-1, 4), bias=None),
        A_log=torch.arange(32 // size),
        dt_bias=torch.arange(32 // size),
        out_proj=NS(weight=rows(4096 // size).T),
        qkv_proj=NS(weight=rows(8192 // size + 512)),
        o_proj=NS(weight=rows(4096 // size).T),
    )
    layout = ParallelLayout(size, size - 1, True)
    local = MOE_35B.for_rank(layout)
    weights = gdn_weights(layer, local, layout)
    assert weights.qkvz is layer.in_proj_qkvz.weight and weights.ba is layer.in_proj_ba.weight
    assert weights.conv.shape == (4, 8192 // size) and weights.conv.is_contiguous()
    assert gqa_weight(layer, local) is layer.qkv_proj.weight
    layer.in_proj_ba.weight = rows(64)
    with pytest.raises(ValueError, match="BA projection"):
        gdn_weights(layer, local, layout)
    layer.disable_tp_for_ba_proj = True
    for rank in range(size):
        gates = gdn_weights(layer, local, ParallelLayout(size, rank, True)).ba
        expected = torch.arange(32).chunk(size)[rank]
        assert torch.equal(gates[:, 0], torch.cat([expected, expected + 32]))
    layer.in_proj_qkvz.weight = rows(12288)
    layer.qkv_proj.weight = rows(9216)
    with pytest.raises(ValueError, match="GDN TP"):
        gdn_weights(layer, local, layout)
    with pytest.raises(ValueError, match="GQA TP"):
        gqa_weight(layer, local)


def test_shared_xattention_pages() -> None:
    device = torch.device("cpu")
    pages, lengths, steps = xattention_decode_metadata(10240, 128, 2, device)
    assert pages.tolist() == [list(range(80))]
    assert lengths.tolist() == [10240]
    assert steps.tolist() == [2]
    with pytest.raises(ValueError, match="page-aligned"):
        xattention_decode_metadata(10239, 128, 1, device)


def _launch_plan(
    *args: str, dense: bool = False, eager: str | None = None
) -> subprocess.CompletedProcess[str]:
    root = Path(__file__).resolve().parents[3]
    launcher = "run_qwen3_5_a5.sh" if dense else "run_qwen3_5_moe_a5.sh"
    script = root / "benchmarks/qwen" / launcher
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


@pytest.mark.parametrize("dense", [True, False])  # type: ignore[misc]
@pytest.mark.parametrize(  # type: ignore[misc]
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
    dense: bool, args: tuple[str, ...], eager: str | None, expected: str | None
) -> None:
    result = _launch_plan(*args, dense=dense, eager=eager)
    if expected is None:
        assert result.returncode == 2 and result.stderr
    else:
        assert result.returncode == 0, result.stderr
        assert f"execution={expected}" in result.stdout.split()


@pytest.mark.parametrize("size", [1, 2, 4, 8])  # type: ignore[misc]
def test_launcher_operator_policy(size: int) -> None:
    devices = ",".join(map(str, range(size)))
    result = _launch_plan("--devices", devices)
    assert result.returncode == 0, result.stderr
    assert (
        result.stdout.strip()
        == f"devices={devices} TP={size} SP={size} EP={size} replicate_experts=0 execution=graph"
    )
    pure_tp = _launch_plan("--devices", devices, "--disable-sp")
    assert pure_tp.returncode == 0, pure_tp.stderr
    assert f"TP={size} SP=1 EP=1 replicate_experts=0" in pure_tp.stdout
    if size > 1:
        replica = _launch_plan("--devices", devices, "--replicate-experts")
        assert replica.returncode == 0, replica.stderr
        assert f"TP={size} SP={size} EP=1 replicate_experts=1" in replica.stdout
        local_tp = _launch_plan("--devices", devices, "--replicate-experts", "--disable-sp")
        assert local_tp.returncode == 0, local_tp.stderr
        assert f"TP={size} SP=1 EP=1 replicate_experts=1" in local_tp.stdout


@pytest.mark.parametrize(  # type: ignore[misc]
    "args",
    [
        ("--devices", "0,0"),
        ("--devices", "0", "--replicate-experts"),
        ("--devices", "0,1,2"),
        ("--devices", "0", "--enable-sp"),
        ("--devices", "0,1", "--tp", "4"),
    ],
)
def test_launcher_rejects_invalid_layout(args: tuple[str, ...]) -> None:
    assert _launch_plan(*args).returncode == 2


@pytest.mark.parametrize("size", [2, 4, 8])  # type: ignore[misc]
def test_fuse_only_sp_prefill(size: int, monkeypatch: pytest.MonkeyPatch) -> None:
    hidden = torch.ones(2, 3)
    weight = torch.ones(4, 3)
    gathered = hidden.repeat(size, 1)
    expected = gathered @ weight.t()
    fused = Mock(return_value=(expected, gathered))
    monkeypatch.setitem(sys.modules, "torch_npu", NS(npu_all_gather_base_mm=fused))
    from vllm_gr.v1.worker.npu.v2.qwen3_5 import projections

    group = NS(world_size=size, rank_in_group=0)
    monkeypatch.setitem(sys.modules, "vllm.distributed", NS(get_tp_group=lambda: group))
    gather = Mock(return_value=gathered)
    scatter = Mock(return_value=expected[:2])
    monkeypatch.setitem(
        sys.modules,
        "vllm_ascend.models.common.ops.sequence_parallel",
        NS(sp_all_gather=gather, sp_reduce_scatter=scatter),
    )
    tp = collectives.TensorParallelContext(MoEParallelPolicy(size, True, replicated_experts=True))
    monkeypatch.setitem(vars(tp), "comm_name", "group")
    layer = NS(attn=NS(layer_name="test"), qkv_proj=Mock(return_value=(expected, None)))
    state = NS(tp=tp, prefill=True, layout=MOE_35B.for_rank(tp.layout))
    monkeypatch.setattr(projections, "gqa_weight", lambda *args: weight)
    assert projections.gqa(layer, state, hidden) is expected
    assert fused.call_args.args[2:] == ("group", size)
    gather.assert_not_called()
    layer.qkv_proj.assert_not_called()

    state.prefill = False
    assert projections.gqa(layer, state, hidden) is expected
    layer.qkv_proj.assert_called_once_with(gathered)
    gather.assert_called_once_with(hidden)
    fused.assert_called_once()
    projection = Mock(weight=weight)
    result = tp.project_output(projection, gathered)
    projection.assert_not_called()
    scatter.assert_called_once()
    torch.testing.assert_close(scatter.call_args.args[0], expected)
    torch.testing.assert_close(result, expected[:2])


@pytest.mark.parametrize("replicated,sp", [(False, True), (False, False), (True, False)])  # type: ignore[misc]
def test_full_input_has_one_reduction(
    replicated: bool, sp: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    group = NS(world_size=4, rank_in_group=3)
    monkeypatch.setitem(sys.modules, "vllm.distributed", NS(get_tp_group=lambda: group))
    policy = MoEParallelPolicy(4, sp, replicated_experts=replicated)
    tp = collectives.TensorParallelContext(policy)
    assert not tp.policy.local_input_rows
    assert tp.input_rows(128, prefill=False) == (0, 128, None)
    hidden = torch.ones(128, 3)
    assert tp.gather_input(hidden) is hidden
    projection = Mock(return_value=(hidden, None))
    assert tp.project_output(projection, hidden) is hidden
    projection.assert_called_once_with(hidden)
    group.world_size = 2
    with pytest.raises(ValueError, match="communicator size"):
        collectives.TensorParallelContext(policy)


@pytest.mark.parametrize("dense", [True, False])  # type: ignore[misc]
def test_single_device_attention_projections(dense: bool) -> None:
    """Single-card inference requires neither HCCL nor a replicated expert backend."""
    from vllm_gr.v1.worker.npu.v2.qwen3_5 import projections
    from vllm_gr.v1.worker.npu.v2.qwen3_5.state import HybridState

    layout = DENSE_08 if dense else MOE_35B
    state = HybridState(None, layout)
    state.prefill = True
    assert state.tp is None
    assert layout.for_rank(ParallelLayout(1, 0, False)) == layout

    # Real projection dimensions, without allocating the full weights on host.
    def tensor(*shape: int) -> torch.Tensor:
        return torch.empty(*shape, device="meta")

    n = 3
    x = tensor(n, layout.hidden)
    layer = NS(
        prefix="linear.0",
        qkv_proj=NS(weight=tensor(layout.gated_qkv, layout.hidden)),
        o_proj=NS(weight=tensor(layout.hidden, layout.q_heads * 256)),
        in_proj_qkvz=NS(weight=tensor(layout.conv_dim + layout.value_dim, layout.hidden)),
        in_proj_ba=NS(weight=tensor(2 * layout.v_heads, layout.hidden)),
        conv1d=NS(weight=tensor(layout.conv_dim, 1, 4), bias=None),
        A_log=tensor(layout.v_heads),
        dt_bias=tensor(layout.v_heads),
        out_proj=NS(weight=tensor(layout.hidden, layout.value_dim)),
        gqa_interleaved_layout=False,
    )
    assert projections.gqa(layer, state, x).shape == (n, 5120 if dense else 9216)
    qkvz, ba, conv = projections.gdn(layer, state, x)
    assert qkvz.shape == (n, 8192 if dense else 12288)
    assert ba.shape == (n, 32 if dense else 64)
    assert conv.shape == (4, 6144 if dense else 8192)
    assert (
        projections.output(layer.out_proj, state, tensor(n, layout.value_dim), None).shape
        == x.shape
    )
    state.prefill = False
    assert projections.gdn(layer, state, x)[2] is conv


def test_replicated_gdn_fused_prefill_and_packed_decode() -> None:
    from vllm_gr.v1.worker.npu.v2.qwen3_5 import projections

    hidden = torch.arange(6, dtype=torch.float32).view(2, 3)
    full = hidden.repeat(4, 1)
    weights = GDNWeights(torch.randn(8, 3), torch.randn(2, 3), torch.randn(4, 6))
    qkvz = full @ weights.qkvz.t()
    ba = full @ weights.ba.t()
    tp = NS(
        policy=MoEParallelPolicy(4, True, replicated_experts=True),
        gather_matmul=Mock(return_value=(qkvz, full)),
        gather_input=Mock(return_value=full),
    )
    state = NS(tp=tp, prefill=True, gdn_weights={"gdn": weights})
    layer = NS(prefix="gdn")
    a, b, c = projections.gdn(layer, state, hidden)
    assert a is qkvz and c is weights.conv
    torch.testing.assert_close(b, ba)
    tp.gather_matmul.assert_called_once_with(hidden, weights.qkvz, keep_input=True)
    tp.gather_input.assert_not_called()
    assert "packed" not in vars(weights)
    state.prefill = False
    a, b, c = projections.gdn(layer, state, hidden)
    tp.gather_input.assert_called_once_with(hidden)
    torch.testing.assert_close(a, qkvz)
    torch.testing.assert_close(b, ba)
    assert "packed" in vars(weights)
    packed = weights.packed
    projections.gdn(layer, state, hidden)
    assert weights.packed is packed
    tp.gather_matmul.assert_called_once()
