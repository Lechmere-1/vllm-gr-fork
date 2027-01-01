# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Exercise loaded-model and priority guards without running device operators."""

from __future__ import annotations

import os
import subprocess
import sys
from types import SimpleNamespace as NS
from typing import Any
from unittest.mock import patch

import pytest


@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.cpu_test  # type: ignore[misc]
def test_paired_capture_guards() -> None:
    # Both the vLLM IR registry and the native OOT registrations are global.
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import runpy, sys; runpy.run_path(sys.argv[1])['_check_with_oot']()",
            __file__,
        ],
        env={**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)},
        check=True,
        timeout=120,
    )


def _check_with_oot() -> None:
    _check()
    from vllm import ir

    from vllm_ascend_native.ops.layers import AscendRotaryEmbedding
    from vllm_ascend_native.platform import AscendPlatform

    priority = AscendPlatform.get_default_ir_op_priority(None)
    config = NS(
        kernel_config=NS(ir_op_priority=priority),
        model_config=NS(hf_text_config=NS(rms_norm_eps=1e-6)),
    )
    with (
        ir.ops.rms_norm.set_priority(priority.rms_norm),
        ir.ops.fused_add_rms_norm.set_priority(priority.fused_add_rms_norm),
    ):
        mgr = _manager(config)
        rope = mgr.runner.get_model().model.layers[-1].self_attn.rotary_emb
        with patch.object(rope, "_forward_method", rope.forward_native):
            _captures(mgr, False)
        assert rope._forward_method.__func__ is AscendRotaryEmbedding.forward_oot
        _captures(mgr, True)


def _manager(config: Any) -> Any:
    import torch
    from torch import nn
    from vllm.model_executor.layers.layernorm import RMSNorm
    from vllm.model_executor.models.qwen3 import (
        Qwen3Attention,
        Qwen3DecoderLayer,
        Qwen3ForCausalLM,
        Qwen3Model,
    )

    from vllm_ascend_native.attention.backend import AscendAttentionImpl
    from vllm_ascend_native.ops.layers import AscendRotaryEmbedding
    from vllm_gr.platforms.npu.gr.graph import _PairedGraphManager

    # Real classes and module traversal, no weight loading or distributed state.
    def bare(cls: Any) -> Any:
        module = object.__new__(cls)
        nn.Module.__init__(module)
        return module

    model = bare(Qwen3ForCausalLM)
    model.model = bare(Qwen3Model)
    model.model.do_not_compile = False
    model.model.layers = nn.ModuleList()
    device = torch.device("meta")
    for index in range(2):
        layer = bare(Qwen3DecoderLayer)
        model.model.layers.append(layer)
        layer.mlp = nn.Identity()
        src = layer.self_attn = bare(Qwen3Attention)
        src.q_size, src.kv_size, src.qk_norm = 2048, 1024, True
        src.q_norm, src.k_norm = bare(RMSNorm), bare(RMSNorm)
        for norm in (src.q_norm, src.k_norm):
            norm._forward_method = norm.forward_native
            norm.variance_epsilon = 1e-6
            norm.variance_size_override = None
            norm.pass_weight = True
            norm.weight = nn.Parameter(torch.empty(128, device=device, dtype=torch.bfloat16))
        rope = src.rotary_emb = bare(AscendRotaryEmbedding)
        rope._forward_method = rope.forward_oot
        rope.head_size, rope.rotary_dim, rope.is_neox_style = 128, 128, True
        rope.cos_sin_cache = torch.empty((1024, 128), device=device, dtype=torch.bfloat16)
        impl: Any = object.__new__(AscendAttentionImpl)
        impl.num_heads, impl.num_kv_heads, impl.head_size = 16, 8, 128
        src.attn = NS(impl=impl, layer_name=str(index))

    mgr: Any = object.__new__(_PairedGraphManager)
    mgr.runner = NS(get_model=lambda: model, vllm_config=config, kv_cache=None)
    mgr.device = device
    mgr.use_zero_page, mgr.extra_blocks, mgr.steps = True, 1, 2
    mgr.max_batch, mgr.max_kvlen, mgr.cols = 1, 1024, 8
    mgr.decode_shapes, mgr.buckets = ((1, 128),), (128,)
    mgr.piecewise_shape = None
    mgr.bsnd_specs, mgr.cached_specs, mgr.repeat_shapes, mgr.options = (), (), (), {}
    return mgr


def _captures(mgr: Any, expected: bool) -> None:
    import torch

    from vllm_ascend_native.attention.metadata import (
        AscendAttentionMetadata,
        BeamDecodeMetadata,
    )
    from vllm_gr.platforms.npu.gr.capture_view import capture_view

    assert mgr.runner.kv_cache is None
    assert ("paired_kv_policy" in mgr.startup_plan_factors()) == expected
    device = mgr.device
    table = torch.empty((1, 8), dtype=torch.int32, device=device)
    ids = torch.empty(128, dtype=torch.long, device=device)
    slots = torch.empty(128, dtype=torch.int32, device=device)

    def bf16(*shape: int) -> Any:
        return torch.empty(shape, dtype=torch.bfloat16, device=device)

    cache = NS(
        num_blocks=8,
        block_size=128,
        caches={str(i): bf16(2, 9, 128, 8, 128) for i in range(2)},
    )
    prefill = NS(
        slots=slots,
        positions=ids,
        ids=ids,
        layout="TND",
        capacity=128,
        zero_cache=cache,
    )
    pmeta = AscendAttentionMetadata((0, 128), (128,), table, slots, graph_prefill=prefill)
    suffix = {key: (bf16(1, 128, 8, 2, 128), bf16(1, 128, 8, 2, 128)) for key in cache.caches}
    int32 = torch.ones(1, dtype=torch.int32, device=device)
    dmeta = BeamDecodeMetadata(table, int32, suffix, 0, step_tensor=int32, beam_slots=int32)
    bank = NS(caches=suffix, steps=2, batch_size=1, beam_width=128)
    decode = NS(ids=ids, positions=ids, metadata=dmeta, suffix_bank=bank)
    with patch.object(mgr.runner, "kv_cache", cache):
        for entry, meta in ((prefill, pmeta), (decode, dmeta)):
            assert (capture_view(mgr, entry, meta) is not None) == expected
            from vllm_ascend_native.graph.manager import AscendGraphManager

            with (
                patch.object(AscendGraphManager, "_capture", autospec=True) as capture,
                patch("vllm.logger.init_logger") as logger,
            ):
                capture.side_effect = RuntimeError("test capture failure")
                with pytest.raises(RuntimeError, match="test capture failure"):
                    mgr._capture(entry, meta)
                assert not hasattr(entry, "paired_kv")
                assert not logger.return_value.info.called
                capture.side_effect = None
                mgr._capture(entry, meta)
                assert getattr(entry, "paired_kv", None) is expected
                assert logger.return_value.info.called is expected
                if expected:
                    assert logger.call_args.args[0].startswith("vllm.")


def _check() -> None:
    import torch
    from vllm import ir

    from vllm_ascend_native.ops import register_model_ops
    from vllm_ascend_native.platform import AscendPlatform

    register_model_ops(unquantized_moe=False)
    AscendPlatform.import_ir_kernels()
    from vllm_ascend_native.ops import layers
    from vllm_gr.platforms.npu.gr.capture_view import uses_ascend_norms

    priority = AscendPlatform.get_default_ir_op_priority(None)
    config = NS(
        kernel_config=NS(ir_op_priority=priority),
        model_config=NS(hf_text_config=NS(rms_norm_eps=1e-6)),
    )
    expected = [layers.IR_PROVIDER, "native"]
    assert priority.rms_norm == priority.fused_add_rms_norm == expected
    assert not uses_ascend_norms(NS())
    ops = ir.ops
    with (
        ops.rms_norm.set_priority(priority.rms_norm),
        ops.fused_add_rms_norm.set_priority(priority.fused_add_rms_norm),
    ):
        x = NS(device=NS(type="npu"), dtype=torch.bfloat16)
        weight = NS(dtype=torch.bfloat16)
        assert ops.rms_norm.dispatch(x, weight, 1e-6) is layers.ascend_rms_norm
        assert (
            ops.fused_add_rms_norm.dispatch(x, x, weight, 1e-6) is layers.ascend_fused_add_rms_norm
        )
        mgr = _manager(config)
        model = mgr.runner.get_model()
        _captures(mgr, True)
        for name in ("rms_norm", "fused_add_rms_norm"):
            op = getattr(ops, name)
            for providers in ([], ["native"], ["native", layers.IR_PROVIDER]):
                with patch.object(priority, name, providers):
                    _captures(mgr, False)
                if providers:
                    with op.set_priority(providers):
                        assert op.get_priority()[0] == "native"
                        _captures(mgr, False)
                assert op.get_priority() == expected
                _captures(mgr, True)
        last = model.model.layers[-1]
        src = last.self_attn
        first = model.model.layers[0].self_attn
        for norm in (src.q_norm, src.k_norm):
            with patch.object(norm, "_forward_method", norm.forward_oot):
                _captures(mgr, True)
                with patch.object(norm, "forward_native", lambda x: x + 3):
                    _captures(mgr, False)
            for method in (lambda x: x + 3, first.q_norm.forward_native, None):
                with patch.object(norm, "_forward_method", method):
                    _captures(mgr, False)
            _captures(mgr, True)
        with patch.object(src.rotary_emb, "_forward_method", first.rotary_emb.forward_oot):
            _captures(mgr, False)
        for child in (src.q_norm, src.k_norm, src.rotary_emb, src.attn):
            with patch.object(child, "_compiled_call_impl", lambda x: x + 3, create=True):
                _captures(mgr, False)
            _captures(mgr, True)
        for owner in (model, model.model, last, last.self_attn):
            for attr in ("forward", "_compiled_call_impl"):
                with patch.object(owner, attr, owner.forward):
                    _captures(mgr, False)
                _captures(mgr, True)
            for register in (owner.register_forward_hook, owner.register_forward_pre_hook):
                with register(lambda *args: None):
                    _captures(mgr, False)
                _captures(mgr, True)
        hooks = torch.nn.modules.module
        for register in (
            hooks.register_module_forward_hook,
            hooks.register_module_forward_pre_hook,
        ):
            with register(lambda *args: None):
                _captures(mgr, False)
            _captures(mgr, True)
        with patch.object(last.self_attn.attn.impl, "forward", lambda *args: None):
            _captures(mgr, False)
        for owner, attr, value in (
            (mgr, "use_zero_page", False),
            (last.self_attn, "qk_norm", False),
            (last.self_attn, "kv_size", 512),
            (last.self_attn.q_norm, "variance_epsilon", 1e-5),
            (last.self_attn.rotary_emb, "is_neox_style", False),
        ):
            with patch.object(owner, attr, value):
                _captures(mgr, False)
            _captures(mgr, True)
