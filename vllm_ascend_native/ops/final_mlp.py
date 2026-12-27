# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Restrict Qwen3's terminal projections to sampled rows in private TND graphs."""

from contextlib import contextmanager
from contextvars import ContextVar
from types import MethodType

import torch
import torch.nn.functional as F
from vllm.utils.torch_utils import direct_register_custom_op

# Ascend 910B4 uses a different BF16 summation order for an M=128 down projection.
# A 16-row tile matches the tested large TND buckets.
TILE = 16


class FinalRows:
    """Bind 16 lanes per graph. Each unused lane gets a distinct scratch row."""

    def __init__(self, capacity, device):
        self.capacity = capacity
        self.indices = torch.arange(TILE, device=device, dtype=torch.long)
        self.padding = self.indices + capacity
        self.captured = False

    def stage(self, indices):
        if indices is None or not 1 <= indices.numel() <= TILE:
            return False
        n = indices.numel()
        self.indices[:n].copy_(indices)
        if n < TILE:
            self.indices[n:].copy_(self.padding[n:])
        return True

    @contextmanager
    def capture(self):
        self.captured = False
        token = _active.set(self)
        try:
            yield
        finally:
            _active.reset(token)

    def gather(self, x):
        return x.index_select(0, self.indices.clamp_max(self.capacity - 1))

    def restore(self, selected):
        # Both residual additions and RMSNorm reductions retain their original
        # sizes. No other token is consumed by Beam logits or subsequent layers.
        out = selected.new_zeros((self.capacity + TILE, selected.shape[1]))
        out.index_copy_(0, self.indices, selected)
        self.captured = True
        return out[: self.capacity]


_active: ContextVar[FinalRows | None] = ContextVar("gr_ascend_final_rows", default=None)


def _dense(x, gate_up, down):
    import torch_npu

    return F.linear(torch_npu.npu_swiglu(F.linear(x, gate_up), dim=-1), down)


def _final_mlp(x: torch.Tensor, gate_up: torch.Tensor, down: torch.Tensor) -> torch.Tensor:
    rows = _active.get()
    if rows is None or x.ndim != 2 or x.shape[0] != rows.capacity:
        return _dense(x, gate_up, down)
    return rows.restore(_dense(rows.gather(x), gate_up, down))


def _fake(x: torch.Tensor, gate_up: torch.Tensor, down: torch.Tensor) -> torch.Tensor:
    return torch.empty_like(x)


direct_register_custom_op(
    op_name="gr_ascend_final_mlp",
    op_func=_final_mlp,
    fake_impl=_fake,
    mutates_args=[],
    dispatch_key="PrivateUse1",
)


def _forward(self, x):
    if not torch.compiler.is_compiling() and _active.get() is None:
        return type(self).forward(self, x)
    return torch.ops.vllm.gr_ascend_final_mlp(x, self.gate_up_proj.weight, self.down_proj.weight)


def _final_projection(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    rows = _active.get()
    if rows is None or x.ndim != 2 or x.shape[0] != rows.capacity:
        return F.linear(x, weight)
    return rows.restore(F.linear(rows.gather(x), weight))


def _fake_projection(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    return x.new_empty((x.shape[0], weight.shape[0]))


direct_register_custom_op(
    op_name="gr_ascend_final_projection",
    op_func=_final_projection,
    fake_impl=_fake_projection,
    mutates_args=[],
    dispatch_key="PrivateUse1",
)


def _sampled_linear(layer, x, weight, bias):
    if bias is not None or x.ndim != 2:
        return F.linear(x, weight, bias)
    return torch.ops.vllm.gr_ascend_final_projection(x, weight)


def prepare_final_mlp(model, config):
    """Require the offline Ascend 910B4 admission and the three prevalidated dense projections."""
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

    from .. import ops
    from .layers import AscendSiluAndMul

    hf = config.model_config.hf_config
    if (
        type(model) is not Qwen3ForCausalLM
        or hf.hidden_act != "silu"
        or model.model.start_layer != 0
        or model.model.end_layer != hf.num_hidden_layers
        or len(model.model.layers) != hf.num_hidden_layers
        or getattr(model.model, "aux_hidden_state_layers", ())
        or getattr(config, "kv_transfer_config", None) is not None
        or any(m._forward_hooks or m._forward_pre_hooks for m in model.modules())
    ):
        return None
    last = model.model.layers[-1]
    if type(last) is not Qwen3DecoderLayer or type(last.mlp) is not Qwen3MLP:
        return None
    mlp = last.mlp
    # The dense branch of the registered op also calls npu_swiglu. A SiLU
    # model can still use forward_native, e.g. with custom_ops=["none"].
    act = getattr(mlp, "act_fn", None)
    dispatch = getattr(act, "_forward_method", None)
    if (
        type(act) is not AscendSiluAndMul
        or getattr(dispatch, "__func__", None) is not AscendSiluAndMul.forward_oot
        or getattr(dispatch, "__self__", None) is not act
    ):
        return None
    projection = last.self_attn.o_proj
    if any(
        "forward" in vars(module) for module in (last, last.self_attn, projection, *mlp.modules())
    ):
        return None
    # Grouped Prefill may have already configured the model. Accept only
    # the loaded backend's own implementation, never a third-party wrapper.
    # The terminal override takes precedence on these three projections.
    grouped = getattr(getattr(ops, "long_gemm", None), "_linear", None)
    # The custom ops read weights directly and cannot preserve a subclass's forward.
    for proj, native, shape in (
        (mlp.gate_up_proj, MergedColumnParallelLinear, (12288, 2048)),
        (mlp.down_proj, RowParallelLinear, (2048, 6144)),
        (projection, RowParallelLinear, (2048, 2048)),
    ):
        method = getattr(proj, "quant_method", None)
        impl = getattr(method, "_gemm_impl", None)
        if (
            type(proj) is not native
            or type(method) is not UnquantizedLinearMethod
            or (impl is not default_unquantized_gemm and (grouped is None or impl is not grouped))
            or getattr(proj, "bias", None) is not None
            or proj.weight.shape != shape
            or proj.weight.dtype != torch.bfloat16
            or proj.weight.device.type != "npu"
            or not proj.weight.is_contiguous()
        ):
            return None
    if any(
        module is not projection
        and getattr(module, "quant_method", None) is projection.quant_method
        for module in model.modules()
    ):
        return None
    if any(
        getattr(block, "mlp", None) is mlp
        or getattr(getattr(block, "self_attn", None), "o_proj", None) is projection
        for block in list(model.model.layers)[:-1]
    ):
        return None
    projection.quant_method._gemm_impl = _sampled_linear
    mlp.forward = MethodType(_forward, mlp)
    return last.self_attn.attn.layer_name
