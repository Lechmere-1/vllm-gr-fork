# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Long BF16 A2 projection using a single group with the original K reduction."""

from typing import Any

import torch
import torch.nn.functional as F
from vllm.utils.torch_utils import direct_register_custom_op

from ..offline_prefill import use_offline_prefill

_SUPPORTED = {
    "mlp.gate_up_proj": (12288, 2048),
    "mlp.down_proj": (2048, 6144),
    "self_attn.qkv_proj": (4096, 2048),
    "self_attn.o_proj": (2048, 2048),
}


def _eligible(x: torch.Tensor, weight: torch.Tensor) -> bool:
    # Small and misaligned M can change the BF16 accumulation order.
    return (
        x.ndim == 2
        and 4096 <= x.shape[0] <= 81920
        and x.shape[0] % 2048 == 0
        and x.is_contiguous()
        and x.dtype == weight.dtype == torch.bfloat16
        and weight.is_contiguous()
        and tuple(weight.shape) in _SUPPORTED.values()
        and x.shape[1] == weight.shape[1]
    )


def _projection(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    import torch_npu

    if not use_offline_prefill.get() or not _eligible(x, weight):
        return F.linear(x, weight)
    counts = torch.full((1,), x.shape[0], dtype=torch.int64, device=x.device)
    return torch_npu.npu_grouped_matmul(
        x=[x],
        weight=[weight.unsqueeze(0).transpose(1, 2)],
        bias=None,
        group_type=0,
        group_list_type=1,
        group_list=counts,
        split_item=2,
    )[0]


def _fake(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    return x.new_empty((*x.shape[:-1], weight.shape[0]))


direct_register_custom_op(
    op_name="gr_ascend_long_projection",
    op_func=_projection,
    fake_impl=_fake,
    mutates_args=[],
    dispatch_key="PrivateUse1",
)


def _linear(
    layer: torch.nn.Module, x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None
) -> torch.Tensor:
    if bias is not None or x.ndim != 2:
        return F.linear(x, weight, bias)
    return torch.ops.vllm.gr_ascend_long_projection(x, weight)


def configure_projection(model: torch.nn.Module) -> None:
    """Select only untouched, bias-free projections on this model instance."""
    from vllm.model_executor.layers.linear import UnquantizedLinearMethod
    from vllm.model_executor.layers.utils import default_unquantized_gemm

    layer: Any
    for name, layer in model.named_modules():
        method = getattr(layer, "quant_method", None)
        suffix = ".".join(name.rsplit(".", 2)[-2:])
        if (
            suffix in _SUPPORTED
            and type(method) is UnquantizedLinearMethod
            and getattr(method, "_gemm_impl", None) is default_unquantized_gemm
            and getattr(layer, "bias", None) is None
            and layer.weight.shape == _SUPPORTED[suffix]
            and layer.weight.dtype == torch.bfloat16
            and layer.weight.device.type == "npu"
            and layer.weight.is_contiguous()
        ):
            method._gemm_impl = _linear
