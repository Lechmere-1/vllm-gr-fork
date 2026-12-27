# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""BF16 grouped projection for verified Ascend 910B4 Prefill shapes."""

from typing import Any

import torch
import torch.nn.functional as F
from vllm.utils.torch_utils import direct_register_custom_op

from . import use_offline_prefill

_SUPPORTED = {
    "mlp.gate_up_proj": (12288, 2048),
    "mlp.down_proj": (2048, 6144),
    "self_attn.qkv_proj": (4096, 2048),
    "self_attn.o_proj": (2048, 2048),
}


# BF16 reduction order can differ even for aligned M on another A2 SKU.
# Only these TND buckets have bitwise replay coverage for all four (N, K) pairs.
_VERIFIED_ROWS = (4096, 6144, 8192, 10240, 40960, 81920)


def _supports_gmm(device: torch.device) -> bool:
    if device.type != "npu" or device.index is None:
        return False

    import torch_npu

    if not callable(getattr(torch_npu, "npu_grouped_matmul", None)):
        return False
    try:
        return (
            torch.npu.get_soc_version() == 224
            and torch.npu.get_device_name(device.index) == "Ascend910B4"
        )
    except (AttributeError, RuntimeError, ValueError):
        return False


def _eligible(x: torch.Tensor, weight: torch.Tensor) -> bool:
    return (
        x.ndim == weight.ndim == 2
        and x.device == weight.device
        and x.shape[0] in _VERIFIED_ROWS
        and x.is_contiguous()
        and x.dtype == weight.dtype == torch.bfloat16
        and weight.is_contiguous()
        and tuple(weight.shape) in _SUPPORTED.values()
        and x.shape[1] == weight.shape[1]
    )


def _projection(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    import torch_npu

    # Also guard direct custom-op callers that bypass model configuration.
    if not use_offline_prefill.get() or not _eligible(x, weight) or not _supports_gmm(x.device):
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


def configure_projection(model: torch.nn.Module) -> bool:
    """Select only untouched, bias-free projections on this model instance."""
    from vllm.model_executor.layers.linear import UnquantizedLinearMethod
    from vllm.model_executor.layers.utils import default_unquantized_gemm

    configured = False
    layer: Any
    for name, layer in model.named_modules():
        method = getattr(layer, "quant_method", None)
        impl = getattr(method, "_gemm_impl", None)
        suffix = ".".join(name.rsplit(".", 2)[-2:])
        if (
            suffix in _SUPPORTED
            and type(method) is UnquantizedLinearMethod
            and (impl is default_unquantized_gemm or impl is _linear)
            and getattr(layer, "bias", None) is None
            and layer.weight.shape == _SUPPORTED[suffix]
            and layer.weight.dtype == torch.bfloat16
            and layer.weight.is_contiguous()
            and _supports_gmm(layer.weight.device)
        ):
            method._gemm_impl = _linear
            configured = True
    return configured
