# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Compatibility checks for the first independent Ascend runtime stack."""

from functools import wraps

from vllm_gr.platforms import compat
from vllm_gr.platforms.npu.soc import is_supported_soc


def check_runtime() -> dict[str, str]:
    import torch
    import torch_npu
    import vllm
    from torch_npu.utils import get_cann_version

    versions = (
        ("vLLM", vllm.__version__, compat.SUPPORTED_VLLM_VERSION),
        ("Torch", torch.__version__, compat.SUPPORTED_NPU_TORCH_VERSION),
        ("torch-npu", torch_npu.__version__, compat.SUPPORTED_TORCH_NPU_VERSION),
    )
    for name, actual, expected in versions:
        if not compat.matches_public_version(actual, expected):
            raise RuntimeError(f"Ascend requires {name} {expected}, found {actual}")

    cann = get_cann_version("CANN")
    if not cann or cann.split("_", 1)[0] != compat.SUPPORTED_CANN_VERSION:
        raise RuntimeError(
            f"Ascend requires CANN {compat.SUPPORTED_CANN_VERSION}, found {cann or 'unknown'}"
        )
    if not torch.npu.is_available():
        raise RuntimeError("No Ascend NPU is available")
    if not torch.distributed.is_backend_available("hccl"):
        raise RuntimeError("The Ascend runtime does not provide the HCCL backend")
    return {"platform": "ascend", "cann": cann, **{name: actual for name, actual, _ in versions}}


def check_device() -> None:
    """Validate that the bound device is supported by the native Ascend backend."""
    import torch

    soc = torch.npu.get_soc_version()
    if not is_supported_soc(soc):
        raise RuntimeError(f"The native Ascend backend does not support SoC {soc}")


def install_npu_allocator_compat() -> bool:
    """Route accelerator cleanup on NPU devices through TorchNPU during shutdown."""
    import torch

    original = torch.accelerator.empty_cache
    if getattr(original, "_gr_ascend_allocator_compat", False) is True:
        return False

    @wraps(original)
    def empty_cache() -> None:
        accelerator = torch.accelerator.current_accelerator()
        if accelerator is not None and accelerator.type == "npu":
            torch.npu.empty_cache()
        else:
            original()

    setattr(empty_cache, "_gr_ascend_allocator_compat", True)
    torch.accelerator.empty_cache = empty_cache
    return True
