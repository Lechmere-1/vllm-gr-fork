# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Compatibility checks for the first independent Ascend runtime stack."""

from functools import wraps

from vllm_gr.platforms import compat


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


def is_a2_soc(soc: int) -> bool:
    return 220 <= soc <= 225


def use_offline_beam_kernels(config) -> bool:
    """Select the validated in-process A2 graph path once per engine."""
    import torch
    from vllm import envs

    from vllm_gr.config import GRConfig
    from vllm_gr.config.models import runtime_constraint_table

    model = getattr(config, "model_config", None)
    hf = getattr(model, "hf_config", None)
    parallel = getattr(config, "parallel_config", None)
    if (
        envs.VLLM_ENABLE_V1_MULTIPROCESSING
        or model is None
        or getattr(hf, "model_type", None) != "qwen3"
        or getattr(hf, "hidden_size", None) != 2048
        or getattr(hf, "intermediate_size", None) != 6144
        or model.dtype != torch.bfloat16
        or model.quantization is not None
        or model.enforce_eager
        or getattr(parallel, "world_size", None) != 1
        or getattr(config, "lora_config", None) is not None
        or getattr(config, "speculative_config", None) is not None
    ):
        return False
    gr = GRConfig.from_vllm_config(config)
    table = runtime_constraint_table(gr)
    plan = gr.deployment
    return (
        gr.beam_graph_active
        and gr.npu_xllm_beam_decision
        and gr.beam_max_decode_steps == 3
        and plan.beam_width == plan.candidate_width == (128, 128, 128)
        and plan.result_width in (None, 128)
        and table is not None
        and table.enabled
        and torch.npu.is_initialized()
        and is_a2_soc(torch.npu.get_soc_version())
    )


def check_device() -> None:
    """Validate the bound device against A2 or Ascend 950 hardware."""
    import torch

    # SoC codes for the A2 family in the reference Ascend hardware table.
    soc = torch.npu.get_soc_version()
    if not (is_a2_soc(soc) or soc == 260):
        raise RuntimeError(f"The independent Ascend backend requires A2 or 950, found SoC {soc}")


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
