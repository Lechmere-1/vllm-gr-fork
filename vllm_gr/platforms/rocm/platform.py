# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""ROCm platform extensions for GR.

ROCm tensors report ``device.type == "cuda"`` and vLLM's ROCm platform exposes
HIP through the ``torch.cuda`` API, so the CUDA Worker, ModelRunner V2, Beam
primitives and constraint kernels are shared. This class inherits the native
``RocmPlatform`` for hardware methods and takes the shared GR defaults from
``cuda_family``, which imports no vendor platform: a ROCm GR platform must load
on a build without vLLM's CUDA extension. This package provides ROCm discovery
and the attention backend (``attention.py``) built on the ROCm FlashAttention
adapter (``flash_attn.py``).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from vllm.platforms.rocm import RocmPlatform

from .. import cuda_family
from ..interface import GRPlatform

if TYPE_CHECKING:
    from vllm.config import VllmConfig


class RocmGRPlatform(GRPlatform, RocmPlatform):
    native_platform_type = RocmPlatform
    backend_id = "rocm"
    beam_attention_backend_cls = "vllm_gr.platforms.rocm.attention.RocmBeamAttentionBackend"
    canonical_constraint_backend = cuda_family.CANONICAL_CONSTRAINT_BACKEND
    supports_online_trie_reload = True
    default_worker_decision = cuda_family.DEFAULT_WORKER_DECISION
    supports_unconstrained = cuda_family.SUPPORTS_UNCONSTRAINED
    supports_dynamic_width = cuda_family.SUPPORTS_DYNAMIC_WIDTH
    # The fused short-suffix kernel needs NVIDIA Gluon; ROCm keeps the generic cascade.
    supports_short_suffix_attention = False

    def get_gr_worker_cls(self) -> str:
        # ROCm uses the CUDA-placement Worker and graphs.
        return cuda_family.WORKER_CLS

    def check_and_update_gr_config(self, config: VllmConfig) -> None:
        from vllm_gr.config.models import deployment_for

        if deployment_for(config).prefix_policy == "auto":
            # Calibrated prefix segmentation selects a FlashAttention version and its
            # split count from vLLM's CUDA FlashAttention interface, which a ROCm build
            # does not ship, and the ROCm adapter ignores the split count.
            raise ValueError(
                "gr.prefix_policy='auto' is not supported on ROCm: calibrated prefix "
                "segmentation needs vLLM's CUDA FlashAttention interface. "
                "Set gr.prefix_policy to 'off'."
            )
        cuda_family.check_and_update_gr_config(config, "ROCm")

    def check_environment(self) -> dict[str, str]:
        report = super().check_environment()
        report["platform"] = "rocm"
        return report
