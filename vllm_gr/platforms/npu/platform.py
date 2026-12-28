# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Native vLLM platform identity and single-device configuration."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from vllm.platforms.interface import Platform, PlatformEnum

from . import require_v2_model_runner

if TYPE_CHECKING:
    from vllm.config import ParallelConfig, VllmConfig
    from vllm.v1.attention.backends.registry import AttentionBackendEnum
    from vllm.v1.attention.selector import AttentionSelectorConfig


def require_single_rank(config: ParallelConfig) -> None:
    if (
        config.tensor_parallel_size != 1
        or config.pipeline_parallel_size != 1
        or config.data_parallel_size != 1
        or config.prefill_context_parallel_size != 1
        or config.decode_context_parallel_size != 1
        or config.enable_expert_parallel
    ):
        raise ValueError("The independent Ascend backend supports single-rank execution only")


class AscendPlatform(Platform):
    _enum = PlatformEnum.OOT
    device_name = "npu"
    device_type = "npu"
    dispatch_key = "PrivateUse1"
    device_control_env_var = "ASCEND_RT_VISIBLE_DEVICES"
    dist_backend = "hccl"
    simple_compile_backend = "eager"

    @classmethod
    def get_compile_backend(cls) -> str:
        return "vllm_gr.platforms.npu.compilation.AscendCompiler"

    @classmethod
    def get_pass_manager_cls(cls) -> str:
        return "vllm_gr.platforms.npu.compilation.AscendPassManager"

    @classmethod
    def get_static_graph_wrapper_cls(cls) -> str:
        return "vllm_gr.platforms.npu.piecewise_graph.AscendPiecewiseGraphWrapper"

    @classmethod
    def support_static_graph_mode(cls) -> bool:
        return True

    @classmethod
    def graph_pool_handle(cls):
        return torch.npu.graph_pool_handle()

    @classmethod
    def opaque_attention_op(cls) -> bool:
        # Keep KV and attention metadata outside traced model fragments.
        return True

    @property
    def supported_dtypes(self) -> list[torch.dtype]:
        return [torch.bfloat16, torch.float16]

    @classmethod
    def import_kernels(cls) -> None:
        # The native platform uses torch-npu, not vLLM's CUDA extensions.
        pass

    @classmethod
    def import_ir_kernels(cls) -> None:
        from .ops import register_compilation_ops, register_ir_ops

        register_ir_ops()
        register_compilation_ops()

    @classmethod
    def get_default_ir_op_priority(cls, vllm_config: VllmConfig):
        from vllm.config.kernel import IrOpPriorityConfig

        from .ops import register_ir_ops

        provider = register_ir_ops()

        return IrOpPriorityConfig.with_default(
            ["native"],
            rms_norm=[provider, "native"],
            fused_add_rms_norm=[provider, "native"],
        )

    @classmethod
    def get_device_name(cls, device_id: int = 0) -> str:
        return torch.npu.get_device_name(device_id)

    @classmethod
    def get_device_uuid(cls, device_id: int = 0) -> str:
        return str(torch.npu.get_device_properties(device_id).uuid)

    @classmethod
    def get_device_total_memory(cls, device_id: int = 0) -> int:
        # Native vLLM may ask about memory before spawning the Worker. Do not
        # initialize the NPU runtime in that process just to answer the query.
        if not torch.npu.is_initialized():
            raise NotImplementedError("NPU total memory requires an initialized runtime")
        return torch.npu.get_device_properties(device_id).total_memory

    @classmethod
    def get_current_memory_usage(cls, device: torch.types.Device | None = None) -> float:
        torch.npu.reset_peak_memory_stats(device)
        return float(torch.npu.max_memory_allocated(device))

    @classmethod
    def set_device(cls, device: torch.device) -> None:
        torch.npu.set_device(device)

    @classmethod
    def manual_seed_all(cls, seed: int) -> None:
        torch.npu.manual_seed_all(seed)

    @classmethod
    def check_if_supports_dtype(cls, dtype: torch.dtype) -> None:
        if dtype not in (torch.float16, torch.bfloat16):
            raise ValueError(f"Ascend supports FP16 and BF16 model execution, not {dtype}")

    @classmethod
    def apply_config_platform_defaults(cls, vllm_config: VllmConfig) -> None:
        from vllm.config import CompilationMode, CUDAGraphMode
        from vllm.config.utils import is_runtime_default

        compilation = vllm_config.compilation_config
        eager = getattr(getattr(vllm_config, "model_config", None), "enforce_eager", True)
        if is_runtime_default(compilation.mode):
            compilation.mode = CompilationMode.NONE if eager else CompilationMode.VLLM_COMPILE
        if is_runtime_default(compilation.cudagraph_mode):
            compilation.cudagraph_mode = (
                CUDAGraphMode.PIECEWISE
                if not eager and compilation.mode == CompilationMode.VLLM_COMPILE
                else CUDAGraphMode.NONE
            )

    @classmethod
    def update_block_size_for_backend(cls, vllm_config: VllmConfig) -> None:
        from .beam.registry import resolve_beam_model

        # The hybrid Beam adapter owns both recurrent state and full-attention
        # history. There is no native Mamba page to align against a KV page.
        if resolve_beam_model(vllm_config) is None:
            super().update_block_size_for_backend(vllm_config)

    @classmethod
    def check_and_update_config(cls, vllm_config: VllmConfig) -> None:
        from vllm.config import CompilationMode, CUDAGraphMode

        require_v2_model_runner(vllm_config)
        parallel = vllm_config.parallel_config
        require_single_rank(parallel)
        if parallel.worker_cls == "auto":
            parallel.worker_cls = "vllm_gr.platforms.npu.worker.AscendWorker"
        elif isinstance(parallel.worker_cls, str) and parallel.worker_cls.startswith(
            ("vllm_ascend.", "vllm_gr.v1.worker.npu.", "vllm_gr_ascend.")
        ):
            raise ValueError(
                "Legacy Ascend worker_cls is incompatible with native Ascend. Use auto."
            )
        cache = vllm_config.cache_config
        if cache.user_specified_block_size and cache.block_size != 128:
            raise ValueError("Ascend V2 requires 128-token KV cache blocks")
        cache.block_size = 128
        if vllm_config.scheduler_config.enable_chunked_prefill:
            raise ValueError("Ascend V2 requires complete Prefill")
        compilation = vllm_config.compilation_config
        if compilation.mode not in (CompilationMode.NONE, CompilationMode.VLLM_COMPILE):
            raise ValueError("Ascend supports NONE and VLLM_COMPILE modes")
        if compilation.mode == CompilationMode.VLLM_COMPILE:
            from .compilation import SPLITTING_OPS

            if compilation.backend != cls.get_compile_backend():
                raise ValueError("Ascend VLLM_COMPILE requires the Ascend compiler")
            if compilation.use_inductor_graph_partition:
                raise ValueError("Ascend compilation requires FX graph partitioning")
            if (
                compilation.cudagraph_mode == CUDAGraphMode.PIECEWISE
                and compilation.splitting_ops is None
            ):
                # Initialize native vLLM's standard attention boundaries before
                # adding our opaque operators. Otherwise its later defaulting
                # sees a nonempty list and refuses PIECEWISE attention capture.
                compilation.set_splitting_ops_for_v1(
                    all2all_backend=parallel.all2all_backend,
                    data_parallel_size=parallel.data_parallel_size,
                )
            compilation.splitting_ops = list(
                dict.fromkeys([*(compilation.splitting_ops or []), *SPLITTING_OPS])
            )
        if compilation.cudagraph_mode not in (CUDAGraphMode.NONE, CUDAGraphMode.PIECEWISE):
            raise ValueError("Use GR Beam and Prefill graph settings instead of native CUDA graphs")
        if (
            compilation.cudagraph_mode == CUDAGraphMode.PIECEWISE
            and compilation.mode != CompilationMode.VLLM_COMPILE
        ):
            raise ValueError("Ascend Piecewise graphs require VLLM_COMPILE")

    @classmethod
    def get_attn_backend_cls(
        cls,
        selected_backend: AttentionBackendEnum,
        attn_selector_config: AttentionSelectorConfig,
        num_heads: int | None = None,
    ) -> str:
        from .attention import AscendAttentionBackend

        if selected_backend is not None and selected_backend.name != "ASCEND_EAGER":
            raise ValueError(f"Unsupported Ascend Attention backend: {selected_backend}")
        if attn_selector_config.use_non_causal:
            raise ValueError("Ascend does not support non-causal attention")
        return f"{AscendAttentionBackend.__module__}.{AscendAttentionBackend.__name__}"
