# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project


from __future__ import annotations

import sys
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import Mock

import pytest
import torch
from torch.fx import symbolic_trace

pytestmark = [pytest.mark.l1, pytest.mark.cpu_test]


def test_platform_uses_native_compilation_without_acl_graph() -> None:
    from vllm.config import CompilationConfig, CompilationMode, CUDAGraphMode

    from vllm_gr.platforms.npu import compilation
    from vllm_gr.platforms.npu.platform import AscendPlatform

    config = SimpleNamespace(
        parallel_config=SimpleNamespace(
            tensor_parallel_size=1,
            pipeline_parallel_size=1,
            data_parallel_size=1,
            prefill_context_parallel_size=1,
            decode_context_parallel_size=1,
            enable_expert_parallel=False,
            worker_cls="auto",
        ),
        cache_config=SimpleNamespace(user_specified_block_size=False, block_size=128),
        scheduler_config=SimpleNamespace(enable_chunked_prefill=False),
        compilation_config=CompilationConfig(
            mode=CompilationMode.VLLM_COMPILE,
            use_inductor_graph_partition=False,
            splitting_ops=[],
        ),
    )
    config.compilation_config.backend = AscendPlatform.get_compile_backend()
    AscendPlatform.apply_config_platform_defaults(config)
    AscendPlatform.check_and_update_config(config)
    assert config.compilation_config.mode == CompilationMode.VLLM_COMPILE
    assert config.compilation_config.cudagraph_mode == CUDAGraphMode.NONE
    assert config.compilation_config.splitting_ops == list(compilation.SPLITTING_OPS)
    assert AscendPlatform.opaque_attention_op()
    assert AscendPlatform.get_compile_backend() == compilation.COMPILER_PATH
    assert AscendPlatform.get_pass_manager_cls() == compilation.PASS_MANAGER_PATH


def test_non_eager_native_defaults_to_piecewise() -> None:
    from vllm.config import CompilationConfig, CompilationMode, CUDAGraphMode

    from vllm_gr.platforms.npu.platform import AscendPlatform

    config = SimpleNamespace(
        model_config=SimpleNamespace(enforce_eager=False),
        compilation_config=CompilationConfig(),
    )
    AscendPlatform.apply_config_platform_defaults(config)
    assert config.compilation_config.mode == CompilationMode.VLLM_COMPILE
    assert config.compilation_config.cudagraph_mode == CUDAGraphMode.PIECEWISE
    assert AscendPlatform.support_static_graph_mode()
    assert AscendPlatform.get_static_graph_wrapper_cls().endswith("AscendPiecewiseGraphWrapper")


def test_native_defaults_preserve_explicit_graph_mode() -> None:
    from vllm.config import CompilationConfig, CompilationMode, CUDAGraphMode

    from vllm_gr.platforms.npu.platform import AscendPlatform

    config = SimpleNamespace(
        model_config=SimpleNamespace(enforce_eager=False),
        compilation_config=CompilationConfig(
            mode=CompilationMode.NONE, cudagraph_mode=CUDAGraphMode.NONE
        ),
    )
    AscendPlatform.apply_config_platform_defaults(config)
    assert config.compilation_config.mode == CompilationMode.NONE
    assert config.compilation_config.cudagraph_mode == CUDAGraphMode.NONE


def test_piecewise_platform_preserves_native_attention_splitting() -> None:
    from vllm.config import CompilationConfig, CompilationMode, CUDAGraphMode

    from vllm_gr.platforms.npu import compilation
    from vllm_gr.platforms.npu.platform import AscendPlatform

    config = SimpleNamespace(
        parallel_config=SimpleNamespace(
            tensor_parallel_size=1,
            pipeline_parallel_size=1,
            data_parallel_size=1,
            prefill_context_parallel_size=1,
            decode_context_parallel_size=1,
            enable_expert_parallel=False,
            worker_cls="auto",
            all2all_backend="allgather_reducescatter",
        ),
        cache_config=SimpleNamespace(user_specified_block_size=False, block_size=128),
        scheduler_config=SimpleNamespace(enable_chunked_prefill=False),
        compilation_config=CompilationConfig(
            mode=CompilationMode.VLLM_COMPILE,
            cudagraph_mode=CUDAGraphMode.PIECEWISE,
            use_inductor_graph_partition=False,
        ),
    )
    # vLLM selects the platform backend after validating the initial config.
    config.compilation_config.backend = AscendPlatform.get_compile_backend()
    AscendPlatform.check_and_update_config(config)
    assert config.compilation_config.is_attention_compiled_piecewise()
    assert set(compilation.SPLITTING_OPS).issubset(config.compilation_config.splitting_ops)


def test_static_and_super_kernel_options_are_opt_in() -> None:
    from vllm_gr.platforms.npu import compilation

    config = SimpleNamespace(
        additional_config={},
        compilation_config=SimpleNamespace(cudagraph_capture_sizes=[64, 128]),
    )
    assert compilation.compiler_options(config) == compilation.COMPILER_OPTIONS
    config.additional_config["ascend_gr"] = {"enable_static_kernel": True}
    static = compilation.compiler_options(config)
    assert static["static_kernel_compile"] and not static["super_kernel_optimize"]
    assert static["_vllm_aclnn_static_kernel_sym_range"] == [64, 128]
    config.additional_config["ascend_gr"] = {"enable_super_kernel": True}
    super_kernel = compilation.compiler_options(config)
    assert super_kernel["super_kernel_optimize"] and not super_kernel["static_kernel_compile"]
    assert super_kernel["super_kernel_optimize_options"] == compilation.SUPER_KERNEL_OPTIONS


@pytest.fixture  # type: ignore[misc]
def vendor(monkeypatch: pytest.MonkeyPatch) -> list[Any]:
    observed = []

    def get_backend(*, compiler_config: Any) -> Callable[..., Any]:
        observed.append(vars(compiler_config))

        def compile_graph(gm: Any, inputs: Any) -> Any:
            gm.recompile()
            return gm

        return compile_graph

    nge = SimpleNamespace(CompilerConfig=SimpleNamespace, get_npu_backend=get_backend)
    monkeypatch.setitem(sys.modules, "npugraph_ex", nge)
    return observed


def test_jit_only_applies_to_vllm_compiled_modules(monkeypatch: pytest.MonkeyPatch) -> None:
    from unittest.mock import Mock

    from vllm.compilation import wrapper
    from vllm.config import CompilationMode

    from vllm_gr.platforms.npu import compilation

    class Wrapped(torch.nn.Module, wrapper.TorchCompileWithNoGuardsWrapper):  # type: ignore[misc]
        def __init__(self, config: Any) -> None:
            torch.nn.Module.__init__(self)
            self.compilation_config = config
            self._allow_aot_compile = True
            wrapper.TorchCompileWithNoGuardsWrapper.__init__(self)

    def config_for(backend: str) -> Any:
        return SimpleNamespace(
            backend=backend,
            mode=CompilationMode.VLLM_COMPILE,
            init_backend=Mock(return_value="eager"),
            dynamic_shapes_config=SimpleNamespace(evaluate_guards=False, type=None),
        )

    target = config_for(compilation.COMPILER_PATH)
    other = config_for("eager")
    current = SimpleNamespace(
        compilation_config=target,
        observability_config=SimpleNamespace(enable_layerwise_nvtx_tracing=False),
    )
    monkeypatch.setattr(wrapper, "get_current_vllm_config", lambda: current)
    monkeypatch.setattr(wrapper.envs, "VLLM_USE_BYTECODE_HOOK", False)
    monkeypatch.setattr(wrapper.envs, "VLLM_USE_STANDALONE_COMPILE", False)
    monkeypatch.setattr(wrapper.envs, "VLLM_USE_AOT_COMPILE", True)
    monkeypatch.setattr(torch, "compile", Mock())
    cls = wrapper.TorchCompileWithNoGuardsWrapper
    original = cls.__init__
    with compilation.jit_model_construction(target):
        assert not Wrapped(target)._allow_aot_compile
        assert target.init_backend.call_args.kwargs["use_aot_compile"] is False
        current.compilation_config = other
        assert Wrapped(other)._allow_aot_compile
        assert other.init_backend.call_args.kwargs["use_aot_compile"] is True
    assert cls.__init__ is original
    with pytest.raises(RuntimeError, match="load failed"):
        with compilation.jit_model_construction(target):
            raise RuntimeError("load failed")
    assert cls.__init__ is original


def test_compiler_keeps_live_inputs_without_disk_artifacts(
    tmp_path: Path, vendor: list[Any]
) -> None:
    from vllm.config.utils import Range

    from vllm_gr.platforms.npu import compilation

    class Model(torch.nn.Module):  # type: ignore[misc]
        def __init__(self) -> None:
            super().__init__()
            self.weight = torch.nn.Parameter(torch.ones(4))
            self.register_buffer("bias", torch.ones(4))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x * self.weight + self.bias

    compiler = compilation.AscendCompiler()
    compiler.initialize_cache(str(tmp_path))
    graph = symbolic_trace(Model())
    x = torch.arange(4.0)
    fn, handle = compiler.compile(graph, [x], {}, Range(start=1, end=4), "fragment")
    assert handle is None
    assert not (tmp_path / "fragment.py").exists()
    assert vendor == [compilation.COMPILER_OPTIONS]
    assert torch.equal(fn(x), x + 1)
    assert torch.equal(fn(x + 10), x + 11)
    # Keep get_attr tensors live while isolating the compiler's FX rewrites.
    with torch.no_grad():
        graph.weight.fill_(2)
        graph.bias.fill_(3)
    assert torch.equal(fn(x), x * 2 + 3)
    assert torch.equal(graph(x), x * 2 + 3)


def test_compile_factors(monkeypatch: pytest.MonkeyPatch) -> None:
    from vllm_gr.platforms.npu import compilation

    monkeypatch.setitem(sys.modules, "torch_npu", SimpleNamespace(__version__="2.10.0.post7"))
    monkeypatch.setitem(
        sys.modules, "torch_npu.utils", SimpleNamespace(get_cann_version=lambda _: "9.3.0")
    )
    monkeypatch.setattr(compilation, "_triton_ascend_version", lambda: "3.6.0.post2")
    factors = compilation.AscendCompiler().compile_factors(None)
    assert factors["torch_npu"] == "2.10.0.post7"
    assert factors["triton_ascend"] == "3.6.0.post2"
    assert "soc.py" in factors["qkv_fusion_sources"]
    assert factors["cann"] == "9.3.0"
    assert factors["compiler_options"] == compilation.COMPILER_OPTIONS


def test_profile_run_warms_max_and_explicit_compile_sizes(monkeypatch: pytest.MonkeyPatch) -> None:
    from vllm.config import CompilationMode

    from vllm_gr.platforms.npu.model_runner import AscendModelRunner

    config = SimpleNamespace(
        model_config=SimpleNamespace(max_model_len=32),
        scheduler_config=SimpleNamespace(max_num_batched_tokens=64, max_num_seqs=2),
        compilation_config=SimpleNamespace(
            mode=CompilationMode.VLLM_COMPILE, compile_sizes=[1, 8, 8, 64]
        ),
    )
    runner = AscendModelRunner(config, torch.device("cpu"))
    sizes: list[int] = []
    monkeypatch.setattr(runner, "_profile_tokens", sizes.append)
    runner.profile_run()
    assert sizes == [64, 1, 8]
    config.compilation_config.compile_sizes = [1, True]
    sizes.clear()
    with pytest.raises(ValueError, match="Unsupported Ascend compile size"):
        runner.profile_run()
    assert not sizes
    config.compilation_config.mode = CompilationMode.NONE
    sizes.clear()
    runner.profile_run()
    assert sizes == [64]


def test_fixed_compile_range_preserves_concrete_fake_tensor_geometry() -> None:
    from torch._subclasses.fake_tensor import FakeTensorMode
    from torch.fx.experimental.symbolic_shapes import ShapeEnv
    from vllm.config.utils import Range

    from vllm_gr.platforms.npu import compilation

    source = FakeTensorMode(shape_env=ShapeEnv())
    with source:
        value = torch.empty(17, 11).as_strided((7, 9), (11, 1), 2)

    target = FakeTensorMode(shape_env=ShapeEnv())
    with target:
        fixed = compilation._normalize_inputs([value], Range(start=2, end=2))[0]
        assert fixed.fake_mode is target
        geometry = (*fixed.shape, *fixed.stride(), fixed.storage_offset())
        assert all(type(dim) is int for dim in geometry)
        assert geometry == (7, 9, 11, 1, 2)

    # Torch 2.14 preserves concrete dimensions across fake modes. Start
    # with a symbolic tensor for the dynamic range, as Dynamo does.
    symbolic = source.from_tensor(torch.empty(7, 9))
    assert isinstance(symbolic.shape[0], torch.SymInt)
    dynamic_target = FakeTensorMode(shape_env=ShapeEnv())
    with dynamic_target:
        dynamic = compilation._normalize_inputs([symbolic], Range(start=1, end=8))[0]
        assert dynamic.fake_mode is dynamic_target
        assert isinstance(dynamic.shape[0], torch.SymInt)


@pytest.mark.parametrize(  # type: ignore[misc]
    "soc,dtype,head_size,enabled",
    [
        (220, torch.float16, 128, True),
        (225, torch.bfloat16, 128, True),
        (260, torch.bfloat16, 128, True),
        (260, torch.float16, 128, True),
        (260, torch.float32, 128, False),
        (260, torch.bfloat16, 256, False),
        (250, torch.bfloat16, 128, False),
        (None, torch.bfloat16, 128, False),
    ],
)
def test_qkv_fusion_registration(
    monkeypatch: pytest.MonkeyPatch,
    soc: int | None,
    dtype: torch.dtype,
    head_size: int,
    enabled: bool,
) -> None:
    from vllm.config import CompilationConfig

    from vllm_gr.platforms.npu import compilation, qkv_fusion

    npu = SimpleNamespace(
        is_initialized=lambda: soc is not None, get_soc_version=Mock(return_value=soc)
    )
    monkeypatch.setattr(compilation, "torch", SimpleNamespace(npu=npu))
    layer = SimpleNamespace(num_heads=16, num_kv_heads=8, head_size=head_size)
    layers = Mock(return_value={"attn": layer})
    register = Mock()
    monkeypatch.setattr(qkv_fusion, "get_layers_from_vllm_config", layers)
    monkeypatch.setattr(qkv_fusion, "register_qkv_pattern", register)

    text = SimpleNamespace(model_type="qwen3", rms_norm_eps=1e-6)
    device = torch.device("cpu")
    config = SimpleNamespace(
        model_config=SimpleNamespace(dtype=dtype, hf_text_config=text),
        compilation_config=CompilationConfig(),
        device_config=SimpleNamespace(device=device),
    )
    manager = compilation.AscendPassManager()
    manager.configure(config)
    if soc is None:
        npu.get_soc_version.assert_not_called()
    if not enabled:
        assert not manager.passes
        register.assert_not_called()
        return

    (fusion,) = manager.passes
    assert isinstance(fusion, qkv_fusion.QkNormRopeFusionPass)
    assert fusion.geometries == ((2048, 1024),)
    register.assert_called_once_with(fusion.patterns, 2048, 1024, 1e-6, dtype, device)


def test_post_grad_manager_accepts_vendor_hook_contract(vendor: list[Any]) -> None:
    from vllm.compilation.passes.inductor_pass import pass_context
    from vllm.config.utils import Range

    from vllm_gr.platforms.npu import compilation

    manager = compilation.AscendPassManager()
    graph = symbolic_trace(lambda x: x + 1)
    observed = []

    # The hook receives (gm, example_inputs, compiler_config) from npugraph_ex.
    # Use a real callable pass while preserving the native compile_range.
    class Pass:
        def is_applicable_for_range(self, selected: Range) -> bool:
            return cast(bool, selected.is_single_size())

        def __call__(self, fx_graph: Any) -> None:
            observed.append(fx_graph)

    compiler = compilation.AscendCompiler()
    config = {"post_grad_custom_post_pass": manager}
    compiler.compile(graph, [torch.ones(2)], config, Range(start=2, end=2))
    assert "post_grad_custom_post_pass" not in vendor[-1]
    manager.add(Pass())
    compiler.compile(graph, [torch.ones(2)], config, Range(start=2, end=2))
    assert vendor[-1]["post_grad_custom_post_pass"] is manager
    with pass_context(Range(start=1, end=4)):
        manager(graph, [torch.ones(2)], SimpleNamespace())
    assert not observed
    with pass_context(Range(start=2, end=2)):
        assert manager(graph, [torch.ones(2)], SimpleNamespace()) is graph
    assert observed == [graph.graph]
