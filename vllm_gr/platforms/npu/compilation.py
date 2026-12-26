# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""vLLM piecewise model compilation using torch-npu's optimized FX backend.

The npugraph_ex compiler optimizes FX fragments without capturing ACL graphs.
The native attention and MoE execution boundaries remain opaque.
"""

from __future__ import annotations

import copy
import hashlib
import signal
import sys
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from functools import wraps
from importlib import metadata
from pathlib import Path
from threading import RLock
from typing import Any

import torch
from torch._guards import detect_fake_mode
from torch._inductor.compile_fx import graph_returns_tuple, make_graph_return_tuple
from vllm.compilation.compiler_interface import CompilerInterface
from vllm.compilation.passes.inductor_pass import get_pass_context

COMPILER_PATH = "vllm_gr.platforms.npu.compilation.AscendCompiler"
PASS_MANAGER_PATH = "vllm_gr.platforms.npu.compilation.AscendPassManager"
SPLITTING_OPS = (
    "vllm::unified_attention_with_output",
    "vllm::unified_kv_cache_update",
    "vllm::moe_forward",
    "vllm::moe_forward_shared",
)
# Keep parameters as graph inputs, including after native in-place reload.
COMPILER_OPTIONS = {
    "force_eager": True,
    "pattern_fusion_pass": True,
    "frozen_parameter": False,
    "inplace_pass": False,
    "clone_input": False,
    "clone_output": False,
    "static_kernel_compile": False,
    "super_kernel_optimize": False,
}
SUPER_KERNEL_OPTIONS = {"dcci_after_kernel_end": [".*"]}


_construction_lock = RLock()


@contextmanager
def jit_model_construction(compilation_config):
    """Disable whole-model artifacts before rc0 creates the backend and Dynamo callable."""
    from vllm.compilation.wrapper import TorchCompileWithNoGuardsWrapper

    # The decorator writes the per-module flag immediately before invoking this
    # initializer. Overriding the class default or changing it after load is too late.
    with _construction_lock:
        original = TorchCompileWithNoGuardsWrapper.__init__

        @wraps(original)
        def init(module, *args, **kwargs):
            if getattr(module, "compilation_config", None) is compilation_config:
                module._allow_aot_compile = False
            original(module, *args, **kwargs)

        TorchCompileWithNoGuardsWrapper.__init__ = init
        try:
            yield
        finally:
            TorchCompileWithNoGuardsWrapper.__init__ = original


def compiler_options(vllm_config):
    additional = getattr(vllm_config, "additional_config", None) or {}
    options = additional.get("ascend_gr", {})
    result: dict[str, Any] = dict(COMPILER_OPTIONS)
    if options.get("enable_static_kernel", False):
        result["static_kernel_compile"] = True
        result["_vllm_aclnn_static_kernel_sym_range"] = list(
            vllm_config.compilation_config.cudagraph_capture_sizes or ()
        )
    if options.get("enable_super_kernel", False):
        result["super_kernel_optimize"] = True
        result["super_kernel_optimize_options"] = SUPER_KERNEL_OPTIONS
    return result


class AscendPassManager:
    """Bridge vLLM's optional graph passes to npugraph_ex's post-grad hook."""

    def __init__(self):
        self.passes = []

    def configure(self, config):
        from .soc import supports_qkv_fusion

        npu = getattr(torch, "npu", None)
        if npu is None or not npu.is_initialized():
            return
        if not supports_qkv_fusion(npu.get_soc_version()):
            return
        from .qkv_fusion import QkNormRopeFusionPass

        fusion = QkNormRopeFusionPass(config)
        if fusion.geometries:
            self.add(fusion)

    def add(self, pass_):
        self.passes.append(pass_)

    def __call__(self, gm, _example_inputs, _compiler_config):
        compile_range = get_pass_context().compile_range
        for pass_ in self.passes:
            if pass_.is_applicable_for_range(compile_range):
                pass_(gm.graph)
        gm.recompile()
        return gm


def _triton_ascend_version():
    try:
        return metadata.version("triton-ascend")
    except metadata.PackageNotFoundError:
        return None


def _tuple_backend(graph, example_inputs, backend):
    if not graph_returns_tuple(graph):
        return make_graph_return_tuple(graph, example_inputs, backend)
    return backend(graph, example_inputs)


def _normalize_inputs(example_inputs, compile_range):
    fake_mode = detect_fake_mode()
    if fake_mode is None:
        return example_inputs
    # vLLM creates concrete inputs in a separate FakeTensorMode for fixed
    # compile sizes. Re-faking them with dynamic shapes introduces symbols
    # for model weight dimensions that the vendor codegen cannot bind.
    static_shapes = True if compile_range.is_single_size() else None
    return [
        fake_mode.from_tensor(value, static_shapes=static_shapes)
        if isinstance(value, torch.Tensor)
        and hasattr(value, "fake_mode")
        and value.fake_mode is not fake_mode
        else value
        for value in example_inputs
    ]


@contextmanager
def _preserve_shutdown_handlers() -> Iterator[None]:
    """Keep the caller's signal handlers across torch-npu's lazy compiler import."""
    if threading.current_thread() is not threading.main_thread():
        yield
        return

    saved = {sig: signal.getsignal(sig) for sig in (signal.SIGTERM, signal.SIGINT)}
    try:
        yield
    finally:
        # The short npugraph_ex name is a lazy proxy. Only undo registrations
        # by the loaded compiler itself. Its atexit finalizer stays registered.
        module = sys.modules.get("torch_npu.dynamo.npugraph_ex")
        handler = getattr(module, "_signal_handler", None)
        if callable(handler):
            for sig, previous in saved.items():
                if previous is None or previous is handler:
                    continue
                if signal.getsignal(sig) is handler:
                    signal.signal(sig, previous)


def load_static_kernel():
    """Static Kernel can load npugraph_ex without invoking AscendCompiler."""
    with _preserve_shutdown_handlers():
        from npugraph_ex._acl_concrete_graph import static_kernel

    return static_kernel


class AscendCompiler(CompilerInterface):
    # Distinguish this JIT-only backend from previously persisted FX handles.
    name = "ascend_npugraph_ex_jit"

    def compile_factors(self, vllm_config):
        import torch_npu
        from torch_npu.utils import get_cann_version

        fusion_sources = {
            name: hashlib.sha256((Path(__file__).parent / name).read_bytes()).hexdigest()
            for name in ("qkv_fusion.py", "ops/qkv_kernel.py", "soc.py")
        }
        self._options = compiler_options(vllm_config)
        return {
            "torch_npu": torch_npu.__version__,
            "triton_ascend": _triton_ascend_version(),
            "qkv_fusion_sources": fusion_sources,
            "cann": get_cann_version("CANN"),
            "compiler_options": self._options,
        }

    def compile(self, graph, example_inputs, compiler_config, compile_range, key=None):
        with _preserve_shutdown_handlers():
            import npugraph_ex

            config = npugraph_ex.CompilerConfig()

        for name, value in getattr(self, "_options", COMPILER_OPTIONS).items():
            setattr(config, name, value)
        manager = compiler_config.get("post_grad_custom_post_pass")
        if manager is not None and manager.passes:
            config.post_grad_custom_post_pass = manager

        # Isolate FX rewrites without cloning parameters or persistent buffers.
        original = graph
        graph = torch.fx.GraphModule(original, copy.deepcopy(original.graph))
        graph.meta = original.meta.copy()
        example_inputs = _normalize_inputs(example_inputs, compile_range)
        backend = npugraph_ex.get_npu_backend(compiler_config=config)
        return _tuple_backend(graph, example_inputs, backend), None
