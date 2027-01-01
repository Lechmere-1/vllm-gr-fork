# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Host tests with explicit vLLM and TorchNPU contract doubles."""

from __future__ import annotations

import importlib
import os
import subprocess
import sys
from collections.abc import Callable, Iterator
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any, Self
from unittest.mock import Mock

import pytest

from vllm_gr.platforms import compat

pytestmark = [pytest.mark.l1, pytest.mark.cpu_test]


@dataclass
class LoadConfig:
    load_format: str = "auto"
    device: str | None = None


@pytest.fixture  # type: ignore[misc]
def native(monkeypatch: pytest.MonkeyPatch) -> Iterator[SimpleNamespace]:
    before_imports = set(sys.modules)
    events = []
    state = SimpleNamespace(distributed=False, workspace=False)
    # Image build settings must not leak into host contract tests; the cases
    # that exercise them set them explicitly.
    monkeypatch.delenv("OPS_REC_BUILT_SOC", raising=False)
    # The runtime under test assigns OPS_REC_FORCE_BUILD_VER directly. A key
    # that is absent when the test starts leaves monkeypatch nothing to undo,
    # so the variable is cleared and restored by hand, at this fixture's own
    # teardown, before a child process of a later test inherits it.
    forced_before = os.environ.get("OPS_REC_FORCE_BUILD_VER")
    os.environ.pop("OPS_REC_FORCE_BUILD_VER", None)
    monkeypatch.delitem(sys.modules, "ops_rec", raising=False)

    def module(name: str, **attrs: Any) -> Any:
        result = ModuleType(name)
        result.__dict__.update(attrs)
        monkeypatch.setitem(sys.modules, name, result)
        return result

    def event(name: str, **changes: bool) -> Mock:
        def invoke(*args: Any, **kwargs: Any) -> None:
            events.append(name)
            for key, value in changes.items():
                setattr(state, key, value)

        return Mock(side_effect=invoke)

    npu = SimpleNamespace(
        device_count=Mock(return_value=1),
        is_available=Mock(return_value=True),
        is_initialized=Mock(return_value=False),
        get_soc_version=Mock(return_value=220),
        get_device_name=Mock(return_value="Ascend910B"),
        get_device_properties=Mock(
            return_value=SimpleNamespace(uuid="device-0", total_memory=1024)
        ),
        set_device=event("set_device"),
        manual_seed_all=Mock(),
        empty_cache=event("empty_cache"),
        synchronize=Mock(),
        reset_peak_memory_stats=Mock(),
        max_memory_allocated=Mock(return_value=128),
        memory_stats=Mock(
            return_value={
                "allocated_bytes.all.peak": 128,
                "allocated_bytes.all.current": 64,
            }
        ),
        mem_get_info=Mock(return_value=(1024, 2048)),
        memory_reserved=Mock(return_value=256),
    )

    class Device(tuple[str | int | None, ...]):
        def __new__(cls, kind: str, index: int | None = None) -> Self:
            if ":" in kind:
                kind, ordinal = kind.split(":", 1)
                index = int(ordinal)
            return super().__new__(cls, (kind, index))

        @property
        def type(self) -> str:
            return str(self[0])

        @property
        def index(self) -> int | None:  # type: ignore[override]
            return self[1] if isinstance(self[1], int) else None

        def __enter__(self) -> Self:
            return self

        def __exit__(self, *args: object) -> None:
            return None

    @contextmanager
    def inference_mode() -> Iterator[None]:
        yield

    torch = module(
        "torch",
        inference_mode=inference_mode,
        __version__=f"{compat.SUPPORTED_NPU_TORCH_VERSION}+vendor",
        npu=npu,
        accelerator=SimpleNamespace(
            empty_cache=event("native_empty_cache"),
            current_accelerator=Mock(return_value=SimpleNamespace(type="npu")),
        ),
        float16="fp16",
        bfloat16="bf16",
        float32="fp32",
        int32="int32",
        int64="int64",
        device=Device,
        distributed=SimpleNamespace(
            is_initialized=lambda: state.distributed,
            is_backend_available=Mock(return_value=True),
            get_backend=Mock(return_value="hccl"),
        ),
    )
    torch_npu = module("torch_npu", __version__=compat.SUPPORTED_TORCH_NPU_VERSION)
    cann = module("torch_npu.utils", get_cann_version=Mock(return_value="9.3.0"))
    vllm = module("vllm", __version__=f"{compat.SUPPORTED_VLLM_VERSION}+empty")

    @contextmanager
    def current_config(config: Any) -> Iterator[None]:
        events.append("config_enter")
        try:
            yield
        finally:
            events.append("config_exit")

    module(
        "vllm.config",
        CompilationMode=SimpleNamespace(NONE="none", VLLM_COMPILE="vllm_compile"),
        CUDAGraphMode=SimpleNamespace(NONE="none", PIECEWISE="piecewise"),
        set_current_vllm_config=current_config,
    )

    unset = object()
    module("vllm.config.utils", is_runtime_default=lambda value: value is unset)

    class Platform:
        @classmethod
        def logical_device_id_to_visible_device_id(cls, local_rank: int) -> int:
            return local_rank

    module(
        "vllm.platforms.interface",
        Platform=Platform,
        PlatformEnum=SimpleNamespace(OOT="OOT"),
        set_assigned_physical_gpu_ids=Mock(),
    )
    distributed = module(
        "vllm.distributed",
        init_distributed_environment=event("distributed", distributed=True),
        ensure_model_parallel_initialized=event("model_parallel"),
        destroy_model_parallel=event("destroy_model_parallel"),
        destroy_distributed_environment=event("destroy_distributed", distributed=False),
    )
    snapshot = SimpleNamespace()

    @contextmanager
    def device_memory_profiler(device: Any) -> Iterator[SimpleNamespace]:
        yield SimpleNamespace(consumed_memory=128)

    memory = module(
        "vllm.utils.mem_utils",
        MemorySnapshot=Mock(return_value=snapshot),
        DeviceMemoryProfiler=device_memory_profiler,
    )
    seed = module(
        "vllm.utils.torch_utils",
        set_random_seed=event("seed"),
        set_default_torch_dtype=lambda dtype: nullcontext(),
    )
    utils = module("vllm.v1.worker.utils", request_memory=Mock(return_value=512))
    workspace = module(
        "vllm.v1.worker.workspace",
        init_workspace_manager=event("workspace", workspace=True),
        is_workspace_manager_initialized=lambda: state.workspace,
        reset_workspace_manager=event("reset_workspace", workspace=False),
    )
    model = Mock()
    model.eval.return_value = model
    from vllm_ascend_native import ops

    register_ops = event("register_ops")
    monkeypatch.setattr(ops, "register_model_ops", register_ops)

    def create_model(**kwargs: Any) -> Any:
        events.append("create_model")
        return model

    native_loader = SimpleNamespace(
        create_model=Mock(side_effect=create_model), load_weights=Mock()
    )
    loader = module(
        "vllm.model_executor.model_loader", get_model_loader=Mock(return_value=native_loader)
    )
    postprocess = module(
        "vllm.model_executor.model_loader.utils", process_weights_after_loading=Mock()
    )

    class WorkerBase:
        def __init__(
            self, config: Any, local_rank: int, rank: int, init_method: str, is_driver_worker: bool
        ) -> None:
            from vllm_ascend_native.platform import AscendPlatform

            self.vllm_config = config
            self.parallel_config = config.parallel_config
            self.model_config = config.model_config
            self.cache_config = config.cache_config
            self.local_rank = local_rank
            self.rank = rank
            self.distributed_init_method = init_method
            self.current_platform = AscendPlatform()
            self.device = None

    module(
        "vllm.v1.worker.worker_base",
        WorkerBase=WorkerBase,
        WorkerWrapperBase=type("WorkerWrapperBase", (), {}),
    )
    native_modules = (
        "vllm_ascend_native.attention.metadata",
        "vllm_ascend_native.attention.backend",
        "vllm_ascend_native.attention.kv_cache",
        "vllm_ascend_native.worker.model_runner",
        "vllm_ascend_native.platform",
        "vllm_ascend_native.runtime.runtime",
        "vllm_ascend_native.worker.worker",
        "vllm_ascend_native.worker.input_batch",
        "vllm_ascend_native.runtime.memory",
        "vllm_gr.platforms.npu.gr.runtime",
        "vllm_gr.platforms.npu.gr.worker",
    )
    for module_path in native_modules:
        parent, _, name = module_path.rpartition(".")
        package = importlib.import_module(parent)
        monkeypatch.delitem(sys.modules, module_path, raising=False)
        monkeypatch.delattr(package, name, raising=False)
    platform = importlib.import_module("vllm_ascend_native.platform")
    runtime = importlib.import_module("vllm_ascend_native.runtime.runtime")
    worker = importlib.import_module("vllm_ascend_native.worker.worker")
    config = SimpleNamespace(
        additional_config={},
        parallel_config=SimpleNamespace(
            tensor_parallel_size=1,
            pipeline_parallel_size=1,
            data_parallel_size=1,
            prefill_context_parallel_size=1,
            decode_context_parallel_size=1,
            enable_expert_parallel=False,
            worker_cls="auto",
            assigned_physical_gpu_ids=None,
        ),
        compilation_config=SimpleNamespace(
            mode=unset, backend="eager", cudagraph_mode=unset, static_forward_context={}
        ),
        model_config=SimpleNamespace(
            seed=123,
            hf_config=SimpleNamespace(model_type="qwen3"),
            dtype=torch.bfloat16,
            quantization=None,
        ),
        cache_config=SimpleNamespace(block_size=None, user_specified_block_size=False),
        scheduler_config=SimpleNamespace(enable_chunked_prefill=False),
        load_config=LoadConfig(),
    )
    yield SimpleNamespace(
        torch=torch,
        torch_npu=torch_npu,
        cann=cann,
        vllm=vllm,
        npu=npu,
        platform=platform.AscendPlatform,
        runtime=runtime,
        gr_runtime=importlib.import_module("vllm_gr.platforms.npu.gr.runtime"),
        worker=worker.AscendWorker,
        config=config,
        distributed=distributed,
        memory=memory,
        utils=utils,
        workspace=workspace,
        loader=loader,
        native_loader=native_loader,
        register_ops=register_ops,
        postprocess=postprocess,
        seed=seed,
        snapshot=snapshot,
        model=model,
        events=events,
        state=state,
    )
    if forced_before is None:
        os.environ.pop("OPS_REC_FORCE_BUILD_VER", None)
    else:
        os.environ["OPS_REC_FORCE_BUILD_VER"] = forced_before
    # A first import in the worker can bind the Torch double in shared
    # constraint scoring. Leave pre-existing modules for real-tensor tests.
    for key in sys.modules.keys() - before_imports:
        if key == "vllm_gr.constraints" or key.startswith("vllm_gr.constraints."):
            loaded = sys.modules.pop(key)
            owner, _, attr = key.rpartition(".")
            package_owner = sys.modules.get(owner)
            if package_owner is not None and vars(package_owner).get(attr) is loaded:
                delattr(package_owner, attr)
    for module_path in native_modules:
        parent, _, name = module_path.rpartition(".")
        package = importlib.import_module(parent)
        sys.modules.pop(module_path, None)
        if hasattr(package, name):
            delattr(package, name)


def test_registration_and_platform_operations(
    native: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    from vllm_gr.platforms.npu import register

    monkeypatch.delenv("VLLM_PLUGINS", raising=False)
    assert register() is None
    monkeypatch.setenv("VLLM_PLUGINS", "vllm_gr,vllm_gr_ascend")
    assert register() == "vllm_ascend_native.platform.AscendPlatform"
    native.npu.device_count.return_value = 0
    assert register() is None
    monkeypatch.setitem(sys.modules, "torch_npu", None)
    assert register() is None
    native.npu.set_device.assert_not_called()
    platform = native.platform
    platform.import_kernels()
    from vllm_ascend_native import ops

    layers = ModuleType("vllm_ascend_native.ops.layers")
    setattr(layers, "IR_PROVIDER", "gr_ascend")
    monkeypatch.setitem(sys.modules, "vllm_ascend_native.ops.layers", layers)
    monkeypatch.setattr(ops, "layers", layers, raising=False)
    qkv_fusion = ModuleType("vllm_ascend_native.compilation.qkv_fusion")
    monkeypatch.setitem(sys.modules, "vllm_ascend_native.compilation.qkv_fusion", qkv_fusion)
    monkeypatch.setattr(
        importlib.import_module("vllm_ascend_native.compilation"),
        "qkv_fusion",
        qkv_fusion,
        raising=False,
    )
    platform.import_ir_kernels()
    assert (platform._enum, platform.device_type, platform.dispatch_key, platform.dist_backend) == (
        "OOT",
        "npu",
        "PrivateUse1",
        "hccl",
    )
    assert platform.get_device_name() == "Ascend910B"
    assert platform.get_device_uuid() == "device-0"
    with pytest.raises(NotImplementedError, match="initialized runtime"):
        platform.get_device_total_memory()
    native.npu.is_initialized.return_value = True
    assert platform.get_device_total_memory() == 1024
    assert platform.get_current_memory_usage() == 128
    platform.manual_seed_all(123)
    native.npu.manual_seed_all.assert_called_once_with(123)
    platform.check_if_supports_dtype(native.torch.float16)
    with pytest.raises(ValueError, match="FP16 and BF16"):
        platform.check_if_supports_dtype(native.torch.float32)


def test_platform_config(native: SimpleNamespace) -> None:
    platform = native.platform
    platform.apply_config_platform_defaults(native.config)
    for worker_cls in (
        "auto",
        "vllm_gr.platforms.npu.worker.AscendWorker",
        "vllm_gr.platforms.npu.backend.worker.worker.AscendWorker",
        "vllm_ascend_native.worker.worker.AscendWorker",
    ):
        native.config.parallel_config.worker_cls = worker_cls
        platform.check_and_update_config(native.config)
        assert (
            native.config.parallel_config.worker_cls
            == "vllm_ascend_native.worker.worker.AscendWorker"
        )
    for old in (
        "vllm_gr.v1.worker.npu.worker.AscendGRWorker",
        "vllm_ascend.worker.worker.NPUWorker",
        "vllm_gr_ascend.worker.Worker",
    ):
        native.config.parallel_config.worker_cls = old
        with pytest.raises(ValueError, match="Legacy Ascend worker_cls"):
            platform.check_and_update_config(native.config)
    native.config.parallel_config.worker_cls = "external.Worker"
    platform.check_and_update_config(native.config)
    assert native.config.parallel_config.worker_cls == "external.Worker"
    native.config.compilation_config.cudagraph_mode = "full"
    with pytest.raises(ValueError, match="native CUDA graphs"):
        platform.check_and_update_config(native.config)


@pytest.mark.parametrize("value", ["0", "false", "off"])  # type: ignore[misc]
def test_native_platform_and_worker_reject_v1(
    native: SimpleNamespace, monkeypatch: pytest.MonkeyPatch, value: str
) -> None:
    monkeypatch.setenv("VLLM_USE_V2_MODEL_RUNNER", value)
    native.platform.apply_config_platform_defaults(native.config)
    with pytest.raises(ValueError, match="requires ModelRunner V2"):
        native.platform.check_and_update_config(native.config)
    with pytest.raises(ValueError, match="requires ModelRunner V2"):
        make_worker(native)


def test_native_runner_config_cannot_select_v1(
    native: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("VLLM_USE_V2_MODEL_RUNNER", raising=False)
    native.config.use_v2_model_runner = False
    native.platform.apply_config_platform_defaults(native.config)
    with pytest.raises(ValueError, match="requires ModelRunner V2"):
        native.platform.check_and_update_config(native.config)


@pytest.mark.parametrize(  # type: ignore[misc]
    "field,value",
    [
        ("tensor_parallel_size", 2),
        ("pipeline_parallel_size", 2),
        ("data_parallel_size", 2),
        ("prefill_context_parallel_size", 2),
        ("decode_context_parallel_size", 2),
        ("enable_expert_parallel", True),
    ],
)
def test_unsupported_parallelism(native: SimpleNamespace, field: str, value: int | bool) -> None:
    native.platform.apply_config_platform_defaults(native.config)
    setattr(native.config.parallel_config, field, value)
    with pytest.raises(ValueError, match="single-rank"):
        native.platform.check_and_update_config(native.config)


@pytest.mark.parametrize(  # type: ignore[misc]
    "package,version,message",
    [
        ("vllm", "0.30.0", f"vLLM {compat.SUPPORTED_VLLM_VERSION}"),
        ("torch", "2.10.0", f"Torch {compat.SUPPORTED_NPU_TORCH_VERSION}"),
        ("torch_npu", "2.10.0.post7", f"torch-npu {compat.SUPPORTED_TORCH_NPU_VERSION}"),
    ],
)
def test_incompatible_versions(
    native: SimpleNamespace, package: str, version: str, message: str
) -> None:
    getattr(native, package).__version__ = version
    with pytest.raises(RuntimeError, match=message):
        native.gr_runtime.check_runtime()


def test_public_runtime_versions_ignore_only_local_builds() -> None:
    expected = "2.13.0.post1+dev20261216"
    assert compat.matches_public_version(expected, expected)
    assert compat.matches_public_version("2.13.0.post1+cpu", expected)
    assert not compat.matches_public_version("2.13.0.post2", expected)
    assert not compat.matches_public_version("invalid", expected)


def test_runtime_checks_cann_npu_and_hccl(native: SimpleNamespace) -> None:
    native.gr_runtime.check_runtime()
    native.cann.get_cann_version.return_value = "9.3.0_build"
    assert native.gr_runtime.check_runtime()["cann"] == "9.3.0_build"
    native.cann.get_cann_version.return_value = None
    with pytest.raises(RuntimeError, match="CANN 9.3.0"):
        native.gr_runtime.check_runtime()
    native.cann.get_cann_version.return_value = "8.5.1"
    with pytest.raises(RuntimeError, match="CANN 9.3.0"):
        native.gr_runtime.check_runtime()
    native.cann.get_cann_version.return_value = "9.3.0"
    native.npu.is_available.return_value = False
    with pytest.raises(RuntimeError, match="No Ascend NPU"):
        native.gr_runtime.check_runtime()
    native.npu.is_available.return_value = True
    native.torch.distributed.is_backend_available.return_value = False
    with pytest.raises(RuntimeError, match="HCCL"):
        native.gr_runtime.check_runtime()


def make_worker(native: SimpleNamespace, rank: int = 0) -> Any:
    return native.worker(native.config, 0, rank, "tcp://127.0.0.1:10001", True)


def test_npu_allocator_cleanup_compat_is_device_scoped_and_idempotent(
    native: SimpleNamespace,
) -> None:
    original = native.torch.accelerator.empty_cache
    assert native.runtime.install_npu_allocator_compat()
    assert not native.runtime.install_npu_allocator_compat()
    native.torch.accelerator.empty_cache()
    native.npu.empty_cache.assert_called_once_with()
    original.assert_not_called()
    native.torch.accelerator.current_accelerator.return_value = SimpleNamespace(type="cuda")
    native.torch.accelerator.empty_cache()
    original.assert_called_once_with()


def test_worker_startup_transport_and_readiness_rpc(
    native: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    from vllm_gr.platforms.npu.gr.worker import AscendGRWorker

    worker = AscendGRWorker(native.config, 0, 0, "local")
    # Avoid native plugin discovery while the fixture replaces vllm modules.
    monkeypatch.setitem(
        vars(sys.modules["vllm_gr.platforms"]), "current_gr_platform", worker.current_platform
    )
    assert worker._pp_transport is None
    with pytest.raises(RuntimeError, match="GR ModelRunner before serving"):
        worker.get_gr_worker_readiness()


def test_worker_lifecycle_and_model_loading(native: SimpleNamespace) -> None:
    worker = make_worker(native)
    worker.init_device()
    try:
        native.distributed.init_distributed_environment.assert_called_once_with(
            world_size=1,
            rank=0,
            distributed_init_method="tcp://127.0.0.1:10001",
            local_rank=0,
            backend="hccl",
        )
        native.distributed.ensure_model_parallel_initialized.assert_called_once_with(
            1,
            1,
            1,
            1,
            backend="hccl",
        )
        native.npu.set_device.assert_called_once_with(("npu", 0))
        native.seed.set_random_seed.assert_called_once_with(123)
        native.memory.MemorySnapshot.assert_called_once_with(device=("npu", 0), auto_measure=False)
        native.utils.request_memory.assert_called_once_with(
            native.snapshot, native.config.cache_config
        )
        native.workspace.init_workspace_manager.assert_called_once_with(("npu", 0), num_ubatches=1)
        assert native.events.index("model_parallel") < native.events.index("workspace")
        assert native.state.distributed and native.state.workspace
        assert worker.requested_memory == 512
        native.config.load_config.device = "npu"
        worker.load_model(load_dummy_weights=True)
        assert worker.get_model() is native.model
        assert worker.get_supported_tasks() == ("generate",)
        native.native_loader.create_model.assert_called_once_with(
            vllm_config=native.config, model_config=native.config.model_config
        )
        native.native_loader.load_weights.assert_called_once_with(
            native.model, native.config.model_config
        )
        native.postprocess.process_weights_after_loading.assert_called_once_with(
            native.model, native.config.model_config, ("npu", 0)
        )
        assert native.loader.get_model_loader.call_args.args[0].load_format == "dummy"
        assert native.config.load_config.load_format == "auto"
        native.register_ops.assert_called_once_with(unquantized_moe=False)
        assert native.events.index("register_ops") < native.events.index("create_model")
        assert native.events[-3:] == ["empty_cache", "empty_cache", "config_exit"]
    finally:
        worker.shutdown()
    assert native.events[-4:] == [
        "reset_workspace",
        "destroy_model_parallel",
        "destroy_distributed",
        "empty_cache",
    ]
    assert not native.state.distributed and not native.state.workspace
    assert worker.device is None and worker.model_runner is None
    worker.shutdown()
    native.workspace.reset_workspace_manager.assert_called_once()


@pytest.mark.parametrize("device", ["cpu", "npu:1"])  # type: ignore[misc]
def test_load_model_rejects_non_worker_device(native: SimpleNamespace, device: str) -> None:
    worker = make_worker(native)
    worker.init_device()
    native.config.load_config.device = device
    with pytest.raises(ValueError, match="requires the Worker device"):
        worker.load_model()
    native.loader.get_model_loader.assert_not_called()
    native.register_ops.assert_not_called()
    assert worker.device is None


def test_worker_memory_cleanup_and_device_sync(native: SimpleNamespace) -> None:
    worker = make_worker(native)
    worker.synchronize_device()
    native.npu.synchronize.assert_not_called()
    worker.init_device()
    try:
        worker.synchronize_device()
        native.npu.synchronize.assert_called_once_with(("npu", 0))
        worker.cache_config.kv_cache_memory_bytes = 128
        worker.model_runner.profile_run = event = Mock()
        native.npu.empty_cache.reset_mock()
        assert worker.determine_available_memory() == 128
        event.assert_called_once_with()
        native.npu.empty_cache.assert_called_once_with()
    finally:
        worker.shutdown()


@pytest.mark.parametrize(  # type: ignore[misc]
    "step", ["distributed", "model_parallel", "workspace", "runner", "load_model"]
)
def test_partial_startup_rolls_back(
    native: SimpleNamespace, monkeypatch: pytest.MonkeyPatch, step: str
) -> None:
    worker = make_worker(native)

    def fail_after(partial: Callable[[], Any] | None = None) -> Callable[..., Any]:
        def fail(*args: Any, **kwargs: Any) -> None:
            if partial is not None:
                partial(*args, **kwargs)
            raise RuntimeError("startup failed")

        return fail

    if step == "distributed":
        init = native.distributed.init_distributed_environment
        init.side_effect = fail_after(init.side_effect)
    elif step == "model_parallel":
        native.distributed.ensure_model_parallel_initialized.side_effect = fail_after()
    elif step == "workspace":
        init = native.workspace.init_workspace_manager
        init.side_effect = fail_after(init.side_effect)
    elif step == "runner":
        monkeypatch.setattr(worker, "_make_model_runner", fail_after())
    else:
        native.native_loader.load_weights.side_effect = fail_after()

    with pytest.raises(RuntimeError, match="startup failed"):
        worker.init_device()
        worker.load_model()
    assert not native.state.distributed and not native.state.workspace
    assert worker.device is None and worker.model_runner is None
    native.distributed.destroy_model_parallel.assert_called_once()
    native.distributed.destroy_distributed_environment.assert_called_once()
    if step in ("workspace", "runner", "load_model"):
        native.workspace.reset_workspace_manager.assert_called_once()
    worker.shutdown()
    native.distributed.destroy_distributed_environment.assert_called_once()


@pytest.mark.parametrize("failure", ["create_model", "load_weights"])  # type: ignore[misc]
def test_model_load_retry_with_same_config(native: SimpleNamespace, failure: str) -> None:
    context = native.config.compilation_config.static_forward_context
    unrelated = object()
    context["unrelated"] = unrelated
    name = "model.layers.0.self_attn.attn"

    def create_model(**kwargs: Any) -> Any:
        registrations = kwargs["vllm_config"].compilation_config.static_forward_context
        if name in registrations:
            raise ValueError(f"Duplicate layer name: {name}")
        registrations[name] = object()
        if failure == "create_model":
            raise RuntimeError("model load failed")
        return native.model

    native.native_loader.create_model.side_effect = create_model
    if failure == "load_weights":
        native.native_loader.load_weights.side_effect = RuntimeError("model load failed")

    worker = make_worker(native)
    worker.init_device()
    with pytest.raises(RuntimeError, match="model load failed"):
        worker.load_model()
    assert worker.model_runner is None
    assert context == {"unrelated": unrelated}

    failure = ""
    native.native_loader.load_weights.side_effect = None
    worker = make_worker(native)
    worker.init_device()
    try:
        worker.load_model()
        assert worker.get_model() is native.model
        assert name in context
    finally:
        worker.shutdown()
    assert context == {"unrelated": unrelated}


def test_worker_does_not_initialize_without_hccl(native: SimpleNamespace) -> None:
    native.torch.distributed.is_backend_available.return_value = False
    with pytest.raises(RuntimeError, match="HCCL"):
        make_worker(native).init_device()
    native.distributed.init_distributed_environment.assert_not_called()
    native.npu.set_device.assert_not_called()


def test_worker_rejects_wrong_rank_and_soc(native: SimpleNamespace) -> None:
    with pytest.raises(ValueError, match="rank 0"):
        make_worker(native, rank=1).init_device()
    native.npu.get_soc_version.return_value = 250
    with pytest.raises(RuntimeError, match="does not support SoC 250"):
        make_worker(native).init_device()
    native.distributed.init_distributed_environment.assert_not_called()


@pytest.mark.parametrize(  # type: ignore[misc]
    ("built_soc", "soc", "accepted"),
    [
        ("ascend910b", 220, True),
        ("ascend910b", 260, False),
        ("ascend950", 260, True),
        ("ascend950", 220, False),
    ],
)
def test_runtime_checks_soc_against_the_image_build_target(
    native: SimpleNamespace,
    monkeypatch: pytest.MonkeyPatch,
    built_soc: str,
    soc: int,
    accepted: bool,
) -> None:
    monkeypatch.setenv("OPS_REC_BUILT_SOC", built_soc)
    os.environ["OPS_REC_FORCE_BUILD_VER"] = built_soc
    native.npu.get_soc_version.return_value = soc
    assert native.runtime.is_a2_soc(soc) is (soc == 220)
    if accepted:
        native.runtime.check_device()
    else:
        with pytest.raises(RuntimeError, match=f"built for {built_soc} but the bound SoC is {soc}"):
            native.runtime.check_device()
    assert os.environ["OPS_REC_FORCE_BUILD_VER"] == built_soc


@pytest.mark.parametrize("soc", [220, 260])  # type: ignore[misc]
def test_runtime_accepts_either_soc_without_a_build_target(
    native: SimpleNamespace, monkeypatch: pytest.MonkeyPatch, soc: int
) -> None:
    native.npu.get_soc_version.return_value = soc
    # The runtime assigns this key, and ``native`` restores what it found at
    # teardown. A monkeypatch record taken in between would delete the key
    # again when pytest undoes it after that restoration, so that a following
    # module would not see the value the image exported.
    os.environ["OPS_REC_FORCE_BUILD_VER"] = "ascend950"
    monkeypatch.setenv("SOC_VERSION", "Ascend950DT_9572")
    monkeypatch.delitem(sys.modules, "ops_rec", raising=False)

    native.runtime.check_device()

    expected = "atlas_a2" if soc == 220 else "atlas_950"
    assert os.environ["OPS_REC_FORCE_BUILD_VER"] == expected

    wheel = ModuleType("ops_rec")
    wheel.__dict__["_variant"] = expected
    monkeypatch.setitem(sys.modules, "ops_rec", wheel)
    native.runtime.check_device()


@pytest.mark.parametrize("soc, family", [(220, "atlas_a2"), (260, "atlas_950")])  # type: ignore[misc]
def test_runtime_preserves_the_probed_family_for_a_child_import(
    native: SimpleNamespace, tmp_path: Path, soc: int, family: str
) -> None:
    # A custom module may accept only the canonical names used by the installer.
    (tmp_path / "ops_rec.py").write_text(
        "import os\n"
        "_variant = os.environ['OPS_REC_FORCE_BUILD_VER']\n"
        "if _variant not in ('atlas_a2', 'atlas_950'):\n"
        "    raise ImportError(_variant)\n",
        encoding="utf-8",
    )
    native.npu.get_soc_version.return_value = soc
    os.environ["OPS_REC_FORCE_BUILD_VER"] = family
    native.runtime.check_device()
    selected = subprocess.check_output(
        [sys.executable, "-E", "-S", "-c", "import ops_rec; print(ops_rec._variant)"],
        cwd=tmp_path,
        text=True,
    )
    assert selected.strip() == family


@pytest.fixture  # type: ignore[misc]
def inherited_forced_chip(inherited: str | None) -> Iterator[None]:
    """Stand in for a host that exports, or does not export, the forced chip.

    The test requests this fixture before ``native``, so it is set up first
    and torn down last: the check below sees what the ``native`` teardown
    left behind.
    """
    original = os.environ.get("OPS_REC_FORCE_BUILD_VER")
    if inherited is None:
        os.environ.pop("OPS_REC_FORCE_BUILD_VER", None)
    else:
        os.environ["OPS_REC_FORCE_BUILD_VER"] = inherited
    try:
        yield
        assert os.environ.get("OPS_REC_FORCE_BUILD_VER") == inherited
    finally:
        if original is None:
            os.environ.pop("OPS_REC_FORCE_BUILD_VER", None)
        else:
            os.environ["OPS_REC_FORCE_BUILD_VER"] = original


@pytest.mark.parametrize("inherited", [None, "ascend950"])  # type: ignore[misc]
def test_native_restores_the_forced_chip_variable_after_the_test(
    inherited_forced_chip: None, native: SimpleNamespace, inherited: str | None
) -> None:
    # The runtime assigns the variable for the chip it bound; the fixture
    # puts back the state it found, including an absent key.
    native.runtime.check_device()
    assert os.environ["OPS_REC_FORCE_BUILD_VER"] == "atlas_a2"


@pytest.mark.parametrize(  # type: ignore[misc]
    ("soc", "selected", "expected"),
    [(220, "atlas_950", "atlas_a2"), (260, "atlas_a2", "atlas_950")],
)
def test_runtime_rejects_a_loaded_ops_rec_variant_for_another_soc(
    native: SimpleNamespace,
    monkeypatch: pytest.MonkeyPatch,
    soc: int,
    selected: str,
    expected: str,
) -> None:
    native.npu.get_soc_version.return_value = soc
    wheel = ModuleType("ops_rec")
    wheel.__dict__["_variant"] = selected
    monkeypatch.setitem(sys.modules, "ops_rec", wheel)
    # A complete registration namespace cannot make the wrong adapter valid.
    native.torch.ops = SimpleNamespace(
        ops_rec=SimpleNamespace(
            **{
                name: Mock()
                for name in (
                    "cache_unshared_kv",
                    "x_attention",
                    "select_unshared_kv",
                    "beam_search_group",
                    "beam_search_rec_final_select",
                    "rec_constrained_topk",
                )
            }
        )
    )

    with pytest.raises(
        RuntimeError,
        match=f"ops_rec selected {selected}.*SoC {soc}.*{expected}",
    ):
        native.runtime.check_device()


def test_worker_rejects_gloo_fallback(native: SimpleNamespace) -> None:
    native.torch.distributed.get_backend.return_value = "gloo"
    with pytest.raises(RuntimeError, match="did not select HCCL"):
        make_worker(native).init_device()
    native.distributed.ensure_model_parallel_initialized.assert_not_called()
    assert not native.state.distributed


def test_platform_selects_native_eager_attention(
    native: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    backend = type(
        "AscendAttentionBackend",
        (),
        {"__module__": "vllm_ascend_native.attention.backend"},
    )
    monkeypatch.setitem(
        sys.modules,
        "vllm_ascend_native.attention.backend",
        SimpleNamespace(AscendAttentionBackend=backend),
    )
    selector = SimpleNamespace(use_non_causal=False)
    assert native.platform.get_attn_backend_cls(None, selector) == (
        "vllm_ascend_native.attention.backend.AscendAttentionBackend"
    )
    with pytest.raises(ValueError, match="Unsupported Ascend Attention backend"):
        native.platform.get_attn_backend_cls(SimpleNamespace(name="CUDA"), selector)
    selector.use_non_causal = True
    with pytest.raises(ValueError, match="non-causal attention"):
        native.platform.get_attn_backend_cls(None, selector)


@pytest.mark.parametrize("mode", ["none", "vllm_compile"])  # type: ignore[misc]
def test_model_construction_with_ascend_backend(
    native: SimpleNamespace, monkeypatch: pytest.MonkeyPatch, mode: str
) -> None:
    construction = Mock(return_value=nullcontext())
    monkeypatch.setitem(
        sys.modules,
        "vllm_ascend_native.compilation.compiler",
        SimpleNamespace(jit_model_construction=construction),
    )
    worker = make_worker(native)
    worker.init_device()
    compilation = native.config.compilation_config
    compilation.mode = mode
    compilation.backend = native.platform.get_compile_backend()
    try:
        worker.load_model()
        if mode == "none":
            construction.assert_not_called()
        else:
            construction.assert_called_once_with(compilation)
    finally:
        worker.shutdown()
