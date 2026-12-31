# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Keep device and model selection outside shared scheduling and worker lifecycles."""

import ast
import os
import subprocess
import sys
from importlib.util import resolve_name
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

pytestmark = [pytest.mark.cpu_test, pytest.mark.l1]

_ROOT = Path(__file__).resolve().parents[2] / "vllm_gr"
_ASCEND = _ROOT.parent / "vllm_ascend_native"


_VENDORS = {"cuda", "npu", "ascend", "musa", "mlu", "rocm"}
_SELECTORS = {
    "npu_decode_execution",
    "cuda_backend",
    "model_type",
    "qwen3",
    "qwen3_moe",
    "onerec",
    "is_cuda",
    "is_npu",
}


def test_shared_runtime_does_not_select_models_or_devices() -> None:
    runtime = _ROOT / "v1"
    paths = [*(runtime / "engine").rglob("*.py"), *(runtime / "core").rglob("*.py")]
    paths.extend(
        runtime / "worker" / f"{name}.py"
        for name in (
            "runner",
            "model_runner_patch",
            "hot_update",
            "readiness",
            "prefill_graph_common",
        )
    )
    violations = []
    for path in paths:
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.ImportFrom):
                names = [node.module or "", *(alias.name for alias in node.names)]
            elif isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            elif isinstance(node, ast.Attribute):
                names = [node.attr.lower()]
            elif isinstance(node, ast.Constant) and isinstance(node.value, str):
                names = [node.value.lower()]
            else:
                continue
            for name in names:
                if (
                    _VENDORS.intersection(name.split("."))
                    or name in _SELECTORS
                    or name.startswith("vllm.model_executor.models.")
                ):
                    line = getattr(node, "lineno", 0)
                    violations.append(f"{path.relative_to(_ROOT)}:{line}: {name}")
    assert not violations, violations


def test_model_features_do_not_name_backends() -> None:
    from vllm_gr.models import ModelFeatures, ProjectionCapabilities

    for features in (ModelFeatures, ProjectionCapabilities):
        for field in features._fields:
            assert field.split("_")[0] not in _VENDORS


def test_native_ascend_backend_does_not_import_gr_adapter() -> None:
    assert (_ASCEND / "worker" / "worker.py").is_file()
    violations = []
    for path in _ASCEND.rglob("*.py"):
        package = ".".join(path.parent.relative_to(_ROOT.parent).parts)
        tree = ast.parse(path.read_text(encoding="utf-8"))
        loaders = {"__import__", "import_module"}
        loaders.update(
            alias.asname
            for node in ast.walk(tree)
            if isinstance(node, ast.ImportFrom) and node.module in {"importlib", "builtins"}
            for alias in node.names
            if alias.name in loaders and alias.asname
        )
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                base = resolve_name("." * node.level + (node.module or ""), package)
                names = [f"{base}.{alias.name}" for alias in node.names]
            elif isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            elif isinstance(node, ast.Call) and (
                (isinstance(node.func, ast.Name) and node.func.id in loaders)
                or (isinstance(node.func, ast.Attribute) and node.func.attr in loaders)
            ):
                args = node.args[:1] + [kw.value for kw in node.keywords if kw.arg == "name"]
                names = [
                    arg.value
                    for arg in args
                    if isinstance(arg, ast.Constant) and isinstance(arg.value, str)
                ]
            else:
                continue
            for name in names:
                if name.split(".")[0] == "vllm_gr":
                    line = getattr(node, "lineno", 0)
                    violations.append(f"{path.relative_to(_ASCEND)}:{line}: {name}")
    assert not violations, violations


def test_native_ascend_runners_import_without_gr_adapter(tmp_path: Path) -> None:
    # Expose only the native package from this checkout, keeping the runtime's
    # own import paths. Block editable and installed GR copies as well.
    (tmp_path / _ASCEND.name).symlink_to(_ASCEND, target_is_directory=True)
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import sys
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

native = Path("vllm_ascend_native").resolve()
sys.path[:] = [p for p in sys.path if Path(p).resolve() != native.parent]
sys.path.insert(0, str(Path.cwd()))
sys.modules["vllm_gr"] = None

import torch
from vllm_ascend_native.worker import async_output, model_runner, worker

assert Path(worker.__file__).resolve().is_relative_to(native)
# Exercise the actual startup and cleanup stack on CPU with device services
# and distributed calls stubbed out.
worker.torch = SimpleNamespace(
    device=lambda *args: torch.device("cpu"),
    npu=Mock(),
    distributed=Mock(is_initialized=lambda: False, get_backend=lambda: "hccl"),
)
worker.set_current_vllm_config = lambda config: nullcontext()
worker.is_workspace_manager_initialized = lambda: False
for name in (
    "check_runtime", "check_device", "install_npu_allocator_compat", "set_random_seed",
    "init_distributed_environment", "ensure_model_parallel_initialized",
    "destroy_distributed_environment", "destroy_model_parallel",
    "npu_memory_snapshot", "request_memory", "init_workspace_manager", "reset_workspace_manager",
):
    setattr(worker, name, Mock())

config = SimpleNamespace(additional_config={}, use_v2_model_runner=True)
with patch.object(worker.WorkerBase, "__init__", return_value=None):
    instance = worker.AscendWorker(config, 0, 0, "local")
instance.vllm_config = config
instance.parallel_config = SimpleNamespace(
    tensor_parallel_size=1, pipeline_parallel_size=1, data_parallel_size=1,
    prefill_context_parallel_size=1, decode_context_parallel_size=1,
    enable_expert_parallel=False, assigned_physical_gpu_ids=None,
)
instance.model_config = SimpleNamespace(seed=0)
instance.cache_config = Mock()
instance.rank = instance.local_rank = 0
instance.current_platform = Mock()
instance.distributed_init_method = "local"
instance.device = None
instance.init_device()
assert isinstance(instance.model_runner, model_runner.AscendModelRunner)
instance.shutdown()
instance.shutdown()
assert instance.model_runner is instance.device is None
worker.reset_workspace_manager.assert_called_once_with()
worker.destroy_distributed_environment.assert_called_once_with()
""",
        ],
        cwd=tmp_path,
        env={**os.environ, "VLLM_PLUGINS": ""},
        check=True,
    )


@pytest.mark.parametrize(  # type: ignore[misc]
    ("model_type", "architecture", "expected"),
    [
        ("qwen2", "Qwen2ForCausalLM", True),
        ("qwen2", "Qwen2ForRewardModel", False),
        ("qwen2", "Qwen2ForSequenceClassification", False),
        ("qwen2", None, False),
        ("unknown", "Qwen2ForCausalLM", False),
    ],
)
def test_qwen2_causal_lm_uses_resolved_architecture(
    model_type: str, architecture: str | None, expected: bool
) -> None:
    from vllm_ascend_native.models import is_qwen2_causal_lm

    # The checkpoint label alone cannot authorize a reward or scoring head.
    hf = SimpleNamespace(model_type=model_type, architectures=["Qwen2ForCausalLM"])
    config = SimpleNamespace(
        hf_config=hf, architecture=architecture, runner_type="generate", convert_type="none"
    )
    assert is_qwen2_causal_lm(config) is expected


@pytest.mark.parametrize(  # type: ignore[misc]
    ("checkpoint", "expected"),
    [
        ("Qwen2ForCausalLM", True),
        ("Qwen2ForRewardModel", False),
        ("Qwen2ForSequenceClassification", False),
        (None, False),
    ],
)
def test_qwen2_transformers_requires_causal_checkpoint(
    checkpoint: str | None, expected: bool
) -> None:
    from vllm_ascend_native.models import is_qwen2_causal_lm

    hf = SimpleNamespace(model_type="qwen2", architectures=[checkpoint] if checkpoint else None)
    config = SimpleNamespace(
        hf_config=hf,
        model_impl="transformers",
        architecture="TransformersForCausalLM",
        runner_type="generate",
        convert_type="none",
    )
    assert is_qwen2_causal_lm(config) is expected


def test_native_ascend_owns_model_admission() -> None:
    import torch

    from vllm_ascend_native.worker.model_runner import AscendModelRunner

    model = SimpleNamespace(hf_config=SimpleNamespace(), quantization=None, dtype=torch.bfloat16)
    config: Any = SimpleNamespace(model_config=model)
    runner = AscendModelRunner(config, torch.device("cpu"))
    for name in ("qwen3", "qwen3_moe"):
        model.hf_config.model_type = name
        runner._validate_model()
    model.hf_config.model_type = "unknown"
    with pytest.raises(NotImplementedError):
        runner._validate_model()
    model.hf_config.model_type = "qwen3"
    model.quantization = "awq"
    with pytest.raises(NotImplementedError):
        runner._validate_model()

    model.hf_config.model_type = "qwen2"
    model.quantization = None
    with pytest.raises(NotImplementedError):
        runner._validate_model()
    model.architecture = "Qwen2ForCausalLM"
    model.runner_type = "generate"
    model.convert_type = "none"
    model.dtype = torch.float32
    with pytest.raises(ValueError, match="FP16 or BF16"):
        runner._validate_model()
    model.dtype = torch.float16
    runner._validate_model()
