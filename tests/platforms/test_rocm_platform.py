# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Contracts for the built-in ROCm GR platform (host-only; no AMD hardware needed)."""

import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch

from tests.helpers.native_platform import native_platform
from tests.helpers.paths import REPO_ROOT
from tests.helpers.rocm_platform import RocmGRPlatform
from vllm_gr.platforms import compat

pytestmark = [pytest.mark.cpu_test, pytest.mark.l1]


def test_rocm_probe_matches_only_the_native_rocm_platform(monkeypatch: pytest.MonkeyPatch) -> None:
    import vllm.platforms

    from vllm_gr.platforms import cuda_platform_plugin, rocm_platform_plugin

    path = "vllm_gr.platforms.rocm.platform.RocmGRPlatform"
    monkeypatch.setattr(vllm.platforms, "current_platform", native_platform("ROCM", "cuda"))
    assert rocm_platform_plugin() == path
    assert cuda_platform_plugin() is None
    monkeypatch.setattr(vllm.platforms, "current_platform", native_platform("CUDA", "cuda"))
    assert rocm_platform_plugin() is None
    assert cuda_platform_plugin() is not None


def test_rocm_probe_ignores_platforms_without_is_rocm(monkeypatch: pytest.MonkeyPatch) -> None:
    import vllm.platforms

    from vllm_gr.platforms import rocm_platform_plugin

    monkeypatch.setattr(
        vllm.platforms,
        "current_platform",
        SimpleNamespace(device_type="cuda", is_cuda=lambda: True),
    )
    assert rocm_platform_plugin() is None


def test_rocm_is_a_builtin_platform(monkeypatch: pytest.MonkeyPatch) -> None:
    import vllm.platforms

    from vllm_gr.platforms import get_current_gr_platform

    monkeypatch.setattr(vllm.platforms, "current_platform", native_platform("ROCM", "cuda"))
    selected = get_current_gr_platform()
    assert type(selected) is RocmGRPlatform
    assert selected.backend_id == "rocm"


def test_rocm_reuses_the_cuda_worker_and_constraints() -> None:
    from vllm_gr.platforms.cuda.platform import CudaGRPlatform

    rocm = RocmGRPlatform()
    assert rocm.get_gr_worker_cls() == CudaGRPlatform().get_gr_worker_cls()
    assert rocm.canonical_constraint_backend == "cuda"


def test_rocm_declares_its_beam_attention() -> None:
    from vllm.utils.import_utils import resolve_obj_by_qualname

    from vllm_gr.platforms.cuda.platform import CudaGRPlatform
    from vllm_gr.v1.attention.backends.cuda.beam_attn import CudaBeamAttentionBackend

    rocm = RocmGRPlatform()
    backend = resolve_obj_by_qualname(RocmGRPlatform.beam_attention_backend_cls)
    assert issubclass(backend, CudaBeamAttentionBackend) and backend is not CudaBeamAttentionBackend
    assert CudaGRPlatform.beam_attention_backend_cls != RocmGRPlatform.beam_attention_backend_cls
    impl = object.__new__(backend.get_impl_cls())
    assert impl._ops.__name__ == "vllm_gr.platforms.rocm.attention"
    assert impl._ops.get_flash_attn_version.__module__ == impl._ops.__name__
    assert not rocm.supports_short_suffix_attention
    assert CudaGRPlatform().supports_short_suffix_attention


@pytest.mark.parametrize(  # type: ignore[misc]
    "options,available,reason",
    [
        pytest.param({}, True, None, id="no-cuda-capability"),
        pytest.param({"block_size": 16}, True, "block_size not supported", id="block-size"),
        pytest.param({"dtype": torch.float32}, True, "dtype not supported", id="dtype"),
        pytest.param(
            {"kv_cache_dtype": "fp8"}, True, "kv_cache_dtype not supported", id="kv-dtype"
        ),
        pytest.param({"has_sink": True}, True, "attention sinks not supported", id="sinks"),
        pytest.param(
            {"use_batch_invariant": True},
            True,
            "batch invariance not supported",
            id="batch-invariance",
        ),
        pytest.param({}, False, "No FlashAttention varlen support", id="missing-flash-attention"),
    ],
)
def test_rocm_selected_backend_validates_its_own_capabilities(
    monkeypatch: pytest.MonkeyPatch,
    options: dict[str, Any],
    available: bool,
    reason: str | None,
) -> None:
    """The GR selector honors ROCm declarations instead of CUDA's inherited defaults."""
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.v1.attention.backends.registry import AttentionBackendEnum
    from vllm.v1.attention.selector import AttentionSelectorConfig

    from vllm_gr.config import GRAttentionBackend, GRConfig
    from vllm_gr.platforms.rocm import attention

    monkeypatch.setattr(
        RocmGRPlatform, "get_device_capability", classmethod(lambda cls, device_id=0: None)
    )
    monkeypatch.setattr(attention, "is_available", lambda: available)
    config = VllmConfig()
    GRConfig(attention_backend=GRAttentionBackend.CUSTOM).write_to_vllm_config(config)
    geometry = AttentionSelectorConfig(128, torch.bfloat16, "auto", 128)._replace(**options)

    with set_current_vllm_config(config):
        if reason is None:
            assert (
                RocmGRPlatform.get_attn_backend_cls(AttentionBackendEnum.CUSTOM, geometry)
                == RocmGRPlatform.beam_attention_backend_cls
            )
        else:
            with pytest.raises(ValueError, match=reason):
                RocmGRPlatform.get_attn_backend_cls(AttentionBackendEnum.CUSTOM, geometry)


def test_rocm_takes_the_shared_gr_defaults_that_cuda_uses() -> None:
    from vllm_gr.platforms.cuda.platform import CudaGRPlatform

    rocm, cuda = RocmGRPlatform(), CudaGRPlatform()
    # vLLM 0.34 has only ModelRunner V2, so ROCm declares no runner default.
    assert RocmGRPlatform.default_use_v2_model_runner is None
    assert rocm.get_gr_worker_cls() == cuda.get_gr_worker_cls()
    for name in (
        "canonical_constraint_backend",
        "default_worker_decision",
        "supports_unconstrained",
        "supports_dynamic_width",
    ):
        assert getattr(rocm, name) == getattr(cuda, name), name


def test_rocm_platform_loads_without_the_native_cuda_platform() -> None:
    """A build without vLLM's CUDA extension must still import the ROCm GR platform."""
    code = """
import sys

import vllm.platforms
from vllm.platforms.interface import Platform

# Fix the native platform first: on an NVIDIA host vLLM would otherwise detect CUDA while
# the import below is blocked, and fail for a reason unrelated to the GR platform.
vllm.platforms._current_platform = Platform()

# Importing vllm.platforms.cuda fails like it does without the CUDA extension.
sys.modules["vllm.platforms.cuda"] = None

from tests.helpers.rocm_platform import RocmGRPlatform

platform = RocmGRPlatform()
assert platform.get_gr_worker_cls().endswith("CudaGRWorker")
assert platform.canonical_constraint_backend == "cuda"
assert "vllm_gr.platforms.cuda.platform" not in sys.modules
"""
    subprocess.run(
        [sys.executable, "-c", code], cwd=REPO_ROOT, check=True, capture_output=True, text=True
    )


def _config(prefix_policy: str) -> Any:
    from vllm_gr.config.models import DeploymentOptions, GRConfig

    config = SimpleNamespace(additional_config={}, compilation_config=None)
    GRConfig(
        beam_max_width=128, deployment=DeploymentOptions(prefix_policy=prefix_policy)
    ).write_to_vllm_config(config)
    return config


def test_prefix_policy_auto_is_rejected_on_rocm() -> None:
    rocm = RocmGRPlatform()
    rocm.check_and_update_gr_config(_config("off"))
    with pytest.raises(ValueError, match=r"prefix_policy='auto' is not supported on ROCm.*'off'"):
        rocm.check_and_update_gr_config(_config("auto"))


@pytest.mark.parametrize(
    ("installed", "accepted"),
    [
        ("0.36.0+rocm101", True),
        ("0.36+rocm101", False),
        ("0.36.0", True),
        ("0.36.0rc0", False),
        ("0.36.0rc2+rocm101", False),
        ("0.34.0", False),
        ("0.30.0", False),
        ("0.34.1", False),
    ],
)  # type: ignore[misc]
def test_rocm_environment_check_accepts_only_the_pinned_release(
    monkeypatch: pytest.MonkeyPatch, installed: str, accepted: bool
) -> None:
    monkeypatch.setattr(compat, "installed_version", lambda name: installed)
    platform = RocmGRPlatform()
    if accepted:
        assert platform.check_environment() == {"vllm": installed, "platform": "rocm"}
    else:
        with pytest.raises(RuntimeError, match="Unsupported vllm version"):
            platform.check_environment()


def test_shared_attention_code_has_no_rocm_branches() -> None:
    """ROCm differences belong to the ROCm platform package, not to shared GPU code."""
    shared = [
        *Path(REPO_ROOT, "vllm_gr/v1/attention/backends").glob("**/*.py"),
        Path(REPO_ROOT, "vllm_gr/v1/worker/gr_context.py"),
        Path(REPO_ROOT, "vllm_gr/utils/accelerator.py"),
    ]
    markers = ("is_rocm", "platforms.rocm", "rocm_flash_attn")
    offenders = [
        path.name
        for path in shared
        if any(marker in path.read_text(encoding="utf-8") for marker in markers)
    ]
    assert offenders == []
