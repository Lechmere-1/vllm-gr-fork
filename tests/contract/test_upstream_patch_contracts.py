# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
# mypy: ignore-errors

from __future__ import annotations

import inspect
from pathlib import Path

import pytest
import regex as re
import yaml

from tests.helpers.ascend_platform import AscendGRPlatform
from tests.helpers.native_platform import native_platform


def _parameter_names(callable_obj: object) -> list[str]:
    return list(inspect.signature(callable_obj).parameters)


def test_patch_inventories_are_aligned_and_complete() -> None:
    inventory = yaml.safe_load(Path("docs/design/patch_inventory.yaml").read_text(encoding="utf-8"))
    patches = inventory["patches"]
    patch_ids = [patch["id"] for patch in patches]
    required_fields = {
        "owner",
        "scope",
        "backend_id",
        "installer",
        "activation",
        "validator_or_test",
        "process_roles",
        "removal_condition",
    }

    assert len(patch_ids) == len(set(patch_ids))
    assert all(re.fullmatch(r"GR-PATCH-\d{3}", patch_id) for patch_id in patch_ids)
    assert all(required_fields <= patch.keys() for patch in patches)

    runtime_inventory = Path("docs/design/runtime_patch_inventory.md").read_text(encoding="utf-8")
    runtime_ids = re.findall(r"^### (GR-PATCH-\d{3})", runtime_inventory, re.MULTILINE)
    assert runtime_ids == patch_ids
    for patch in patches:
        section = runtime_inventory.split(f"### {patch['id']}", 1)[1].split("\n### ", 1)[0]
        backend_id = patch["backend_id"] or "null"
        assert f"Scope: `{patch['scope']}`; backend ID: `{backend_id}`" in section


class _SyntheticAscendPlatform(AscendGRPlatform.native_platform_type):
    pass


@pytest.mark.l1
@pytest.mark.parametrize("backend_id", ["cuda", "ascend"])
def test_common_and_selected_platform_patch_ownership_is_unique(
    monkeypatch: pytest.MonkeyPatch, backend_id: str
) -> None:
    import vllm.platforms

    from vllm_gr.patch import CORE_PATCH_IDS
    from vllm_gr.platforms import get_current_gr_platform

    inventory = yaml.safe_load(Path("docs/design/patch_inventory.yaml").read_text(encoding="utf-8"))
    patches = inventory["patches"]
    assert all(
        (p["scope"] == "core" and p["backend_id"] is None)
        or (p["scope"] == "backend" and p["backend_id"] in {"cuda", "ascend"})
        for p in patches
    )
    platforms = {
        "cuda": native_platform("CUDA", "cuda"),
        "ascend": _SyntheticAscendPlatform(),
    }
    monkeypatch.setattr(vllm.platforms, "current_platform", platforms[backend_id])
    assert get_current_gr_platform().backend_id == backend_id
    core_ids = {p["id"] for p in patches if p["scope"] == "core"}
    backend_ids = {p["id"] for p in patches if p["backend_id"] == backend_id}
    assert set(CORE_PATCH_IDS) == core_ids
    # Ownership is documented where the retained compatibility hook is installed.
    # Platform selection no longer carries a second list of patch identifiers.
    assert core_ids.isdisjoint(backend_ids)
    for item in patches:
        for path in item["owner"].split(", "):
            if " and " not in path and path.startswith("vllm_gr/") and path.endswith(".py"):
                assert Path(path).is_file(), path


def test_engine_core_method_contracts() -> None:
    from vllm.v1.engine.core import EngineCoreProc

    assert hasattr(EngineCoreProc, "process_input_sockets")
    assert hasattr(EngineCoreProc, "run_engine_core")

    process_params = _parameter_names(EngineCoreProc.process_input_sockets)
    assert process_params[0] == "self"

    run_signature = inspect.signature(EngineCoreProc.run_engine_core)
    assert run_signature.parameters["dp_rank"].default == 0
    assert run_signature.parameters["local_dp_rank"].default == 0


@pytest.mark.l1
def test_core_hot_update_utility_contracts(monkeypatch: pytest.MonkeyPatch) -> None:
    from concurrent.futures import Future
    from unittest.mock import Mock

    from vllm.v1.engine.core import EngineCoreProc

    from vllm_gr.v1.engine import hot_update

    assert _parameter_names(EngineCoreProc.pause_scheduler) == ["self", "mode", "clear_cache"]
    assert _parameter_names(EngineCoreProc.resume_scheduler) == ["self"]

    class Core(EngineCoreProc):
        pass

    native_pause, native_resume = Core.pause_scheduler, Core.resume_scheduler
    hot_update.install_core_hot_update_hooks(Core)
    installed = {
        name: getattr(Core, name) for name in ("service_status", "pause", "resume", "reload_trie")
    }
    hot_update.install_core_hot_update_hooks(Core)
    assert all(getattr(Core, name) is method for name, method in installed.items())
    assert Core.pause_scheduler is native_pause and Core.resume_scheduler is native_resume

    core = object.__new__(Core)
    pending = Future()
    native_pause_call = Mock(return_value=pending)
    native_resume_call = Mock()
    monkeypatch.setattr(core, "pause_scheduler", native_pause_call)
    monkeypatch.setattr(core, "resume_scheduler", native_resume_call)
    assert core.pause() is pending
    native_pause_call.assert_called_once_with(mode="wait", clear_cache=True)
    assert not pending.done()
    pending.set_result(None)
    assert core.resume() == {"ok": True}
    native_resume_call.assert_called_once_with()


def test_scheduler_contracts() -> None:
    from vllm.v1.core.sched.output import SchedulerOutput
    from vllm.v1.core.sched.scheduler import Scheduler

    assert _parameter_names(Scheduler.schedule) == ["self", "throttle_prefills"]
    assert inspect.signature(Scheduler.schedule).parameters["throttle_prefills"].default is False
    assert not hasattr(SchedulerOutput, "__slots__")


def test_engine_args_descriptor_contracts() -> None:
    from vllm.engine.arg_utils import AsyncEngineArgs, EngineArgs

    from vllm_gr.engine.arg_utils import (
        create_engine_config,
        patch_create_engine_config,
    )

    patch_create_engine_config()
    assert EngineArgs.create_engine_config is create_engine_config
    for method in (
        EngineArgs.__init__,
        AsyncEngineArgs.__init__,
        EngineArgs.add_cli_args,
        EngineArgs.from_cli_args,
    ):
        assert method.__module__ == "vllm.engine.arg_utils"
    assert isinstance(inspect.getattr_static(EngineArgs, "add_cli_args"), staticmethod)
    assert EngineArgs.add_cli_args is object.__new__(EngineArgs).add_cli_args
    assert isinstance(inspect.getattr_static(EngineArgs, "from_cli_args"), classmethod)
    assert inspect.isfunction(inspect.getattr_static(EngineArgs, "create_engine_config"))


def test_attention_selector_contracts() -> None:
    from vllm.v1.attention.backends.registry import (
        AttentionBackendEnum,
        register_backend,
    )
    from vllm.v1.attention.selector import _cached_get_attn_backend

    assert _parameter_names(_cached_get_attn_backend) == [
        "backend",
        "attn_selector_config",
        "num_heads",
    ]
    assert AttentionBackendEnum.CUSTOM is not None
    assert callable(register_backend)


def test_gpu_model_runner_private_method_contracts() -> None:
    from vllm.v1.worker.gpu_model_runner import GPUModelRunner

    assert _parameter_names(GPUModelRunner._may_reorder_batch) == ["self", "scheduler_output"]
    assert _parameter_names(GPUModelRunner._prepare_inputs) == [
        "self",
        "scheduler_output",
        "num_scheduled_tokens",
    ]
    assert _parameter_names(GPUModelRunner._bookkeeping_sync) == [
        "self",
        "scheduler_output",
        "sampler_output",
        "logits",
        "hidden_states",
        "num_scheduled_tokens",
    ]


pytestmark = pytest.mark.cpu_test
