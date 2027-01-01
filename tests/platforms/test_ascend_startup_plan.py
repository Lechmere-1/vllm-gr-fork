# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Exercise native startup-plan hashing and persistence with resolved Ascend geometry."""

import json
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import pytest
import torch
from transformers import Qwen2Config
from vllm.config import CacheConfig, ModelConfig, SchedulerConfig, VllmConfig
from vllm.config.device import DeviceConfig
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager
from vllm.v1.kv_cache_interface import AttentionSpec
from vllm.v1.worker import startup_plan

from vllm_ascend_native.worker import worker
from vllm_ascend_native.worker.model_runner import AscendModelRunner
from vllm_gr.config import GRConfig
from vllm_gr.config.models import DeploymentOptions
from vllm_gr.config.parser import ASCEND_KV_PLAN_KEY
from vllm_gr.platforms.npu.gr.graph import build_graph_manager
from vllm_gr.platforms.npu.gr.worker import AscendGRWorker

pytestmark = [pytest.mark.l1, pytest.mark.cpu_test]
MIB = 1 << 20


@pytest.fixture  # type: ignore[misc]
def boot(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Any:
    monkeypatch.setattr(startup_plan.envs, "VLLM_ENABLE_STARTUP_PLAN", True)
    monkeypatch.setattr(startup_plan.envs, "VLLM_CACHE_ROOT", str(tmp_path))
    monkeypatch.setattr(
        startup_plan,
        "current_platform",
        SimpleNamespace(
            get_device_name=lambda: "Ascend 910B1",
            get_device_total_memory=lambda: 64 << 30,
            get_device_capability=lambda: None,
        ),
    )
    monkeypatch.setattr(worker, "profile_non_kv_memory", Mock(return_value=100 * MIB))
    npu = Mock()
    npu.mem_get_info.return_value = (0, 0)
    monkeypatch.setattr(torch, "npu", npu, raising=False)
    model_dir = tmp_path / "model"
    Qwen2Config(
        architectures=["Qwen2ForCausalLM"],
        hidden_size=32,
        num_attention_heads=2,
        num_key_value_heads=1,
        num_hidden_layers=1,
        intermediate_size=64,
    ).save_pretrained(model_dir)
    model = ModelConfig(
        model=str(model_dir), max_model_len=256, dtype="float16", skip_tokenizer_init=True
    )

    def new(
        max_length: int = 256,
        explicit: int | None = None,
        free: int = 900 * MIB,
        prefill: bool = True,
        block_size: int = 128,
        constrained: bool = False,
    ) -> Any:
        config = VllmConfig(
            device_config=DeviceConfig(device="cpu"),
            scheduler_config=SchedulerConfig.default_factory(
                max_model_len=max_length,
                max_num_batched_tokens=512,
                max_num_seqs=2,
                enable_chunked_prefill=False,
            ),
        )
        config.model_config = deepcopy(model)
        config.model_config.max_model_len = max_length
        config.cache_config = CacheConfig(block_size=128, kv_cache_memory_bytes=explicit)
        config.cache_config.kv_cache_layout = "LBNHC"
        gr = GRConfig(
            beam_max_width=8,
            beam_max_decode_steps=3,
            beam_graph_enabled=False,
            deployment=DeploymentOptions(
                beam_batch_sizes=(1, 2),
                prefill_graph_enabled=prefill,
                prefill_token_buckets=(128, 256, 512),
                npu_bsnd_capture_specs="128,1" if prefill else "",
            ),
        )
        gr.write_to_vllm_config(config)
        layer = SimpleNamespace(kv_cache=None)
        layer.bind_kv_cache = lambda value: setattr(layer, "kv_cache", value)
        config.compilation_config.static_forward_context["layer"] = layer
        spec = AttentionSpec(
            block_size=block_size, num_kv_heads=1, head_size=128, dtype=torch.float16
        )
        runner = Mock(
            _startup_repeat_routes=None,
            offline_prefill=False,
            offline_gmm=False,
            vllm_config=config,
            device=torch.device("cpu"),
            kv_cache=None,
            constraint_backend=Mock() if constrained else None,
        )
        runner.get_kv_cache_layer_configs.return_value = {
            "layer": FullAttentionManager.layer_config(spec)
        }
        runner.postprocessing_memory_bytes.return_value = 32
        runner.beam_execution.suffix_memory_bytes.return_value = 50 * MIB
        graph = runner.graph_manager = build_graph_manager(runner, gr, {})
        graph._capture_graphs = Mock()
        runner.graph_reserved_bytes.side_effect = lambda: AscendModelRunner.graph_reserved_bytes(
            runner
        )
        instance: Any = object.__new__(AscendGRWorker)
        instance.vllm_config = config
        instance.cache_config = config.cache_config
        instance.parallel_config = config.parallel_config
        instance.device, instance.rank = runner.device, 0
        instance.requested_memory = 700 * MIB
        instance.init_snapshot = SimpleNamespace(free_memory=free)
        instance.model_runner = runner
        instance._kv_budget, instance._save_kv_plan = None, False
        return instance

    return new


def test_completed_plan_reuses_final_budget(boot: Any, tmp_path: Path) -> None:
    cold = boot()
    graph = cold.model_runner.graph_manager
    expected = 550 * MIB - 6 * 65536
    assert graph.extra_blocks == 6
    assert "offline_prefill" not in graph.startup_plan_factors()
    assert "offline_gmm" not in graph.startup_plan_factors()
    assert cold.determine_available_memory() == cold.determine_available_memory() == expected
    graph._capture_graphs.assert_called_once()
    assert not list(tmp_path.glob("startup_plan/*.json"))
    cold.compile_or_warm_up_model()
    (path,) = tmp_path.glob("startup_plan/*.json")
    assert json.loads(path.read_text())["kv_cache_memory_bytes"] == expected
    warm = boot()
    assert warm.determine_available_memory() == expected
    warm.model_runner.profile_run.assert_called_once()
    warm.model_runner.graph_reserved_bytes.assert_not_called()
    assert warm.cache_config.kv_cache_memory_bytes == expected
    assert (
        warm.vllm_config.additional_config[ASCEND_KV_PLAN_KEY]["graph"]
        == graph.startup_plan_factors()
    )


@pytest.mark.parametrize(  # type: ignore[misc]
    ("constrained", "legacy_policy"),
    [
        (False, None),
        (True, None),
        (True, "shared_window_fp32_v1"),
        (True, "shared_window_tiled_v2"),
        (True, "shared_window_all_stages_v3"),
        (True, "shared_window_all_stages_v4"),
        (True, "shared_window_max_k_v5"),
        (True, "shared_window_projection_v6"),
        (True, "shared_window_full_head_v7"),
        (True, "shared_window_prefill_v8"),
        (True, "shared_window_prefill_v9"),
        (True, "shared_window_routing_v10"),
        (True, "shared_window_routing_v11"),
        (True, "shared_window_terminal_v12"),
    ],
    ids=[
        "unconstrained",
        "prefix-only",
        "dense",
        "first-stage-only",
        "single-root",
        "scalar-k",
        "padded-only",
        "no-full-head",
        "decode-sized-prefill",
        "prefill-sized-decode",
        "single-route",
        "selection-without-sort",
        "sort-without-terminal-selection",
        "terminal-without-packing",
    ],
)
def test_shared_window_scorer_only_invalidates_constrained_plans(
    boot: Any,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    constrained: bool,
    legacy_policy: str | None,
) -> None:
    legacy = boot(constrained=constrained)
    old_budget = legacy.determine_available_memory()
    # Persist a budget from an earlier scoring or profiling policy.
    factors = legacy.vllm_config.additional_config[ASCEND_KV_PLAN_KEY]
    if legacy_policy is None:
        factors.pop("constraint_scorer_memory_policy", None)
    else:
        factors["constraint_scorer_memory_policy"] = legacy_policy
    legacy.compile_or_warm_up_model()
    (legacy_plan,) = tmp_path.glob("startup_plan/*.json")
    assert json.loads(legacy_plan.read_text())["kv_cache_memory_bytes"] == old_budget

    profile = Mock(return_value=164 * MIB)
    monkeypatch.setattr(worker, "profile_non_kv_memory", profile)
    current = boot(constrained=constrained)
    budget = current.determine_available_memory()
    current_factors = current.vllm_config.additional_config[ASCEND_KV_PLAN_KEY]
    if not constrained:
        assert "constraint_scorer_memory_policy" not in current_factors
        assert budget == old_budget
        profile.assert_not_called()
        return

    assert current_factors["constraint_scorer_memory_policy"] == "shared_window_packing_v13"
    assert budget == old_budget - 64 * MIB
    profile.assert_called_once()
    current.compile_or_warm_up_model()
    assert len(list(tmp_path.glob("startup_plan/*.json"))) == 2

    profile.reset_mock()
    warm = boot(constrained=True)
    assert warm.determine_available_memory() == budget
    warm.model_runner.profile_run.assert_called_once()
    profile.assert_not_called()


@pytest.mark.parametrize("version", [6, 7])  # type: ignore[misc]
def test_old_tuple_rejected(boot: Any, version: int) -> None:
    old = boot()
    old.vllm_config.additional_config[ASCEND_KV_PLAN_KEY] = (version, 2)
    startup_plan.maybe_save_startup_plan(old, 123)
    startup_plan.maybe_apply_startup_plan(old)
    assert old.cache_config.kv_cache_memory_bytes == 123
    current = boot()
    current.vllm_config.additional_config[ASCEND_KV_PLAN_KEY] = (version, 2)
    assert current.determine_available_memory() != 123
    current.model_runner.graph_reserved_bytes.assert_called_once()


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("buckets", (128, 512)),
        ("bsnd_specs", ()),
        ("decode_shapes", ((1, 8),)),
        ("piecewise_shape", (1, 8)),
        ("extra_blocks", 7),
        ("max_batch", 1),
        ("max_kvlen", 128),
        ("cols", 3),
        ("options", {"policy": 1}),
        ("requested_memory", 700 * MIB + 1),
        ("suffix", 50 * MIB + 1),
        ("workspace", 33),
        ("free", 900 * MIB - 1),
    ],
)  # type: ignore[misc]
def test_changed_plan_or_lower_free_memory_reprofiles(boot: Any, field: str, value: Any) -> None:
    cold = boot()
    cold.determine_available_memory()
    cold.compile_or_warm_up_model()
    changed = boot()
    runner = changed.model_runner
    if field == "free":
        changed.init_snapshot.free_memory = value
    elif field == "requested_memory":
        changed.requested_memory = value
    elif field == "suffix":
        runner.beam_execution.suffix_memory_bytes.return_value = value
    elif field == "workspace":
        runner.postprocessing_memory_bytes.return_value = value
    else:
        setattr(runner.graph_manager, field, value)
    changed.determine_available_memory()
    runner.graph_reserved_bytes.assert_called_once()
    assert changed.cache_config.kv_cache_memory_bytes is None


def test_explicit_budget_bypasses_plan_and_profiling(
    boot: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    lookup = Mock(side_effect=AssertionError("unexpected lookup"))
    monkeypatch.setattr(startup_plan, "_load_plan", lookup)
    w = boot(explicit=512 * MIB)
    assert w.determine_available_memory() == 512 * MIB
    w.model_runner.profile_run.assert_called_once()
    w.model_runner.graph_reserved_bytes.assert_not_called()
    assert ASCEND_KV_PLAN_KEY not in w.vllm_config.additional_config
    lookup.assert_not_called()


def test_failed_profile_does_not_persist(boot: Any, tmp_path: Path) -> None:
    w = boot()
    w.model_runner.graph_manager._capture_graphs.side_effect = RuntimeError("probe failed")
    with pytest.raises(RuntimeError, match="probe failed"):
        w.determine_available_memory()
    assert w.cache_config.kv_cache_memory_bytes is None and w.model_runner.kv_cache is None
    assert not w._save_kv_plan and not list(tmp_path.glob("startup_plan/*.json"))


@pytest.mark.parametrize(("length", "cols", "extra"), [(127, 1, 4), (128, 1, 4), (129, 2, 5)])  # type: ignore[misc]
def test_ascend_block_boundary(boot: Any, length: int, cols: int, extra: int) -> None:
    w = boot(max_length=length)
    graph = w.model_runner.graph_manager
    assert (graph.cols, graph.extra_blocks) == (cols, extra)
    assert w.model_runner.graph_reserved_bytes() == extra * 65536
    assert boot(prefill=False).model_runner.graph_reserved_bytes() == 0


def test_invalid_page_size_rejected(boot: Any) -> None:
    with pytest.raises(NotImplementedError, match="128-token"):
        boot(block_size=64).determine_available_memory()


def test_prefill_capture_uses_group_order_and_workspace_lifetime(boot: Any) -> None:
    from vllm_ascend_native.graph.manager import AscendGraphManager

    graph = boot().model_runner.graph_manager
    graph._capture_prefill = Mock()
    for _ in range(2):
        AscendGraphManager._capture_graphs(graph)
        graph.close()
    calls = graph._capture_prefill.call_args_list
    assert [c.args for c in calls] == [
        ("BSND", 128, 1),
        ("TND", 512, 2),
        ("TND", 256, 2),
        ("TND", 128, 2),
    ] * 2
    for i in (0, 4):
        assert not calls[i].kwargs
        assert all(
            c.kwargs["shared_workspaces"] is calls[i + 1].kwargs["shared_workspaces"]
            for c in calls[i + 2 : i + 4]
        )
    assert calls[1].kwargs["shared_workspaces"] is not calls[5].kwargs["shared_workspaces"]
