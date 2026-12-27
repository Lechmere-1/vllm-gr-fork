# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""First-slot KV reorder eligibility for fixed-width, in-process Ascend graphs."""

from dataclasses import replace
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock, patch

import pytest
import torch

from vllm_gr.config import GRConfig


def _offline_config(monkeypatch: pytest.MonkeyPatch) -> tuple[SimpleNamespace, GRConfig]:
    from vllm import envs

    from vllm_gr.config.models import (
        ConstraintConfig,
        ConstraintMode,
        ConstraintTableSpec,
        DeploymentOptions,
    )

    npu = SimpleNamespace(is_initialized=lambda: True, get_soc_version=lambda: 220)
    monkeypatch.setattr(torch, "npu", npu, raising=False)
    monkeypatch.setitem(vars(envs), "VLLM_ENABLE_V1_MULTIPROCESSING", False)
    table = ConstraintTableSpec(
        enabled=True,
        path="/tmp/table.safetensors",
        max_top_k=128,
        artifact_digest="sha256:" + "a" * 64,
        tokenizer_digest="sha256:" + "b" * 64,
    )
    fixed = DeploymentOptions(
        beam_width=(128,) * 3, candidate_width=(128,) * 3, prefill_graph_enabled=False
    )
    gr = GRConfig(
        deployment=fixed,
        beam_graph_enabled=True,
        constraint=ConstraintConfig(ConstraintMode.TABLE, table),
    )
    hf = SimpleNamespace(model_type="qwen3", hidden_size=2048, intermediate_size=6144)
    config = SimpleNamespace(
        model_config=SimpleNamespace(
            hf_config=hf,
            dtype=torch.bfloat16,
            quantization=None,
            enforce_eager=False,
            max_model_len=2048,
        ),
        parallel_config=SimpleNamespace(world_size=1),
        scheduler_config=SimpleNamespace(max_num_batched_tokens=2048, max_num_seqs=8),
        lora_config=None,
        speculative_config=None,
        additional_config={},
    )
    gr.write_to_vllm_config(config)
    return config, gr


@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.cpu_test  # type: ignore[misc]
@pytest.mark.parametrize(  # type: ignore[misc]
    "field,value",
    [("intermediate_size", 12288), ("hidden_size", 1024), ("model_type", "qwen3_moe")],
)
def test_first_slot_does_not_depend_on_ffn_or_model_name(
    monkeypatch: pytest.MonkeyPatch, field: str, value: int | str
) -> None:
    from vllm_gr.platforms.npu.runtime import use_offline_beam_kernels
    from vllm_gr.v1.engine import core_client

    config, _ = _offline_config(monkeypatch)
    monkeypatch.setattr(core_client, "building_gr_inproc_core", lambda: True)
    assert use_offline_beam_kernels(config)
    setattr(config.model_config.hf_config, field, value)
    assert use_offline_beam_kernels(config)


@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.cpu_test  # type: ignore[misc]
def test_offline_beam_kernel_scope(monkeypatch: pytest.MonkeyPatch) -> None:
    from vllm import envs

    from vllm_gr.platforms.npu.runtime import use_offline_beam_kernels
    from vllm_gr.v1.engine import core_client

    config, gr = _offline_config(monkeypatch)
    fixed = gr.deployment
    npu = torch.npu
    assert not use_offline_beam_kernels(config)
    monkeypatch.setattr(core_client, "building_gr_inproc_core", lambda: True)
    assert use_offline_beam_kernels(config)
    for obj, name, value in (
        (config, "model_config", None),
        (config, "lora_config", object()),
        (config, "speculative_config", object()),
        (config.model_config, "dtype", torch.float16),
        (config.model_config, "enforce_eager", True),
        (config.model_config, "quantization", "int8"),
        (config.parallel_config, "world_size", 2),
        (npu, "get_soc_version", lambda: 260),
        (npu, "is_initialized", lambda: False),
    ):
        with monkeypatch.context() as local:
            local.setattr(obj, name, value)
            assert not use_offline_beam_kernels(config)
    with monkeypatch.context() as local:
        local.setitem(vars(envs), "VLLM_ENABLE_V1_MULTIPROCESSING", True)
        assert not use_offline_beam_kernels(config)
    for variant in (
        replace(gr, beam_graph_enabled=False),
        replace(gr, npu_xllm_beam_decision=False),
        replace(gr, constraint=None),
        replace(gr, deployment=replace(fixed, beam_width=(128, 64, 128))),
        replace(gr, deployment=replace(fixed, candidate_width=(128, 64, 128))),
    ):
        variant.write_to_vllm_config(config)
        assert not use_offline_beam_kernels(config)
    gr.write_to_vllm_config(config)
    assert use_offline_beam_kernels(config)


@pytest.mark.l2  # type: ignore[misc]
@pytest.mark.cpu_test  # type: ignore[misc]
@pytest.mark.parametrize("client", ["inproc", "sync_mp", "async_mp"])  # type: ignore[misc]
def test_actual_client_controls_first_slot_warmup(
    monkeypatch: pytest.MonkeyPatch, client: str
) -> None:
    from vllm.v1.engine import core_client as native

    from vllm_gr.platforms.npu.acl_graph import AscendGraphManager
    from vllm_gr.platforms.npu.ops import xllm_beam
    from vllm_gr.platforms.npu.runtime import use_offline_beam_kernels
    from vllm_gr.v1.engine import core_client, core_client_patch

    config, gr = _offline_config(monkeypatch)
    runner = SimpleNamespace(
        vllm_config=config,
        device=torch.device("cpu"),
        kv_cache=SimpleNamespace(
            caches={"a": torch.zeros(2, 1, 128, 8, 128, dtype=torch.bfloat16)}
        ),
    )
    managers: list[Any] = []

    def build(*args: Any, **kwargs: Any) -> Any:
        managers.append(AscendGraphManager(runner, gr, {}))
        return Mock()

    # All three factories see the same otherwise eligible configuration and
    # VLLM_ENABLE_V1_MULTIPROCESSING=0. Only the actual client mode differs.
    with (
        patch.object(core_client, "GREngineCore", side_effect=build),
        patch.object(native, "SyncMPClient", side_effect=build),
        patch.object(native.EngineCoreClient, "make_async_mp_client", side_effect=build),
    ):
        instance = core_client_patch._make_client(
            client != "inproc", client == "async_mp", config, Mock(), False
        )
        instance.shutdown()
    assert not use_offline_beam_kernels(config)
    (manager,) = managers
    if client == "inproc":
        assert manager.offline_beam
        return

    assert not manager.offline_beam
    warmup, ops = Mock(), Mock()
    monkeypatch.setattr(xllm_beam, "warmup_first_slot_reorder", warmup)
    monkeypatch.setattr(xllm_beam, "require_ops", lambda *_: ops)
    manager._capture = Mock()
    manager._capture_decode(1, 128)
    warmup.assert_not_called()
    bank = manager.decode[(1, 128)].suffix_bank
    assert not bank.first_slot_ready
    parents = torch.arange(128, dtype=torch.int32).reshape(1, 128)
    xllm_beam.reorder_xllm_suffix(bank, parents, parents + 1, decode_step=0)
    ops.select_unshared_kv.assert_called_once()


@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.cpu_test  # type: ignore[misc]
def test_failed_startup_clears_inproc_scope() -> None:
    from vllm_gr.v1.engine import core_client

    with (
        patch.object(core_client, "GREngineCore", side_effect=RuntimeError("startup failed")),
        pytest.raises(RuntimeError, match="startup failed"),
    ):
        core_client.GRInprocClient(Mock(), Mock(), False)
    assert not core_client.building_gr_inproc_core()
