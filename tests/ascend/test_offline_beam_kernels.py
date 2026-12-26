# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""First-slot KV reorder eligibility for fixed-width, in-process Ascend graphs."""

from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch


@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.cpu_test  # type: ignore[misc]
def test_offline_beam_kernel_scope(monkeypatch: pytest.MonkeyPatch) -> None:
    from vllm import envs

    from vllm_gr.config import GRConfig
    from vllm_gr.config.models import (
        ConstraintConfig,
        ConstraintMode,
        ConstraintTableSpec,
        DeploymentOptions,
    )
    from vllm_gr.platforms.npu.runtime import use_offline_beam_kernels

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
    fixed = DeploymentOptions(beam_width=(128,) * 3, candidate_width=(128,) * 3)
    gr = GRConfig(
        deployment=fixed,
        beam_graph_enabled=True,
        constraint=ConstraintConfig(ConstraintMode.TABLE, table),
    )
    hf = SimpleNamespace(model_type="qwen3", hidden_size=2048, intermediate_size=6144)
    config = SimpleNamespace(
        model_config=SimpleNamespace(
            hf_config=hf, dtype=torch.bfloat16, quantization=None, enforce_eager=False
        ),
        parallel_config=SimpleNamespace(world_size=1),
        lora_config=None,
        speculative_config=None,
        additional_config={},
    )
    gr.write_to_vllm_config(config)
    assert use_offline_beam_kernels(config)
    for obj, name, value in (
        (config, "model_config", None),
        (hf, "model_type", "qwen2"),
        (config, "lora_config", object()),
        (config, "speculative_config", object()),
        (hf, "hidden_size", 1024),
        (hf, "intermediate_size", 12288),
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
