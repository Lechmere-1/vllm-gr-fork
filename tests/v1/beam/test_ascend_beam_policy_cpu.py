# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Host-only checks for Beam policy selection and parent-state isolation."""

from collections.abc import Callable
from types import SimpleNamespace as NS
from typing import Literal, TypeVar

import pytest
import torch

from vllm_gr.config.execution import validate_gr_execution_runtime
from vllm_gr.platforms.npu.gr.beam.registry import resolve_beam_model
from vllm_gr.v1.beam.capabilities import BeamCapabilities, beam_capabilities

_Test = TypeVar("_Test", bound=Callable[..., None])
_parametrize: Callable[..., Callable[[_Test], _Test]] = pytest.mark.parametrize
_Fixture = TypeVar("_Fixture", bound=Callable[..., NS])
_fixture: Callable[[_Fixture], _Fixture] = pytest.fixture

pytestmark = [pytest.mark.cpu_test, pytest.mark.l1]


@_fixture
def config(monkeypatch: pytest.MonkeyPatch) -> NS:
    def capabilities(config: NS) -> BeamCapabilities | None:
        spec = resolve_beam_model(config)
        return spec.capabilities if spec else None

    platform = NS(get_beam_capabilities=capabilities)
    monkeypatch.setattr("vllm_gr.platforms.get_current_gr_platform", lambda **kwargs: platform)

    text = NS(model_type="qwen3_5_text", hidden_size=1024, num_hidden_layers=24)
    hf = NS(model_type="qwen3_5", text_config=text, gr_qwen3_5_dense=True)
    return NS(
        model_config=NS(hf_config=hf, is_hybrid=True, is_multimodal_model=True),
        parallel_config=NS(world_size=1, enable_expert_parallel=False),
        scheduler_config=NS(async_scheduling=True),
        device_config=NS(device_type="npu"),
        cache_config=NS(enable_prefix_caching=False),
    )


def test_hybrid_beam_geometry_uses_text_config(config: NS) -> None:
    from vllm_gr.platforms.npu.gr.platform import AscendGRPlatform

    hf = config.model_config.hf_config
    hf.text_config.num_key_value_heads = 2
    hf.text_config.head_dim = 256
    platform = AscendGRPlatform()
    assert platform.beam_kv_geometry(config) == (2, 256)
    assert platform.get_managed_attention_head_size(config) == 256
    del hf.gr_qwen3_5_dense
    hf.num_key_value_heads, hf.head_dim = 8, 128
    assert platform.beam_kv_geometry(config) == (8, 128)
    assert platform.get_managed_attention_head_size(config) is None


def test_worker_owned_history_has_no_native_pages(config: NS) -> None:
    from vllm_gr.v1.beam.batch_contracts import GRAdmissionError
    from vllm_gr.v1.core.sched.beam_async_scheduler import _first_prefill_cache_pins

    scheduler = NS(
        vllm_config=config,
        kv_cache_manager=NS(num_kv_cache_groups=0, enable_caching=False),
        requests={"r": NS(num_prompt_tokens=128)},
        running=[],
        scheduler_config=NS(max_num_batched_tokens=128),
    )
    owner = NS(request_ids=["r"], user_kv=None, max_decode_steps=3)
    assert _first_prefill_cache_pins(scheduler, owner, None) == ()
    scheduler.running.append(object())
    assert _first_prefill_cache_pins(scheduler, owner, None) is None
    del config.model_config.hf_config.gr_qwen3_5_dense
    with pytest.raises(GRAdmissionError, match="exactly one"):
        _first_prefill_cache_pins(scheduler, owner, None)


def test_default_preserves_uniform_decoder(config: NS) -> None:
    del config.model_config.hf_config.gr_qwen3_5_dense
    assert resolve_beam_model(config) is None
    assert beam_capabilities(config) == BeamCapabilities()
    with pytest.raises(ValueError, match="uniform text decoder"):
        validate_gr_execution_runtime(config)
    config.model_config = NS()
    validate_gr_execution_runtime(config)


@_parametrize(
    ("path", "value"),
    [
        ("model_config.hf_config.gr_qwen3_5_dense", False),
        ("model_config.hf_config.gr_qwen3_5_dense", "false"),
        ("model_config.hf_config.model_type", "other"),
        ("model_config.hf_config.text_config.hidden_size", 2048),
        ("model_config.hf_config.text_config.num_hidden_layers", 32),
        ("model_config.is_encoder_decoder", True),
        ("parallel_config.enable_expert_parallel", True),
        ("parallel_config.world_size", 4),
        ("device_config.device_type", "cuda"),
        ("cache_config.enable_prefix_caching", True),
    ],
)
def test_unsupported_config_keeps_native_checks(config: NS, path: str, value: object) -> None:
    node = config
    *fields, key = path.split(".")
    for field in fields:
        node = getattr(node, field)
    setattr(node, key, value)
    assert resolve_beam_model(config) is None
    with pytest.raises(ValueError, match="uniform text decoder"):
        validate_gr_execution_runtime(config)


def test_hybrid_policy_does_not_relax_other_checks(config: NS) -> None:
    validate_gr_execution_runtime(config)
    caps = beam_capabilities(config)
    assert caps.supports_hybrid_text and caps.supports_hybrid_cache
    assert not caps.requires_beam_kv_allocation and not caps.supports_stage_projection
    config.model_config.quantization = "fp8"
    with pytest.raises(ValueError, match="quantization"):
        validate_gr_execution_runtime(config)
    config.parallel_config.tensor_parallel_size = 2
    with pytest.raises(ValueError, match="TP/PP"):
        validate_gr_execution_runtime(config)


def test_worker_history_isolation(config: NS) -> None:
    spec = resolve_beam_model(config)
    assert spec is not None
    first, second = spec.create_state(config), spec.create_state(config)
    assert first is not second
    first.prefill_tokens = 3
    parents = torch.tensor([2, 2, 0, 1])
    first.set_parents(torch.zeros_like(parents), parents)
    torch.testing.assert_close(first.parents, parents)
    assert second.parents is None
    with pytest.raises(RuntimeError, match="Prefill"):
        second.set_parents(None, None)


@_parametrize(
    "constrained,last,candidate_width,message",
    [
        (False, False, 128, "constrained"),
        (True, True, 128, "two Decode"),
        (True, False, 64, "fixed Beam"),
    ],
)
def test_bad_stage_does_not_initialize_history(
    config: NS, constrained: bool, last: bool, candidate_width: int, message: str
) -> None:
    spec = resolve_beam_model(config)
    assert spec is not None
    state = spec.create_state(config)
    view = NS(
        kind="prefill",
        batch_size=1,
        stage_index=0,
        beam_width=128,
        output_width=128,
        candidate_top_k=candidate_width,
        dynamic_beam_widths=None,
        num_prompt_tokens_by_request=(3,),
    )
    with (
        pytest.raises(ValueError, match=message),
        state.prepare_stage(
            NS(),
            NS(
                view=view,
                metadata=NS(is_last_stage=last, user_kv_plan=None),
                constrained=constrained,
            ),
            model=None,
            upload=None,
        ),
    ):
        pytest.fail("Invalid Beam inputs reached the model")
    assert state.prefill_tokens is None and state.parents is None


def test_backend_without_hybrid_support_keeps_native_policy(
    config: NS, monkeypatch: pytest.MonkeyPatch
) -> None:
    from vllm_gr.platforms.interface import GRPlatform

    class DefaultPlatform:
        get_beam_capabilities = GRPlatform.get_beam_capabilities

    platform = DefaultPlatform()
    monkeypatch.setattr("vllm_gr.platforms.get_current_gr_platform", lambda **kwargs: platform)
    assert beam_capabilities(config) == BeamCapabilities()
    with pytest.raises(ValueError, match="uniform text decoder"):
        validate_gr_execution_runtime(config)


def test_missing_config_does_not_probe_platform(monkeypatch: pytest.MonkeyPatch) -> None:
    def unexpected(**kwargs: object) -> None:
        pytest.fail("No platform discovery outside engine construction")

    monkeypatch.setattr("vllm_gr.platforms.get_current_gr_platform", unexpected)
    assert beam_capabilities(None) == BeamCapabilities()


def test_hybrid_cache_admission_is_opt_in(config: NS) -> None:
    from vllm_gr.v1.beam.batch_contracts import GRAdmissionError
    from vllm_gr.v1.core.sched.beam_async_scheduler import _first_prefill_cache_pins

    pool = NS(num_gpu_blocks=5, get_num_free_blocks=lambda: 4)
    manager = NS(num_kv_cache_groups=2, enable_caching=False, block_pool=pool)
    scheduler = NS(
        vllm_config=config,
        kv_cache_manager=manager,
        requests={"r": NS(num_prompt_tokens=128)},
        running=[],
        cache_config=NS(block_size=128),
        scheduler_config=NS(max_num_batched_tokens=128),
    )
    owner = NS(request_ids=["r"], user_kv=None, max_decode_steps=3)
    assert _first_prefill_cache_pins(scheduler, owner, None) == ()
    pool.get_num_free_blocks = lambda: 3
    assert _first_prefill_cache_pins(scheduler, owner, None) is None
    pool.num_gpu_blocks = 4
    with pytest.raises(GRAdmissionError, match="capacity"):
        _first_prefill_cache_pins(scheduler, owner, None)
    del config.model_config.hf_config.gr_qwen3_5_dense
    with pytest.raises(GRAdmissionError, match="exactly one"):
        _first_prefill_cache_pins(scheduler, owner, None)


@_parametrize("operation", ["populate", "reuse"])
def test_hybrid_user_history_keeps_full_native_schedule(
    config: NS, monkeypatch: pytest.MonkeyPatch, operation: Literal["populate", "reuse"]
) -> None:
    from dataclasses import replace

    from tests.helpers.beam_requests import make_batch_request
    from tests.helpers.gr_config import publish_test_limits
    from vllm_gr.config import GRConfig
    from vllm_gr.user_kv import USER_KV_EXTRA_ARG, UserKVRef, history_token_digest
    from vllm_gr.v1.beam.batch_contracts import GRAdmissionError
    from vllm_gr.v1.beam.dispatch import (
        validate_dispatch_session,
        validate_dispatch_step,
    )
    from vllm_gr.v1.core.sched.beam_async_scheduler import (
        _admit_owner,
        add_gr_session,
        attach_gr_stage_metadata,
    )

    config.additional_config = {}
    config.scheduler_config.max_num_batched_tokens = 128
    GRConfig(beam_max_width=4, beam_graph_enabled=False).write_to_vllm_config(config)
    publish_test_limits(config, "npu")
    batch = make_batch_request()
    req = batch.items[0].request
    req.cache_salt = "tenant-a"
    ref = UserKVRef("alice", "1", 2, history_token_digest([1, 2]), operation)
    assert req.sampling_params is not None
    req.sampling_params.extra_args = {USER_KV_EXTRA_ARG: ref.to_wire()}
    native = NS(num_computed_tokens=3, num_prompt_tokens=3, is_prefill_chunk=False)
    scheduler = NS(
        vllm_config=config,
        scheduler_config=config.scheduler_config,
        requests={batch.batch_id: native},
    )
    monkeypatch.delenv("GR_QWEN3_5_USER_KV", raising=False)
    with pytest.raises(GRAdmissionError, match="opt-in"):
        add_gr_session(scheduler, batch)
    monkeypatch.setenv("GR_QWEN3_5_USER_KV", "1")
    config.model_config.enforce_eager = False
    with pytest.raises(GRAdmissionError, match="eager"):
        add_gr_session(scheduler, batch)
    config.model_config.enforce_eager = True
    for invalid_ref, reason in (
        (replace(ref, history_length=3), "nonempty"),
        (replace(ref, history_digest=history_token_digest([2, 1])), "digest"),
    ):
        req.sampling_params.extra_args = {USER_KV_EXTRA_ARG: invalid_ref.to_wire()}
        with pytest.raises(GRAdmissionError, match=reason):
            add_gr_session(scheduler, batch)
    req.sampling_params.extra_args = {USER_KV_EXTRA_ARG: ref.to_wire()}
    session = add_gr_session(scheduler, batch)
    assert session.user_kv is None
    assert _admit_owner(scheduler) is session
    first = NS(num_scheduled_tokens={batch.batch_id: 3})
    prefill = attach_gr_stage_metadata(scheduler, first, session)
    assert prefill is not None and prefill.hybrid_user_kv == ref
    assert prefill.hybrid_cache_salt == "tenant-a" and prefill.num_prompt_tokens == 3
    assert prefill.user_kv_plan is None
    first.gr_stage_metadata = {batch.batch_id: prefill}
    record = validate_dispatch_session(first)
    native.num_computed_tokens += 1
    second = NS(num_scheduled_tokens={batch.batch_id: 1})
    decode = attach_gr_stage_metadata(scheduler, second, session)
    assert decode is not None
    second.gr_stage_metadata = {batch.batch_id: decode}
    assert validate_dispatch_step(second, record, previous=prefill) == (decode,)
    second.gr_stage_metadata = {batch.batch_id: replace(decode, hybrid_cache_salt="tenant-b")}
    with pytest.raises(ValueError, match="identity changed"):
        validate_dispatch_step(second, record, previous=prefill)
