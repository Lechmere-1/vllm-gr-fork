# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
# mypy: disable-error-code="misc"
"""CPU references for catalog-free NPU Beam admission and candidate scoring."""

from __future__ import annotations

import math
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import pytest
import torch
from vllm.sampling_params import SamplingParams
from vllm.v1.engine import EngineCoreRequest

from tests.helpers.gr_config import publish_test_limits
from vllm_gr.config import ConstraintConfig, ConstraintMode, GRConfig
from vllm_gr.constraints.backend import (
    ConstraintOutput,
)
from vllm_gr.platforms.npu.gr.beam.candidates import (
    select_unconstrained_candidates,
)
from vllm_gr.v1.beam.batch_contracts import (
    BEAM_BATCH_PROTOCOL_VERSION,
    BeamBatchItem,
    BeamBatchParams,
    BeamBatchRequest,
    BeamOutputOptions,
)


def _scalar_reference(
    row: list[float], temperature: float, top_k: int
) -> tuple[list[int], list[float]]:
    """Enumerate the full finite vocabulary, independently of device TopK."""
    temperature = temperature if temperature > 0.0 else 1.0
    finite = [(index, value) for index, value in enumerate(row) if math.isfinite(value)]
    if not finite:
        return [], []
    finite.sort(key=lambda pair: (-pair[1], pair[0]))
    maximum = max(value for _, value in finite)
    centered = [(index, (value - maximum) / temperature) for index, value in finite]
    normalizer = math.log(math.fsum(math.exp(value) for _, value in centered))
    finite = [(index, value - normalizer) for index, value in centered]
    finite = [(index, value) for index, value in finite if value >= -torch.finfo(torch.float32).max]
    ordered = finite[:top_k]
    return (
        [index for index, _ in ordered],
        [value for _, value in ordered],
    )


def _assert_matches_reference(
    result: ConstraintOutput, logits: torch.Tensor, temperatures: torch.Tensor, top_k: int
) -> None:
    assert (
        result.token_ids.shape
        == result.logprobs.shape
        == result.valid_mask.shape
        == (
            logits.shape[0],
            top_k,
        )
    )
    assert result.token_ids.dtype == torch.int32
    assert result.logprobs.dtype == torch.float32
    assert result.valid_mask.dtype == torch.bool
    assert (
        result.token_ids.device
        == result.logprobs.device
        == result.valid_mask.device
        == logits.device
    )
    rows = logits.float().cpu().tolist()
    scales = temperatures.float().cpu().reshape(-1).tolist()
    for row, values in enumerate(rows):
        ids, scores = _scalar_reference(values, scales[0 if len(scales) == 1 else row], top_k)
        live = len(ids)
        assert result.token_ids[row, :live].cpu().tolist() == ids
        torch.testing.assert_close(
            result.logprobs[row, :live].cpu(), torch.tensor(scores), rtol=1e-5, atol=2e-5
        )
        assert result.valid_mask[row].cpu().tolist() == [True] * live + [False] * (top_k - live)
        assert torch.isneginf(result.logprobs[row, live:]).all()
        assert (result.token_ids[row, live:] == 0).all()
        assert not torch.isnan(result.logprobs).any()


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize(
    "vocab_size,top_k", [(17, 1), (17, 17), (17, 32), (1031, 3), (1031, 512), (1031, 1024)]
)
@pytest.mark.parametrize("broadcast_temperature", [False, True])
def test_full_vocab_scores_match_scalar_enumeration(
    dtype: torch.dtype, vocab_size: int, top_k: int, broadcast_temperature: bool
) -> None:
    logits = torch.randn((3, vocab_size), generator=torch.Generator().manual_seed(408)).to(dtype)
    # Exact ties, including a Top1 cutoff, must have reproducible token ordering.
    logits[0].zero_()
    temperatures = torch.tensor([0.75] if broadcast_temperature else [0.0, 0.5, 2.0])
    result = select_unconstrained_candidates(logits, temperatures, top_k)
    _assert_matches_reference(result, logits, temperatures, top_k)


def test_scores_are_normalized_before_candidate_truncation() -> None:
    logits = torch.tensor([[2.0, 1.0, 0.0, -1.0], [-1.0, -2.0, -3.0, -4.0]])
    temperatures = torch.ones(2)
    narrow = select_unconstrained_candidates(logits, temperatures, 1)
    wide = select_unconstrained_candidates(logits, temperatures, 4)
    _assert_matches_reference(narrow, logits, temperatures, 1)
    torch.testing.assert_close(narrow.logprobs[:, 0], wide.logprobs[:, 0], rtol=0, atol=0)
    assert (narrow.logprobs < 0).all(), "Top1 must retain the full-vocabulary denominator"


@pytest.mark.parametrize("temperature", [0.0, 0.5, 1.0, 2.0])
def test_ordinary_scores_remain_close_to_direct_fp32_normalization(temperature: float) -> None:
    logits = torch.randn((4, 257), generator=torch.Generator().manual_seed(953))
    result = select_unconstrained_candidates(logits, torch.tensor([temperature]), 17)
    direct = logits / (temperature or 1.0)
    expected_scores, expected_ids = torch.sort(direct, dim=-1, descending=True, stable=True)
    expected = expected_scores[:, :17] - torch.logsumexp(direct, dim=-1, keepdim=True)
    assert torch.equal(result.token_ids, expected_ids[:, :17].to(torch.int32))
    torch.testing.assert_close(result.logprobs, expected, rtol=1e-5, atol=2e-5)
    zero = select_unconstrained_candidates(logits, torch.zeros(1), 17)
    one = select_unconstrained_candidates(logits, torch.ones(1), 17)
    torch.testing.assert_close(zero.logprobs, one.logprobs, rtol=0, atol=0)


@pytest.mark.parametrize(
    "values,temperature",
    [
        ([2.0, 1.0], 1e-40),
        ([-2.0, -1.0], 1e-40),
        ([2.0, 2.0, 1.0], 1e-40),
        ([float("nan"), float("inf"), -float("inf"), 2.0, 1.0], 1e-40),
        ([float("nan"), float("inf"), -float("inf")], 1e-40),
        ([2e-40, 1e-40], 1e-40),
        ([3e38, 3e38, 2e38], 0.0),
        ([-3e38, -3e38, -3.1e38], 0.5),
        ([-3e38, 3e38], 3e38),
        ([-3e38, 3e38], 1.0),
        ([1.0, 2.0], 3e38),
    ],
)
def test_extreme_temperatures_and_logits_match_double_precision_reference(
    values: list[float], temperature: float
) -> None:
    logits, temperatures = torch.tensor([values]), torch.tensor([temperature])
    top_k = len(values) + 2
    _assert_matches_reference(
        select_unconstrained_candidates(logits, temperatures, top_k), logits, temperatures, top_k
    )


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_temperature_dtype_matches_native_npu_arithmetic(dtype: torch.dtype) -> None:
    result = select_unconstrained_candidates(
        torch.tensor([[2.0, 1.0]]), torch.ones(1, dtype=dtype), 2
    )
    assert result.valid_mask.tolist() == [[True, True]]


@pytest.mark.parametrize("temperature", [1.0, 1e-50, 1e40])
def test_float64_temperature_is_rejected_before_silent_fp32_conversion(temperature: float) -> None:
    with pytest.raises(TypeError, match="temperatures.*float16, bfloat16, or float32"):
        select_unconstrained_candidates(
            torch.tensor([[2.0, 1.0]]), torch.tensor([temperature], dtype=torch.float64), 2
        )


@pytest.mark.parametrize("top_k", [1, 4, 8])
def test_nonfinite_logits_never_become_candidates_or_poison_finite_rows(top_k: int) -> None:
    logits = torch.tensor(
        [
            [float("nan"), float("inf"), -float("inf"), 1.0, 0.0],
            [-float("inf"), float("nan"), float("inf"), -float("inf"), float("nan")],
            [0.0, -float("inf"), -float("inf"), -float("inf"), -float("inf")],
        ]
    )
    temperatures = torch.tensor([0.0, 1.0, 0.5])
    _assert_matches_reference(
        select_unconstrained_candidates(logits, temperatures, top_k), logits, temperatures, top_k
    )


def test_candidate_selection_accepts_row_padding_without_host_tensor_reads(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    storage = torch.randn((4, 23), generator=torch.Generator().manual_seed(1708))
    logits, temperatures = storage[:, :17], torch.tensor([0.0, 0.5, 1.0, 2.0])
    original = storage.clone()

    def forbid_host_read(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("candidate selection must not read tensor values on the host")

    with monkeypatch.context() as guard:
        for name in ("cpu", "item", "tolist", "__bool__"):
            guard.setattr(torch.Tensor, name, forbid_host_read)
        result = select_unconstrained_candidates(logits, temperatures, 8)
    _assert_matches_reference(result, logits, temperatures, 8)
    torch.testing.assert_close(storage, original, rtol=0, atol=0)


def test_selection_preserves_caller_owned_fp32_nonfinite_logits() -> None:
    storage = torch.tensor([[2.0, float("nan"), float("inf"), -float("inf"), 1.0, 17.0]])
    logits = storage[:, :5]
    original_bits = storage.view(torch.int32).clone()
    result = select_unconstrained_candidates(logits, torch.tensor([1e-40]), 7)
    assert torch.equal(storage.view(torch.int32), original_bits)
    assert result.token_ids.tolist() == [[0] * 7]
    assert result.valid_mask.tolist() == [[True] + [False] * 6]
    assert result.logprobs[0, 0] == 0


def _generation_request(
    steps: int, *, dynamic_beam_widths: tuple[int, ...] | None = None
) -> BeamBatchRequest:
    native = EngineCoreRequest(
        request_id="native-generation-budget",
        prompt_token_ids=[1, 2],
        mm_features=None,
        sampling_params=SamplingParams(max_tokens=steps, temperature=0.0, ignore_eos=True),
        pooling_params=None,
        arrival_time=0.0,
        lora_request=None,
        cache_salt=None,
        data_parallel_rank=None,
    )
    return BeamBatchRequest(
        protocol_version=BEAM_BATCH_PROTOCOL_VERSION,
        batch_id=native.request_id,
        items=(BeamBatchItem(0, native),),
        beam_params=BeamBatchParams(
            2, steps, 0.0, (), True, dynamic_beam_widths=dynamic_beam_widths
        ),
        output_options=BeamOutputOptions(2, True, True, False),
    )


@pytest.mark.l1
@pytest.mark.parametrize(
    "device,capacity,steps,error",
    [
        ("npu", 6, 1, None),
        ("npu", 6, 2, None),
        ("npu", 6, 3, None),
        ("npu", 4, 4, None),
        ("npu", 6, 4, None),
        ("npu", 6, 5, None),
        ("npu", 6, 6, None),
        ("npu", 3, 4, "runtime limit 3"),
        ("npu", 5, 6, "runtime limit 5"),
        ("npu", 6, 7, r"NPU unconstrained.*1\.\.6 generated tokens"),
        ("npu", 7, 6, r"NPU unconstrained.*1\.\.6 generated tokens"),
        ("cuda", 4, 4, None),
        ("cuda", 5, 5, None),
        ("cuda", 6, 6, None),
        ("cuda", 8, 8, None),
    ],
)
def test_generation_horizon_checks_actual_request_and_capacity(
    device: str, capacity: int, steps: int, error: str | None
) -> None:
    from vllm_gr.config import GRConfig
    from vllm_gr.v1.engine.beam_admission import (
        validate_gr_device_config,
        validate_gr_request,
    )

    config = SimpleNamespace(
        additional_config={},
        device_config=SimpleNamespace(device=device),
    )
    GRConfig(
        constraint=ConstraintConfig(), beam_max_width=2, beam_max_decode_steps=capacity
    ).write_to_vllm_config(config)
    publish_test_limits(config, config.device_config.device)
    request = _generation_request(steps)

    def validate() -> None:
        validate_gr_device_config(config, request)
        validate_gr_request(request, config=config)

    if error is None:
        validate()
    else:
        with pytest.raises(ValueError, match=error):
            validate()


@pytest.mark.l1
def test_remote_frontend_uses_admitted_kv_geometry_and_runner() -> None:
    from dataclasses import asdict

    from vllm_gr.config import GRConfig
    from vllm_gr.platforms.npu.gr.platform import AscendGRPlatform
    from vllm_gr.v1.beam.admission import beam_limits
    from vllm_gr.v1.engine.beam_admission import validate_gr_device_config

    config = SimpleNamespace(
        additional_config={},
        device_config=SimpleNamespace(device="npu"),
        scheduler_config=SimpleNamespace(max_num_batched_tokens=128),
        model_config=SimpleNamespace(
            hf_config=SimpleNamespace(num_key_value_heads=2), get_head_size=lambda: 64
        ),
    )
    GRConfig(
        constraint=ConstraintConfig(), beam_max_width=2, beam_max_decode_steps=5
    ).write_to_vllm_config(config)
    integration = AscendGRPlatform()
    config.additional_config["vllm_gr_limits"] = asdict(integration.get_beam_limits(config))
    config.device_config.device = "cpu"
    config.model_config = SimpleNamespace(get_num_kv_heads=Mock(side_effect=AssertionError))
    validate_gr_device_config(config)
    limits = beam_limits(config)
    assert (limits.local_kv_heads, limits.head_size, limits.runner_generation) == (2, 64, "v2")
    config.model_config.get_num_kv_heads.assert_not_called()


@pytest.mark.l1
@pytest.mark.parametrize("device,capacity", [("npu", 6), ("npu", 3), ("cuda", 6)])
@pytest.mark.parametrize("missing_model", [False, True])
def test_extended_generation_admission_does_not_require_model_geometry(
    device: str, capacity: int, missing_model: bool
) -> None:
    from vllm_gr.config import GRConfig
    from vllm_gr.v1.engine.beam_admission import validate_gr_device_config

    config = SimpleNamespace(additional_config={}, device_config=SimpleNamespace(device=device))
    if not missing_model:
        config.model_config = SimpleNamespace()
    GRConfig(constraint=ConstraintConfig(), beam_max_decode_steps=capacity).write_to_vllm_config(
        config
    )
    publish_test_limits(config, device)
    validate_gr_device_config(config)


@pytest.mark.l1
@pytest.mark.parametrize("steps", [4, 5, 6])
def test_bounded_generic_support_preserves_sid_stage_capacity(steps: int) -> None:
    from vllm_gr.config import GRConfig
    from vllm_gr.v1.engine.beam_admission import (
        validate_gr_device_config,
        validate_gr_request,
    )

    with pytest.raises(ValueError, match=r"gr\.max_decode_steps <= 3"):
        GRConfig(
            constraint=ConstraintConfig(),
            beam_worker_decision=True,
            beam_max_width=2,
            beam_max_decode_steps=steps,
            beam_sid_stage_vocab=True,
        )
    config = SimpleNamespace(additional_config={}, device_config=SimpleNamespace(device="npu"))
    GRConfig(
        constraint=ConstraintConfig(),
        beam_worker_decision=True,
        beam_max_width=2,
        beam_max_decode_steps=3,
        beam_sid_stage_vocab=True,
    ).write_to_vllm_config(config)
    publish_test_limits(config, config.device_config.device)
    request = _generation_request(steps)
    validate_gr_device_config(config, request)
    with pytest.raises(ValueError, match="runtime limit 3"):
        validate_gr_request(request, config=config)


@pytest.mark.l1
@pytest.mark.parametrize("steps", [4, 5, 6])
def test_bounded_generic_support_preserves_catalog_depth(steps: int) -> None:
    from vllm_gr.config import (
        ConstraintBackendKind,
        ConstraintTableSpec,
        GRConfig,
        write_canonical_gr_config,
    )
    from vllm_gr.v1.engine.beam_admission import validate_gr_request

    config = SimpleNamespace(additional_config={}, device_config=SimpleNamespace(device="npu"))
    gr_config = GRConfig(
        beam_max_width=2,
        beam_max_decode_steps=6,
        constraint=ConstraintConfig(
            mode=ConstraintMode.TABLE,
            table=ConstraintTableSpec(
                enabled=True,
                backend=ConstraintBackendKind.PLATFORM,
                path="/tmp/test-constraint-table.safetensors",
                format="constraint_table_v1",
                artifact_digest="sha256:" + "a" * 64,
                tokenizer_digest="sha256:" + "b" * 64,
                max_top_k=2,
            ),
        ),
    )
    write_canonical_gr_config(config, gr_config)
    publish_test_limits(config, "npu")
    table = GRConfig.from_vllm_config(config).constraint_config.table
    assert table is not None and table.enabled and table.format == "constraint_table_v1"
    validate_gr_request(_generation_request(3), config=config)
    with pytest.raises(
        ValueError,
        match=rf"^effective generation length {steps} must equal constraint_table_v1 depth \(3\)$",
    ):
        validate_gr_request(_generation_request(steps), config=config)


@pytest.mark.l1
@pytest.mark.parametrize("entry", ["public", "wire"])
@pytest.mark.parametrize("steps", [4, 5, 6])
def test_bounded_generic_support_preserves_dynamic_schedule_contract(
    entry: str, steps: int
) -> None:
    from vllm.exceptions import VLLMValidationError

    from vllm_gr.sampling_params import BeamSearchParams
    from vllm_gr.v1.engine.beam_admission import validate_gr_request

    error_type = VLLMValidationError if entry == "public" else ValueError
    with pytest.raises(error_type, match="dynamic_beam_widths"):
        if entry == "public":
            BeamSearchParams(beam_width=2, max_tokens=steps, dynamic_beam_widths=[2] * steps)
        else:
            validate_gr_request(_generation_request(steps, dynamic_beam_widths=(2,) * steps))


@pytest.mark.parametrize("device", ["cuda", "npu"])
@pytest.mark.parametrize("candidate_width", [None, 2, 4])
@pytest.mark.parametrize("widths", [None, (1, 2, 1)])
def test_native_request_candidate_width_is_checked_at_device_admission(
    device: str, candidate_width: int | None, widths: tuple[int, ...] | None
) -> None:
    from vllm_gr.v1.engine.beam_admission import (
        validate_gr_device_config,
        validate_gr_request,
    )

    config = SimpleNamespace(additional_config={}, device_config=SimpleNamespace(device=device))
    GRConfig(
        constraint=ConstraintConfig(), beam_max_width=2, beam_max_decode_steps=3
    ).write_to_vllm_config(config)
    native = EngineCoreRequest(
        request_id="native-candidate-width",
        prompt_token_ids=[1, 2],
        mm_features=None,
        sampling_params=SamplingParams(max_tokens=3, temperature=0.0, ignore_eos=True),
        pooling_params=None,
        arrival_time=0.0,
        lora_request=None,
        cache_salt=None,
        data_parallel_rank=None,
    )
    request = BeamBatchRequest(
        protocol_version=BEAM_BATCH_PROTOCOL_VERSION,
        batch_id=native.request_id,
        items=(BeamBatchItem(0, native),),
        beam_params=BeamBatchParams(
            beam_width=2,
            max_tokens=3,
            temperature=0.0,
            stop_token_ids=(),
            ignore_stop_tokens=True,
            candidate_width=candidate_width,
            dynamic_beam_widths=widths,
        ),
        output_options=BeamOutputOptions(1, True, True, False),
    )
    # The wire payload is structurally valid even when it carries an NPU-only
    # unsupported K. Native submission must reject it before a Worker starts.
    publish_test_limits(config, device)
    validate_gr_request(request, config=config)
    unsupported = candidate_width == 4
    if device == "npu" and unsupported:
        with pytest.raises(ValueError, match="candidate_width"):
            validate_gr_device_config(config, request)
    else:
        validate_gr_device_config(config, request)


pytestmark = pytest.mark.cpu_test


@pytest.fixture(autouse=True)
def select_test_npu_platform(
    monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest
) -> None:
    import vllm_gr.platforms
    from tests.helpers.gr_config import test_platform

    device = getattr(getattr(request.node, "callspec", None), "params", {}).get("device", "npu")
    monkeypatch.setattr(
        vllm_gr.platforms, "get_current_gr_platform", lambda **kw: test_platform(device)
    )


@pytest.mark.l1
@pytest.mark.parametrize("ignore_stop_tokens", [False, True])  # type: ignore[misc]
def test_npu_dynamic_beam_admission_requires_fixed_horizon(ignore_stop_tokens: bool) -> None:
    from vllm_gr.v1.beam.batch_contracts import BeamBatchParams
    from vllm_gr.v1.beam.dispatch import _validate_gr_generation_params

    params = BeamBatchParams(
        beam_width=4,
        max_tokens=3,
        temperature=0.0,
        stop_token_ids=(99,),
        ignore_stop_tokens=ignore_stop_tokens,
        dynamic_beam_widths=(4, 2, 1),
    )
    if ignore_stop_tokens:
        _validate_gr_generation_params(params)
    else:
        with pytest.raises(ValueError, match="requires ignore_eos=True"):
            _validate_gr_generation_params(params)


@pytest.mark.l1  # type: ignore[misc]
def test_dynamic_npu_cases_use_public_engine_configuration(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tests.helpers.gr_config import npu_dynamic_engine_args, prepared_engine_args
    from vllm_gr.config import GRConfig

    # Exercise EngineArgs with the fixture platform without starting its device runtime.
    monkeypatch.setattr("vllm.plugins.load_general_plugins", lambda: None)
    observed: list[Any] = []

    def probe(**kwargs: Any) -> None:
        args = prepared_engine_args(**kwargs)
        assert args.dtype == "float16"
        config = GRConfig.from_vllm_config(args)
        assert args.attention_config.backend.name == "CUSTOM"
        assert args.enforce_eager is not config.beam_graph_enabled
        assert config.beam_max_width == 32
        assert config.deployment.candidate_width == (32, 32, 32)
        assert config.constraint is not None and config.constraint.table is not None
        assert config.constraint.table.backend.value == "platform"
        observed.append(config)

    for graph, explicit_widths in ((False, True), (True, True), (True, False)):
        probe(
            **npu_dynamic_engine_args(
                str(tmp_path),
                tmp_path / "table.safetensors",
                "sha256:" + "a" * 64,
                "sha256:" + "b" * 64,
                beam_width=32,
                graph=graph,
                explicit_widths=explicit_widths,
            )
        )
    assert [config.beam_graph_enabled for config in observed] == [False, True, True]
    assert [config.beam_graph_widths for config in observed] == [(8, 16, 32), (8, 16, 32), None]
