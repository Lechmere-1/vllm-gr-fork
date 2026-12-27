# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Configuration declaration checks that do not load the inference runtime."""

from __future__ import annotations

import subprocess
import sys
from collections.abc import Callable
from dataclasses import FrozenInstanceError, dataclass, field
from types import SimpleNamespace

import pytest

from vllm_gr.config import (
    ConstraintTableSpec,
    GRConfig,
    gr_config_from_mapping,
    validation,
)
from vllm_gr.config.models import UserKVConfig
from vllm_gr.config.parser import resolve_startup_config
from vllm_gr.config.schema import ConfigFieldSpec, config_default, config_fields

pytestmark = [pytest.mark.cpu_test, pytest.mark.l1]


@pytest.mark.parametrize("source", ["python", "canonical"])  # type: ignore[misc]
def test_field_validation_runs_once_at_each_ingress(
    monkeypatch: pytest.MonkeyPatch, source: str
) -> None:
    calls: list[object] = []
    original: Callable[[object], int | None] = validation.validate_beam_max_width

    def record(value: object) -> int | None:
        calls.append(value)
        return original(value)

    monkeypatch.setattr(validation, "validate_beam_max_width", record)
    if source == "python":
        config = GRConfig(beam_max_width=32)
    else:
        config = gr_config_from_mapping(
            {"gr": {"beam_width": [32] * 3, "candidate_width": [32] * 3}}
        )
    assert config.beam_max_width == 32
    # Only the Python input supplies a scalar. The deployment schedule
    # supplies its own validated width in the public mapping.
    assert calls == [32 if source == "python" else None]


def test_existing_positional_constructor_and_frozen_slots_contract() -> None:
    config = GRConfig(None, False, 16, 2)
    assert config.beam_max_width == 16
    assert config.beam_max_decode_steps == 2
    assert not config.beam_graph_active
    with pytest.raises(FrozenInstanceError):
        setattr(config, "beam_max_width", 32)
    table = ConstraintTableSpec(max_top_k=32)
    assert table.max_top_k == 32
    assert not hasattr(table, "__dict__")


@pytest.mark.parametrize("second_path", [("beam",), ("beam", "path")])  # type: ignore[misc]
def test_overlapping_canonical_paths_fail_before_parsing(second_path: tuple[str, ...]) -> None:
    first = ConfigFieldSpec("validate_constraint_table_path", canonical_path=("beam", "path"))
    second = ConfigFieldSpec("validate_constraint_table_path", canonical_path=second_path)

    @dataclass
    class InvalidConfig:
        one: str | None = field(default=None, metadata={"gr": first})
        two: str | None = field(default=None, metadata={"gr": second})

    with pytest.raises(ValueError, match="overlapping canonical"):
        config_fields(InvalidConfig)


def test_unknown_validator_is_not_silently_ignored() -> None:
    @dataclass
    class InvalidConfig:
        value: int = field(default=1, metadata={"gr": ConfigFieldSpec("unknown_validator")})

    with pytest.raises(ValueError, match="unknown config validator"):
        validation.validate_config_fields(InvalidConfig())


def test_default_factory_values_are_not_shared() -> None:
    @dataclass
    class FactoryConfig:
        sizes: list[int] = field(
            default_factory=list,
            metadata={"gr": ConfigFieldSpec("validate_beam_graph_widths")},
        )

    first = config_default(FactoryConfig, "sizes")
    second = config_default(FactoryConfig, "sizes")
    assert first == second == []
    assert first is not second


def test_user_kv_mapping_accepts_declared_settings_and_rejects_unknown_keys() -> None:
    settings = {"enabled": True, "namespace": "test", "max_users": 2, "max_blocks": 4}
    assert validation.validate_user_kv(settings) == UserKVConfig(True, "test", 2, 4)
    assert validation.validate_user_kv({}) == UserKVConfig()
    with pytest.raises(ValueError, match="mapping of user KV settings"):
        validation.validate_user_kv({**settings, "max_pages": 4})


def test_repeat_prefill_shapes_round_trip_and_override() -> None:
    settings = {"enabled": True, "namespace": "test", "max_users": 2, "max_blocks": 16}
    assert (
        resolve_startup_config({"gr": {"user_kv": settings}})[0].user_kv.repeat_prefill_shapes == ()
    )
    shapes = [[1152, 128], [1280, 256]]
    document = {"gr": {"user_kv": {**settings, "repeat_prefill_shapes": shapes}}}
    config, _, _ = resolve_startup_config(document)
    cleared, _, _ = resolve_startup_config(document, {"user_kv": {"repeat_prefill_shapes": []}})
    assert cleared.user_kv == UserKVConfig(True, "test", 2, 16)

    shapes[0][1] = 16
    assert config.user_kv.repeat_prefill_shapes == ((1152, 128), (1280, 256))
    driver = SimpleNamespace(additional_config={})
    config.write_to_vllm_config(driver)
    snapshot = driver.additional_config
    assert snapshot["vllm_gr"]["gr"]["user_kv"]["repeat_prefill_shapes"] == [
        [1152, 128],
        [1280, 256],
    ]
    worker = SimpleNamespace(additional_config=snapshot)
    assert GRConfig.from_vllm_config(worker).user_kv == config.user_kv


@pytest.mark.parametrize(  # type: ignore[misc]
    "shapes",
    [
        None,
        "256,128",
        [256, 128],
        [[256]],
        [[256, 128, 1]],
        [[256, True]],
        [[256.0, 128]],
        [[256, "128"]],
        [[256, 0]],
        [[256, -1]],
        [[256, 256]],
        [[256, 512]],
        [[256, 128], (256, 128)],
    ],
)
def test_invalid_repeat_prefill_shapes(shapes: object) -> None:
    settings = {"enabled": True, "namespace": "test", "max_users": 2, "max_blocks": 16}
    with pytest.raises(ValueError, match="repeat_prefill_shapes"):
        validation.validate_user_kv({**settings, "repeat_prefill_shapes": shapes})


def test_repeat_prefill_shapes_require_enabled_user_kv() -> None:
    with pytest.raises(ValueError, match="requires gr.user_kv.enabled"):
        validation.validate_user_kv({"repeat_prefill_shapes": [[256, 128]]})


def test_repeat_delta_budget_round_trip_and_explicit_disable() -> None:
    settings = {
        "enabled": True,
        "namespace": "test",
        "max_users": 2,
        "max_blocks": 16,
        "repeat_prefill_shapes": [[1088, 64], [1120, 96]],
    }
    document = {"gr": {"user_kv": settings}}
    defaults, _, _ = resolve_startup_config(document)
    assert defaults.user_kv.repeat_delta_budget_mib == 0
    config, _, _ = resolve_startup_config(document, {"user_kv": {"repeat_delta_budget_mib": 64}})
    assert config.user_kv.repeat_delta_budget_mib == 64
    driver = SimpleNamespace(additional_config={})
    config.write_to_vllm_config(driver)
    snapshot = driver.additional_config
    assert snapshot["vllm_gr"]["gr"]["user_kv"]["repeat_delta_budget_mib"] == 64
    assert (
        GRConfig.from_vllm_config(SimpleNamespace(additional_config=snapshot)).user_kv
        == config.user_kv
    )

    inherited = {"gr": {"user_kv": {**settings, "repeat_delta_budget_mib": 64}}}
    disabled, _, _ = resolve_startup_config(inherited, {"user_kv": {"repeat_delta_budget_mib": 0}})
    assert disabled.user_kv == defaults.user_kv
    with pytest.raises(ValueError, match="repeat_delta_budget_mib"):
        resolve_startup_config(inherited, {"user_kv": {"repeat_prefill_shapes": []}})


@pytest.mark.parametrize("budget", [None, False, True, -1, 2.0, "64"])  # type: ignore[misc]
def test_repeat_delta_budget_rejects_invalid_values(budget: object) -> None:
    with pytest.raises(ValueError, match="repeat_delta_budget_mib must be a nonnegative integer"):
        validation.validate_user_kv({"repeat_delta_budget_mib": budget})


def test_repeat_delta_budget_requires_enabled_user_kv_and_shapes() -> None:
    settings = {"enabled": True, "namespace": "test", "max_users": 2, "max_blocks": 16}
    for values in ({}, settings):
        with pytest.raises(ValueError, match="repeat_delta_budget_mib requires"):
            validation.validate_user_kv({**values, "repeat_delta_budget_mib": 1})


def test_config_import_keeps_device_runtime_unloaded() -> None:
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; from vllm_gr.config import GRConfig; GRConfig(); "
            "assert 'torch' not in sys.modules; assert 'vllm' not in sys.modules",
        ],
        check=True,
    )
