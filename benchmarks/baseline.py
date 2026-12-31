# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Baseline lookup and JSON helpers shared by benchmark scripts and tests.

Benchmark entry points import this module directly. ``tests`` is not installed
with the package, so these helpers must not live under ``tests/``.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from copy import deepcopy
from pathlib import Path
from typing import Any


def read_json(path: Path) -> dict[str, Any]:
    """Read a JSON object from a result or metadata file."""
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object: {path}")
    return value


def write_json(path: Path, value: Mapping[str, Any]) -> None:
    """Write finite JSON values as UTF-8, creating the parent directory."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def read_baseline(path: Path) -> dict[str, Any]:
    """Read a baseline JSON object without creating a missing reference."""
    if not path.is_file():
        raise ValueError(f"Missing baseline: {path}. Save a reviewed baseline before comparing.")
    return read_json(path)


def _merge_baseline(shared: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    result = deepcopy(shared)
    for key, value in override.items():
        if isinstance(result.get(key), dict) and isinstance(value, dict):
            result[key] = _merge_baseline(result[key], value)
        else:
            result[key] = deepcopy(value)
    return result


def select_hardware_baseline(
    baseline: dict[str, Any], accelerator: str, *, allow_default: bool = False
) -> tuple[dict[str, Any], str | None]:
    """Match a model and merge its profile with the shared baseline fields.

    Model names ignore letter case and surrounding whitespace. Missing models
    fail unless the caller explicitly permits returning the shared defaults;
    that fallback returns ``None`` as the selected model. Inputs are not mutated.
    """
    if not isinstance(accelerator, str) or not accelerator.strip():
        raise ValueError("Baseline selection requires the actual accelerator model")
    if not isinstance(baseline, dict):
        raise ValueError("Baseline must be an object")
    profiles = baseline.get("hardware_baselines")
    if not isinstance(profiles, dict):
        raise ValueError("Baseline must define hardware_baselines")
    names = {}
    for name in profiles:
        normalized = name.strip().casefold() if isinstance(name, str) else ""
        if not normalized or normalized in names:
            raise ValueError("Baseline has invalid or duplicate accelerator models")
        names[normalized] = name
    name = names.get(accelerator.strip().casefold())
    shared = {key: value for key, value in baseline.items() if key != "hardware_baselines"}
    if name is None:
        if allow_default:
            return deepcopy(shared), None
        raise ValueError(
            f"No baseline for accelerator {accelerator!r}; "
            f"configured models: {', '.join(profiles) or '(none)'}"
        )
    profile = profiles[name]
    if not isinstance(profile, dict):
        raise ValueError(f"Invalid baseline for accelerator {name!r}")
    return _merge_baseline(shared, profile), name
