# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Native startup settings shared by Python and CLI entrypoints."""

import argparse
import os
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from functools import lru_cache
from typing import Any


# A synchronous worker can identify the offline entry point without changing
# the serialized engine configuration or inferring it from the executor.
_offline_pid: ContextVar[int | None] = ContextVar("gr_offline_pid", default=None)


def building_offline_llm() -> bool:
    return _offline_pid.get() == os.getpid()


@contextmanager
def offline_llm_construction() -> Iterator[None]:
    token = _offline_pid.set(os.getpid())
    try:
        yield
    finally:
        _offline_pid.reset(token)


def configure_model_runner_default() -> None:
    """Apply the selected platform's runner default before native config creation."""
    from vllm_gr.platforms import get_current_gr_platform

    platform = get_current_gr_platform(required=False)
    default = platform.default_use_v2_model_runner
    if default is None:
        return

    value = os.environ.get("VLLM_USE_V2_MODEL_RUNNER")
    if value is None:
        os.environ["VLLM_USE_V2_MODEL_RUNNER"] = str(int(default))
        return

    normalized = value.strip().lower()
    if normalized in ("1", "true", "yes", "on"):
        # Normalize truthy spellings to "1": vLLM's env parser converts the
        # value with int(), which rejects "true"/"yes"/"on" (ValueError).
        os.environ["VLLM_USE_V2_MODEL_RUNNER"] = "1"
    elif normalized in ("0", "false", "no", "off", ""):
        # Likewise normalize falsy spellings (and empty string) to "0".
        os.environ["VLLM_USE_V2_MODEL_RUNNER"] = "0"
    # Any other value is left untouched so vLLM surfaces its own parse error.


def argument_parsers(parser: argparse.ArgumentParser) -> Iterator[argparse.ArgumentParser]:
    yield parser
    for action in parser._actions:
        if isinstance(action, argparse._SubParsersAction):
            for child in action.choices.values():
                yield from argument_parsers(child)


@lru_cache(maxsize=1)
def _native_parser() -> argparse.ArgumentParser:
    from vllm.engine.arg_utils import EngineArgs
    from vllm.utils.argparse_utils import FlexibleArgumentParser

    return EngineArgs.add_cli_args(FlexibleArgumentParser(add_help=False))


def native_settings(
    document: Mapping, *, parser: argparse.ArgumentParser | None = None
) -> dict[str, Any]:
    """Use upstream CLI converters for strings, retaining typed YAML nulls/lists."""
    actions = {
        action.dest: action
        for owner in argument_parsers(parser or _native_parser())
        for action in owner._actions
    }
    result = {}
    for key, value in document.items():
        if key == "gr":
            continue
        name = key.replace("-", "_")
        if name not in actions:
            raise ValueError(f"Unknown engine configuration setting: {key}")
        action = actions[name]
        try:
            if action.type is not None:
                if isinstance(value, str):
                    value = action.type(value)
                elif isinstance(value, list) and action.nargs is not None:
                    value = [action.type(item) if isinstance(item, str) else item for item in value]
            if value is not None and action.choices is not None:
                choices = value if isinstance(value, list) else [value]
                if any(item not in action.choices for item in choices):
                    raise ValueError(f"expected one of {action.choices}")
        except (ValueError, TypeError, argparse.ArgumentTypeError) as error:
            raise ValueError(f"Invalid engine configuration setting {key}: {error}") from error
        result[name] = value
    return result


def resolve_native_settings(
    document: Mapping | None,
    overrides: Mapping[str, Any],
    *,
    explicit_fields: set[str] | None = None,
) -> dict[str, Any]:
    """Merge defaults < YAML/imports < explicit arguments, then derive defaults.

    CLI namespaces carry parser defaults too, so their explicit field set must
    be captured before parsing. An explicit value equal to a default is still
    explicit; null, false and empty lists are never dropped.
    """
    from vllm_gr.config.parser import common_engine_defaults

    supplied = native_settings(document) if document is not None else {}
    explicit = set(supplied) | (set(overrides) if explicit_fields is None else explicit_fields)
    defaults = common_engine_defaults()
    selected_overrides = {
        key: value
        for key, value in overrides.items()
        if explicit_fields is None
        or key in explicit_fields
        or key not in defaults.keys() | supplied.keys()
    }
    native_names = {action.dest for action in _native_parser()._actions}
    converted = native_settings(
        {
            key: value
            for key, value in selected_overrides.items()
            if key in native_names and isinstance(value, str)
        }
    )
    values = {**defaults, **supplied, **selected_overrides, **converted}
    model_len = values.get("max_model_len")
    budget = values.get("max_num_batched_tokens")
    if (
        "max_num_batched_tokens" not in explicit
        and values.get("enable_chunked_prefill") is False
        and type(model_len) is int
        and type(budget) is int
    ):
        values["max_num_batched_tokens"] = max(budget, model_len)
    return values


def prepare_engine_settings(
    document: Mapping | None,
    overrides: Mapping[str, Any],
    gr: Mapping | None,
    *,
    explicit_fields: set[str] | None = None,
) -> tuple[dict[str, Any], str, int | None]:
    """Prepare native arguments and a validated snapshot in an engine-owned mapping."""
    from vllm_gr.config.parser import (
        GR_CONFIG_KEY,
        gr_config_to_mapping,
        resolve_startup_config,
        validate_additional_keys,
    )
    from vllm_gr.platforms import get_current_gr_platform

    values = resolve_native_settings(document, overrides, explicit_fields=explicit_fields)
    additional = values.get("additional_config")
    if additional is not None and not isinstance(additional, Mapping):
        raise ValueError("GR startup requires mapping additional_config")
    additional = additional or {}
    validate_additional_keys(additional)
    if GR_CONFIG_KEY in additional:
        raise ValueError("Supply GR settings with gr=..., --gr-config, or --config")
    cfg, host, port = resolve_startup_config(
        document or {},
        gr,
        worker_decision_default=get_current_gr_platform(required=False).default_worker_decision
        or None,
    )
    values["additional_config"] = {**additional, GR_CONFIG_KEY: gr_config_to_mapping(cfg)}
    return values, host, port
