# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

import json
import logging
from collections.abc import Mapping
from copy import copy
from dataclasses import replace
from pathlib import Path

from vllm.engine.arg_utils import EngineArgs

from vllm_gr.config import (
    ConstraintBackendKind,
    GRAttentionBackend,
    GRConfig,
    gr_config_from_mapping,
    gr_config_to_mapping,
    load_gr_config,
    write_canonical_gr_config,
)
from vllm_gr.config.models import (
    resolve_constraint_backend,
)
from vllm_gr.config.parser import (
    GR_CONFIG_KEY,
    validate_additional_keys,
)
from vllm_gr.platforms import get_current_gr_platform
from vllm_gr.platforms.interface import GRPlatform

origin_create_engine_config = EngineArgs.create_engine_config
logger = logging.getLogger(__name__)


def _resolve_constraint_backend(config: GRConfig) -> GRConfig:
    """Resolve ``constraint.table.backend='auto'`` to the active device."""
    if (
        config.constraint is None
        or config.constraint.table is None
        or config.constraint.table.backend is not ConstraintBackendKind.AUTO
    ):
        return config
    from vllm_gr.platforms import get_current_gr_platform

    return resolve_constraint_backend(
        config, get_current_gr_platform().canonical_constraint_backend
    )


def _beam_worker_decision_default(
    service: GRPlatform,
    *,
    beam_width_configured: bool,
    worker_decision: bool | None,
) -> bool | None:
    """Resolve an omitted accelerator control while preserving explicit False."""
    if beam_width_configured and service.default_worker_decision:
        if worker_decision is None:
            return True
    return worker_decision


def _backend_name(value: object) -> str:
    return str(getattr(value, "name", value))


def _is_explicit_native(value: object) -> bool:
    """Whether a backend value selects a native backend other than CUSTOM.

    vLLM accepts ``"auto"`` for automatic selection and normalizes it to
    ``None`` while creating the configuration, so it is not an explicit
    native backend here either.
    """
    return value is not None and _backend_name(value).upper() not in ("AUTO", "CUSTOM")


def _explicit_native_backends(args: object) -> list[str]:
    """Native attention backends selected other than the CUSTOM slot."""
    names: list[str] = []
    selected = getattr(args, "attention_backend", None)
    if selected is None:
        selected = getattr(getattr(args, "attention_config", None), "backend", None)
    if _is_explicit_native(selected):
        names.append(_backend_name(selected))
    per_kind = getattr(getattr(args, "attention_config", None), "backend_per_kind", None) or {}
    for kind, backend in per_kind.items():
        if _is_explicit_native(backend):
            names.append(f"{kind}={_backend_name(backend)}")
    return names


def create_engine_config(self, usage_context=None, headless=False):
    requested_backend = getattr(self, "attention_backend", None)
    if requested_backend is None:
        requested_backend = getattr(getattr(self, "attention_config", None), "backend", None)
    requested_custom = _backend_name(requested_backend).upper() == "CUSTOM"
    additional = getattr(self, "additional_config", None)
    if not isinstance(additional, Mapping) or not any(
        key == GR_CONFIG_KEY or isinstance(key, str) and key.startswith("vllm_gr_")
        for key in additional
    ):
        return origin_create_engine_config(self, usage_context, headless)
    # Upstream can add kernel selectors to its dictionary during construction.
    # Give each creation its own copy, including when creation raises.
    validate_additional_keys(additional)
    native_args = copy(self)
    native_args.additional_config = dict(additional)
    if GR_CONFIG_KEY in additional:
        effective_gr_config = gr_config_from_mapping(
            native_args.additional_config.pop(GR_CONFIG_KEY), base_dir=Path.cwd()
        )
    else:
        effective_gr_config = load_gr_config()
    service = get_current_gr_platform()
    # Publish the worker's actual capability to the shared admission path.
    if service.beam_only_for_engine(additional) and not effective_gr_config.deployment.beam_only:
        effective_gr_config = replace(
            effective_gr_config, deployment=replace(effective_gr_config.deployment, beam_only=True)
        )
    beam_configured = effective_gr_config.beam_max_width is not None
    gr_custom = (
        effective_gr_config.attention_backend is GRAttentionBackend.CUSTOM
        or requested_custom
        or (beam_configured and service.requires_custom_beam_attention)
    )
    explicit_native = _explicit_native_backends(self)
    if explicit_native and gr_custom:
        # Fail before native construction: an ordinary attention backend cannot
        # serve a GR engine that selects Beam attention, not even for one kind,
        # and silently dropping either choice is worse.
        raise ValueError(
            "vLLM-GR attention backend CUSTOM conflicts with the explicitly selected "
            f"native attention backend {', '.join(explicit_native)}; remove one of them"
        )
    if gr_custom and effective_gr_config.attention_backend is not GRAttentionBackend.CUSTOM:
        effective_gr_config = replace(
            effective_gr_config, attention_backend=GRAttentionBackend.CUSTOM
        )
    needs_worker = beam_configured or gr_custom
    if needs_worker and getattr(native_args, "worker_cls", None) in (None, "auto"):
        native_args.worker_cls = service.get_gr_worker_cls()
    config = origin_create_engine_config(native_args, usage_context, headless)
    worker_decision = _beam_worker_decision_default(
        service,
        beam_width_configured=beam_configured,
        worker_decision=effective_gr_config.beam_worker_decision,
    )
    if worker_decision != effective_gr_config.beam_worker_decision:
        effective_gr_config = replace(effective_gr_config, beam_worker_decision=worker_decision)
    effective_gr_config = _resolve_constraint_backend(effective_gr_config)

    write_canonical_gr_config(config, effective_gr_config)

    # Beam attention travels in effective_gr_config: nothing is registered or
    # restored at engine construction. The GR Worker writes the CUSTOM choice
    # into ``attention_config.backend`` (part of vLLM's selector cache key)
    # right before building its runner.
    config.additional_config.pop("vllm_gr_limits", None)
    if effective_gr_config.user_kv.enabled:
        from vllm_gr.config.execution import validate_user_kv_startup

        validate_user_kv_startup(config, service)
    service.check_and_update_gr_config(config)
    from vllm_gr.config.scheduler import select_gr_scheduler

    select_gr_scheduler(config)

    from dataclasses import asdict

    config.additional_config["vllm_gr_limits"] = asdict(service.get_beam_limits(config))

    logger.info(
        "Resolved vLLM-GR configuration: %s",
        json.dumps(gr_config_to_mapping(effective_gr_config), sort_keys=True),
    )
    return config


def patch_create_engine_config() -> None:
    EngineArgs.create_engine_config = create_engine_config


def validate_engine_args_patch() -> str | None:
    if EngineArgs.create_engine_config is create_engine_config:
        return None
    return "EngineArgs.create_engine_config GR integration is incomplete"
