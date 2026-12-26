# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""One Worker reload_trie operation backed by VersionedConstraintTable."""

from __future__ import annotations

import hashlib
from collections.abc import Callable
from dataclasses import replace
from functools import partial
from pathlib import Path
from typing import Any, cast

import torch

from vllm_gr.config.models import deployment_for, runtime_constraint_table
from vllm_gr.constraints.versioned_table import (
    VersionedConstraintTable,
    current_backend,
)


def _sync(runner: Any) -> None:
    device = getattr(runner, "device", None)
    if device is None or torch.device(device).type == "cpu":
        return
    synchronize = getattr(runner, "synchronize", None)
    if callable(synchronize):
        synchronize()
    else:
        torch.accelerator.synchronize(device)


def _load_trie(runner: Any, path: str, load_backend: Callable[..., Any]) -> Any:
    from vllm_gr.config import GRConfig

    config = runtime_constraint_table(GRConfig.from_vllm_config(runner.vllm_config))
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    assert config is not None
    config = replace(config, path=path, artifact_digest="sha256:" + digest.hexdigest())
    backend = load_backend(
        config,
        device=torch.device(runner.device),
        vocab_size=runner.model_config.get_vocab_size(),
        dtype=runner.model_config.dtype,
        max_rows=current_backend(runner.constraint_backend).info.max_rows,
    )
    return backend


def versioned_constraint_table(
    runner: Any,
    backend: Any,
    *,
    prepare_backend: Callable[[Any, Any], None] | None = None,
    load_backend: Callable[..., Any] | None = None,
    before_publish: Callable[[Any, Any], None] | None = None,
    validate_activation: Callable[[Any, tuple[Any, ...]], None] | None = None,
) -> VersionedConstraintTable:
    """Finish runner-specific preparation before initial or replacement publication."""
    from vllm_gr.constraints.loader import load_constraint_backend

    loader = (
        cast(Callable[..., Any], load_constraint_backend) if load_backend is None else load_backend
    )
    if prepare_backend is not None:
        prepare_backend(runner, backend)

    def load(path: str) -> Any:
        candidate = _load_trie(runner, path, loader)
        try:
            if prepare_backend is not None:
                prepare_backend(runner, candidate)
        except BaseException:
            candidate.close()
            raise
        return candidate

    settings = deployment_for(getattr(runner, "vllm_config", None))
    return VersionedConstraintTable(
        backend,
        loader=load,
        retention_seconds=settings.trie_retention_seconds,
        before_release=lambda: _sync(runner),
        before_publish=partial(before_publish, runner) if before_publish is not None else None,
        validate_activation=(
            partial(validate_activation, runner) if validate_activation is not None else None
        ),
    )


def reload_trie(self: Any, path: str, version: str) -> dict[str, Any]:
    self.model_runner.constraint_backend.reload(path, version)
    return {"version": version, "ready": True}


def install_worker_hot_update_hooks(worker_cls: type) -> None:
    setattr(worker_cls, "reload_trie", reload_trie)
