# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Shared lazy loader for the ops-rec Ascend operator library."""

from __future__ import annotations

from typing import Any

from .ops_rec_loader import custom_ops, has_op, reason

REQUIRED_OPS = (
    "cache_unshared_kv",
    "x_attention",
    "select_unshared_kv",
    "beam_search_group",
    "beam_search_rec_final_select",
    "rec_constrained_topk",
)


def require_ops(*names: str) -> Any:
    """Return the operator facade, or explain which part of it is unavailable."""
    module = custom_ops()
    if module is None:
        raise RuntimeError(
            _with_reason("Ascend requires the ops-rec operator wheel and CANN operators")
        )
    missing = [name for name in names if not has_op(name)]
    if missing:
        raise RuntimeError(_with_reason(f"ops_rec does not register {', '.join(missing)}"))
    return module


def _with_reason(message: str) -> str:
    """Append the loader's diagnosis so the caller sees the original cause."""
    detail = reason()
    return f"{message}: {detail}" if detail else message


__all__ = ["REQUIRED_OPS", "custom_ops", "has_op", "reason", "require_ops"]
