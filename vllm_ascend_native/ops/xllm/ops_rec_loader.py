# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Lazy loader for the ``ops-rec`` Ascend operator library.

``ops-rec`` registers the six fused OneRec beam-decode operators on
``torch.ops.ops_rec``.  The facade keeps the xLLM-era call surface: an
operator whose schema already matches is forwarded to its packet unchanged,
and the two whose argument order differs keep an explicit wrapper.
"""

from __future__ import annotations

import logging
import os
import threading
from collections.abc import Sequence
from typing import Any

import torch

_NAMESPACE = "ops_rec"

try:
    # vLLM configures only the ``vllm`` logger tree, with its own handler and
    # without propagation to the root logger; a name outside that tree has no
    # handler under the default configuration and emits nothing.
    from vllm.logger import init_logger as _init_logger

    _LOGGER = _init_logger(f"vllm.{__name__}")
except Exception:  # noqa: BLE001 - optional dependency probe  # pragma: no cover
    _LOGGER = logging.getLogger(__name__)

# VLLM_GR_OPS_REC_TRACE=1 logs the first call of each operator.
_TRACE_ENV = "VLLM_GR_OPS_REC_TRACE"
_TRACE_OFF = {"", "0", "false", "no", "off"}
_TRACED: set[str] = set()
# Serializes the first import; see load_ops_rec().
_PROBE_LOCK = threading.RLock()

# Public (xLLM-era) name -> registered schema spellings; canonical spelling first.
#
# The ops-rec Torch plugins at the pinned revision (``9203d49``) register both
# spellings of the two renamed operators, ``onerec_final_beam_select`` and
# ``beam_search_rec_final_select`` as well as ``rec_constrained_top_k`` and
# ``rec_constrained_topk``, with one implementation each.  Wheels built from
# that revision therefore resolve the canonical spelling.  The legacy entry
# only serves a wheel that registers the xLLM-era spelling alone, which none
# of the upstream revisions inspected for this loader does.
_SCHEMA_NAMES: dict[str, tuple[str, ...]] = {
    "cache_unshared_kv": ("cache_unshared_kv",),
    "x_attention": ("x_attention",),
    "select_unshared_kv": ("select_unshared_kv",),
    "beam_search_group": ("beam_search_group",),
    "beam_search_rec_final_select": (
        "onerec_final_beam_select",
        "beam_search_rec_final_select",
    ),
    "rec_constrained_topk": ("rec_constrained_top_k", "rec_constrained_topk"),
}

_CACHED: Any = None
_PROBED = False
_REASON = "not probed yet"
_RESOLVED: dict[str, bool] = {}


def _namespace() -> Any:
    """Return the ops-rec operator namespace (resolved lazily by torch.ops)."""
    return getattr(torch.ops, _NAMESPACE)


def _resolve_with_name(name: str) -> tuple[str, Any]:
    """Resolve one operator packet and its registered schema spelling."""
    namespace = _namespace()
    for candidate in _SCHEMA_NAMES[name]:
        if hasattr(namespace, candidate):
            op = getattr(namespace, candidate)
            if callable(op):
                return candidate, op
    raise AttributeError(
        f"ops_rec does not register operator '{name}' (tried: {', '.join(_SCHEMA_NAMES[name])})"
    )


def _resolve(name: str) -> Any:
    """Resolve one operator packet without logging availability probes."""
    return _resolve_with_name(name)[1]


def _trace_enabled() -> bool:
    """Read the trace switch when an operator is resolved.

    Only a value other than empty, ``0``, ``false``, ``no`` and ``off`` enables
    the trace, so that ``VLLM_GR_OPS_REC_TRACE=0`` keeps the plain path.
    """
    return os.environ.get(_TRACE_ENV, "").strip().lower() not in _TRACE_OFF


def _dispatch(name: str) -> Any:
    """Resolve one operator; when tracing, wrap it so its first call is logged.

    Backends resolve an operator once and keep the callable, so a lookup is not
    evidence that a kernel ran. Without the trace switch the packet itself is
    returned and calls keep their plain path.
    """
    candidate, op = _resolve_with_name(name)
    if not _trace_enabled():
        return op
    # The trace is an explicit diagnostic switch: raise this logger to INFO so
    # the dispatch lines are not dropped by the inherited WARNING level. The
    # switch is read per lookup, so the level follows the first traced lookup.
    if _LOGGER.getEffectiveLevel() > logging.INFO:
        _LOGGER.setLevel(logging.INFO)

    def traced(*args: Any, **kwargs: Any) -> Any:
        if name not in _TRACED:
            _TRACED.add(name)
            _LOGGER.info("ops-rec dispatch -> torch.ops.ops_rec.%s", candidate)
        return op(*args, **kwargs)

    return traced


class OpsRecOperators:
    """xLLM-compatible facade over the six ``torch.ops.ops_rec`` operators.

    ``cache_unshared_kv``, ``beam_search_group``, ``beam_search_rec_final_select``
    and ``rec_constrained_topk`` share the argument order and return value of
    their ops-rec schema.  Each one resolves lazily and forwards every call to
    the registered packet unchanged.  ``x_attention`` and ``select_unshared_kv``
    keep explicit wrappers because ops-rec orders their block tables differently.
    """

    def __getattr__(self, name: str) -> Any:
        """Return the packet of an operator that needs no argument mapping."""
        if name not in _SCHEMA_NAMES:
            raise AttributeError(f"{type(self).__name__!r} object has no operator {name!r}")
        return _dispatch(name)

    def x_attention(
        self,
        query: torch.Tensor,
        shared_key_block: torch.Tensor,
        shared_value_block: torch.Tensor,
        unshared_key_block: torch.Tensor,
        unshared_value_block: torch.Tensor,
        shared_block_tables: torch.Tensor | None,
        unshared_block_tables: torch.Tensor | None,
        shared_kv_lens: torch.Tensor,
        decode_step: torch.Tensor,
        scale_value: float = 0.0,
    ) -> torch.Tensor:
        """See :mod:`vllm_ascend_native.ops.xllm.xattention` for the ABI contract."""
        return _dispatch("x_attention")(
            query,
            shared_key_block,
            shared_value_block,
            unshared_key_block,
            unshared_value_block,
            unshared_block_tables,
            shared_kv_lens,
            decode_step,
            shared_block_tables,
            scale_value,
        )

    def select_unshared_kv(
        self,
        beam_index: torch.Tensor,
        key_blocks: Sequence[torch.Tensor],
        value_blocks: Sequence[torch.Tensor],
        block_table: torch.Tensor,
        group_token_num: torch.Tensor,
        decode_step: int,
        beam_size: int,
        layer_num: int,
    ) -> None:
        """Reorders every layer's unshared beam pool in place; returns ``None``."""
        _dispatch("select_unshared_kv")(
            beam_index,
            block_table,
            list(key_blocks),
            list(value_blocks),
            group_token_num,
            decode_step,
            beam_size,
            layer_num,
        )


def load_ops_rec() -> None:
    """Import ``ops_rec`` once; a missing wheel leaves :func:`custom_ops` as ``None``.

    The result is published only once the import has finished, so a caller that
    arrives during the first import waits for it and receives the same facade,
    or the same final diagnostic, as the caller that started the import. The
    lock is reentrant because the probe below resolves an operator through
    this module.
    """
    global _PROBED
    if _PROBED:
        return
    with _PROBE_LOCK:
        if _PROBED:
            return
        try:
            _import_ops_rec()
        finally:
            _PROBED = True


def _opp_was_preset(paths: str, package: str | None, variant: str | None) -> bool:
    """Match the imported wheel's family root or one of its vendor directories."""
    entries = (os.path.realpath(path) for path in paths.split(os.pathsep) if path)
    if not package or not variant or os.path.basename(package) == "ops_rec.py":
        # A standalone module can use a manually installed CANN vendor.
        return any(entry.endswith("/vendors/ops_rec") for entry in entries)
    root = os.path.realpath(os.path.join(os.path.dirname(package), "opp", variant))
    vendors = os.path.join(root, "vendors")
    return any(entry == root or os.path.dirname(entry) == vendors for entry in entries)


def _import_ops_rec() -> None:
    global _CACHED, _REASON
    # ops_rec rewrites this variable on import, possibly after CANN cached it.
    paths_before_import = os.environ.get("ASCEND_CUSTOM_OPP_PATH", "")
    try:
        import ops_rec  # side effect: registers torch.ops.ops_rec
    except Exception as exc:  # noqa: BLE001 - optional operator wheel
        _CACHED = None
        _REASON = f"importing ops_rec failed: {exc!r}"
        return
    package = getattr(ops_rec, "__file__", None)
    # The facade is published only after the probe, so a failed probe never
    # hands out an unverified one.
    operators = OpsRecOperators()
    try:
        _resolve("cache_unshared_kv")  # prove at least one kernel is registered
    except AttributeError as exc:
        _CACHED = None
        # A source tree shadowing the wheel has no compiled kernels.
        _REASON = (
            f"torch.ops.ops_rec is incomplete ({exc}); imported package: {package}. "
            "Check that the ops_rec wheel is installed and that the current "
            "directory is not the ops-rec source root."
        )
        return
    except Exception as exc:  # noqa: BLE001 - optional operator wheel
        _CACHED = None
        _REASON = f"probing ops_rec failed: {exc!r}; imported package: {package}"
        return
    _CACHED = operators
    _REASON = ""
    if _opp_was_preset(paths_before_import, package, getattr(ops_rec, "_variant", None)):
        return
    _LOGGER.warning(
        "ops-rec was imported lazily from %s and ASCEND_CUSTOM_OPP_PATH did not contain its "
        "vendor path before import. CANN may have already cached its "
        "custom-OPP vendor list, which makes the ops-rec kernels fail with "
        "'The tiling function does not exist'. From the vLLM-GR checkout, run "
        "'source tools/npu/ops_rec_env.sh && load_ops_rec_env' before launching Python.",
        package or "an unknown location",
    )


def custom_ops() -> Any | None:
    """Return the ops-rec operator facade, or ``None`` when unavailable."""
    load_ops_rec()
    return _CACHED


def reason() -> str:
    """Return why :func:`custom_ops` is unavailable ('' when it is available)."""
    load_ops_rec()
    return _REASON


def reset() -> None:
    """Clear the one-shot probe cache and the trace history."""
    global _CACHED, _PROBED, _REASON
    _CACHED = None
    _PROBED = False
    _REASON = "not probed yet"
    _RESOLVED.clear()
    _TRACED.clear()


def has_op(name: str) -> bool:
    """Return whether ops-rec actually registers the named operator."""
    load_ops_rec()
    if _CACHED is None or name not in _SCHEMA_NAMES:
        return False
    if name not in _RESOLVED:
        try:
            _resolve(name)
            _RESOLVED[name] = True
        except (AttributeError, KeyError, TypeError):
            _RESOLVED[name] = False
    return _RESOLVED[name]


__all__ = [
    "OpsRecOperators",
    "custom_ops",
    "has_op",
    "load_ops_rec",
    "reason",
    "reset",
]
