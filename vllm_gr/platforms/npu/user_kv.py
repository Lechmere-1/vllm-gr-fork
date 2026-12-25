# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""User KV admission from captures owned by the in-tree NPU backend."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.v1.executor.abstract import Executor


def supports_repeat_source(
    groups: Mapping[tuple[int, int], int],
    prompt_length: int,
    query: int,
    source_length: int,
    delta_enabled: bool = False,
) -> bool:
    """Check source compatibility for an already qualified target shape."""
    if source_length == prompt_length:
        return True
    prefix = prompt_length - query
    group = groups.get((prompt_length, query))
    source = groups.get((source_length, source_length - prefix))
    return group is not None and source is not None and (group == source or delta_enabled)


@dataclass(frozen=True, slots=True)
class AscendUserKVGraphPolicy:
    prefill_bounds: Mapping[int, int]
    decode_widths: frozenset[int]
    repeat_shapes: frozenset[tuple[int, int]] = frozenset()

    # (full, query) -> representative full length for this exact cached prefix.
    repeat_groups: Mapping[tuple[int, int], int] = field(default_factory=dict)
    delta_enabled: bool = False

    def supports_repeat_prefill(self, prompt_length: int, query: int, source_length: int) -> bool:
        target = (prompt_length, query)
        if target not in self.repeat_shapes or self.prefill_bounds.get(query, 0) < prompt_length:
            return False
        return supports_repeat_source(
            self.repeat_groups, prompt_length, query, source_length, self.delta_enabled
        )

    def validate_decode_width(self, width: int) -> None:
        if width not in self.decode_widths:
            raise ValueError("user_kv requires a captured xllm Beam FULL width for B=1")

    def validate_prefill(self, query_tokens: int, kv_tokens: int) -> None:
        if self.prefill_bounds.get(query_tokens, 0) < kv_tokens:
            raise ValueError(
                f"user_kv requires an exact TND Prefill capture for Q={query_tokens}, KV={kv_tokens}"
            )


def validate_ascend_user_kv_startup(config: VllmConfig) -> None:
    if config.device_config.device_type != "npu":
        raise ValueError("gr.user_kv requires an Ascend NPU")
    if config.model_config.enforce_eager:
        raise ValueError("gr.user_kv requires graph mode")
    if config.parallel_config.world_size != 1:
        raise ValueError("gr.user_kv requires a single Ascend rank (world_size=1)")


def load_ascend_user_kv_graph_policy(executor: Executor) -> AscendUserKVGraphPolicy:
    reports = executor.collective_rpc("get_gr_beam_graph_runtime_stats")
    if not isinstance(reports, (list, tuple)) or len(reports) != 1:
        raise ValueError("gr.user_kv requires exactly one Ascend Worker graph report")
    stats = reports[0]
    invalid_report = "gr.user_kv received an invalid Ascend Worker graph report"
    if not isinstance(stats, Mapping):
        raise ValueError(invalid_report)
    kv_bounds = stats.get("gr_prefill_kv_bounds", {})
    if not isinstance(kv_bounds, Mapping):
        raise ValueError(invalid_report)
    try:
        # Only the worker can determine which shared TND captures support B=1.
        bounds = {
            bucket: kv_bounds[f"{bucket}:1"]
            for bucket, batch in stats.get("gr_prefill_captures", ())
            if batch == 1
        }
        widths = frozenset(width for batch, width in stats.get("decode_shapes", ()) if batch == 1)
        repeat_shapes = frozenset((p, q) for p, q in stats.get("user_kv_repeat_shapes", ()))
        groups = {}
        for p, q, anchor in stats.get("user_kv_repeat_groups", ()):
            if (p, q) in groups or any(type(x) is not int for x in (p, q, anchor)):
                raise ValueError(invalid_report)
            groups[p, q] = anchor
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError(invalid_report) from error
    if any(
        type(bucket) is not int or type(bound) is not int or not 0 < bucket <= bound
        for bucket, bound in bounds.items()
    ) or any(type(width) is not int or width <= 0 for width in widths):
        raise ValueError(invalid_report)
    if not bounds or not widths:
        raise ValueError("gr.user_kv requires B=1 TND Prefill and xllm Beam FULL captures")
    if any(
        type(p) is not int
        or type(q) is not int
        or not 0 < q < p
        or p not in bounds
        or bounds.get(q, 0) < p
        for p, q in repeat_shapes
    ):
        raise ValueError(invalid_report)
    if any(
        (p, q) not in repeat_shapes or groups.get((anchor, anchor - (p - q))) != anchor
        for (p, q), anchor in groups.items()
    ):
        raise ValueError(invalid_report)
    delta_enabled = stats.get("user_kv_delta_enabled", False)
    if type(delta_enabled) is not bool:
        raise ValueError(invalid_report)
    return AscendUserKVGraphPolicy(bounds, widths, repeat_shapes, groups, delta_enabled)
