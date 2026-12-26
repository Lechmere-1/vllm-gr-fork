# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Ascend Beam limits checked before allocation or dispatch."""

from typing import Any

from vllm_gr.config import GRConfig, resolve_candidate_width
from vllm_gr.v1.beam.admission import beam_execution_batch_limit

NPU_UNCONSTRAINED_MAX_GENERATED_TOKENS = 6


def validate_unconstrained_steps(gr: GRConfig, max_tokens: int = 0) -> None:
    if max(gr.beam_max_decode_steps, max_tokens) > NPU_UNCONSTRAINED_MAX_GENERATED_TOKENS:
        raise ValueError(
            "NPU unconstrained beam_search supports "
            f"1..{NPU_UNCONSTRAINED_MAX_GENERATED_TOKENS} generated tokens"
        )


def beam_capacity(gr: GRConfig, scheduler: Any) -> tuple[int, int]:
    """Size logical Beam state separately from the physical Decode input rows."""
    budget = scheduler.max_num_batched_tokens
    limit = min(beam_execution_batch_limit(scheduler), budget)
    sizes = gr.deployment.beam_batch_sizes
    batch = max((size for size in sizes if size <= limit), default=0)
    if not batch:
        raise ValueError(f"No gr.beam_batch_sizes={list(sizes)} fit the scheduler limit {limit}")
    assert gr.beam_max_width is not None
    return batch, min(batch * gr.beam_max_width, budget)


def candidate_capacity(gr: GRConfig) -> int:
    """The number of columns allocated for each Beam row."""
    assert gr.beam_max_width is not None
    return max(gr.beam_max_width, resolve_candidate_width(gr))
