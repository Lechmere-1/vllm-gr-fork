# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Native execution options and device limits checked before allocation or dispatch."""

from collections.abc import Mapping
from typing import Any

import torch

from vllm_gr.config import GRConfig, resolve_candidate_width
from vllm_gr.v1.beam.admission import beam_execution_batch_limit

OPTIONS_KEY = "ascend_gr"
NPU_UNCONSTRAINED_MAX_GENERATED_TOKENS = 6
MAX_CONSTRAINED_TOP_K = 256


def read_execution_options(additional_config):
    options = (additional_config or {}).get(OPTIONS_KEY, {})
    if isinstance(options, Mapping) and "stage_lm_head" in options:
        raise ValueError("ascend_gr.stage_lm_head has moved to gr.npu_stage_lm_head")
    if not isinstance(options, Mapping) or options.keys() - {
        "offline_thinking",
        "enable_static_kernel",
        "enable_super_kernel",
    }:
        raise ValueError("Unknown Ascend GR backend option")
    for key in ("enable_static_kernel", "enable_super_kernel", "offline_thinking"):
        if type(options.get(key, False)) is not bool:
            raise ValueError(f"Ascend {key} must be a boolean")
    return options


def validate_constraint_backend(*, device, dtype, max_top_k):
    if device.type != "npu" or dtype not in (torch.float16, torch.bfloat16):
        raise ValueError("Ascend constraints require NPU FP16/BF16")
    if not 1 <= max_top_k <= MAX_CONSTRAINED_TOP_K:
        raise ValueError("Ascend Constraint Top-K supports at most 256 candidates")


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
