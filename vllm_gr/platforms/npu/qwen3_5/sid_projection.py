# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Verified SID-only projections for the native Qwen3.5 text decoder."""

from __future__ import annotations

import torch
from vllm.config import set_current_vllm_config
from vllm.logger import init_logger

from vllm_gr.ops.sliced_logits import is_supported_unquantized_lm_head

from ..candidates import StageProjection, StageVocabulary

logger = init_logger(__name__)


def _native_decoder(model, vocab_size: int):
    from vllm.model_executor.layers.logits_processor import LogitsProcessor
    from vllm.model_executor.layers.vocab_parallel_embedding import ParallelLMHead
    from vllm.model_executor.models.qwen3_5 import (
        Qwen3_5ForCausalLM,
        Qwen3_5ForConditionalGeneration,
    )

    if type(model) is Qwen3_5ForConditionalGeneration:
        if (
            getattr(model.compute_logits, "__func__", None)
            is not Qwen3_5ForConditionalGeneration.compute_logits
        ):
            return None
        model = model.language_model
    if type(model) is not Qwen3_5ForCausalLM:
        return None
    processor, head = model.logits_processor, model.lm_head
    weight = getattr(head, "weight", None)
    if (
        getattr(model.compute_logits, "__func__", None) is Qwen3_5ForCausalLM.compute_logits
        and type(processor) is LogitsProcessor
        and not processor.logits_as_input
        and processor.scale == 1.0
        and processor.soft_cap is None
        and getattr(processor, "head_dtype", None) in (None, torch.bfloat16)
        and type(head) is ParallelLMHead
        and is_supported_unquantized_lm_head(head)
        and getattr(head, "bias", None) is None
        and isinstance(weight, torch.Tensor)
        and weight.ndim == 2
        and weight.shape[0] >= vocab_size
        and weight.dtype == torch.bfloat16
    ):
        return model
    return None


def _matches_native(
    model, projection: StageProjection, vocab: StageVocabulary, max_width: int
) -> bool:
    """Probe every admitted row count without advancing model or caller RNG."""
    weight = projection.weights[0]
    generator = torch.Generator(device="cpu").manual_seed(2635)
    values = torch.randn(
        max_width, weight.shape[1], device="cpu", generator=generator, dtype=torch.float32
    )
    probe = values.to(device=weight.device, dtype=weight.dtype)
    checks = []
    for width in range(1, max_width + 1):
        hidden = probe[:width]
        full = model.compute_logits(hidden)
        if (
            full is None
            or full.shape != (width, vocab.full_vocab_size)
            or full.dtype != weight.dtype
        ):
            return False
        # Only Prefill uses stage A, and this profile admits one prompt.
        for stage in (0, 1, 2) if width == 1 else (1, 2):
            ids = vocab.stage_token_ids[stage]
            native = full.index_select(1, ids)
            compact = projection.compute_logits(hidden, stage)[:, : ids.numel()].contiguous()
            checks.append(native.view(torch.int16).eq(compact.view(torch.int16)).all())
        del full
    return bool(torch.stack(checks).all().item())


@torch.inference_mode()
def build_sid_projection(runner, vocab: StageVocabulary, max_width: int) -> StageProjection | None:
    """Recheck the loaded model and its weights on startup and every reload."""
    model = runner.get_model()
    decoder = _native_decoder(model, vocab.full_vocab_size)
    if decoder is None:
        logger.info("Using the native Qwen3.5 LM head for unsupported SID projection layout")
        return None
    projection = StageProjection.from_model(decoder, vocab)
    with set_current_vllm_config(runner.vllm_config):
        if _matches_native(model, projection, vocab, max_width):
            return projection
    projection.close()
    logger.warning("Qwen3.5 SID projection probe differed from the native head, using full logits")
    return None
