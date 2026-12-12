# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Ascend Beam candidate selection, catalog routing, and stage projections."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import regex as re
import torch
import torch.nn.functional as F

from vllm_gr.constraints.backend import ConstraintOutput

if TYPE_CHECKING:
    from vllm_gr.ops.npu.candidate_topk import CandidateWorkspace


_SID_TOKEN = re.compile(r"<s_([abc])_([0-9]+)>")


def select_unconstrained_candidates(
    logits: torch.Tensor,
    temperatures: torch.Tensor,
    top_k: int,
    *,
    workspace: CandidateWorkspace | None = None,
) -> ConstraintOutput:
    """Select from the full finite vocabulary with stable global-ID ties."""
    if logits.ndim != 2 or min(logits.shape) < 1:
        raise ValueError("logits must be a nonempty [rows, vocab] tensor")
    if logits.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise TypeError("logits must use float16, bfloat16, or float32")
    rows, vocab_size = logits.shape
    if type(top_k) is not int or top_k < 1:
        raise ValueError("top_k must be positive")
    if (
        temperatures.device != logits.device
        or temperatures.ndim != 1
        or temperatures.numel() not in (1, rows)
        or temperatures.dtype not in (torch.float16, torch.bfloat16, torch.float32)
    ):
        raise ValueError("temperatures must be one or one per row on logits.device")

    if logits.device.type == "npu":
        from vllm_gr.ops.npu.candidate_topk import select_npu_candidates

        return ConstraintOutput(
            *select_npu_candidates(logits, temperatures, top_k, workspace=workspace)
        )

    # Host/reference execution retains the original stable FP32 oracle.
    temperature = temperatures.float().reshape(-1, 1)
    divisors = torch.where(temperature == 0, torch.ones_like(temperature), temperature)
    scores = logits.float().masked_fill(~torch.isfinite(logits), -float("inf"))
    scores, ids = torch.sort(scores, dim=-1, descending=True, stable=True)
    maximum = scores[:, :1]
    maximum = torch.where(torch.isfinite(maximum), maximum, torch.zeros_like(maximum))
    # Center before scaling small temperatures; scale first for large ones
    # to avoid overflow from subtracting extreme mixed-sign logits.
    large = divisors.clamp_min(1.0)
    centered = scores / large - maximum / large
    scores = torch.where(
        centered == 0, torch.zeros_like(centered), centered / divisors.clamp_max(1.0)
    )
    normalizer = torch.logsumexp(scores, dim=-1, keepdim=True)
    normalizer = torch.where(torch.isfinite(normalizer), normalizer, torch.zeros_like(normalizer))
    count = min(top_k, vocab_size)
    selected = scores[:, :count]
    valid = torch.isfinite(selected)
    logprobs = (selected - normalizer).masked_fill(~valid, -float("inf"))
    token_ids = torch.zeros((rows, top_k), dtype=torch.int32, device=logits.device)
    output_scores = torch.full(
        (rows, top_k), -float("inf"), dtype=torch.float32, device=logits.device
    )
    valid_mask = torch.zeros((rows, top_k), dtype=torch.bool, device=logits.device)
    token_ids[:, :count].copy_(torch.where(valid, ids[:, :count], 0).to(torch.int32))
    output_scores[:, :count].copy_(logprobs)
    valid_mask[:, :count].copy_(valid)
    return ConstraintOutput(token_ids, output_scores, valid_mask)


@dataclass(frozen=True, slots=True)
class StageVocabulary:
    """Ascending global token IDs and common stage projection width."""

    full_vocab_size: int
    vocab_size: int
    stage_token_ids: tuple[torch.Tensor, torch.Tensor, torch.Tensor]


def build_sid_stage_vocab(
    tokenizer: Any, vocab_size: int, device: torch.device | str
) -> StageVocabulary:
    """Build independent SA, SB, SC maps from the model tokenizer."""
    vocabulary = tokenizer.get_vocab()
    if not isinstance(vocabulary, Mapping):
        raise TypeError("tokenizer.get_vocab() must return a mapping")
    stages: dict[str, list[int]] = {family: [] for family in "abc"}
    seen_ids: set[int] = set()
    seen_names: set[tuple[str, int]] = set()
    for token, token_id in vocabulary.items():
        match = _SID_TOKEN.fullmatch(token)
        if match is None:
            continue
        family, number = match.group(1), int(match.group(2))
        if type(token_id) is not int or not 0 <= token_id < vocab_size:
            raise ValueError(f"SID token {token!r} has an invalid token ID")
        if token_id in seen_ids or (family, number) in seen_names:
            raise ValueError(f"duplicate SID token ID or numeric name: {token!r}")
        seen_ids.add(token_id)
        seen_names.add((family, number))
        stages[family].append(token_id)
    if any(not ids for ids in stages.values()):
        raise ValueError("SID stage vocabulary requires all three families")
    maps = tuple(
        torch.tensor(sorted(stages[family]), dtype=torch.int64, device=device) for family in "abc"
    )
    return StageVocabulary(vocab_size, max(map(len, stages.values())), (maps[0], maps[1], maps[2]))


def select_sid_stage_candidates(
    logits: torch.Tensor,
    temperatures: torch.Tensor,
    top_k: int,
    stage_index: int,
    stage_vocab: StageVocabulary,
    *,
    compact_logits: bool = False,
    workspace: CandidateWorkspace | None = None,
) -> ConstraintOutput:
    """Normalize over the entire current SID family, excluding projection padding."""
    if stage_index not in (0, 1, 2):
        raise ValueError("SID stage index must be 0, 1, or 2")
    ids = stage_vocab.stage_token_ids[stage_index]
    width = stage_vocab.vocab_size if compact_logits else stage_vocab.full_vocab_size
    if logits.ndim != 2 or logits.shape[1] != width or ids.device != logits.device:
        raise ValueError("SID logits do not match the stage vocabulary")
    selected = logits[:, : ids.numel()] if compact_logits else logits.index_select(1, ids)
    local = select_unconstrained_candidates(selected, temperatures, top_k, workspace=workspace)
    mapped = ids.index_select(0, local.token_ids.flatten().to(torch.int64))
    mapped = mapped.reshape_as(local.token_ids).to(torch.int32)
    return ConstraintOutput(
        torch.where(local.valid_mask, mapped, 0), local.logprobs, local.valid_mask
    )


class StageProjection:
    """Own indexed unquantized LM-head rows without patching the native model."""

    def __init__(
        self,
        weight: torch.Tensor,
        stage_vocab: StageVocabulary,
        *,
        bias: torch.Tensor | None = None,
        head_dtype: torch.dtype | None = None,
        scale: float = 1.0,
        soft_cap: float | None = None,
    ) -> None:
        self.vocab_size = stage_vocab.vocab_size
        self.dtype = head_dtype or weight.dtype
        self.scale = scale
        self.soft_cap = soft_cap
        with torch.no_grad():
            self.weights = tuple(
                weight.index_select(0, ids).to(dtype=self.dtype)
                for ids in stage_vocab.stage_token_ids
            )
            self.biases = tuple(
                None if bias is None else bias.index_select(0, ids).to(dtype=self.dtype)
                for ids in stage_vocab.stage_token_ids
            )
        self.device_memory_bytes = sum(
            tensor.numel() * tensor.element_size()
            for tensor in (*self.weights, *self.biases)
            if tensor is not None
        )

    @classmethod
    def from_model(cls, model: torch.nn.Module, stage_vocab: StageVocabulary) -> StageProjection:
        head = model.lm_head
        processor = model.logits_processor
        return cls(
            head.weight,
            stage_vocab,
            bias=getattr(head, "bias", None),
            head_dtype=getattr(processor, "head_dtype", None),
            scale=processor.scale,
            soft_cap=processor.soft_cap,
        )

    def compute_logits(self, hidden_states: torch.Tensor, stage_index: int) -> torch.Tensor:
        if stage_index not in (0, 1, 2):
            raise ValueError("projection stage index must be 0, 1, or 2")
        logits = F.linear(
            hidden_states.to(dtype=self.dtype), self.weights[stage_index], self.biases[stage_index]
        )
        if self.soft_cap is not None:
            logits = torch.tanh(logits / self.soft_cap) * self.soft_cap
        if self.scale != 1.0:
            logits *= self.scale
        return F.pad(logits, (0, self.vocab_size - logits.shape[-1]), value=-float("inf"))

    def close(self) -> None:
        self.weights = ()
        self.biases = ()


class ProjectedConstraintBackend:
    """Keep a native constraint table and its optional projection together."""

    def __init__(self, backend, model, project: bool) -> None:
        self.backend = backend
        self.stage_projection: StageProjection | None = None
        if project:
            self.refresh_stage_projection(model)

    def __getattr__(self, name):
        return getattr(self.backend, name)

    @property
    def device_memory_bytes(self) -> int:
        projection = self.stage_projection
        return self.info.device_memory_bytes + (
            projection.device_memory_bytes if projection is not None else 0
        )

    def refresh_stage_projection(self, model) -> None:
        stage_vocab = getattr(self.backend, "stage_vocab", None)
        if stage_vocab is None or stage_vocab.vocab_size >= self.info.table_metadata.vocab_size:
            return
        projection = StageProjection.from_model(model, stage_vocab)
        if self.stage_projection is not None:
            self.stage_projection.close()
        self.stage_projection = projection

    def close(self) -> None:
        if self.stage_projection is not None:
            self.stage_projection.close()
        self.backend.close()
