# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Ascend Beam candidate selection, catalog routing, and stage projections."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any

import numpy as np
import regex as re
import torch
import torch.nn.functional as F
from numpy.typing import NDArray

from vllm_gr.config import ConstraintBackendKind
from vllm_gr.constraints import npu_routing
from vllm_gr.constraints.backend import (
    BackendState,
    Capabilities,
    ConstraintBackendInfo,
    ConstraintMetadata,
    ConstraintOutput,
    HostRoots,
    SelectionRequest,
    SelectionResult,
    build_constraint_output,
    metadata_from_request,
    result_from_output,
    validate_select_inputs,
)
from vllm_gr.constraints.layout.csr3 import csr3_table_set
from vllm_gr.constraints.readiness import readiness_cases, run_device_readiness
from vllm_gr.constraints.scoring import center_and_scale, score_selected_tokens
from vllm_gr.constraints.table import CONSTRAINT_TABLE_TENSOR_NAMES, ConstraintTable

if TYPE_CHECKING:
    from .ops.candidate_topk import CandidateWorkspace


MAX_CONSTRAINED_TOP_K = 256
_SID_TOKEN = re.compile(r"<s_([abc])_([0-9]+)>")
ConstraintOp = Callable[..., tuple[torch.Tensor, torch.Tensor]]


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
    if temperatures.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise TypeError("temperatures must use float16, bfloat16, or float32")
    if (
        temperatures.device != logits.device
        or temperatures.ndim != 1
        or temperatures.numel() not in (1, rows)
    ):
        raise ValueError("temperatures must be one or one per row on logits.device")

    if logits.device.type == "npu":
        from .ops.candidate_topk import select_npu_candidates

        return ConstraintOutput(
            *select_npu_candidates(logits, temperatures, top_k, workspace=workspace)
        )

    # Host/reference execution retains the original stable FP32 oracle.
    temperature = temperatures.float().reshape(-1, 1)
    divisors = torch.where(temperature == 0, torch.ones_like(temperature), temperature)
    scores = logits.float().masked_fill(~torch.isfinite(logits), -float("inf"))
    scores, ids = torch.sort(scores, dim=-1, descending=True, stable=True)
    scores = center_and_scale(scores, scores[:, :1], divisors, top_k=top_k)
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

    @staticmethod
    def supports(model: torch.nn.Module) -> bool:
        """Direct projection must preserve the loaded model's logits implementation."""
        from vllm.model_executor.layers.logits_processor import LogitsProcessor

        from vllm_gr.models import projection_capabilities
        from vllm_gr.ops.sliced_logits import is_supported_unquantized_lm_head

        processor = getattr(model, "logits_processor", None)
        head = getattr(model, "lm_head", None)
        weight = getattr(head, "weight", None)
        return (
            projection_capabilities(model).indexed_stage
            and type(processor) is LogitsProcessor
            and not processor.logits_as_input
            and isinstance(weight, torch.Tensor)
            and weight.ndim == 2
            and weight.is_floating_point()
            and is_supported_unquantized_lm_head(head)
        )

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


def npu_trie_arrays(table: ConstraintTable, trie_id: int) -> tuple[NDArray[Any], ...]:
    """Rebase one root's CSR arrays without changing the canonical artifact."""
    tables = csr3_table_set(table, trie_id)
    return tuple(tables[name] for name in CONSTRAINT_TABLE_TENSOR_NAMES)


@dataclass(frozen=True, slots=True)
class ConstraintStageVocabulary(StageVocabulary):
    """Shared global stage maps and isolated root-local compact CSR tables."""

    prefix_token_maps: tuple[torch.Tensor, torch.Tensor]
    trie_tables: tuple[tuple[torch.Tensor, ...], ...]

    def local_prefixes(self, prefixes: torch.Tensor, step: int) -> torch.Tensor:
        padding = self.vocab_size - 1
        if step and prefixes.device.type == "npu" and prefixes.is_contiguous():
            from .ops.catalog_scoring import local_prefixes

            return local_prefixes(prefixes, self.prefix_token_maps, padding, step)

        local = torch.zeros_like(prefixes)
        for index in range(step):
            ids = prefixes[:, index].to(torch.int64)
            mapping = self.prefix_token_maps[index]
            in_range = ids.ge(0) & ids.lt(mapping.numel())
            mapped = mapping[ids.clamp(0, mapping.numel() - 1)]
            local[:, index] = torch.where(in_range, mapped, padding)
        return local

    def global_tokens(
        self, token_ids: torch.Tensor, valid_mask: torch.Tensor, step: int
    ) -> torch.Tensor:
        ids = self.stage_token_ids[step]
        mapped = ids[token_ids.to(torch.int64).clamp(0, ids.numel() - 1)].to(torch.int32)
        return torch.where(valid_mask, mapped, 0).contiguous()


def _build_constraint_stage_vocab(
    table: ConstraintTable, upload: Callable[[NDArray[Any]], torch.Tensor]
) -> ConstraintStageVocabulary | None:
    first, second, third = (
        np.unique(table.first_token_ids),
        np.unique(table.prefix1_values),
        np.unique(table.prefix2_values),
    )
    # xllm cannot use vocab_size - 1 as a first-prefix token.
    max_stage_size = max(first.size, second.size, third.size)
    vocab_size = ((max_stage_size + 1 + 127) // 128) * 128
    if vocab_size >= table.metadata.vocab_size:
        return None
    trie_tables = []
    for root in range(table.metadata.trie_count):
        root_first, offsets1, values1, _, offsets2, values2 = npu_trie_arrays(table, root)
        local_first = np.searchsorted(first, root_first).astype(np.int32)
        degrees = offsets1[root_first + 1] - offsets1[root_first]
        offsets = np.zeros(vocab_size + 1, dtype=np.int32)
        offsets[local_first + 1] = degrees
        offsets = np.cumsum(offsets, dtype=np.int64).astype(np.int32)
        second_values = np.searchsorted(second, values1).astype(np.int32)
        arrays = (
            local_first,
            offsets,
            second_values,
            np.repeat(local_first.astype(np.int64), degrees) * vocab_size
            + second_values.astype(np.int64),
            offsets2,
            np.searchsorted(third, values2).astype(np.int32),
        )
        trie_tables.append(tuple(upload(array) for array in arrays))
    prefix_maps = []
    for ids in (first, second):
        mapping = np.full(table.metadata.vocab_size, vocab_size - 1, dtype=np.int32)
        mapping[ids] = np.arange(ids.size, dtype=np.int32)
        prefix_maps.append(upload(mapping))
    stage_token_ids = (
        upload(first.astype(np.int64)),
        upload(second.astype(np.int64)),
        upload(third.astype(np.int64)),
    )
    return ConstraintStageVocabulary(
        full_vocab_size=table.metadata.vocab_size,
        vocab_size=vocab_size,
        stage_token_ids=stage_token_ids,
        prefix_token_maps=(prefix_maps[0], prefix_maps[1]),
        trie_tables=tuple(trie_tables),
    )


def _constraint_candidate_counts(
    prefixes: torch.Tensor, tables: tuple[torch.Tensor, ...], step: int, vocab_size: int
) -> torch.Tensor:
    """Derive validity from canonical legality, never from score sentinels."""
    first_ids, offsets1, _, pair_keys, offsets2, _ = tables
    if step == 0:
        return torch.full(
            (prefixes.shape[0],), first_ids.numel(), dtype=torch.int64, device=prefixes.device
        )
    first = prefixes[:, 0].to(torch.int64)
    first_valid = (first >= 0) & (first < vocab_size)
    safe_first = first.clamp(0, vocab_size - 1)
    if step == 1:
        counts = offsets1[safe_first + 1] - offsets1[safe_first]
        return torch.where(first_valid, counts, 0).to(torch.int64)
    second = prefixes[:, 1].to(torch.int64)
    valid = first_valid & (second >= 0) & (second < vocab_size)
    if pair_keys.numel() == 0:
        return torch.zeros_like(first)
    queries = safe_first * vocab_size + second.clamp(0, vocab_size - 1)
    positions = torch.searchsorted(pair_keys, queries)
    safe_positions = positions.clamp(0, pair_keys.numel() - 1)
    found = (positions < pair_keys.numel()) & (pair_keys[safe_positions] == queries)
    counts = offsets2[safe_positions + 1] - offsets2[safe_positions]
    return torch.where(valid & found, counts, 0).to(torch.int64)


def _resolve_constraint_op() -> ConstraintOp:
    # Import only at Ascend backend creation, not during plugin discovery.
    from .ops.xllm import require_ops

    return require_ops("rec_constrained_topk").rec_constrained_topk


class AscendConstraintBackend:
    """Own canonical root tables and dispatch xllm's legal-set Top-K."""

    def __init__(
        self,
        table: ConstraintTable,
        *,
        device: torch.device,
        max_top_k: int,
        max_rows: int,
        op: ConstraintOp | None = None,
        dtype: torch.dtype = torch.float32,
    ) -> None:
        if not 1 <= max_top_k <= MAX_CONSTRAINED_TOP_K or max_rows < 1:
            raise ValueError("unsupported Ascend constraint capacity")
        vocab = table.metadata.vocab_size
        for root in range(table.metadata.trie_count):
            last = (root + 1) * vocab - 1
            if table.prefix1_offsets[last] != table.prefix1_offsets[last + 1]:
                raise ValueError("xllm does not support an active prefix at vocab_size - 1")
        self._op: ConstraintOp | None = op if op is not None else _resolve_constraint_op()
        device_bytes = 0

        def upload(array: NDArray[Any]) -> torch.Tensor:
            nonlocal device_bytes
            tensor = torch.from_numpy(np.array(array, copy=True)).to(device=device)
            device_bytes += tensor.numel() * tensor.element_size()
            return tensor

        self._root_tables = tuple(
            tuple(upload(array) for array in npu_trie_arrays(table, root))
            for root in range(table.metadata.trie_count)
        )
        self._rank_temperature: torch.Tensor | None = upload(np.ones(1, dtype=np.float32))

        # The shared loader has no runner-specific plan options. Defer
        # compact-table preparation until the pre-publication runner hook.
        def build_stage_vocab() -> tuple[ConstraintStageVocabulary | None, int]:
            return _build_constraint_stage_vocab(table, upload), device_bytes

        self._build_stage_vocab: (
            Callable[[], tuple[ConstraintStageVocabulary | None, int]] | None
        ) = build_stage_vocab
        self._stage_vocab: ConstraintStageVocabulary | None = None
        self._stage_projection: StageProjection | None = None
        self._info = ConstraintBackendInfo(
            table_metadata=table.metadata,
            backend=ConstraintBackendKind.PLATFORM,
            max_top_k=max_top_k,
            max_rows=max_rows,
            host_memory_bytes=0,
            device_memory_bytes=device_bytes,
            capabilities=Capabilities(fixed_output=True, host_routing=True),
        )
        self._state = BackendState.INITIALIZING
        self._device = device
        self._dtype = dtype
        self._readiness_cases = tuple(
            case
            for root in range(table.metadata.trie_count)
            for case in readiness_cases(table, max_top_k, root)
        )
        try:
            self._verify()
        except BaseException:
            self.close()
            raise
        self._state = BackendState.READY

    def prepare_stage_vocab(self, enabled: bool) -> None:
        if self.state is not BackendState.READY:
            raise RuntimeError("Ascend constraint backend is not ready")
        build, self._build_stage_vocab = self._build_stage_vocab, None
        if enabled and build is not None:
            self._state = BackendState.INITIALIZING
            try:
                self._stage_vocab, device_bytes = build()
                self._info = replace(
                    self._info,
                    device_memory_bytes=device_bytes,
                    capabilities=replace(
                        self._info.capabilities, sliced_logits=self._stage_vocab is not None
                    ),
                )
                if self._stage_vocab is not None:
                    self._verify()
            except BaseException:
                self.close()
                raise
            self._state = BackendState.READY
        self._readiness_cases = ()

    def _verify(self) -> None:
        run_device_readiness(
            self,
            cases=self._readiness_cases,
            device=self._device,
            dtype=self._dtype,
            max_rows=self.info.max_rows,
            normalize_over_candidates=False,
            stage_vocab=self._stage_vocab,
        )

    @property
    def state(self) -> BackendState:
        return self._state

    @property
    def info(self) -> ConstraintBackendInfo:
        return self._info

    @property
    def stage_vocab(self) -> ConstraintStageVocabulary | None:
        return self._stage_vocab

    @property
    def stage_projection(self) -> StageProjection | None:
        return self._stage_projection

    def refresh_stage_projection(self, model: torch.nn.Module) -> None:
        if self.stage_vocab is None:
            raise ValueError("Stage LM Head needs an available stage vocabulary")
        projection = StageProjection.from_model(model, self.stage_vocab)
        if self._stage_projection is not None:
            self._stage_projection.close()
        self._stage_projection = projection

    def _active_stage_vocab(self, logits: torch.Tensor) -> ConstraintStageVocabulary | None:
        vocab = self._stage_vocab
        if vocab is not None and logits.ndim == 2 and logits.shape[1] == vocab.vocab_size:
            return vocab
        return None

    def _invoke(
        self, logits: torch.Tensor, metadata: ConstraintMetadata, root: int
    ) -> ConstraintOutput:
        if self._op is None or self._rank_temperature is None:
            raise RuntimeError("Ascend constraint backend is closed")
        tables = self._root_tables[root]
        stage_vocab = self._active_stage_vocab(logits)
        prefix = metadata.prefix_token_ids
        op_tables = tables
        if stage_vocab is not None:
            prefix = stage_vocab.local_prefixes(prefix, metadata.current_step)
            op_tables = stage_vocab.trie_tables[root]
        # xLLM replaces any slot below -3e38 with the level's first ID.
        # A positive temperature preserves order but can overflow in either
        # direction. Rank with bounded FP32 keys and score the original logits.
        if logits.device.type == "npu":
            from .ops.catalog_scoring import ranking_logits

            op_logits = ranking_logits(logits)
        else:
            op_logits = (logits.float() * 0.5).clamp_(-2.0e38, 2.0e38)
        args = (
            prefix.unsqueeze(1),
            *op_tables,
            self._rank_temperature,
            metadata.current_step,
            metadata.top_k,
            self.info.table_metadata.max_prefix1_degree,
            self.info.table_metadata.max_prefix2_degree,
        )
        token_ids, logprobs = self._op(op_logits, *args)
        del op_logits
        if logits.device.type == "npu":
            from .ops.catalog_mask import canonical_valid_mask

            # Compact projections remap the operator inputs, but validity is
            # defined by the original prefixes and the selected root's CSR.
            mask = canonical_valid_mask(
                metadata.prefix_token_ids,
                tables,
                self.info.table_metadata,
                metadata.current_step,
                metadata.top_k,
            )
        else:
            counts = _constraint_candidate_counts(
                metadata.prefix_token_ids,
                tables,
                metadata.current_step,
                self.info.table_metadata.vocab_size,
            )
            mask = (
                torch.arange(metadata.top_k, device=logits.device)[None, :] < counts[:, None]
            ).contiguous()
        build_constraint_output(token_ids, logprobs, mask, logits=logits, top_k=metadata.top_k)
        if logits.dtype == torch.float32:
            # Halving preserves the entire negative tail but can tie subnormals.
            # A second ordering preserves the upper range and ties only the tail.
            # Both sorts put the same number of upper keys first, so splice by
            # slot without a host readback or two live vocabulary-sized buffers.
            cutoff = -(2.0**127)
            upper_ids, upper_scores = self._op(
                logits.clamp(cutoff, torch.finfo(torch.float32).max), *args
            )
            build_constraint_output(
                upper_ids, upper_scores, mask, logits=logits, top_k=metadata.top_k
            )
            safe = token_ids.long().clamp_(0, logits.shape[1] - 1)
            token_ids = torch.where(logits.gather(1, safe) > cutoff, upper_ids, token_ids)
        # xLLM selects legal tokens but normalizes each prefix independently.
        # Score local IDs over the shared, unpadded window before global remapping.
        window = logits
        if stage_vocab is not None:
            stage_ids = stage_vocab.stage_token_ids[metadata.current_step]
            window = window[:, : stage_ids.numel()]
        scorer: Callable[[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor]
        scorer = score_selected_tokens
        if logits.device.type == "npu":
            from .ops.catalog_scoring import (
                MAX_WINDOW,
                score_compact_candidates,
                score_wide_candidates,
            )

            if window.shape[1] > MAX_WINDOW and window.stride(1) == 1:
                scorer = score_wide_candidates
            elif stage_vocab is not None and 0 < window.shape[1] <= MAX_WINDOW:
                token_ids, scores = score_compact_candidates(
                    window, token_ids, mask, metadata.temperatures, stage_ids
                )
                return ConstraintOutput(token_ids, scores, mask)
        scores = scorer(window, token_ids, mask, metadata.temperatures)
        if stage_vocab is not None:
            token_ids = stage_vocab.global_tokens(token_ids, mask, metadata.current_step)
        return ConstraintOutput(token_ids, scores, mask)

    def _select_rows(
        self, logits: torch.Tensor, metadata: ConstraintMetadata, roots: tuple[int, ...]
    ) -> ConstraintOutput:
        parts = []
        start = 0
        while start < len(roots):
            stop = start + 1
            while stop < len(roots) and roots[stop] == roots[start]:
                stop += 1
            temperatures = metadata.temperatures
            part = replace(
                metadata,
                prefix_token_ids=metadata.prefix_token_ids[start:stop],
                temperatures=temperatures
                if temperatures.numel() == 1
                else temperatures[start:stop],
                trie_ids=None,
            )
            parts.append(self._invoke(logits[start:stop], part, roots[start]))
            start = stop
        if len(parts) == 1:
            return parts[0]
        return ConstraintOutput(
            torch.cat([part.token_ids for part in parts], dim=0),
            torch.cat([part.logprobs for part in parts], dim=0),
            torch.cat([part.valid_mask for part in parts], dim=0),
        )

    def select_for_rows(
        self, logits: torch.Tensor, metadata: ConstraintMetadata, trie_ids: tuple[int, ...]
    ) -> ConstraintOutput:
        """Route immutable host root IDs in request-major physical row order."""
        if self.state is not BackendState.READY:
            raise RuntimeError("Ascend constraint backend is not ready or is closed")
        if not isinstance(trie_ids, tuple) or len(trie_ids) != logits.shape[0]:
            raise ValueError("trie_ids must be a tuple with one ID per logits row")
        if any(
            type(root) is not int or not 0 <= root < self.info.table_metadata.trie_count
            for root in trie_ids
        ):
            raise ValueError("trie_id is outside the constraint table")
        unrooted = replace(metadata, trie_ids=None)
        info = replace(self.info, table_metadata=replace(self.info.table_metadata, trie_count=1))
        stage_vocab = self._active_stage_vocab(logits)
        validate_select_inputs(
            logits,
            unrooted,
            info,
            expected_logits_vocab_size=stage_vocab.vocab_size if stage_vocab is not None else None,
        )
        if stage_vocab is None:
            return self._select_rows(logits, unrooted, trie_ids)
        return npu_routing.select_compact_rows(logits, unrooted, trie_ids, self._select_rows)

    def _select_checked(
        self, logits: torch.Tensor, metadata: ConstraintMetadata
    ) -> ConstraintOutput:
        stage_vocab = self._active_stage_vocab(logits)
        validate_select_inputs(
            logits,
            metadata,
            self.info,
            expected_logits_vocab_size=stage_vocab.vocab_size if stage_vocab is not None else None,
        )
        if self.info.table_metadata.trie_count == 1:
            return self._invoke(logits, metadata, 0)
        assert metadata.trie_ids is not None
        roots = tuple(metadata.trie_ids.to(device="cpu").tolist())
        return self._select_rows(logits, metadata, roots)

    def select(self, logits: torch.Tensor, metadata: ConstraintMetadata) -> ConstraintOutput:
        if self.state is not BackendState.READY:
            raise RuntimeError("Ascend constraint backend is not ready or is closed")
        return self._select_checked(logits, metadata)

    def select_for_readiness(
        self, logits: torch.Tensor, metadata: ConstraintMetadata
    ) -> ConstraintOutput:
        if self.state is not BackendState.INITIALIZING:
            raise RuntimeError("Ascend readiness requires an initializing backend")
        return self._select_checked(logits, metadata)

    def select_request(self, logits: torch.Tensor, request: SelectionRequest) -> SelectionResult:
        if isinstance(request.routing, HostRoots):
            metadata = ConstraintMetadata(
                request.prefixes, request.temperatures, request.step, request.top_k
            )
            output = self.select_for_rows(logits, metadata, request.routing.roots)
        else:
            output = self.select(logits, metadata_from_request(request))
        return result_from_output(output)

    def close(self) -> None:
        if self._stage_projection is not None:
            self._stage_projection.close()
            self._stage_projection = None
        self._root_tables = ()
        self._rank_temperature = None
        self._build_stage_vocab = None
        self._stage_vocab = None
        self._op = None
        self._readiness_cases = ()
        self._state = BackendState.CLOSED
