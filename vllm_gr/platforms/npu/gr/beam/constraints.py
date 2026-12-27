# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Constraint table ownership and legal candidate selection."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace
from itertools import groupby
from typing import Any

import numpy as np
import torch
from numpy.typing import NDArray

from vllm_gr.config import ConstraintBackendKind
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
from vllm_gr.constraints.scoring import score_selected_tokens
from vllm_gr.constraints.table import CONSTRAINT_TABLE_TENSOR_NAMES, ConstraintTable
from vllm_gr.platforms.npu.gr.options import MAX_CONSTRAINED_TOP_K

from .projection import StageProjection, StageVocabulary
from .routing import select_compact_rows
from .sid_exclusions import SidExclusions

ConstraintOp = Callable[..., tuple[torch.Tensor, torch.Tensor]]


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
            from vllm_gr.platforms.npu.gr.beam.catalog_scoring import local_prefixes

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
    from vllm_ascend_native.ops.xllm.loader import require_ops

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

        # An unused Trie with a high degree must never trigger refill work.
        degrees = []
        tables = []
        for root in range(table.metadata.trie_count):
            arrays = npu_trie_arrays(table, root)
            degrees.append(
                table.metadata.max_prefix2_degree
                if table.metadata.trie_count == 1
                else int(np.diff(arrays[4]).max(initial=0))
            )
            tables.append(tuple(upload(array) for array in arrays))
        self._root_degrees = tuple(degrees)
        self._root_tables = tuple(tables)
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
        ids, mask = self._rank(logits, metadata, root)
        return self._score(logits, metadata, ids, mask)

    def _rank(
        self, logits: torch.Tensor, metadata: ConstraintMetadata, root: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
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
            from vllm_gr.platforms.npu.gr.beam.catalog_scoring import ranking_logits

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
            from vllm_gr.platforms.npu.gr.beam.catalog_mask import canonical_valid_mask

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
        return token_ids, mask

    def _score(
        self,
        logits: torch.Tensor,
        metadata: ConstraintMetadata,
        token_ids: torch.Tensor,
        mask: torch.Tensor,
    ) -> ConstraintOutput:
        stage_vocab = self._active_stage_vocab(logits)
        # xLLM selects legal tokens but normalizes each prefix independently.
        # Score local IDs over the shared, unpadded window before global remapping.
        window = logits
        if stage_vocab is not None:
            stage_ids = stage_vocab.stage_token_ids[metadata.current_step]
            window = window[:, : stage_ids.numel()]
        scorer: Callable[[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor]
        scorer = score_selected_tokens
        if logits.device.type == "npu":
            from vllm_gr.platforms.npu.gr.beam.catalog_scoring import (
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
        return self._join_rows(parts)

    @staticmethod
    def _join_rows(parts: list[ConstraintOutput]) -> ConstraintOutput:
        if len(parts) == 1:
            return parts[0]
        return ConstraintOutput(
            torch.cat([part.token_ids for part in parts], dim=0),
            torch.cat([part.logprobs for part in parts], dim=0),
            torch.cat([part.valid_mask for part in parts], dim=0),
        )

    def profile_exclusions(
        self, logits: torch.Tensor, metadata: ConstraintMetadata, batch: int, storage: torch.Tensor
    ) -> None:
        """Exercise the largest active root and the widest possible refill."""
        rows = logits.shape[0]
        limit = storage.shape[-1]
        # Fold all list slots into one dummy prompt for uneven row counts.
        # Refill must still cover min(rows, batch * limit) lanes, even on misses.
        count = batch if rows % batch == 0 else 1
        slots = batch * limit // count
        data = storage[:, :batch].view(2, count, slots)
        exclusions = SidExclusions(data[0], data[1].flatten(), (slots,) * count)
        root = self._root_degrees.index(max(self._root_degrees))
        degree = self._root_degrees[root]
        parents = logits.new_zeros(rows, dtype=torch.float32)
        widths = [metadata.top_k]
        if 1 < degree <= metadata.top_k:
            widths.append(degree - 1)
        for k in widths:
            self.select_excluding(
                logits,
                replace(metadata, current_step=2, top_k=k),
                (root,) * rows,
                exclusions,
                parents,
            )

    def select_excluding(
        self,
        logits: torch.Tensor,
        metadata: ConstraintMetadata,
        roots: tuple[int, ...],
        exclusions: SidExclusions,
        parent_scores: torch.Tensor,
    ) -> tuple[ConstraintOutput, torch.Tensor]:
        """Preserve shared-window scores and report loss of viable paths per prompt."""
        if metadata.current_step != 2:
            raise ValueError("excluded_sids requires the final step of a three-token SID")
        metadata = self._validate_rows(logits, metadata, roots)
        groups = exclusions.lookup(metadata.prefix_token_ids)
        batch, width = groups.shape
        parents = parent_scores.reshape(-1, 1)
        parts = []
        lost = []
        begin = 0
        # Physical rows of a prompt share the same root. Never copy the
        # vocabulary-sized logits to group disjoint runs or refill a row.
        for root, run in groupby(roots[::width]):
            end = begin + sum(1 for _ in run)
            sl = slice(begin * width, end * width)
            temps = metadata.temperatures
            part = replace(
                metadata,
                prefix_token_ids=metadata.prefix_token_ids[sl],
                temperatures=temps if temps.numel() == 1 else temps[sl],
            )
            counts = exclusions.prefix_counts[begin:end]
            capacity = sum(min(n, width) for n in counts)
            result, removed = self._exclude_run(
                logits[sl], part, root, exclusions, groups[begin:end], parents[sl], capacity
            )
            parts.append(result)
            lost.append(removed)
            begin = end
        result = self._join_rows(parts)
        before = torch.cat(lost).view(batch, -1).any(dim=1)
        after = result.valid_mask & torch.isfinite(parents + result.logprobs)
        return result, before & ~after.view(batch, -1).any(dim=1)

    def _exclude_run(
        self,
        logits: torch.Tensor,
        metadata: ConstraintMetadata,
        root: int,
        exclusions: SidExclusions,
        groups: torch.Tensor,
        parents: torch.Tensor,
        capacity: int,
    ) -> tuple[ConstraintOutput, torch.Tensor]:
        ids, mask = self._rank(logits, metadata, root)
        compact = self._active_stage_vocab(logits)
        tokens = ids if compact is None else compact.global_tokens(ids, mask, metadata.current_step)
        removed = mask & exclusions.matches(groups, tokens) if capacity else torch.zeros_like(mask)
        k = metadata.top_k
        if capacity and self._root_degrees[root] > k:
            # Bound the CSR work by listed prefixes without a host readback.
            # Inactive beams may all carry the same padding prefix, e.g. (0, 0).
            # Only live parents count against the distinct-prefix bound.
            hit = removed.any(dim=1) & torch.isfinite(parents[:, 0])
            ranks = hit.long().cumsum(0) - 1
            rows = torch.arange(len(hit), device=logits.device)
            slots = rows.new_full((capacity + 1,), logits.shape[0])
            slots.scatter_(0, torch.where(hit, ranks, capacity), rows)
            refill_ids, valid = self._refill(
                logits, metadata, root, exclusions, groups, slots[:-1], compact
            )
            restore = ranks.clamp_min(0)
            # Score both sets in one pass over the original, unpadded window.
            # Adding a delta to an already rounded logprob can flip Top-1 or
            # lose a finite FP32 score at the overflow boundary.
            ids = torch.cat((ids, refill_ids[restore]), dim=1)
            mask = torch.cat((mask, valid[restore]), dim=1)
        scored = self._score(logits, metadata, ids, mask)
        scores = scored.logprobs[:, :k]
        lost = removed & torch.isfinite(parents + scores)
        keep = mask[:, :k] & ~removed
        if ids.shape[1] > k:
            refill = lost.any(dim=1, keepdim=True)
            tokens = torch.where(refill, scored.token_ids[:, k:], tokens)
            scores = torch.where(refill, scored.logprobs[:, k:], scores)
            keep = torch.where(refill, mask[:, k:] & torch.isfinite(scores), keep)
        return ConstraintOutput(
            torch.where(keep, tokens, 0), torch.where(keep, scores, -torch.inf), keep
        ), lost

    def _refill(
        self,
        logits: torch.Tensor,
        metadata: ConstraintMetadata,
        root: int,
        exclusions: SidExclusions,
        groups: torch.Tensor,
        rows: torch.Tensor,
        compact: ConstraintStageVocabulary | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Rank only the selected root's legal children, before the local cutoff."""
        _, _, _, keys, offsets, children = self._root_tables[root]
        live = rows < logits.shape[0]
        selected = rows.clamp_max(logits.shape[0] - 1)
        a, b = metadata.prefix_token_ids[selected, :2].long().unbind(1)
        pair = a * self.info.table_metadata.vocab_size + b
        pos = torch.searchsorted(keys, pair).clamp_max(keys.numel() - 1)
        degree = self._root_degrees[root]
        cols = torch.arange(degree, device=logits.device)
        index = offsets[pos, None] + cols
        legal = live[:, None] & (index < offsets[pos + 1, None])
        index.clamp_max_(children.numel() - 1)
        ids = children[index]
        banned = exclusions.matches(groups.flatten()[selected], ids)
        # Compact and full CSR have identical edge order. Use global IDs for
        # exclusion matching and projection-local IDs only for the logits read.
        local = ids if compact is None else compact.trie_tables[root][5][index]
        raw = logits[selected[:, None], local.long()].float()
        values, order = raw.masked_fill(~legal | banned, -torch.inf).topk(metadata.top_k, dim=1)

        return local.gather(1, order), torch.isfinite(values)

    def _validate_rows(
        self, logits: torch.Tensor, metadata: ConstraintMetadata, trie_ids: tuple[int, ...]
    ) -> ConstraintMetadata:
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
        return unrooted

    def select_for_rows(
        self, logits: torch.Tensor, metadata: ConstraintMetadata, trie_ids: tuple[int, ...]
    ) -> ConstraintOutput:
        """Route immutable host root IDs in request-major physical row order."""
        unrooted = self._validate_rows(logits, metadata, trie_ids)
        if self._active_stage_vocab(logits) is None:
            return self._select_rows(logits, unrooted, trie_ids)
        return select_compact_rows(logits, unrooted, trie_ids, self._select_rows)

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
        self._root_degrees = ()
        self._rank_temperature = None
        self._build_stage_vocab = None
        self._stage_vocab = None
        self._op = None
        self._readiness_cases = ()
        self._state = BackendState.CLOSED
