# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Host oracles for the Ascend candidate and stage projection contracts."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import Mock

import numpy as np
import pytest
import torch

from tests.ascend.sid_reference import SIDReference
from tests.helpers.npu import require_npu
from vllm_gr.constraints.artifact_compiler import ConstraintTableArtifactCompiler
from vllm_gr.constraints.backend import (
    INVALID_LOGIT,
    BackendState,
    ConstraintMetadata,
    HostRoots,
    SelectionRequest,
)
from vllm_gr.constraints.json_compiler import compile_relations_json
from vllm_gr.platforms.npu.gr import output as gr_output
from vllm_gr.platforms.npu.gr import runner as gr_runner
from vllm_gr.platforms.npu.gr.beam import constraints
from vllm_gr.platforms.npu.gr.beam.candidates import (
    select_sid_stage_candidates,
    select_unconstrained_candidates,
)
from vllm_gr.platforms.npu.gr.beam.constraints import (
    AscendConstraintBackend,
    npu_trie_arrays,
)
from vllm_gr.platforms.npu.gr.beam.projection import (
    StageProjection,
    StageVocabulary,
)
from vllm_gr.platforms.npu.gr.sid_vocab import parse_sid_vocab


@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.cpu_test  # type: ignore[misc]
def test_unconstrained_candidates_normalize_over_full_finite_vocab() -> None:
    logits = torch.tensor([[1.0, 3.0, 3.0, -2.0, float("nan")], [float("inf")] * 5])
    result = select_unconstrained_candidates(logits, torch.tensor([0.0, 1.0]), 6)
    assert result.token_ids.tolist() == [[1, 2, 0, 3, 0, 0], [0] * 6]
    assert result.valid_mask.tolist() == [[True] * 4 + [False] * 2, [False] * 6]
    expected = logits[0, :4].log_softmax(dim=-1)
    torch.testing.assert_close(result.logprobs[0, :4], expected[torch.tensor([1, 2, 0, 3])])
    assert torch.isneginf(result.logprobs[~result.valid_mask]).all()


@pytest.mark.parametrize("temperature", [1e-40, 3e38])  # type: ignore[misc]
@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.cpu_test  # type: ignore[misc]
def test_unconstrained_extreme_temperatures_keep_finite_maximum(temperature: float) -> None:
    logits = torch.tensor([[2.0, 1.0, 2.0, -3e38]], dtype=torch.float32)
    result = select_unconstrained_candidates(logits, torch.tensor([temperature]), 4)
    assert result.token_ids[0, :2].tolist() == [0, 2]
    assert result.valid_mask[0, :2].all()
    assert torch.isfinite(result.logprobs[0, :2]).all()


@pytest.mark.parametrize(  # type: ignore[misc]
    "scale,soft_cap", [(1.0, None), (2.0, None), (1.0, 2.0), (0.5, 2.0)]
)
@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.cpu_test  # type: ignore[misc]
def test_sid_stage_projection_and_full_logits_match_without_padding_mass(
    scale: float, soft_cap: float | None
) -> None:
    tokens = {
        "<s_a_8>": 11,
        "<s_a_1>": 6,
        "<s_b_0>": 2,
        "<s_c_0>": 4,
        "<s_c_1>": 8,
        "<s_c_2>": 3,
        "other": 9,
    }
    vocab = StageVocabulary.from_token_ids(parse_sid_vocab(tokens, 16), 16, "cpu")
    assert [ids.tolist() for ids in vocab.stage_token_ids] == [[6, 11], [2], [3, 4, 8]]
    weight = torch.randn(16, 4, generator=torch.Generator().manual_seed(557))
    bias = torch.randn(16, generator=torch.Generator().manual_seed(17))
    hidden = torch.arange(8, dtype=torch.float32).reshape(2, 4)
    model = cast(
        torch.nn.Module,
        SimpleNamespace(
            lm_head=SimpleNamespace(weight=weight, bias=bias),
            logits_processor=SimpleNamespace(scale=scale, soft_cap=soft_cap, head_dtype=None),
        ),
    )
    projection = StageProjection.from_model(model, vocab)
    full = torch.nn.functional.linear(hidden, weight, bias)
    if soft_cap is not None:
        full = torch.tanh(full / soft_cap) * soft_cap
    full *= scale
    for stage, ids in enumerate(vocab.stage_token_ids):
        compact = projection.compute_logits(hidden, stage)
        torch.testing.assert_close(compact[:, : ids.numel()], full.index_select(1, ids))
        assert torch.isneginf(compact[:, ids.numel() :]).all()
        temps = torch.ones(2)
        full_result = select_sid_stage_candidates(full, temps, 4, stage, vocab)
        # Padding is deliberately large to prove it is not normalized.
        compact[:, ids.numel() :] = 1000
        compact_result = select_sid_stage_candidates(
            compact, temps, 4, stage, vocab, compact_logits=True
        )
        torch.testing.assert_close(full_result.token_ids, compact_result.token_ids)
        torch.testing.assert_close(full_result.valid_mask, compact_result.valid_mask)
        torch.testing.assert_close(full_result.logprobs, compact_result.logprobs)
    # Equal logits in stage C are sorted by global token ID.
    tied = select_sid_stage_candidates(torch.zeros(1, 16), torch.ones(1), 4, 2, vocab)
    assert tied.token_ids.tolist() == [[3, 4, 8, 0]]


_ROOTS = [
    [(11, 7, 101), (11, 7, 211), (53, 137, 221)],
    [(11, 7, 0), (11, 7, 451), (237, 399, 499)],
    [(11, 6, 7), (33, 21, 501)],
]


class _TableTokenizer:
    def convert_tokens_to_ids(self, tokens: list[str]) -> list[int]:
        return [int(token) for token in tokens]


def _table(roots: list[list[tuple[int, int, int]]] | None = None, *, vocab_size: int = 512) -> Any:
    return ConstraintTableArtifactCompiler(
        _TableTokenizer(), vocab_size, tokenizer_digest="sha256:" + "b" * 64
    ).compile_tries(
        [
            compile_relations_json([[str(token) for token in triple] for triple in root])
            for root in (_ROOTS if roots is None else roots)
        ]
    )


def _no_suffix_budget() -> SimpleNamespace:
    return SimpleNamespace(
        missing_bytes=0,
        stage_missing_bytes=lambda step, batch: 0,
        stage_shapes=lambda step, batch: (),
    )


def _fused_candidate_set_op(
    logits: torch.Tensor,
    sequence_group: torch.Tensor,
    first_token_ids: torch.Tensor,
    offsets1: torch.Tensor,
    values1: torch.Tensor,
    pair_keys: torch.Tensor,
    offsets2: torch.Tensor,
    values2: torch.Tensor,
    temperatures: torch.Tensor,
    step: int,
    top_k: int,
    max_prefix1_degree: int,
    max_prefix2_degree: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Stand-in for native ABI, independently enumerating each legal bucket."""
    del max_prefix1_degree, max_prefix2_degree
    assert logits.dtype == torch.float32  # xLLM ranks widened inputs.
    token_ids = torch.full((logits.shape[0], top_k), -1, dtype=torch.int32)
    logprobs = torch.full((logits.shape[0], top_k), INVALID_LOGIT, dtype=torch.float32)
    for row, prefix in enumerate(sequence_group[:, 0].tolist()):
        if step == 0:
            candidates = first_token_ids.tolist()
        elif step == 1:
            candidates = (
                values1[int(offsets1[prefix[0]]) : int(offsets1[prefix[0] + 1])].tolist()
                if 0 <= prefix[0] < logits.shape[1]
                else []
            )
        else:
            key = prefix[0] * logits.shape[1] + prefix[1]
            key_list = pair_keys.tolist()
            if (
                0 <= prefix[0] < logits.shape[1]
                and 0 <= prefix[1] < logits.shape[1]
                and key in key_list
            ):
                index = key_list.index(key)
                candidates = values2[int(offsets2[index]) : int(offsets2[index + 1])].tolist()
            else:
                candidates = []
        if candidates:
            temp = float(temperatures[0 if temperatures.numel() == 1 else row]) or 1.0
            scaled = logits[row, candidates] / temp
            scores = scaled.log_softmax(dim=-1)
            order = torch.argsort(scaled, descending=True, stable=True)[:top_k]
            count = order.numel()
            # xLLM substitutes the level's first ID even for a single low slot.
            fallback = (first_token_ids, values1, values2)[step][0]
            replaced = scaled[order] < -3.0e38
            selected = torch.tensor(candidates, dtype=torch.int32)[order]
            token_ids[row, :count] = torch.where(replaced, fallback, selected)
            logprobs[row, :count] = torch.where(replaced, INVALID_LOGIT, scores[order])
    return token_ids, logprobs


@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.cpu_test  # type: ignore[misc]
def test_root_rebasing_keeps_artifact_immutable() -> None:
    table = _table()
    before = tuple(getattr(table, name).tobytes() for name in table.tensor_names)
    for root, triples in enumerate(_ROOTS):
        first, offsets1, values1, keys, offsets2, values2 = npu_trie_arrays(table, root)
        assert first.tolist() == sorted({triple[0] for triple in triples})
        assert offsets1[0] == offsets2[0] == 0
        assert offsets1[-1] == values1.size == keys.size
        assert offsets2[-1] == values2.size
        assert np.all(keys < table.metadata.vocab_size**2)
    assert tuple(getattr(table, name).tobytes() for name in table.tensor_names) == before


@pytest.mark.parametrize("compact", [False, True])  # type: ignore[misc]
@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.cpu_test  # type: ignore[misc]
def test_constraint_profile_widens_full_decode_batch(
    compact: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    from vllm_gr.config import GRConfig
    from vllm_gr.platforms.npu.gr.beam.warmup import _profile_constraint_selection

    calls = []
    windows: list[int] = []
    score = constraints.score_selected_tokens

    def observe_scores(window: torch.Tensor, *args: Any) -> torch.Tensor:
        windows.append(window.shape[1])
        return score(window, *args)

    def observe(logits: torch.Tensor, *args: Any) -> tuple[torch.Tensor, torch.Tensor]:
        calls.append((logits.shape, logits.dtype))
        return _fused_candidate_set_op(logits, *args)

    device = torch.device("cpu")
    # The widest unpadded stage still uses dense scoring, unlike the full head.
    table = ConstraintTableArtifactCompiler(
        _TableTokenizer(), 12288, tokenizer_digest="sha256:" + "b" * 64
    ).compile_catalog([[str(i // 64), str(i + 128), "9000"] for i in range(8192)])
    backend = AscendConstraintBackend(table, device=device, max_top_k=4, max_rows=16, op=observe)
    backend.prepare_stage_vocab(compact)
    if compact:
        model = SimpleNamespace(
            lm_head=torch.nn.Linear(2, 12288, bias=False, dtype=torch.bfloat16),
            logits_processor=SimpleNamespace(scale=1.0, soft_cap=None),
        )
        backend.refresh_stage_projection(cast(Any, model))
    calls.clear()
    monkeypatch.setattr(constraints, "score_selected_tokens", observe_scores)
    runner = SimpleNamespace(
        device=device,
        profile_full_logits=lambda rows: torch.zeros(rows, 12288, dtype=torch.bfloat16),
        beam_execution=SimpleNamespace(gr_config=GRConfig(beam_max_width=4)),
        vllm_config=SimpleNamespace(
            scheduler_config=SimpleNamespace(max_num_seqs=4, max_num_batched_tokens=16),
            model_config=SimpleNamespace(
                head_dtype=None, dtype=torch.bfloat16, get_vocab_size=lambda: 12288
            ),
        ),
    )
    _profile_constraint_selection(runner, backend)
    expected = [((16, 12288), torch.float32)]
    if compact:
        expected.extend([((n, 8320), torch.float32) for n in (4, 16, 16)])
    assert calls == expected
    assert windows == ([12288, 128, 8192, 1] if compact else [12288])
    backend.close()


@pytest.mark.parametrize("compact", [False, True])  # type: ignore[misc]
@pytest.mark.parametrize(  # type: ignore[misc]
    "batches,limit,budget,stage_rows,multi_batch",
    [
        ((1,), 4, 16, (1, 4, 8), 0),
        ((2,), 4, 16, (2, 8, 16), 2),
        ((1, 2, 4), 2, 16, (2, 8, 16), 2),
        ((1, 2, 4), 4, 3, (2, 3, 3), 2),
        ((4,), 4, 8, (4, 8, 8), 4),
        ((4,), 4, 16, (4, 16, 16), 4),
    ],
)
@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.cpu_test  # type: ignore[misc]
def test_constraint_profile_probes_admitted_multi_root_routes(
    compact: bool,
    batches: tuple[int, ...],
    limit: int,
    budget: int,
    stage_rows: tuple[int, int, int],
    multi_batch: int,
) -> None:
    from vllm_gr.config import GRConfig
    from vllm_gr.config.models import DeploymentOptions
    from vllm_gr.platforms.npu.gr.beam.warmup import _profile_constraint_selection

    calls: list[torch.Size] = []

    def observe(logits: torch.Tensor, *args: Any) -> tuple[torch.Tensor, torch.Tensor]:
        calls.append(logits.shape)
        return _fused_candidate_set_op(logits, *args)

    device = torch.device("cpu")
    table = ConstraintTableArtifactCompiler(
        _TableTokenizer(), 512, tokenizer_digest="sha256:" + "b" * 64
    ).compile_tries(
        [
            compile_relations_json([["1", "2", "3"], ["4", "5", "6"]]),
            compile_relations_json([["7", "8", "9"]]),
        ]
    )
    backend = AscendConstraintBackend(table, device=device, max_top_k=4, max_rows=16, op=observe)
    backend.prepare_stage_vocab(compact)
    if compact:
        model = SimpleNamespace(
            lm_head=torch.nn.Linear(2, 512, bias=False, dtype=torch.bfloat16),
            logits_processor=SimpleNamespace(scale=1.0, soft_cap=None),
        )
        backend.refresh_stage_projection(cast(Any, model))
    calls.clear()
    gr = GRConfig(beam_max_width=8, deployment=DeploymentOptions(beam_batch_sizes=batches))
    runner = SimpleNamespace(
        device=device,
        profile_full_logits=lambda rows: torch.zeros(rows, 512, dtype=torch.bfloat16),
        # The table caps K at 4 even when the workspace admits wider rows.
        beam_execution=SimpleNamespace(gr_config=gr),
        vllm_config=SimpleNamespace(
            scheduler_config=SimpleNamespace(max_num_seqs=limit, max_num_batched_tokens=budget),
            model_config=SimpleNamespace(
                head_dtype=None, dtype=torch.bfloat16, get_vocab_size=lambda: 512
            ),
        ),
    )
    _profile_constraint_selection(runner, backend)
    expected: list[tuple[int, int]] = []

    def stage(count: int, columns: int) -> None:
        expected.append((count, columns))
        if not multi_batch:
            return
        width = count // multi_batch
        half = multi_batch // 2 * width
        expected.extend([(half, columns)] * 2)
        if multi_batch == 4:
            if columns == 512:
                # Full heads process each contiguous run independently.
                expected.extend([(width, columns)] * 4)
            else:
                # Compact heads group by root. The largest group runs first
                # or last depending on which root occurs repeatedly.
                expected.extend([(n * width, columns) for n in (3, 1, 1, 3)])

    stage(stage_rows[-1], 512)
    if compact:
        for count in stage_rows:
            stage(count, 128)
    assert calls == expected
    backend.close()


@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.cpu_test  # type: ignore[misc]
@pytest.mark.parametrize(  # type: ignore[misc]
    "compact,final_width,split",
    [
        (False, 64, (128, 128)),
        (False, 128, (128, 128)),
        (False, 512, (128, 128)),
        (True, 128, (64, 192)),
        (True, 128, (128, 64, 64)),
    ],
)
def test_reload_checks_reachable_routed_peak_before_publication(
    monkeypatch: pytest.MonkeyPatch, compact: bool, final_width: int, split: tuple[int, ...]
) -> None:
    from vllm_gr.config import GRConfig
    from vllm_gr.config.models import DeploymentOptions
    from vllm_gr.platforms.npu.gr.beam import warmup
    from vllm_gr.v1.worker import hot_update

    gr = GRConfig(
        deployment=DeploymentOptions(
            beam_batch_sizes=(4,), beam_width=(8, 64, final_width), candidate_width=(8, 8, 8)
        )
    )
    model = SimpleNamespace(
        lm_head=torch.nn.Linear(2, 512, bias=False, dtype=torch.bfloat16),
        logits_processor=SimpleNamespace(scale=1.0, soft_cap=None),
    )

    def project(rows: int) -> torch.Tensor:
        # The final output width is never consumed by a fourth projection.
        assert rows == 4 * 64
        return torch.zeros(rows, 512, dtype=torch.bfloat16)

    runner = SimpleNamespace(
        device=torch.device("cpu"),
        synchronize=Mock(),
        profile_constraint_prefill=Mock(),
        profile_constraint_decode=Mock(),
        profile_full_logits=project,
        beam_execution=SimpleNamespace(gr_config=gr, suffix_memory_budget=_no_suffix_budget),
        vllm_config=SimpleNamespace(
            scheduler_config=SimpleNamespace(max_num_seqs=4, max_num_batched_tokens=2048),
            model_config=SimpleNamespace(dtype=torch.bfloat16),
        ),
    )
    table = _table(_ROOTS[: len(split)])

    def backend() -> AscendConstraintBackend:
        return AscendConstraintBackend(
            table,
            device=runner.device,
            max_top_k=8,
            max_rows=4 * final_width,
            op=_fused_candidate_set_op,
        )

    def prepare(runner: Any, candidate: AscendConstraintBackend) -> None:
        candidate.prepare_stage_vocab(candidate is initial or compact)
        if candidate.stage_vocab is not None:
            candidate.refresh_stage_projection(cast(Any, model))

    initial, rejected, replacement = backend(), backend(), backend()
    tables = hot_update.versioned_constraint_table(
        runner,
        initial,
        prepare_backend=prepare,
        validate_activation=warmup.validate_constraint_activation,
    )
    version = tables.version
    monkeypatch.setattr(hot_update, "_load_trie", Mock(side_effect=[rejected, replacement]))
    # Full heads concatenate contiguous groups. Compact grouping sorts
    # (1, 1, 0, 1) so the smaller group's results are live for the larger one.
    cat = torch.cat

    def fail_concat(parts: list[torch.Tensor], dim: int = 0) -> torch.Tensor:
        if tuple(part.shape[0] for part in parts) == split:
            raise torch.OutOfMemoryError("routed results")
        return cat(parts, dim=dim)

    with monkeypatch.context() as patch:
        patch.setattr(torch, "cat", fail_concat)
        with pytest.raises(torch.OutOfMemoryError, match="routed results"):
            tables.reload("new", "v2")
    assert tables.version == version and tables.current is initial
    assert rejected.state is BackendState.CLOSED and initial.state is BackendState.READY
    assert tables.reload("new", "v2") is replacement
    assert tables.current is replacement
    tables.close()


def _terminal_bank(scores: torch.Tensor) -> tuple[torch.Tensor, ...]:
    shape = (*scores.shape, 3)
    return (
        torch.zeros(shape, dtype=torch.int32),
        scores,
        torch.zeros(shape, dtype=torch.long),
        torch.ones_like(scores, dtype=torch.bool),
        torch.zeros_like(scores, dtype=torch.long),
    )


@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.cpu_test  # type: ignore[misc]
def test_activation_packs_expanded_terminal_width(monkeypatch: pytest.MonkeyPatch) -> None:
    from vllm_gr.config import GRConfig
    from vllm_gr.config.models import DeploymentOptions
    from vllm_gr.constraints.backend import ConstraintOutput
    from vllm_gr.platforms.npu.gr.beam import warmup

    gr = GRConfig(
        deployment=DeploymentOptions(
            beam_batch_sizes=(8,),
            beam_width=(8, 8, 1024),
            candidate_width=(8, 8, 128),
            result_width=1024,
        )
    )
    # The token budget limits inputs to 64 rows. No further Decode consumes
    # the 1,024 results per request, so that limit cannot cap the output.
    scratch = torch.empty(8, 8 * 128)
    indices = torch.empty_like(scratch, dtype=torch.long)
    bank = _terminal_bank(torch.full((8, 1024), 9.0))
    output_view = Mock(return_value=bank)
    runner = SimpleNamespace(
        device=torch.device("cpu"),
        beam_workspace=SimpleNamespace(
            scores_view=Mock(return_value=(None, scratch, indices)), output_view=output_view
        ),
        beam_execution=SimpleNamespace(gr_config=gr, beams=None),
    )
    selected = ConstraintOutput(
        torch.zeros(64, 128, dtype=torch.int32),
        torch.zeros(64, 128),
        torch.ones(64, 128, dtype=torch.bool),
    )
    cat = Mock(wraps=torch.cat)
    monkeypatch.setattr(torch, "cat", cat)
    warmup._profile_beam_advance(runner, 8, 1, selected)
    cat.assert_not_called()
    warmup._profile_beam_advance(runner, 8, 2, selected)
    output_view.assert_called_once_with(None, 8, 1024, 3, torch.int32)
    cat.assert_called_once()
    fields = cat.call_args.args[0]
    assert [t.shape for t in fields] == [(8, 1024, n) for n in (3, 3, 1, 1)]
    assert all(t.dtype == torch.int32 for t in fields)
    assert fields[0].data_ptr() == bank[0].data_ptr()
    assert fields[2].data_ptr() == bank[1].data_ptr()
    assert (bank[1] == 9).all()


@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.cpu_test  # type: ignore[misc]
@pytest.mark.parametrize("result_width", [32, 256])  # type: ignore[misc]
def test_reload_profiles_xllm_final_without_touching_leased_state(
    monkeypatch: pytest.MonkeyPatch, result_width: int
) -> None:
    from vllm_gr.config import GRConfig
    from vllm_gr.config.models import DeploymentOptions
    from vllm_gr.constraints.backend import ConstraintOutput
    from vllm_gr.platforms.npu.gr.beam import warmup

    width = 256
    gr = GRConfig(beam_max_width=width, deployment=DeploymentOptions(result_width=result_width))
    leased = torch.full((1, width), 7.0)
    scratch = torch.empty(1, width * width)
    indices = torch.empty_like(scratch, dtype=torch.long)
    runner = SimpleNamespace(
        device=SimpleNamespace(type="npu"),
        beam_workspace=SimpleNamespace(
            scores_view=Mock(return_value=(None, scratch, indices)),
            output_view=Mock(return_value=_terminal_bank(torch.zeros_like(leased))),
        ),
        beam_execution=SimpleNamespace(gr_config=gr, beams=SimpleNamespace(scores=leased)),
    )
    selected = ConstraintOutput(
        torch.zeros(width, width, dtype=torch.int32),
        torch.zeros(width, width),
        torch.ones(width, width, dtype=torch.bool),
    )
    sort = Mock(wraps=torch.sort)
    final = Mock(side_effect=torch.OutOfMemoryError("terminal decision"))
    monkeypatch.setattr(torch, "sort", sort)
    monkeypatch.setattr(warmup, "select_xllm_beams", final)
    # Both R=32 and R=256 are admissible regardless of the deployment default.
    # The first Decode must not run the terminal-only selector at W=256.
    warmup._profile_beam_advance(runner, 1, 1, selected)
    final.assert_not_called()
    with pytest.raises(torch.OutOfMemoryError, match="terminal decision"):
        warmup._profile_beam_advance(runner, 1, 2, selected)
    assert sort.call_count == 2 and final.call_count == 1
    previous, ids, scores, mask = final.call_args.args
    assert final.call_args.kwargs["is_last"]
    assert previous.parent_history.shape == (1, width, 2)
    assert previous.scores.data_ptr() != leased.data_ptr()
    assert (leased == 7).all()
    assert ids.data_ptr() == selected.token_ids.data_ptr()
    assert scores.data_ptr() == selected.logprobs.data_ptr()
    assert mask.data_ptr() == selected.valid_mask.data_ptr()

    # The xLLM selector owns an additional state that survives until packing.
    final.side_effect = None
    packed = Mock()
    final.return_value = SimpleNamespace(state=SimpleNamespace(pack=packed))
    warmup._profile_beam_advance(runner, 1, 2, selected)
    packed.assert_called_once_with(include_parents=True, include_scores=True)
    assert (leased == 7).all()


@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.cpu_test  # type: ignore[misc]
@pytest.mark.parametrize("failure", ["stable sort", "output packing"])  # type: ignore[misc]
def test_reload_sort_failure_preserves_leased_table_and_beam_state(
    monkeypatch: pytest.MonkeyPatch, failure: str
) -> None:
    import weakref

    from vllm_gr.config import GRConfig
    from vllm_gr.config.models import DeploymentOptions
    from vllm_gr.platforms.npu.gr.beam import warmup
    from vllm_gr.v1.worker import hot_update

    scratch = (torch.zeros(2, 16), torch.empty(2, 16), torch.empty(2, 16, dtype=torch.int64))
    banks = (torch.full((2, 4), 7.0), torch.full((2, 4), 9.0))
    live: list[Any] = []

    def scores_view(batch: int, width: int, k: int) -> tuple[torch.Tensor, ...]:
        assert (batch, width, k) == (2, 4, 4)
        return scratch

    def project(rows: int) -> torch.Tensor:
        # A strided full head stays live through the Beam decision.
        assert all(ref() is None for ref in live)
        original = torch.zeros(rows, 513)[:, :512]
        live[:] = [weakref.ref(original)]
        return original

    runner = SimpleNamespace(
        device=torch.device("cpu"),
        synchronize=Mock(),
        profile_constraint_prefill=Mock(),
        profile_constraint_decode=Mock(),
        profile_full_logits=project,
        beam_workspace=SimpleNamespace(
            max_batch_size=2,
            max_beam_width=4,
            max_candidate_width=4,
            scores_view=scores_view,
            output_view=Mock(return_value=_terminal_bank(banks[1])),
            score_banks=banks,
        ),
        beam_execution=SimpleNamespace(
            gr_config=GRConfig(
                beam_max_width=4, deployment=DeploymentOptions(beam_batch_sizes=(2,))
            ),
            beams=SimpleNamespace(scores=banks[0]),
            suffix_memory_budget=_no_suffix_budget,
        ),
        vllm_config=SimpleNamespace(
            scheduler_config=SimpleNamespace(max_num_seqs=2, max_num_batched_tokens=8),
            model_config=SimpleNamespace(dtype=torch.float32),
        ),
    )
    table = _table([[(0, 0, 101)], [(0, 0, 102)]])

    def backend() -> AscendConstraintBackend:
        return AscendConstraintBackend(
            table, device=runner.device, max_top_k=4, max_rows=8, op=_fused_candidate_set_op
        )

    initial, rejected, replacement = backend(), backend(), backend()
    tables = hot_update.versioned_constraint_table(
        runner,
        initial,
        prepare_backend=lambda r, b: b.prepare_stage_vocab(False),
        validate_activation=warmup.validate_constraint_activation,
    )
    version, leased = tables.acquire()
    select = AscendConstraintBackend.select_for_rows
    sort = torch.sort
    calls = 0

    def observe(backend: AscendConstraintBackend, *args: Any) -> Any:
        # Only the projection may remain live between two routing patterns.
        assert all(ref() is None for ref in live[1:])
        result = select(backend, *args)
        live[1:] = [weakref.ref(t) for t in (result.token_ids, result.logprobs, result.valid_mask)]
        return result

    def check_sort(scores: torch.Tensor, **kwargs: Any) -> Any:
        nonlocal calls
        assert scores.shape == (2, 16) and kwargs["stable"] and kwargs["descending"]
        assert kwargs["out"][0] is scratch[1] and kwargs["out"][1] is scratch[2]
        assert len(live) == 4 and all(ref() is not None for ref in live)
        assert scores.data_ptr() == live[2]().data_ptr()
        calls += 1
        if calls == 1 and failure == "stable sort":
            raise torch.OutOfMemoryError("stable sort")
        return sort(scores, **kwargs)

    pack = warmup.BeamState.pack

    def check_pack(state: Any, **kwargs: Any) -> torch.Tensor:
        assert state.scores is banks[1]
        assert len(live) == 4 and all(ref() is not None for ref in live)
        if calls == 1 and failure == "output packing":
            raise torch.OutOfMemoryError("output packing")
        return pack(state, **kwargs)

    monkeypatch.setattr(hot_update, "_load_trie", Mock(side_effect=[rejected, replacement]))
    with monkeypatch.context() as patch:
        patch.setattr(AscendConstraintBackend, "select_for_rows", observe)
        patch.setattr(torch, "sort", check_sort)
        patch.setattr(warmup.BeamState, "pack", check_pack)
        with pytest.raises(torch.OutOfMemoryError, match=failure):
            tables.reload("new", "v2")
        assert rejected.state is BackendState.CLOSED
        assert tables.version == version and tables.current is initial
        assert tables.reload("new", "v2") is replacement
        assert calls == 3  # Retry checks both the replacement and the leased table.
    assert runner.beam_execution.beams.scores is banks[0]
    assert all(ref() is None for ref in live)
    assert (banks[0] == 7).all() and (banks[1] == 9).all()
    metadata = ConstraintMetadata(torch.zeros(1, 3, dtype=torch.int32), torch.ones(1), 2, 1)
    assert leased.select_for_rows(torch.zeros(1, 512), metadata, (0,)).token_ids.item() == 101
    tables.release(version)
    tables.close()


@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.cpu_test  # type: ignore[misc]
def test_suffix_budget_uses_reachable_transitions_and_history(tmp_path: Path) -> None:
    from vllm_ascend_native.beam.state import PackedSuffixKV
    from vllm_gr.config import GRConfig
    from vllm_gr.config.models import (
        ConstraintConfig,
        ConstraintMode,
        ConstraintTableSpec,
        DeploymentOptions,
    )
    from vllm_gr.platforms.npu.gr.beam.runner import AscendBeamExecution

    mib = 1 << 20
    model = SimpleNamespace(
        dtype=torch.bfloat16,
        head_dtype=None,
        get_vocab_size=lambda: 512,
        hf_config=SimpleNamespace(num_hidden_layers=16, num_key_value_heads=8, head_dim=128),
    )

    def execution(
        widths: tuple[int, ...], candidates: tuple[int, ...], top_k: int, steps: int
    ) -> Any:
        spec = ConstraintTableSpec(
            path=str(tmp_path / "table.safetensors"),
            enabled=True,
            max_top_k=top_k,
            artifact_digest="sha256:" + "a" * 64,
            tokenizer_digest="sha256:" + "b" * 64,
        )
        gr = GRConfig(
            beam_max_decode_steps=steps,
            deployment=DeploymentOptions(beam_width=widths, candidate_width=candidates),
            constraint=ConstraintConfig(ConstraintMode.TABLE, spec),
        )
        runner = SimpleNamespace(
            device=torch.device("cpu"),
            graph_manager=None,
            synchronize=Mock(),
            vllm_config=SimpleNamespace(
                model_config=model,
                scheduler_config=SimpleNamespace(max_num_seqs=4, max_num_batched_tokens=512),
            ),
        )
        return AscendBeamExecution(runner, gr, {}, output_handler=gr_output)

    # The first Decode reorder can only grow 32 -> 128 at batch 4.
    dynamic = execution((32, 128, 128), (32, 32, 32), 32, 3)
    offsets = 4 * 8  # One int64 row offset per request per eager bank.
    budget = dynamic.suffix_memory_budget()
    assert dynamic.suffix_memory_bytes() == budget.missing_bytes == 80 * mib + 2 * offsets
    assert budget.stage_missing_bytes(0, 4) == 0
    assert budget.stage_missing_bytes(1, 4) == 80 * mib + 2 * offsets
    assert budget.stage_missing_bytes(2, 4) == 64 * mib + offsets
    assert budget.stage_missing_bytes(2, 2) == 32 * mib + offsets // 2
    assert budget.stage_shapes(1, 4) == (
        (32, (16 * mib, offsets, 16 * mib), (16 * mib, offsets, 64 * mib, offsets)),
    )
    assert budget.stage_shapes(2, 4) == ((128, (64 * mib, offsets), ()),)
    # At K=96 the narrower same-width path retains scratch. Its reservation
    # must not be added to the wider 128-row-per-request projection.
    mixed = execution((96, 128, 128), (96, 96, 96), 96, 3)
    assert mixed.suffix_memory_budget().stage_shapes(2, 4) == (
        (128, (64 * mib, offsets), ()),
        (96, (48 * mib, offsets, 48 * mib), ()),
    )
    # A bank at 128 is only reachable for the terminal Decode, so a live
    # eager bank needs no same-width scratch reservation.
    dynamic.suffix = PackedSuffixKV(range(16), 4, 128, 8, 2, 128, device="meta", dtype=model.dtype)
    budget = dynamic.suffix_memory_budget()
    assert budget.missing_bytes == 16 * mib + offsets
    assert budget.stage_missing_bytes(2, 4) == 0

    # Constrained admission fixes max_tokens to three even when the runtime
    # supports more steps, so history slots stay at two.
    for steps in (3, 6):
        fixed = execution((128, 128, 128), (128, 128, 128), 128, steps)
        assert fixed.suffix_memory_bytes() == 128 * mib + offsets
        budget = fixed.suffix_memory_budget()
        # A same-width scratch tensor survives until terminal output retirement.
        assert budget.missing_bytes == budget.stage_missing_bytes(2, 4) == 128 * mib + offsets

    # A loaded constraint backend also identifies table mode when a partial
    # runner configuration omits the table specification.
    partial = GRConfig(
        beam_max_decode_steps=6,
        deployment=DeploymentOptions(beam_width=(128, 128, 128), candidate_width=(128, 128, 128)),
    )
    runner = SimpleNamespace(
        device=torch.device("cpu"),
        graph_manager=None,
        synchronize=Mock(),
        vllm_config=SimpleNamespace(
            model_config=model,
            scheduler_config=SimpleNamespace(max_num_seqs=4, max_num_batched_tokens=512),
        ),
    )
    loaded = AscendBeamExecution(runner, partial, {}, output_handler=gr_output)
    loaded.constraint_backend = SimpleNamespace(
        tables={"v": SimpleNamespace(info=SimpleNamespace(max_top_k=128))}
    )
    assert loaded.suffix_memory_bytes() == 128 * mib + offsets
    assert loaded.suffix_memory_budget().missing_bytes == 128 * mib + offsets

    # Captured Decode banks also use their captured history capacity.
    captured_steps = execution((128, 128, 128), (128, 128, 128), 128, 6)
    captured_steps.runner.graph_manager = SimpleNamespace(
        steps=5,
        decode={"shape": True},
        decode_bank=lambda *_: None,
    )
    assert captured_steps.suffix_memory_bytes() == 320 * mib + offsets
    assert captured_steps.suffix_memory_budget().missing_bytes == 320 * mib + offsets


@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.cpu_test  # type: ignore[misc]
def test_reload_uses_survivor_rows_for_compact_decode(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from vllm_gr.config import GRConfig
    from vllm_gr.config.models import (
        ConstraintConfig,
        ConstraintMode,
        ConstraintTableSpec,
        DeploymentOptions,
    )
    from vllm_gr.platforms.npu.gr.beam import warmup
    from vllm_gr.v1.worker import hot_update

    table = _table([[(i % 128, i, i % 128) for i in range(8192)]], vocab_size=12288)
    model = SimpleNamespace(
        lm_head=torch.nn.Linear(2, 12288, bias=False, dtype=torch.bfloat16),
        logits_processor=SimpleNamespace(scale=1.0, soft_cap=None),
    )
    spec = ConstraintTableSpec(
        path=str(tmp_path / "table.safetensors"),
        enabled=True,
        max_top_k=32,
        artifact_digest="sha256:" + "a" * 64,
        tokenizer_digest="sha256:" + "b" * 64,
    )
    runner = SimpleNamespace(
        device=torch.device("cpu"),
        synchronize=Mock(),
        profile_constraint_prefill=Mock(),
        profile_constraint_decode=Mock(),
        beam_execution=SimpleNamespace(
            gr_config=GRConfig(
                deployment=DeploymentOptions(
                    beam_width=(32, 128, 128), candidate_width=(32, 32, 32)
                ),
                constraint=ConstraintConfig(ConstraintMode.TABLE, spec),
            ),
            suffix_memory_budget=_no_suffix_budget,
        ),
        vllm_config=SimpleNamespace(
            scheduler_config=SimpleNamespace(max_num_seqs=4, max_num_batched_tokens=512),
            model_config=SimpleNamespace(dtype=torch.bfloat16),
        ),
    )

    def backend() -> AscendConstraintBackend:
        return AscendConstraintBackend(
            table, device=runner.device, max_top_k=32, max_rows=512, op=_fused_candidate_set_op
        )

    def prepare(runner: Any, candidate: AscendConstraintBackend) -> None:
        candidate.prepare_stage_vocab(True)
        candidate.refresh_stage_projection(cast(Any, model))

    replacement = backend()
    tables = hot_update.versioned_constraint_table(
        runner,
        backend(),
        prepare_backend=prepare,
        validate_activation=warmup.validate_constraint_activation,
    )
    rows: list[int] = []
    select = replacement.select_for_rows

    def check_rows(logits: torch.Tensor, metadata: ConstraintMetadata, roots: Any) -> Any:
        count = logits.shape[0]
        assert count == metadata.prefix_token_ids.shape[0] == len(roots)
        if metadata.current_step == 1 and count > 128:
            raise torch.OutOfMemoryError("oversized first Decode")
        rows.append(count)
        return select(logits, metadata, roots)

    monkeypatch.setattr(replacement, "select_for_rows", check_rows)
    monkeypatch.setattr(hot_update, "_load_trie", lambda *_: replacement)
    assert tables.reload("new", "v2") is replacement
    assert tables.current is replacement and rows == [4, 128, 512]
    tables.close()


@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.cpu_test  # type: ignore[misc]
def test_reload_validation_reserves_non_resident_suffix_budget(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import weakref

    from vllm_gr.config import GRConfig
    from vllm_gr.platforms.npu.gr.beam import warmup

    device = torch.device("cpu")
    table = ConstraintTableArtifactCompiler(
        _TableTokenizer(), 512, tokenizer_digest="sha256:" + "b" * 64
    ).compile_catalog([["1", "2", "3"]])
    backend = AscendConstraintBackend(
        table, device=device, max_top_k=4, max_rows=16, op=_fused_candidate_set_op
    )
    backend.prepare_stage_vocab(False)
    runner = SimpleNamespace(
        device=device,
        profile_full_logits=lambda rows: torch.zeros(rows, 512, dtype=torch.bfloat16),
        synchronize=lambda: None,
        profile_constraint_prefill=Mock(),
        profile_constraint_decode=Mock(),
        beam_execution=SimpleNamespace(
            gr_config=GRConfig(beam_max_width=4),
            suffix_memory_budget=lambda: SimpleNamespace(
                missing_bytes=4096,
                stage_shapes=lambda step, batch: (
                    (4, (2048,), (4096,)) if step == 1 else (4, (3072,), ()),
                ),
            ),
        ),
        vllm_config=SimpleNamespace(
            scheduler_config=SimpleNamespace(max_num_seqs=4, max_num_batched_tokens=16),
            model_config=SimpleNamespace(
                head_dtype=None, dtype=torch.bfloat16, get_vocab_size=lambda: 512
            ),
        ),
    )
    refs: list[Any] = []
    empty = torch.empty

    def record(size: Any, **kwargs: Any) -> torch.Tensor:
        tensor = empty(size, **kwargs)
        if kwargs.get("dtype") == torch.uint8 and size in (2048, 3072, 4096):
            refs.append((size, weakref.ref(tensor)))
        return tensor

    monkeypatch.setattr(torch, "empty", record)
    score = constraints.score_selected_tokens
    seen = []

    def check(window: torch.Tensor, *args: Any) -> torch.Tensor:
        assert refs[-1][1]() is not None
        assert all(ref() is None for _, ref in refs[:-1])
        seen.append((window.shape, refs[-1][0]))
        return score(window, *args)

    monkeypatch.setattr(constraints, "score_selected_tokens", check)
    reorder = warmup._profile_reorder_indices

    def check_reorder(*args: Any) -> torch.Tensor:
        assert refs[-1][0] == 4096 and refs[-1][1]() is not None
        indices: torch.Tensor = reorder(*args)
        assert indices.tolist() == [i * 4 for i in range(4) for _ in range(4)]
        return indices

    monkeypatch.setattr(warmup, "_profile_reorder_indices", check_reorder)
    warmup.validate_constraint_activation(runner, [backend])
    assert seen == [((16, 512), 2048), ((16, 512), 3072)]
    assert [size for size, _ in refs] == [2048, 4096, 3072]
    assert refs[-1][1]() is None

    def fail(*args: Any) -> torch.Tensor:
        raise RuntimeError("probe failed")

    monkeypatch.setattr(constraints, "score_selected_tokens", fail)
    with pytest.raises(RuntimeError, match="probe failed"):
        warmup.validate_constraint_activation(runner, [backend])
    assert refs[-1][1]() is None
    backend.close()


@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.cpu_test  # type: ignore[misc]
@pytest.mark.parametrize("failure", ["suffix", "top-k"])  # type: ignore[misc]
def test_reload_checks_decode_peak_before_switch(
    monkeypatch: pytest.MonkeyPatch, failure: str
) -> None:
    pytest.importorskip("vllm")
    from vllm_ascend_native.graph.manager import AscendGraphManager
    from vllm_gr.config import GRConfig
    from vllm_gr.config.models import DeploymentOptions
    from vllm_gr.platforms.npu.gr.beam import warmup
    from vllm_gr.platforms.npu.gr.beam.runner import AscendBeamExecution
    from vllm_gr.v1.worker import hot_update

    gr = GRConfig(
        deployment=DeploymentOptions(beam_width=(32, 128, 128), candidate_width=(32, 64, 64))
    )
    config = SimpleNamespace(
        model_config=SimpleNamespace(
            dtype=torch.bfloat16,
            head_dtype=None,
            get_vocab_size=lambda: 512,
            hf_config=SimpleNamespace(num_hidden_layers=16, num_key_value_heads=8, head_dim=128),
        ),
        scheduler_config=SimpleNamespace(max_num_seqs=4, max_num_batched_tokens=512),
    )
    graph: Any = object.__new__(AscendGraphManager)
    graph.decode = {}
    mib = 1 << 20
    for batch in (1, 2, 4):
        storage = torch.empty(batch * 16 * mib, device="meta", dtype=torch.uint8)
        bank = SimpleNamespace(batch_size=batch, beam_width=128, steps=2, storage=storage)
        graph.decode[batch, 128] = SimpleNamespace(ready=True, suffix_bank=bank)
    runner = SimpleNamespace(
        device=torch.device("cpu"),
        vllm_config=config,
        graph_manager=graph,
        synchronize=Mock(),
        profile_constraint_prefill=Mock(),
        profile_constraint_decode=Mock(),
        profile_full_logits=lambda rows: torch.zeros(rows, 512, dtype=torch.bfloat16),
    )
    execution = runner.beam_execution = AscendBeamExecution(
        runner, gr, {}, output_handler=gr_output
    )
    offsets = 4 * 8
    assert execution.suffix_memory_bytes() == 128 * mib + offsets
    # B=4 needs 64 MiB scratch at W=128 and an eager bank plus scratch at W=127.
    assert execution.suffix_memory_budget().missing_bytes == 127 * mib + offsets
    assert execution.suffix_memory_budget().stage_shapes(2, 4) == (
        (128, (64 * mib,), ()),
        (127, (127 * mib // 2, offsets, 127 * mib // 2), ()),
    )
    graph.decode[4, 128].ready = False
    assert execution.suffix_memory_budget().missing_bytes == 128 * mib + offsets
    graph.decode[4, 128].ready = True
    # The graph retains its bank when the owner retires. Only scratch is freed.
    execution.suffix = graph.decode[4, 128].suffix_bank
    execution._suffix_scratch = torch.empty_like(execution.suffix.storage)
    assert execution.suffix_memory_budget().missing_bytes == 63 * mib + offsets
    # The bank may already be cleared while scratch is still being retired.
    execution.suffix = None
    assert execution.suffix_memory_budget().missing_bytes == 63 * mib + offsets
    # Even fully credited storage cannot turn an eager W=127 forward into a graph.
    execution._suffix_scratch = torch.empty(128 * mib, device="meta", dtype=torch.uint8)
    assert execution.suffix_memory_budget().stage_shapes(2, 4) == ((128, (), ()), (127, (), ()))
    execution._release_after_fence()

    table = ConstraintTableArtifactCompiler(
        _TableTokenizer(), 512, tokenizer_digest="sha256:" + "b" * 64
    ).compile_catalog([["1", "2", "3"]])

    def backend() -> AscendConstraintBackend:
        return AscendConstraintBackend(
            table, device=runner.device, max_top_k=128, max_rows=512, op=_fused_candidate_set_op
        )

    initial, replacement = backend(), backend()
    tables = hot_update.versioned_constraint_table(
        runner,
        initial,
        prepare_backend=lambda r, b: b.prepare_stage_vocab(False),
        validate_activation=warmup.validate_constraint_activation,
    )
    version = tables.version
    monkeypatch.setattr(hot_update, "_load_trie", lambda *_: replacement)
    empty = torch.empty

    def allocate(size: Any, **kwargs: Any) -> torch.Tensor:
        if kwargs.get("dtype") == torch.uint8 and isinstance(size, int):
            if failure == "suffix" and size == 127 * mib // 2:
                raise torch.OutOfMemoryError("suffix")
            kwargs["device"] = "meta"
        return empty(size, **kwargs)

    select_rows = replacement.select_for_rows

    def select(logits: torch.Tensor, metadata: ConstraintMetadata, roots: Any) -> Any:
        if failure == "top-k" and logits.shape[0] == 512:
            assert metadata.top_k == 128
            raise torch.OutOfMemoryError("top-k")
        return select_rows(logits, metadata, roots)

    monkeypatch.setattr(torch, "empty", allocate)
    monkeypatch.setattr(replacement, "select_for_rows", select)
    with pytest.raises(torch.OutOfMemoryError, match=failure):
        tables.reload("new", "v2")
    assert tables.current is initial and tables.version == version
    assert replacement.state is BackendState.CLOSED
    tables.close()


@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.cpu_test  # type: ignore[misc]
def test_reload_reuses_retiring_eager_suffix_budget(monkeypatch: pytest.MonkeyPatch) -> None:
    import weakref
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event

    pytest.importorskip("vllm")
    from vllm_ascend_native.beam.state import PackedSuffixKV
    from vllm_gr.config import GRConfig
    from vllm_gr.platforms.npu.gr.beam import warmup
    from vllm_gr.platforms.npu.gr.beam.runner import AscendBeamExecution
    from vllm_gr.v1.worker import hot_update

    model = SimpleNamespace(
        dtype=torch.bfloat16,
        head_dtype=None,
        get_vocab_size=lambda: 512,
        hf_config=SimpleNamespace(num_hidden_layers=16, num_key_value_heads=8, head_dim=128),
    )
    runner = SimpleNamespace(
        device=torch.device("cpu"),
        graph_manager=None,
        profile_full_logits=lambda rows: torch.zeros(rows, 512, dtype=torch.bfloat16),
        synchronize=Mock(),
        profile_constraint_prefill=Mock(),
        # A Mock would retain the credited buffers in its call history.
        profile_constraint_decode=lambda budget: None,
        vllm_config=SimpleNamespace(
            model_config=model,
            scheduler_config=SimpleNamespace(max_num_seqs=4, max_num_batched_tokens=512),
        ),
    )

    def backend() -> AscendConstraintBackend:
        return AscendConstraintBackend(
            _table(), device=runner.device, max_top_k=128, max_rows=512, op=_fused_candidate_set_op
        )

    tables = hot_update.versioned_constraint_table(
        runner,
        backend(),
        prepare_backend=lambda r, b: b.prepare_stage_vocab(False),
        validate_activation=warmup.validate_constraint_activation,
    )
    execution = runner.beam_execution = AscendBeamExecution(
        runner, GRConfig(beam_max_width=128), {}, tables, output_handler=gr_output
    )
    execution._active_version, execution._active_backend = tables.acquire()
    execution.suffix = PackedSuffixKV(
        range(16), 4, 128, 8, 2, 128, device="meta", dtype=model.dtype
    )
    mib = 1 << 20
    assert execution.suffix_memory_budget().missing_bytes == 64 * mib
    execution._suffix_scratch = execution.suffix.new_scratch()
    assert execution.suffix_memory_budget().missing_bytes == 0
    reservations = []
    empty = torch.empty

    def allocate(size: Any, **kwargs: Any) -> torch.Tensor:
        if kwargs.get("dtype") == torch.uint8 and isinstance(size, int):
            live = 128 * mib if execution.suffix is not None else 0
            if live + size > 192 * mib:
                raise torch.OutOfMemoryError("suffix limit")
            reservations.append(size)
            kwargs["device"] = "meta"
        return empty(size, **kwargs)

    during, after = backend(), backend()
    monkeypatch.setattr(hot_update, "_load_trie", Mock(side_effect=[during, after]))
    monkeypatch.setattr(torch, "empty", allocate)
    bank = weakref.ref(execution.suffix.storage)
    scratch = weakref.ref(execution._suffix_scratch)
    selecting, cleared = Event(), Event()
    release, select = tables.release, during.select_for_rows

    def retire() -> None:
        assert selecting.wait(10)
        execution._release_after_fence()

    def release_lease(version: str) -> None:
        # Both owner references are gone before release takes the reload lock.
        cleared.set()
        release(version)

    def check_selection(*args: Any) -> Any:
        selecting.set()
        assert cleared.wait(10)
        assert execution.suffix is None and execution._suffix_scratch is None
        assert bank() is not None and scratch() is not None
        return select(*args)

    fences: list[bool] = []
    runner.synchronize.side_effect = lambda: fences.append(
        bank() is not None and scratch() is not None
    )
    monkeypatch.setattr(tables, "release", release_lease)
    monkeypatch.setattr(during, "select_for_rows", check_selection)
    with ThreadPoolExecutor(max_workers=1) as pool:
        retired = pool.submit(retire)
        assert tables.reload("during", "v2") is during
        retired.result(timeout=10)
    assert fences == [True]
    assert bank() is None and scratch() is None
    assert not reservations
    assert tables.reload("after", "v3") is after
    assert sorted(reservations) == sorted(
        size for batch in (1, 2, 4) for size in (batch * 16 * mib, batch * 8, batch * 16 * mib)
    )
    tables.close()


@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.cpu_test  # type: ignore[misc]
@pytest.mark.parametrize("failure", ["projection", "copy", "selection"])  # type: ignore[misc]
def test_reload_full_head_failure_keeps_compact_version(
    monkeypatch: pytest.MonkeyPatch, failure: str
) -> None:
    import weakref

    pytest.importorskip("vllm")
    from vllm_ascend_native.worker.model_runner import AscendModelRunner
    from vllm_gr.config import GRConfig
    from vllm_gr.platforms.npu.gr.beam import warmup
    from vllm_gr.platforms.npu.gr.beam.runner import prepare_constraint_backend
    from vllm_gr.v1.worker import hot_update

    device = torch.device("cpu")
    config = SimpleNamespace(
        additional_config={},
        scheduler_config=SimpleNamespace(max_num_seqs=4, max_num_batched_tokens=16),
        model_config=SimpleNamespace(
            dtype=torch.bfloat16,
            head_dtype=torch.float16,
            get_hidden_size=lambda: 8,
            get_vocab_size=lambda: 511,
        ),
    )
    from vllm_gr.platforms.npu.gr.beam import provider

    runner: Any = AscendModelRunner(cast(Any, config), device, beam_provider=provider)
    runner.beam_execution = SimpleNamespace(
        gr_config=GRConfig(beam_max_width=4),
        suffix_memory_budget=_no_suffix_budget,
    )
    runner.synchronize = Mock()
    runner.profile_constraint_prefill = Mock()
    runner.profile_constraint_decode = Mock()
    head = torch.nn.Linear(8, 512, bias=False, dtype=torch.bfloat16)
    original: Any = None

    def compute_logits(hidden: torch.Tensor) -> torch.Tensor:
        nonlocal original
        assert hidden.shape == (16, 8) and hidden.dtype == torch.bfloat16
        if failure == "projection":
            raise torch.OutOfMemoryError("projection")
        logits = torch.nn.functional.linear(hidden.half(), head.weight.half())[:, :511]
        original = weakref.ref(logits)
        return logits

    runner.model = SimpleNamespace(
        lm_head=head,
        logits_processor=SimpleNamespace(scale=1.0, soft_cap=None, head_dtype=torch.float16),
        compute_logits=compute_logits,
    )

    def backend(count: int) -> AscendConstraintBackend:
        table = _table([[(i % 4, i, 1) for i in range(count)]], vocab_size=511)
        return AscendConstraintBackend(
            table, device=device, max_top_k=4, max_rows=16, op=_fused_candidate_set_op
        )

    initial, replacement = backend(4), backend(510)
    tables = hot_update.versioned_constraint_table(
        runner,
        initial,
        prepare_backend=lambda r, b: prepare_constraint_backend(r, b, stage_lm_head=True),
        validate_activation=warmup.validate_constraint_activation,
    )
    assert initial.stage_projection is not None
    version = tables.version
    contiguous = torch.Tensor.contiguous

    def copy(tensor: torch.Tensor, *args: Any, **kwargs: Any) -> torch.Tensor:
        if original is not None and original() is tensor and failure == "copy":
            raise torch.OutOfMemoryError("copy")
        return contiguous(tensor, *args, **kwargs)

    def select(logits: torch.Tensor, metadata: ConstraintMetadata, roots: Any) -> None:
        assert logits.shape == (16, 511) and logits.is_contiguous()
        assert original() is not None and original().stride(0) == 512
        assert original().data_ptr() != logits.data_ptr()
        raise torch.OutOfMemoryError("selection")

    monkeypatch.setattr(hot_update, "_load_trie", lambda *_: replacement)
    monkeypatch.setattr(torch.Tensor, "contiguous", copy)
    monkeypatch.setattr(replacement, "select_for_rows", select)
    with pytest.raises(torch.OutOfMemoryError, match=failure):
        tables.reload("full", "v2")
    assert tables.current is initial and tables.version == version
    assert initial.state is BackendState.READY and replacement.state is BackendState.CLOSED
    tables.close()


@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.cpu_test  # type: ignore[misc]
def test_reload_uses_request_rows_for_wide_compact_prefill(monkeypatch: pytest.MonkeyPatch) -> None:
    from vllm_gr.config import GRConfig
    from vllm_gr.platforms.npu.gr.beam import warmup
    from vllm_gr.v1.worker import hot_update

    table = _table([[(i, i % 128, i % 128) for i in range(8192)]], vocab_size=12288)
    model = SimpleNamespace(
        lm_head=torch.nn.Linear(2, 12288, bias=False, dtype=torch.bfloat16),
        logits_processor=SimpleNamespace(scale=1.0, soft_cap=None),
    )
    runner = SimpleNamespace(
        device=torch.device("cpu"),
        synchronize=Mock(),
        profile_constraint_prefill=Mock(),
        profile_constraint_decode=Mock(),
        beam_execution=SimpleNamespace(
            gr_config=GRConfig(beam_max_width=128),
            suffix_memory_budget=_no_suffix_budget,
        ),
        vllm_config=SimpleNamespace(
            scheduler_config=SimpleNamespace(max_num_seqs=4, max_num_batched_tokens=512),
            model_config=SimpleNamespace(dtype=torch.bfloat16),
        ),
    )

    def backend() -> AscendConstraintBackend:
        return AscendConstraintBackend(
            table, device=runner.device, max_top_k=128, max_rows=512, op=_fused_candidate_set_op
        )

    def prepare(runner: Any, candidate: AscendConstraintBackend) -> None:
        candidate.prepare_stage_vocab(True)
        candidate.refresh_stage_projection(cast(Any, model))

    replacement = backend()
    tables = hot_update.versioned_constraint_table(
        runner,
        backend(),
        prepare_backend=prepare,
        validate_activation=warmup.validate_constraint_activation,
    )
    rows: list[int] = []
    select = replacement.select_for_rows

    def check_rows(logits: torch.Tensor, metadata: ConstraintMetadata, roots: Any) -> Any:
        count = logits.shape[0]
        assert count == metadata.prefix_token_ids.shape[0] == len(roots)
        if metadata.current_step == 0 and count > 4:
            raise torch.OutOfMemoryError("oversized Prefill")
        rows.append(count)
        return select(logits, metadata, roots)

    monkeypatch.setattr(replacement, "select_for_rows", check_rows)
    monkeypatch.setattr(hot_update, "_load_trie", lambda *_: replacement)
    assert tables.reload("new", "v2") is replacement
    assert tables.current is replacement and rows == [4, 512, 512]
    tables.close()


@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.cpu_test  # type: ignore[misc]
def test_fp16_projection_padding_failure_blocks_reload(monkeypatch: pytest.MonkeyPatch) -> None:
    from vllm_gr.config import GRConfig
    from vllm_gr.platforms.npu.gr.beam import warmup
    from vllm_gr.v1.worker import hot_update

    # The middle stage uses tiled selection, but padding still needs both
    # the 8193-column linear output and the 8320-column padded output.
    table = _table([[(i % 128, i, i % 128) for i in range(8193)]], vocab_size=12288)
    model = SimpleNamespace(
        lm_head=torch.nn.Linear(2, 12288, bias=False, dtype=torch.float16),
        logits_processor=SimpleNamespace(scale=1.0, soft_cap=None),
    )
    runner = SimpleNamespace(
        device=torch.device("cpu"),
        synchronize=Mock(),
        profile_constraint_prefill=Mock(),
        profile_constraint_decode=Mock(),
        profile_full_logits=lambda rows: torch.zeros(rows, 12288, dtype=torch.float16),
        beam_execution=SimpleNamespace(
            gr_config=GRConfig(beam_max_width=4),
            suffix_memory_budget=_no_suffix_budget,
        ),
        vllm_config=SimpleNamespace(
            scheduler_config=SimpleNamespace(max_num_seqs=4, max_num_batched_tokens=16),
            model_config=SimpleNamespace(
                dtype=torch.float16, head_dtype=None, get_vocab_size=lambda: 12288
            ),
        ),
    )

    def backend() -> AscendConstraintBackend:
        return AscendConstraintBackend(
            table,
            device=runner.device,
            max_top_k=4,
            max_rows=16,
            op=lambda logits, *args: _fused_candidate_set_op(logits.float(), *args),
        )

    def prepare(runner: Any, candidate: AscendConstraintBackend) -> None:
        candidate.prepare_stage_vocab(True)
        candidate.refresh_stage_projection(cast(Any, model))

    initial, replacement = backend(), backend()
    tables = hot_update.versioned_constraint_table(
        runner,
        initial,
        prepare_backend=prepare,
        validate_activation=warmup.validate_constraint_activation,
    )
    version = tables.version
    pad = torch.nn.functional.pad
    widths: list[int] = []
    fail = False

    def check_pad(logits: torch.Tensor, *args: Any, **kwargs: Any) -> torch.Tensor:
        expected_rows = 16 if widths else 4
        assert logits.dtype == torch.float16 and logits.shape[0] == expected_rows
        widths.append(logits.shape[1])
        if fail and logits.shape[1] == 8193:
            raise torch.OutOfMemoryError("projection padding")
        padded = pad(logits, *args, **kwargs)
        assert padded.shape == (expected_rows, 8320)
        return padded

    monkeypatch.setattr(torch.nn.functional, "pad", check_pad)
    monkeypatch.setattr(hot_update, "_load_trie", lambda *_: replacement)
    warmup._profile_constraint_selection(runner, initial)
    assert widths == [128, 8193, 128]
    widths.clear()
    fail = True
    with pytest.raises(torch.OutOfMemoryError, match="projection padding"):
        tables.reload("new", "v2")
    assert widths == [128, 8193]
    assert tables.current is initial and tables.version == version
    assert replacement.state is BackendState.CLOSED
    tables.close()


@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.cpu_test  # type: ignore[misc]
def test_wider_trie_reload_keeps_active_projection_on_allocation_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pytest.importorskip("vllm")
    from vllm_gr.platforms.npu.gr.beam.runner import prepare_constraint_backend
    from vllm_gr.v1.worker import hot_update

    device = torch.device("cpu")
    model = SimpleNamespace(
        lm_head=torch.nn.Linear(2, 512, bias=False, dtype=torch.bfloat16),
        logits_processor=SimpleNamespace(scale=1.0, soft_cap=None),
    )
    runner = SimpleNamespace(device=device, get_model=lambda: model)

    def backend(size: int) -> AscendConstraintBackend:
        table = ConstraintTableArtifactCompiler(
            _TableTokenizer(), 512, tokenizer_digest="sha256:" + "b" * 64
        ).compile_tries([compile_relations_json([[str(i), "7", "9"] for i in range(size)])])
        return AscendConstraintBackend(
            table, device=device, max_top_k=4, max_rows=16, op=_fused_candidate_set_op
        )

    tables = hot_update.versioned_constraint_table(
        runner,
        backend(4),
        prepare_backend=lambda r, b: prepare_constraint_backend(r, b, stage_lm_head=True),
    )
    assert tables.get().stage_projection.vocab_size == 128
    replacement = backend(128)
    monkeypatch.setattr(hot_update, "_load_trie", lambda *_: replacement)
    active = tables.reload("wider", "v2")
    assert active.stage_projection.vocab_size == 256

    def out_of_memory(*args: Any) -> None:
        raise torch.OutOfMemoryError("projection allocation failed")

    replacement = backend(256)
    monkeypatch.setattr(replacement, "refresh_stage_projection", out_of_memory)
    with pytest.raises(torch.OutOfMemoryError, match="projection allocation"):
        tables.reload("too-large", "v3")
    assert replacement.state is BackendState.CLOSED
    assert tables.get() is active and tables.version == "v2"
    logits = active.stage_projection.compute_logits(torch.ones(1, 2, dtype=torch.bfloat16), 0)
    metadata = ConstraintMetadata(torch.zeros(1, 3, dtype=torch.int32), torch.ones(1), 0, 4)
    assert active.select_for_rows(logits, metadata, (0,)).valid_mask.all()

    replacement = backend(384)
    assert tables.reload("full", "v4").stage_projection is None
    tables.close()


@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.cpu_test  # type: ignore[misc]
@pytest.mark.parametrize("dense_owner", ["incoming", "leased", "retained"])  # type: ignore[misc]
def test_reload_checks_scoring_capacity_before_publication(
    monkeypatch: pytest.MonkeyPatch, dense_owner: str, tmp_path: Path
) -> None:
    pytest.importorskip("vllm")
    from vllm_ascend_native.worker.model_runner import AscendModelRunner
    from vllm_gr.config import GRConfig
    from vllm_gr.config.models import (
        ConstraintConfig,
        ConstraintMode,
        ConstraintTableSpec,
        DeploymentOptions,
    )
    from vllm_gr.v1.worker import hot_update

    device = torch.device("cpu")
    rows = 16
    compiler = ConstraintTableArtifactCompiler(
        _TableTokenizer(), 12288, tokenizer_digest="sha256:" + "b" * 64
    )
    catalog = [[str(i % 128), str(128 + i), str(128 + i)] for i in range(8193)]

    def backend(dense: bool) -> AscendConstraintBackend:
        # Both heads pad to 8320. Only the second stage crosses into dense scoring.
        catalog[-1][1] = "8319" if dense else "8320"
        return AscendConstraintBackend(
            compiler.compile_catalog(catalog),
            device=device,
            max_top_k=4,
            max_rows=rows,
            op=_fused_candidate_set_op,
        )

    initial = backend(False)
    config = SimpleNamespace(
        additional_config={},
        model_config=SimpleNamespace(
            dtype=torch.bfloat16,
            head_dtype=None,
            enforce_eager=True,
            get_vocab_size=lambda: 12288,
            hf_config=SimpleNamespace(num_hidden_layers=1, num_key_value_heads=1, head_dim=1),
        ),
        scheduler_config=SimpleNamespace(max_num_seqs=4, max_num_batched_tokens=rows),
    )
    from vllm_gr.platforms.npu.gr.beam import provider

    runner: Any = AscendModelRunner(cast(Any, config), device, beam_provider=provider)
    runner.model = SimpleNamespace(
        lm_head=torch.nn.Linear(2, 12288, bias=False, dtype=torch.bfloat16),
        logits_processor=SimpleNamespace(scale=1.0, soft_cap=None),
    )
    runner.synchronize = Mock()
    runner.profile_constraint_prefill = Mock()
    runner.profile_constraint_decode = Mock()
    spec = ConstraintTableSpec(
        path=str(tmp_path / "table.safetensors"),
        enabled=True,
        max_top_k=4,
        artifact_digest="sha256:" + "a" * 64,
        tokenizer_digest="sha256:" + "b" * 64,
    )
    GRConfig(
        beam_max_width=4,
        deployment=DeploymentOptions(beam_batch_sizes=(4,)),
        constraint=ConstraintConfig(ConstraintMode.TABLE, spec),
    ).write_to_vllm_config(config)
    monkeypatch.setattr(StageProjection, "supports", lambda _: True)
    monkeypatch.setattr("vllm_gr.v1.worker.runner.initialize_gr_attention", lambda _: None)
    monkeypatch.setattr(
        "vllm_gr.constraints.loader.load_constraint_backend", lambda *a, **kw: initial
    )
    load = Mock()
    monkeypatch.setattr(hot_update, "_load_trie", load)
    gr_runner.initialize(runner)
    tables = runner.constraint_backend
    tables.retention_seconds = 600
    dense = backend(True)
    if dense_owner != "incoming":
        load.return_value = dense
        tables.reload("dense", "A")
    if dense_owner == "leased":
        lease, pinned = tables.acquire()
        assert pinned is dense
    if dense_owner == "retained":
        load.return_value = backend(False)
        tables.reload("tiled", "B")

    current = tables.current
    version = tables.version
    target = "B" if dense_owner == "leased" else "A"
    path = "tiled" if target == "B" else "dense"
    load.return_value = dense if dense_owner == "incoming" else backend(target == "A")
    runner.synchronize.reset_mock()
    score = constraints.score_selected_tokens
    shapes: list[tuple[int, int]] = []
    fail_dense = True

    def check_capacity(window: torch.Tensor, *args: Any) -> torch.Tensor:
        if window.shape[0] in (4, rows):
            assert tables.current is current
            if dense_owner == "retained":
                assert load.return_value.state is BackendState.CLOSED
            shapes.append((window.shape[0], window.shape[1]))
            if fail_dense and window.shape[1] == 8192:
                raise torch.OutOfMemoryError("dense scoring allocation failed")
        return score(window, *args)

    monkeypatch.setattr(constraints, "score_selected_tokens", check_capacity)
    try:
        assert initial.stage_projection is not None and initial.stage_projection.vocab_size == 8320
        assert initial.stage_vocab is not None
        assert [ids.numel() for ids in initial.stage_vocab.stage_token_ids] == [128, 8193, 8193]
        tiled = [(4, 128), (rows, 8193), (rows, 8193)] if dense_owner == "leased" else []
        with pytest.raises(torch.OutOfMemoryError, match="dense scoring"):
            tables.reload(path, target)
        assert shapes == tiled + [(4, 128), (rows, 8192)]
        assert load.return_value.state is BackendState.CLOSED
        assert tables.version == version and tables.current is current
        if dense_owner != "incoming":
            assert tables.get("A") is dense and dense.state is BackendState.READY
        logits = current.stage_projection.compute_logits(torch.ones(1, 2, dtype=torch.bfloat16), 0)
        metadata = ConstraintMetadata(torch.zeros(1, 3, dtype=torch.int32), torch.ones(1), 0, 4)
        assert current.select_for_rows(logits, metadata, (0,)).valid_mask.all()

        fail_dense = False
        shapes.clear()
        load.return_value = backend(target == "A")
        replacement = dense if dense_owner == "retained" else load.return_value
        assert tables.reload(path, target) is replacement
        assert shapes == tiled + [(4, 128), (rows, 8192), (rows, 8193)]
        assert replacement.stage_projection is not None
        assert replacement.stage_projection.vocab_size == 8320
        assert tables.version == target and tables.current is replacement
        runner.synchronize.assert_called_once()
        if dense_owner == "leased":
            assert pinned.select_for_rows(logits, metadata, (0,)).valid_mask.all()
            tables.release(lease)
    finally:
        tables.close()


def _stage_logits(
    full: torch.Tensor, backend: AscendConstraintBackend, step: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pair backend input with global-ID logits for the independent CPU oracle."""
    vocab = backend.stage_vocab
    if vocab is None:
        return full, full
    projected = sorted({path[step] for root in _ROOTS for path in root})
    assert vocab.stage_token_ids[step].tolist() == projected
    # An accidentally included alignment column would dominate the normalizer.
    compact = torch.nn.functional.pad(
        full[:, projected], (0, vocab.vocab_size - len(projected)), value=1000
    )
    window = torch.full_like(full, -torch.inf)
    window[:, projected] = full[:, projected]
    return compact, window


@pytest.mark.parametrize("compact", [False, True])  # type: ignore[misc]
@pytest.mark.parametrize("step", [0, 1, 2])  # type: ignore[misc]
@pytest.mark.parametrize("broadcast_temperature", [False, True])  # type: ignore[misc]
@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.cpu_test  # type: ignore[misc]
def test_mixed_tries_match_shared_window_oracle_in_physical_row_order(
    compact: bool, step: int, broadcast_temperature: bool
) -> None:
    calls: list[int] = []

    def observed(*args: Any) -> tuple[torch.Tensor, torch.Tensor]:
        calls.append(args[0].shape[0])
        return _fused_candidate_set_op(*args)

    backend = AscendConstraintBackend(
        _table(),
        device=torch.device("cpu"),
        max_top_k=4,
        max_rows=16,
        op=observed,
    )
    full_bytes = backend.info.device_memory_bytes
    assert backend.stage_vocab is None
    backend.prepare_stage_vocab(compact)
    assert backend.state is BackendState.READY
    assert (backend.stage_vocab is not None) is compact
    assert (backend.info.device_memory_bytes > full_bytes) is compact
    assert backend._build_stage_vocab is None
    calls.clear()  # Exclude the startup readiness probe from routing assertions.
    roots = (1, 1, 0, 2, 2, 1)
    prefixes = torch.tensor(
        [[11, 7, 0], [237, 399, 0], [11, 7, 0], [11, 6, 0], [33, 21, 0], [555, 7, 0]],
        dtype=torch.int32,
    )
    temperatures = torch.tensor([2.0] if broadcast_temperature else [0.0, 2.0, 0.5, 1.0, 3.0, 1.0])
    full = torch.randn(6, 512, generator=torch.Generator().manual_seed(913)).bfloat16()
    logits, window = _stage_logits(full, backend, step)
    metadata = ConstraintMetadata(
        prefixes, temperatures, step, 4, torch.tensor(roots, dtype=torch.int32)
    )
    try:
        output = backend.select_for_rows(logits, metadata, roots)
        assert calls == ([1, 3, 2] if compact else [2, 1, 2, 1])
        request_output = backend.select_request(
            logits, SelectionRequest(prefixes, temperatures, step, 4, HostRoots(roots))
        )
        torch.testing.assert_close(output.token_ids, request_output.token_ids)
        torch.testing.assert_close(output.logprobs, request_output.logprobs)
        torch.testing.assert_close(output.valid_mask, request_output.valid_mask)
        checked = backend.select(logits, metadata)
        torch.testing.assert_close(output.token_ids, checked.token_ids)
        torch.testing.assert_close(output.logprobs, checked.logprobs)
        torch.testing.assert_close(output.valid_mask, checked.valid_mask)
        reference = SIDReference(_ROOTS, depth=3, vocab_size=512)
        expected = reference.select(
            window, temperatures, roots, [tuple(row[:step]) for row in prefixes.tolist()], 4
        )
        mask = expected.valid_mask
        torch.testing.assert_close(output.valid_mask, mask)
        torch.testing.assert_close(output.token_ids[mask], expected.token_ids[mask])
        torch.testing.assert_close(output.logprobs[mask], expected.logprobs[mask])
    finally:
        backend.close()
    assert backend.state is BackendState.CLOSED


@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.cpu_test  # type: ignore[misc]
def test_host_routing_ignores_device_root_metadata() -> None:
    backend = AscendConstraintBackend(
        _table(),
        device=torch.device("cpu"),
        max_top_k=3,
        max_rows=2,
        op=_fused_candidate_set_op,
    )
    backend.prepare_stage_vocab(False)
    metadata = ConstraintMetadata(
        torch.tensor([[11, 7, 0]] * 2, dtype=torch.int32),
        torch.ones(2),
        2,
        3,
        cast(torch.Tensor, object()),
    )
    try:
        output = backend.select_for_rows(torch.zeros(2, 512), metadata, (0, 1))
        assert output.token_ids[0, output.valid_mask[0]].tolist() == [101, 211]
        assert output.token_ids[1, output.valid_mask[1]].tolist() == [0, 451]
    finally:
        backend.close()


@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.cpu_test  # type: ignore[misc]
def test_constrained_topk_rejects_active_last_vocab_prefix() -> None:
    table = _table([[(5, 1, 2)]], vocab_size=6)
    with pytest.raises(ValueError, match="vocab_size - 1"):
        AscendConstraintBackend(table, device=torch.device("cpu"), max_top_k=1, max_rows=1)


@pytest.mark.l2  # type: ignore[misc]
@pytest.mark.npu_test  # type: ignore[misc]
def test_direct_topk_normalizes_over_legal_continuations() -> None:
    from tests.helpers.npu import require_npu
    from vllm_gr.ops import rec_constrained_topk

    require_npu()
    device = torch.device("npu:0")
    tables = [torch.tensor(array, device=device) for array in npu_trie_arrays(_table(), 0)]
    # Only 221 is legal for the first two rows. The third allows both 101 and 211.
    prefixes = torch.tensor([[53, 137, 0], [53, 137, 0], [11, 7, 0]], device=device)
    logits = torch.zeros(3, 512, device=device)
    logits[1, 0] = 8
    logits[2, 211] = 1
    tokens, scores = rec_constrained_topk(
        logits,
        prefixes,
        *tables,
        temperatures=torch.tensor([1.0, 1.0, 0.5], device=device),
        current_step=2,
        top_k=1,
    )
    assert tokens.dtype == torch.int32
    assert scores.dtype == torch.float32
    assert tokens.tolist() == [[221], [221], [211]]
    expected = torch.tensor([0.0, 2.0]).log_softmax(0)[1]
    torch.testing.assert_close(scores.cpu().flatten(), torch.tensor([0.0, 0.0, expected]))


@pytest.mark.l2  # type: ignore[misc]
@pytest.mark.npu_test  # type: ignore[misc]
@pytest.mark.parametrize("step", [0, 1, 2])  # type: ignore[misc]
@pytest.mark.parametrize("top_k", [1, 2])  # type: ignore[misc]
def test_direct_topk_temperature_shapes(step: int, top_k: int) -> None:
    from tests.helpers.npu import require_npu
    from vllm_gr.ops import rec_constrained_topk

    require_npu()
    device = torch.device("npu:0")
    # At steps 1 and 2, degrees [4, 2, 4, 2] split into two buckets only for K=1.
    root = [(1, i, 0) for i in range(1, 5)] + [(2, 1, 0), (2, 2, 0)]
    root += [(1, 1, i) for i in range(1, 4)] + [(2, 1, 1)]
    table = _table([root], vocab_size=6)
    tables = [torch.tensor(array, device=device) for array in npu_trie_arrays(table, 0)]
    logits = torch.arange(6, dtype=torch.float32, device=device).repeat(4, 1)
    prefixes = torch.tensor([[1, 1], [2, 1]] * 2, device=device)[:, :step].contiguous()

    def select(temps: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        tokens, scores = rec_constrained_topk(logits, prefixes, *tables, temps, step, top_k)
        return tokens, scores

    temps = torch.tensor([1.0, 2.0, 0.5, 3.0], device=device)
    with pytest.raises(ValueError, match="temperatures"):
        select(temps[:2])
    vector = select(temps)
    for shape in ((4, 1), (1, 4), (2, 2)):
        torch.testing.assert_close(select(temps.reshape(shape)), vector, rtol=0, atol=0)
    torch.testing.assert_close(select(temps[1:2, None]), select(temps[1:2]), rtol=0, atol=0)
    torch.testing.assert_close(select(temps[:0]), select(temps[:1]), rtol=0, atol=0)


@pytest.mark.l2  # type: ignore[misc]
@pytest.mark.npu_test  # type: ignore[misc]
@pytest.mark.parametrize("step", [1, 2])  # type: ignore[misc]
def test_direct_topk_checks_active_degree_and_prefix(step: int) -> None:
    from tests.helpers.npu import require_npu
    from vllm_gr.ops import rec_constrained_topk

    require_npu()
    device = torch.device("npu:0")
    # Both (1,) and (1, 2) allow tokens 1..4. Invalid (0, 8) also encodes to key 8.
    root = [(1, i, 1) for i in (1, 3, 4)] + [(1, 2, i) for i in range(1, 5)]
    table = _table([root], vocab_size=6)
    tables = [torch.tensor(array, device=device) for array in npu_trie_arrays(table, 0)]
    prefixes = torch.tensor([[1, 2, 0], [0, 8, 0], [-1, 2, 0], [6, 2, 0]], device=device)
    logits = torch.tensor([[0.0, 1.0, 2.0, 3.0, 8.0, 0.0]], device=device).repeat(4, 1)
    temperatures = torch.ones(4, device=device)

    def select(prefix: torch.Tensor, bound: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
        tokens, scores = rec_constrained_topk(
            logits,
            prefix,
            *tables,
            temperatures,
            step,
            1,
            max_prefix1_degree=bound if step == 1 else 0,
            max_prefix2_degree=bound if step == 2 else 0,
        )
        return tokens, scores

    for bound in (-1, 2, 3):
        with pytest.raises(ValueError, match=f"max_prefix{step}_degree"):
            select(prefixes, bound)
    with pytest.raises(ValueError, match="requested prefix"):
        select(prefixes[:, : step - 1])
    for bound in (0, 4):
        tokens, scores = select(prefixes, bound)
        compact = select(prefixes[:, :step].contiguous(), bound)
        torch.testing.assert_close(compact, (tokens, scores), rtol=0, atol=0)
        assert tokens.dtype == torch.int32 and tokens[0, 0].item() == 4
        torch.testing.assert_close(scores[0, 0].cpu(), logits[0, 1:5].cpu().log_softmax(0)[-1])
        assert (scores[1:].cpu() == INVALID_LOGIT).all()


@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.cpu_test  # type: ignore[misc]
@pytest.mark.parametrize("compact", [False, True])  # type: ignore[misc]
def test_low_mass_singleton_loses_to_confident_parent(compact: bool) -> None:
    backend = AscendConstraintBackend(
        _table(), device=torch.device("cpu"), max_top_k=2, max_rows=2, op=_fused_candidate_set_op
    )
    try:
        backend.prepare_stage_vocab(compact)
        # Both parents have equal cumulative scores. Only 221 is legal after
        # (53, 137), while (11, 7) permits both 101 and 211.
        logits = torch.full((2, 512), -20.0)
        logits[:, 101] = 8.0
        logits[0, 221] = 0.0
        logits[1, 211] = 7.0
        logits, _ = _stage_logits(logits, backend, 2)
        metadata = ConstraintMetadata(
            torch.tensor([[53, 137, 0], [11, 7, 0]], dtype=torch.int32), torch.zeros(1), 2, 2
        )
        output = backend.select_for_rows(logits, metadata, (0, 0))
        assert output.valid_mask.tolist() == [[True, False], [True, True]]
        assert output.token_ids[:, 0].tolist() == [221, 101]
        assert output.logprobs[0, 1] == INVALID_LOGIT
        assert output.logprobs[0, 0] < -7.99
        assert output.logprobs[1, 0] > -0.32
        assert output.logprobs[:, 0].argmax().item() == 1
    finally:
        backend.close()


def _check_xllm_rank_ids(device: torch.device, compact: bool, dtype: torch.dtype) -> None:
    from vllm_ascend_native.beam.state import BeamState, advance_beams

    workspace = None
    if device.type == "npu":
        from vllm_ascend_native.ops.triton.beam_kernel import (
            BeamAdvanceWorkspace,
        )

        workspace = BeamAdvanceWorkspace(1, 2, 2, 3, device)
    backend = AscendConstraintBackend(
        _table([[(11, 7, 101), (11, 7, 102), (53, 137, 221)]]),
        device=device,
        max_top_k=2,
        max_rows=2,
        dtype=dtype,
        op=_fused_candidate_set_op if device.type == "cpu" else None,
    )
    try:
        backend.prepare_stage_vocab(compact)
        prefixes = torch.tensor([[11, 7, 0], [53, 137, 0]], dtype=torch.int32, device=device)
        previous = BeamState(
            prefixes[None, :, :2].contiguous(),
            torch.zeros((1, 2), device=device),
            torch.zeros((1, 2, 2), dtype=torch.int32, device=device),
            torch.ones((1, 2), dtype=torch.bool, device=device),
        )
        # The level's fallback ID (101) is legal for the first parent only.
        # It must neither replace 221 nor occupy both slots of the first row.
        for value, temp in ((-torch.inf, 1.0), (torch.finfo(dtype).min, 1.0), (-4.0, 1.25e-38)):
            full = torch.full((2, 512), -10.0, dtype=dtype)
            full[:, [101, 102, 221]] = torch.tensor([[10, value, 0], [9, 0, 9]], dtype=dtype)
            for singleton in (False, True):
                if singleton:
                    full[1, 221] = value
                logits = full
                if (vocab := backend.stage_vocab) is not None:
                    logits = torch.nn.functional.pad(
                        full[:, [101, 102, 221]], (0, vocab.vocab_size - 3), value=-torch.inf
                    )
                metadata = ConstraintMetadata(prefixes, torch.tensor([temp], device=device), 2, 2)
                output = backend.select_for_rows(logits.to(device), metadata, (0, 0))
                assert output.valid_mask.tolist() == [[True, True], [True, False]]
                assert output.token_ids[0].tolist() == [101, 102]
                assert output.token_ids[1, 0].item() == 221
                if value == -torch.inf:
                    assert torch.isneginf(output.logprobs[0, 1])
                state, _ = advance_beams(
                    previous,
                    output.token_ids,
                    output.logprobs,
                    output.valid_mask,
                    batch_size=1,
                    output_width=1 if singleton else 2,
                    workspace=workspace,
                )
                expected = [[11, 7, 101]] if singleton else [[11, 7, 101], [53, 137, 221]]
                assert state.sequences.tolist() == [expected]
                assert state.valid_mask.all()

        # Both positives overflow if divided by this temperature before Top-K.
        logits = torch.zeros_like(logits)
        logits[0, [0, 1] if compact else [101, 102]] = torch.tensor([6, 7], dtype=dtype)
        metadata = ConstraintMetadata(prefixes, torch.tensor([1.25e-38], device=device), 2, 1)
        output = backend.select_for_rows(logits.to(device), metadata, (0, 0))
        assert output.token_ids[0, 0].item() == 102
        assert output.logprobs[0, 0].item() == 0.0

        if dtype == torch.float32:
            # Halving the smallest signed gaps ties them with zero. Clipping
            # the negative tail would also tie the two lowest finite keys.
            tiny = 2.0**-149
            limit = torch.finfo(dtype).max
            neighbor = limit - 2.0**104
            for low, high, temp in (
                (0.0, tiny, tiny),
                (-tiny, 0.0, tiny),
                (-limit, -neighbor, 1.0),
                (neighbor, limit, 1.0),
            ):
                logits.fill_(-1.0)
                logits[0, [0, 1] if compact else [101, 102]] = torch.tensor([low, high])
                metadata = ConstraintMetadata(prefixes, torch.tensor([temp], device=device), 2, 1)
                output = backend.select_for_rows(logits.to(device), metadata, (0, 0))
                assert output.token_ids[0, 0].item() == 102

            # Adjacent FP32 values at -2**127 must not tie before rescoring.
            # Dropping 102 at K=1 lets the second parent win at -log(2).
            cutoff = -(2.0**127)
            logits.fill_(-torch.inf)
            logits[0, [0, 1] if compact else [101, 102]] = torch.tensor([cutoff - 2.0**104, cutoff])
            logits[1, [0, 2] if compact else [101, 221]] = 0.0
            for k in (1, 2):
                metadata = ConstraintMetadata(prefixes, torch.ones(1, device=device), 2, k)
                output = backend.select_for_rows(logits.to(device), metadata, (0, 0))
                state, _ = advance_beams(
                    previous,
                    output.token_ids,
                    output.logprobs,
                    output.valid_mask,
                    batch_size=1,
                    output_width=1,
                    workspace=workspace,
                )
                assert state.sequences.tolist() == [[[11, 7, 102]]]
                assert state.scores.item() == 0.0
    finally:
        backend.close()


@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.cpu_test  # type: ignore[misc]
@pytest.mark.parametrize("compact", [False, True])  # type: ignore[misc]
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])  # type: ignore[misc]
def test_rank_ids_survive_extreme_logits_and_temperatures(
    compact: bool, dtype: torch.dtype
) -> None:
    _check_xllm_rank_ids(torch.device("cpu"), compact, dtype)


@pytest.mark.l2  # type: ignore[misc]
@pytest.mark.npu_test  # type: ignore[misc]
@pytest.mark.parametrize("compact", [False, True])  # type: ignore[misc]
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])  # type: ignore[misc]
def test_real_xllm_rank_ids(compact: bool, dtype: torch.dtype) -> None:
    require_npu()
    _check_xllm_rank_ids(torch.device("npu:0"), compact, dtype)


@pytest.mark.parametrize(  # type: ignore[misc]
    "device_type",
    [
        pytest.param("cpu", marks=[pytest.mark.l1, pytest.mark.cpu_test]),
        pytest.param("npu", marks=[pytest.mark.l2, pytest.mark.npu_test]),
    ],
)
@pytest.mark.parametrize(  # type: ignore[misc]
    "compact,width", [(True, 512), (False, 512), (False, 12288)]
)
def test_selected_fp32_gap_at_overflow_boundary(
    device_type: str, compact: bool, width: int
) -> None:
    if device_type == "npu":
        require_npu()
    device = torch.device(device_type)
    limit = torch.finfo(torch.float32).max
    small = 5 * 2.0**-128
    temperatures = torch.tensor([1.25, 1.25, small, small])
    # Only 221 is legal for this prefix. A spurious -inf drops the entire path.
    full = torch.full((4, width), -torch.inf)
    full[:, 101] = torch.tensor([limit, limit, 4.0 - 2.0**-22, 4.0])
    full[:, 221] = torch.tensor([-(2.0**126), -limit, -1.0, -1.0])
    expected = (full.double() / temperatures[:, None]).log_softmax(1)[:, 221].float()
    assert torch.isfinite(expected).tolist() == [True, False, True, False]
    backend = AscendConstraintBackend(
        _table(vocab_size=width),
        device=device,
        max_top_k=2,
        max_rows=4,
        op=_fused_candidate_set_op if device_type == "cpu" else None,
    )
    try:
        backend.prepare_stage_vocab(compact)
        logits, _ = _stage_logits(full, backend, 2)
        prefixes = torch.tensor([[53, 137, 0]] * 4, dtype=torch.int32, device=device)
        metadata = ConstraintMetadata(prefixes, temperatures.to(device), 2, 1)
        selected = backend.select_for_rows(logits.to(device), metadata, (0,) * 4)
        assert selected.token_ids[:, 0].tolist() == [221] * 4
        torch.testing.assert_close(selected.logprobs[:, 0].cpu(), expected, atol=0, rtol=0)
    finally:
        backend.close()


def _near_tie_logits(temperature: float) -> torch.Tensor:
    full = torch.full((2, 512), -20.0)
    if temperature == 1.1:
        # The equal 1/4 gaps straddle a power of two after division.
        full[0, [221, 101]] = torch.tensor([35.25, 35.0])
        full[1, [101, 221, 211]] = torch.tensor([35.5, 35.25, 21.25])
    elif temperature == 0.03:
        # The top two logits in each row differ by exactly 1/16. Scaling
        # before centering rounds the two gaps in opposite directions.
        full[0, [221, 101]] = torch.tensor([1.0, 0.9375])
        full[1, [101, 221, 211]] = torch.tensor([16.0, 15.9375, 15.625])
    else:
        # Two tied maxima per row. Only parent 1 has extra mass on 211.
        full[0, [221, 101]] = 8.0
        full[1, [101, 221]] = 16.0
        full[1, 211] = 15.875
    return full


@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.cpu_test  # type: ignore[misc]
@pytest.mark.parametrize("compact", [False, True])  # type: ignore[misc]
@pytest.mark.parametrize("temperature", [0.0125, 0.03, 1.1])  # type: ignore[misc]
def test_temperature_preserves_parent_ranking(compact: bool, temperature: float) -> None:
    from vllm_ascend_native.beam.state import BeamState, advance_beams

    backend = AscendConstraintBackend(
        _table(), device=torch.device("cpu"), max_top_k=2, max_rows=2, op=_fused_candidate_set_op
    )
    try:
        backend.prepare_stage_vocab(compact)
        logits, window = _stage_logits(_near_tie_logits(temperature).bfloat16(), backend, 2)
        temperatures = torch.tensor([temperature])
        prefixes = torch.tensor([[53, 137, 0], [11, 7, 0]], dtype=torch.int32)
        metadata = ConstraintMetadata(prefixes, temperatures, 2, 2)
        output = backend.select_for_rows(logits, metadata, (0, 0))
        expected = SIDReference(_ROOTS, depth=3, vocab_size=512).select(
            window, temperatures, (0, 0), [(53, 137), (11, 7)], 2
        )
        assert output.token_ids[:, 0].tolist() == [221, 101]
        previous = BeamState(
            prefixes[None, :, :2].contiguous(),
            torch.zeros(1, 2),
            torch.tensor([[[0, 0], [0, 1]]]),
            torch.ones(1, 2, dtype=torch.bool),
        )
        state, parents = advance_beams(
            previous,
            output.token_ids,
            output.logprobs,
            output.valid_mask,
            batch_size=1,
            output_width=2,
        )
        assert state.sequences[0, :, -1].tolist() == [221, 101]
        assert parents[0].tolist() == [0, 1]
        assert output.logprobs[:, 0].argmax().item() == expected.logprobs[:, 0].argmax().item() == 0
        torch.testing.assert_close(output.logprobs[:, 0], expected.logprobs[:, 0])
    finally:
        backend.close()


@pytest.mark.l2  # type: ignore[misc]
@pytest.mark.npu_test  # type: ignore[misc]
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])  # type: ignore[misc]
@pytest.mark.parametrize("compact", [False, True])  # type: ignore[misc]
@pytest.mark.parametrize("temperature", [0.03, 1.1])  # type: ignore[misc]
def test_temperature_xllm_winner_matches_fp64(
    dtype: torch.dtype, compact: bool, temperature: float
) -> None:
    require_npu()
    from vllm_ascend_native.beam.state import BeamState
    from vllm_ascend_native.ops.xllm.beam import select_xllm_beams

    device = torch.device("npu:0")
    width = 128
    backend = AscendConstraintBackend(
        _table(), device=device, max_top_k=width, max_rows=width, dtype=dtype
    )
    try:
        backend.prepare_stage_vocab(compact)
        logits, window = _stage_logits(_near_tie_logits(temperature).to(dtype), backend, 2)
        temps = torch.tensor([temperature])
        reference = SIDReference(_ROOTS, depth=3, vocab_size=512).select(
            window, temps, (0, 0), [(53, 137), (11, 7)], width
        )
        order = reference.logprobs[:, 0].argsort(descending=True)
        assert order.tolist() == [0, 1]
        prefixes = torch.zeros((width, 3), dtype=torch.int32)
        prefixes[:2, :2] = torch.tensor([[53, 137], [11, 7]])
        prefixes = prefixes.to(device)
        output = backend.select_for_rows(
            torch.nn.functional.pad(logits, (0, 0, 0, width - 2)).to(device),
            ConstraintMetadata(prefixes, temps.to(device), 2, width),
            (0,) * width,
        )
        scores = torch.full((1, width), -torch.inf, device=device)
        scores[:, :2] = 0
        previous = BeamState(
            prefixes[None, :, :2].contiguous(), scores, None, torch.isfinite(scores)
        )
        decision = select_xllm_beams(
            previous,
            output.token_ids,
            output.logprobs,
            output.valid_mask,
            is_last=True,
            track_parents=False,
        )
        assert decision.parent_indices[0, :2].cpu().tolist() == order.tolist()
        assert decision.state.sequences[0, :2, -1].cpu().tolist() == [221, 101]
    finally:
        backend.close()


@pytest.mark.l2  # type: ignore[misc]
@pytest.mark.npu_test  # type: ignore[misc]
def test_compact_prefix_translation_with_invalid_global_ids() -> None:
    require_npu()
    from vllm_gr.platforms.npu.gr.beam.catalog_scoring import local_prefixes

    prefixes = torch.tensor(
        [[0, 3, 99], [1, 0, 99], [-1, 4, 99], [2**31 - 1, -(2**31), 99]],
        dtype=torch.int32,
        device="npu:0",
    )
    first = torch.tensor([1, 127, 2, 0], dtype=torch.int32, device="npu:0")
    second = torch.tensor([2, 0, 127, 1], dtype=torch.int32, device="npu:0")
    expected = torch.tensor(
        [[1, 1, 0], [127, 2, 0], [127, 127, 0], [127, 127, 0]], dtype=torch.int32
    )
    for step in (2, 1):
        expected[:, step:] = 0
        actual = local_prefixes(prefixes, (first, second), 127, step)
        torch.testing.assert_close(actual.cpu(), expected)


@pytest.mark.l2  # type: ignore[misc]
@pytest.mark.npu_test  # type: ignore[misc]
@pytest.mark.parametrize("k", [1, 128])  # type: ignore[misc]
@pytest.mark.parametrize("temperature", [0.03, 1.1])  # type: ignore[misc]
def test_wide_window_includes_every_tile_and_excludes_padding(k: int, temperature: float) -> None:
    require_npu()
    from vllm_gr.platforms.npu.gr.beam.catalog_scoring import (
        score_wide_candidates,
    )

    width = 16387
    values = torch.full((8, width + 13), torch.nan)
    values[:, :width] = -20
    values[:2, :512] = _near_tie_logits(temperature)
    values[2, :width] = -torch.inf
    values[3, width - 1] = torch.inf
    values[4, width - 1] = torch.nan
    values[5, [0, width - 1]] = 1.0
    values[6, :width] = torch.linspace(-5.0, 5.0, width)
    values[7, [0, width - 1]] = torch.tensor([-3e38, 3e38])
    ids = torch.arange(k, dtype=torch.int32).repeat(8, 1)
    ids[:, 0] = torch.tensor([221, 101, 0, 0, 0, 0, width - 1, 0])
    mask = torch.ones_like(ids, dtype=torch.bool)
    if k > 1:
        mask[:, -1] = False
        ids[:, 1:3] = torch.tensor([-1, width])
    temps = torch.tensor([temperature, temperature, 0.0, 0.0, 1.0, 0.0, 2.0, 3e38])
    device = torch.device("npu:0")
    actual = score_wide_candidates(
        values.to(device)[:, :width], ids.to(device), mask.to(device), temps.to(device)
    ).cpu()
    expected = values[:, :width].double() / temps.masked_fill(temps == 0, 1)[:, None]
    expected = expected.log_softmax(1).gather(1, ids.long().clamp(0, width - 1)).float()
    expected[2] = -torch.inf
    expected.masked_fill_(~mask | (ids < 0) | (ids >= width), INVALID_LOGIT)
    torch.testing.assert_close(actual, expected, equal_nan=True, atol=2e-5, rtol=2e-5)
    assert actual[0, 0] > actual[1, 0]


@pytest.mark.l2  # type: ignore[misc]
@pytest.mark.npu_test  # type: ignore[misc]
def test_wide_scores_follow_routed_group_sizes() -> None:
    require_npu()
    from vllm_gr.platforms.npu.gr.beam.catalog_scoring import (
        score_wide_candidates,
    )

    device = torch.device("npu:0")
    rows, width, k = 512, 16384, 128
    logits = torch.randn(rows, width, generator=torch.Generator().manual_seed(42))
    ids = torch.arange(k, dtype=torch.int32).repeat(rows, 1)
    expected = logits.double().log_softmax(1).gather(1, ids.long()).float()
    logits, ids = logits.to(device), ids.to(device)
    mask = torch.ones_like(ids, dtype=torch.bool)
    temps = torch.ones(1, device=device)
    # Alternate full batches, 2+2 and 3+1 splits, and smaller launch grids.
    for count in (512, 256, 384, 128, 8, 1, 512):
        actual = score_wide_candidates(logits[:count], ids[:count], mask[:count], temps)
        torch.testing.assert_close(actual.cpu(), expected[:count], atol=2e-5, rtol=2e-5)


@pytest.mark.l2  # type: ignore[misc]
@pytest.mark.npu_test  # type: ignore[misc]
def test_wide_scores_cross_signed_int32_row_offset() -> None:
    require_npu()
    from vllm_gr.platforms.npu.gr.beam.catalog_scoring import (
        score_wide_candidates,
    )

    device = torch.device("npu:0")
    rows, width = 8192, 327680
    # Keep a wrapped read inside the allocation even if an i32 multiply
    # regresses. Row 6554 is the first to cross the signed offset boundary.
    guard = 1 << 31
    if torch.npu.mem_get_info(0)[0] < 21 * (1 << 30):
        pytest.skip("Guarded 18 GiB window needs 21 GiB of free NPU memory")
    storage = torch.empty(guard + rows * width, device=device, dtype=torch.float32)
    storage[:guard].fill_(-4.0)
    window = storage[guard:].view(rows, width)
    row = torch.full((width,), -10.0, dtype=torch.float64)
    row[0], row[1], row[-1] = 8.0, 5.0, 4.0
    template = row.float().to(device)
    for chunk in window.split(512):
        chunk.copy_(template.expand_as(chunk))
    ids = torch.arange(128, dtype=torch.int32)
    ids[-1] = width - 1
    selected = ids.repeat(rows, 1).to(device)
    actual = score_wide_candidates(
        window, selected, torch.ones_like(selected, dtype=torch.bool), torch.ones(1, device=device)
    ).cpu()
    expected = row.log_softmax(0)[ids.long()].float().expand(rows, -1)
    torch.testing.assert_close(actual, expected, atol=2e-5, rtol=2e-5)


@pytest.mark.l2  # type: ignore[misc]
@pytest.mark.npu_test  # type: ignore[misc]
@pytest.mark.parametrize("k", [7, 128, 256])  # type: ignore[misc]
def test_compact_scores_match_shared_window_on_npu(k: int) -> None:
    require_npu()
    from vllm_gr.constraints.scoring import score_selected_tokens
    from vllm_gr.platforms.npu.gr.beam.catalog_scoring import (
        score_compact_candidates,
    )

    device = torch.device("npu:0")
    # Non-power-of-two width and poisoned alignment padding. Only the first
    # slot is legal for the two low-temperature parents with tied maxima.
    width = 5259
    logits = torch.full((6, 5376), -20.0)
    logits[:, width:] = torch.nan
    logits[0, :2] = 8.0
    logits[1, :3] = torch.tensor([16.0, 16.0, 15.875])
    logits[2, :width] = -torch.inf
    logits[3, width - 1] = torch.inf
    logits[4, width - 1] = torch.nan
    logits[5, 0] = -torch.inf
    window = logits.to(device)[:, :width]
    temps = torch.tensor([0.0125, 0.0125, 0, 1, 0, 0.5], device=device)
    ids = torch.arange(k, dtype=torch.int32).repeat(6, 1)
    ids[:, 1:4] = torch.tensor([width - 1, -1, width], dtype=torch.int32)
    mask = torch.ones_like(ids, dtype=torch.bool)
    mask[:2, 1:] = False
    mask[:, -1] = False
    stage = torch.arange(width, dtype=torch.int64) * 2 + 11
    tokens, scores = score_compact_candidates(
        window, ids.to(device), mask.to(device), temps, stage.to(device)
    )
    expected = score_selected_tokens(window, ids.to(device), mask.to(device), temps)
    mapped = stage[ids.long().clamp(0, width - 1)].int()
    torch.testing.assert_close(tokens.cpu(), mapped.masked_fill(~mask, 0))
    actual = scores.cpu()
    torch.testing.assert_close(actual, expected.cpu(), atol=0, rtol=0, equal_nan=True)
    assert actual[0, 0] > actual[1, 0]
    assert torch.isneginf(actual[2, 0]) and torch.isneginf(actual[5, 0])
    assert torch.isnan(actual[3:5, 0]).all()
    assert (actual[:, 2:4] == INVALID_LOGIT).all()
    assert (actual[:, -1] == INVALID_LOGIT).all()


@pytest.mark.l2  # type: ignore[misc]
@pytest.mark.npu_test  # type: ignore[misc]
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])  # type: ignore[misc]
@pytest.mark.parametrize("k", [1, 4])  # type: ignore[misc]
@pytest.mark.parametrize("compact", [False, True])  # type: ignore[misc]
def test_real_constraint_backend_matches_shared_window_oracle(
    dtype: torch.dtype, k: int, compact: bool
) -> None:
    pytest.importorskip("torch_npu")
    if not torch.npu.is_available():
        pytest.skip("No usable Ascend NPU")

    device = torch.device("npu:0")
    backend = AscendConstraintBackend(_table(), device=device, max_top_k=4, max_rows=2, dtype=dtype)
    prefixes = torch.tensor([[11, 7, 0], [11, 7, 0]], dtype=torch.int32)
    temperatures = torch.tensor([0.5, 1.0])
    row = torch.arange(512, dtype=torch.float32) / 64
    full = torch.stack((row, -row)).to(dtype)
    roots = (0, 1)
    reference = SIDReference(_ROOTS, depth=3, vocab_size=512)
    try:
        backend.prepare_stage_vocab(compact)
        assert (backend.stage_vocab is not None) is compact
        for step in range(3):
            logits, window = _stage_logits(full, backend, step)
            result = backend.select_for_rows(
                logits.to(device),
                ConstraintMetadata(
                    prefixes.to(device),
                    temperatures.to(device),
                    step,
                    k,
                    torch.tensor(roots, dtype=torch.int32, device=device),
                ),
                roots,
            )
            expected = reference.select(
                window, temperatures, roots, [tuple(row[:step]) for row in prefixes.tolist()], k
            )
            mask = expected.valid_mask
            torch.testing.assert_close(result.valid_mask.cpu(), mask)
            torch.testing.assert_close(result.token_ids.cpu()[mask], expected.token_ids[mask])
            torch.testing.assert_close(
                result.logprobs.cpu()[mask], expected.logprobs[mask], atol=2e-3, rtol=2e-3
            )
    finally:
        backend.close()


# ---------------------------------------------------------------------------
# Input validation contracts for the shared full-vocabulary selector.
# ---------------------------------------------------------------------------


@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.cpu_test  # type: ignore[misc]
def test_unconstrained_rejects_non_2d_or_empty_logits() -> None:
    for logits in (
        torch.arange(6, dtype=torch.float32),
        torch.empty((0, 4), dtype=torch.float32),
        torch.empty((2, 0), dtype=torch.float32),
    ):
        with pytest.raises(ValueError, match=r"nonempty \[rows, vocab\] tensor"):
            select_unconstrained_candidates(logits, torch.ones(1), 4)


@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.cpu_test  # type: ignore[misc]
def test_unconstrained_rejects_three_dimensional_logits() -> None:
    with pytest.raises(ValueError, match=r"nonempty \[rows, vocab\] tensor"):
        select_unconstrained_candidates(torch.zeros((1, 2, 3)), torch.ones(1), 2)


@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.cpu_test  # type: ignore[misc]
def test_unconstrained_rejects_unsupported_logits_dtype() -> None:
    with pytest.raises(TypeError, match="float16, bfloat16, or float32"):
        select_unconstrained_candidates(torch.zeros((2, 8), dtype=torch.float64), torch.ones(2), 4)


@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.cpu_test  # type: ignore[misc]
def test_unconstrained_rejects_non_positive_or_non_integer_top_k() -> None:
    logits = torch.zeros((2, 8), dtype=torch.float32)
    temperatures = torch.ones(2)
    for top_k in (0, -1, True, 2.5):
        # ``True`` is an ``int`` subclass and must not pass the exact-type check.
        with pytest.raises(ValueError, match="top_k must be positive"):
            select_unconstrained_candidates(logits, temperatures, top_k)


@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.cpu_test  # type: ignore[misc]
def test_unconstrained_rejects_invalid_temperatures() -> None:
    logits = torch.zeros((2, 8), dtype=torch.float32)
    for temperatures in (
        torch.empty(2, dtype=torch.float32, device="meta"),
        torch.ones((2, 1)),
        torch.ones(3),
        torch.tensor(1.0),  # 0-D scalars: the contract requires exactly 1-D.
    ):
        with pytest.raises(
            ValueError, match="temperatures must be one or one per row on logits.device"
        ):
            select_unconstrained_candidates(logits, temperatures, 4)


@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.cpu_test  # type: ignore[misc]
def test_unconstrained_accepts_broadcast_temperatures() -> None:
    logits = torch.tensor([[1.0, 2.0, 3.0], [1.0, 2.0, 3.0]])
    for temperatures in (torch.tensor([1.0]), torch.tensor([2.0])):
        result = select_unconstrained_candidates(logits, temperatures, 2)
        assert result.valid_mask.all()
        assert result.token_ids.tolist() == [[2, 1], [2, 1]]
        expected = (logits / temperatures).log_softmax(dim=-1)[:, [2, 1]]
        torch.testing.assert_close(result.logprobs, expected)


@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.cpu_test  # type: ignore[misc]
def test_constrained_topk_requires_native_binding(monkeypatch: pytest.MonkeyPatch) -> None:
    from vllm_ascend_native.ops.xllm import loader as xllm

    table = _table()
    for binding in (None, SimpleNamespace(), SimpleNamespace(rec_constrained_topk=None)):
        monkeypatch.setattr(xllm, "custom_ops", Mock(return_value=binding))
        with pytest.raises(RuntimeError, match="custom_ops_lib"):
            AscendConstraintBackend(table, device=torch.device("cpu"), max_top_k=2, max_rows=2)


@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.cpu_test  # type: ignore[misc]
def test_constrained_topk_native_dispatch(monkeypatch: pytest.MonkeyPatch) -> None:
    from vllm_ascend_native.ops.xllm import loader as xllm

    op = Mock(side_effect=_fused_candidate_set_op)
    monkeypatch.setattr(xllm, "custom_ops", lambda: SimpleNamespace(rec_constrained_topk=op))
    table = _table()
    backend = AscendConstraintBackend(table, device=torch.device("cpu"), max_top_k=2, max_rows=2)
    try:
        prefixes = torch.tensor([[11, 7, 0]], dtype=torch.int32)
        metadata = ConstraintMetadata(prefixes, torch.tensor([0.6]), 2, 1)
        for dtype in (torch.bfloat16, torch.float16, torch.float32):
            logits = torch.zeros(1, 512, dtype=dtype)
            logits[0, 101] = 2.0
            expected = (logits.float() / 0.6).log_softmax(dim=1)[:, 101:102]
            op.reset_mock()
            selected = backend.select_for_rows(logits, metadata, (0,))
            torch.testing.assert_close(selected.logprobs, expected)
            assert op.call_count == (2 if dtype == torch.float32 else 1)
            assert logits.dtype == dtype
            for call in op.call_args_list:
                args = call.args
                assert args[0].dtype == torch.float32
                assert args[8].tolist() == [1.0]
                assert args[9:] == (
                    2,
                    1,
                    table.metadata.max_prefix1_degree,
                    table.metadata.max_prefix2_degree,
                )
    finally:
        backend.close()


@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.cpu_test  # type: ignore[misc]
@pytest.mark.parametrize("compact", [True, False])  # type: ignore[misc]
@pytest.mark.parametrize("k", [1, 4])  # type: ignore[misc]
def test_exclusions_before_topk_keep_original_scores(compact: bool, k: int) -> None:
    _check_sid_exclusions(compact, k, torch.device("cpu"))


@pytest.mark.l2  # type: ignore[misc]
@pytest.mark.npu_test  # type: ignore[misc]
@pytest.mark.parametrize("compact", [True, False])  # type: ignore[misc]
@pytest.mark.parametrize("k", [1, 4])  # type: ignore[misc]
def test_real_sid_exclusions(compact: bool, k: int) -> None:
    require_npu()
    _check_sid_exclusions(compact, k, torch.device("npu:0"))


def _check_sid_exclusions(compact: bool, k: int, device: torch.device) -> None:
    from vllm_gr.platforms.npu.gr.beam.sid_exclusions import SidExclusions

    backend = AscendConstraintBackend(
        _table(),
        device=device,
        max_top_k=4,
        max_rows=16,
        dtype=torch.bfloat16,
        op=_fused_candidate_set_op if device.type == "cpu" else None,
    )
    backend.prepare_stage_vocab(compact)
    roots = (1, 1, 0, 0, 1, 1)
    prefixes = torch.tensor(
        [[11, 7, 0], [237, 399, 0], [11, 7, 0], [53, 137, 0], [11, 7, 0], [237, 399, 0]],
        dtype=torch.int32,
    )
    temps = torch.tensor([0.6, 0.6, 0.0, 0.0, 1.0, 1.0])
    meta = ConstraintMetadata(prefixes.to(device), temps.to(device), 2, k)
    logits = torch.zeros(6, 512, dtype=torch.bfloat16, device=device)
    logits[:, 0] = 5
    logits[:, 101] = 2
    vocab = backend.stage_vocab
    if vocab is not None:
        ids = vocab.stage_token_ids[2]
        logits = torch.nn.functional.pad(
            logits.index_select(1, ids), (0, vocab.vocab_size - ids.numel())
        )
    snapshot = logits.clone()
    first = SimpleNamespace(
        excluded_sids=np.array([[11, 7, 0], [11, 7, 101], [237, 399, 499]], dtype=np.int32)
    )
    second = SimpleNamespace(
        excluded_sids=np.array([[11, 7, 101], [11, 7, 351], [11, 8, 211]], dtype=np.int32)
    )
    empty = SimpleNamespace(excluded_sids=None)
    assert SidExclusions.from_items([empty], logits.device) is None
    lists = SidExclusions.from_items([first, second, empty], logits.device)
    assert lists is not None
    baseline = backend.select_for_rows(logits, meta, roots)
    result, emptied = backend.select_excluding(
        logits, meta, roots, lists, torch.zeros(3, 2, device=device)
    )
    assert not emptied.any()
    assert result.valid_mask.sum(1).tolist() == [1, 0, 1, 1, min(2, k), 1]
    assert result.token_ids.cpu()[result.valid_mask.cpu()].tolist() == [451, 211, 221, 0] + (
        [451] if k > 1 else []
    ) + [499]
    selected = result.logprobs.cpu()[result.valid_mask.cpu()]
    # The denominator includes other roots and the excluded winners, but
    # never alignment padding. Compare replacement tokens against that window.
    window = snapshot.cpu().float()
    if vocab is not None:
        window = window[:, : vocab.stage_token_ids[2].numel()]
    # Both replacement logits are zero.
    scaled = window[[0, 2]] / torch.tensor([[0.6], [1.0]])
    torch.testing.assert_close(selected[:2], -scaled.logsumexp(dim=1), atol=1e-6, rtol=1e-6)
    assert torch.isneginf(result.logprobs[~result.valid_mask]).all()
    assert torch.equal(
        result.logprobs[4:][result.valid_mask[4:]], baseline.logprobs[4:][baseline.valid_mask[4:]]
    )
    assert torch.equal(logits, snapshot)
    backend.close()


def _exclusions(device: torch.device, *lists: list[tuple[int, int, int]]) -> Any:
    from vllm_gr.platforms.npu.gr.beam.sid_exclusions import SidExclusions

    items = [
        SimpleNamespace(excluded_sids=np.array(sids, dtype=np.int32) if sids else None)
        for sids in lists
    ]
    index = SidExclusions.from_items(items, device)
    assert index is not None
    return index


@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.cpu_test  # type: ignore[misc]
def test_refill_is_bounded_by_listed_prefixes_and_active_root(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    device = torch.device("cpu")
    backend = AscendConstraintBackend(
        _table(), device=device, max_top_k=4, max_rows=128, op=_fused_candidate_set_op
    )
    logits = torch.zeros(128, 512)
    logits[:, 101] = 1
    parents = torch.zeros(2, 64)
    prefixes = torch.tensor([[11, 6, 0]] * 128, dtype=torch.int32)
    meta = ConstraintMetadata(prefixes, torch.ones(1), 2, 1)
    ex = _exclusions(device, [(11, 7, 101)], [])
    refill = Mock(wraps=backend._refill)
    monkeypatch.setattr(backend, "_refill", refill)
    # Root 2 has degree one. A wider unused Trie cannot force a second Top-K.
    baseline = backend.select_for_rows(logits, meta, (2,) * 128)
    result, emptied = backend.select_excluding(logits, meta, (2,) * 128, ex, parents)
    refill.assert_not_called()
    assert not emptied.any()
    assert torch.equal(result.token_ids, baseline.token_ids)
    assert torch.equal(result.logprobs, baseline.logprobs)

    # One affected row, at a nonzero offset, in the first prompt only.
    prefixes[42, 1] = prefixes[70, 1] = 7
    result, emptied = backend.select_excluding(logits, meta, (0,) * 128, ex, parents)
    refill.assert_called_once()
    assert refill.call_args.args[-2].tolist() == [42]
    assert result.token_ids[[42, 70], 0].tolist() == [211, 101]
    assert not emptied.any()

    refill.reset_mock()
    ex = _exclusions(device, [(11, 7, 101)], [(11, 7, 101)])
    result, emptied = backend.select_excluding(logits, meta, (0,) * 128, ex, parents)
    refill.assert_called_once()
    assert refill.call_args.args[-2].tolist() == [42, 70]
    assert result.token_ids[[42, 70], 0].tolist() == [211, 211]
    assert not emptied.any()
    backend.close()


@pytest.mark.parametrize("compact", [False, True])  # type: ignore[misc]
@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.cpu_test  # type: ignore[misc]
def test_refill_preserves_winning_parent_at_small_temperature(compact: bool) -> None:
    device = torch.device("cpu")
    backend = AscendConstraintBackend(
        _table(), device=device, max_top_k=2, max_rows=2, op=_fused_candidate_set_op
    )
    backend.prepare_stage_vocab(compact)
    logits = torch.zeros(2, 512)
    logits[:, [101, 211]] = torch.tensor([[16.0, 16.0 - 2**-20], [0.0, -1.2e-6]])
    if compact:
        vocab = backend.stage_vocab
        assert vocab is not None
        ids = vocab.stage_token_ids[2]
        logits = torch.nn.functional.pad(
            logits.index_select(1, ids), (0, vocab.vocab_size - ids.numel())
        )
    prefix = torch.tensor([[11, 7, 0]] * 2, dtype=torch.int32)
    temp = torch.tensor([1e-7])
    reference = backend.select_for_rows(logits, ConstraintMetadata(prefix, temp, 2, 2), (0, 0))
    banned = [(11, 7, 101)]
    result, emptied = backend.select_excluding(
        logits,
        ConstraintMetadata(prefix, temp, 2, 1),
        (0, 0),
        _exclusions(device, banned, banned),
        torch.zeros(2, 1),
    )
    assert not emptied.any()
    assert torch.equal(result.token_ids, reference.token_ids[:, 1:])
    torch.testing.assert_close(result.logprobs, reference.logprobs[:, 1:])
    # Scoring centers each row before division, so the smaller gap wins.
    assert result.logprobs.argmax().item() == 0
    backend.close()


@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.cpu_test  # type: ignore[misc]
def test_exclusion_profile_covers_full_and_compact_final_step(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from vllm_gr.config.models import DeploymentOptions
    from vllm_gr.platforms.npu.gr.beam import warmup

    device = torch.device("cpu")
    backend = AscendConstraintBackend(
        _table(), device=device, max_top_k=4, max_rows=8, op=_fused_candidate_set_op
    )
    backend.prepare_stage_vocab(True)
    model = SimpleNamespace(
        lm_head=torch.nn.Linear(2, 512, bias=False, dtype=torch.bfloat16),
        logits_processor=SimpleNamespace(scale=1.0, soft_cap=None),
    )
    backend.refresh_stage_projection(cast(Any, model))
    gr = SimpleNamespace(
        enable_sid_exclusions=True,
        beam_max_width=4,
        beam_candidate_width=None,
        deployment=DeploymentOptions(beam_batch_sizes=(2,)),
    )
    runner = SimpleNamespace(
        device=device,
        profile_full_logits=lambda rows: torch.zeros(rows, 512, dtype=torch.bfloat16),
        beam_execution=SimpleNamespace(gr_config=gr),
        vllm_config=SimpleNamespace(
            scheduler_config=SimpleNamespace(max_num_seqs=2, max_num_batched_tokens=8),
            model_config=SimpleNamespace(dtype=torch.bfloat16),
        ),
    )
    select = Mock(wraps=backend.select_excluding)
    monkeypatch.setattr(backend, "select_excluding", select)
    warmup._profile_constraint_selection(
        runner, backend, index=warmup.reserve_exclusion_index(runner)
    )
    # For each final projection, profile masking at K=4 and refill at K=1.
    observed = []
    for call in select.call_args_list:
        logits, meta, _, exclusions, _ = call.args
        observed.append(
            (logits.shape, meta.current_step, meta.top_k, len(exclusions.prefix_counts))
        )
    assert observed == [((8, width), 2, k, 2) for width in (512, 128) for k in (4, 1)]
    backend.close()


@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.cpu_test  # type: ignore[misc]
def test_refill_profile_covers_uneven_row_budget(monkeypatch: pytest.MonkeyPatch) -> None:
    from vllm_gr import config

    # Scale down the list limit so the row budget exceeds one prompt's allowance.
    monkeypatch.setattr(config, "MAX_EXCLUDED_SIDS_PER_PROMPT", 4, raising=False)
    backend = AscendConstraintBackend(
        _table(), device=torch.device("cpu"), max_top_k=1, max_rows=6, op=_fused_candidate_set_op
    )
    refill = Mock(wraps=backend._refill)
    monkeypatch.setattr(backend, "_refill", refill)
    meta = ConstraintMetadata(torch.zeros(6, 3, dtype=torch.int32), torch.ones(1), 2, 1)
    backend.profile_exclusions(
        torch.zeros(6, 512), meta, batch=5, storage=torch.full((2, 5, 4), -1, dtype=torch.int64)
    )
    refill.assert_called_once()
    assert refill.call_args.args[-2].numel() == 6
    backend.close()


@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.cpu_test  # type: ignore[misc]
def test_reload_rejects_unprofiled_refill_degree(monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("vllm")
    from vllm_gr.platforms.npu.gr.beam.runner import prepare_constraint_backend
    from vllm_gr.v1.worker import hot_update

    device = torch.device("cpu")

    def backend(degree: int) -> AscendConstraintBackend:
        return AscendConstraintBackend(
            _table([[(11, 7, i) for i in range(degree)]]),
            device=device,
            max_top_k=128,
            max_rows=16,
            op=_fused_candidate_set_op,
        )

    initial = backend(1)
    tables = hot_update.versioned_constraint_table(
        SimpleNamespace(device=device),
        initial,
        prepare_backend=lambda r, b: prepare_constraint_backend(
            r, b, stage_lm_head=False, max_refill_degree=1
        ),
    )
    replacement = backend(129)
    monkeypatch.setattr(hot_update, "_load_trie", lambda *_: replacement)
    with pytest.raises(ValueError, match="exceeds the profiled SID exclusion refill"):
        tables.reload("wider", "v2")
    assert replacement.state is BackendState.CLOSED
    assert tables.get() is initial and tables.version != "v2"
    replacement = backend(1)
    assert tables.reload("same", "v3") is replacement


@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.cpu_test  # type: ignore[misc]
def test_refill_keeps_opposite_fp32_extremes_finite() -> None:
    device = torch.device("cpu")
    backend = AscendConstraintBackend(
        _table(), device=device, max_top_k=1, max_rows=4, op=_fused_candidate_set_op
    )
    prefix = torch.tensor([[11, 7, 0]], dtype=torch.int32)
    meta = ConstraintMetadata(prefix, torch.tensor([4.0]), 2, 1)
    logits = torch.zeros(1, 512)
    logits[0, 101], logits[0, 211] = 3e38, -3e38
    ex = _exclusions(device, [(11, 7, 101)])
    result, emptied = backend.select_excluding(logits, meta, (0,), ex, torch.zeros(1, 1))
    assert not emptied.item()
    assert result.valid_mask.item() and result.token_ids.item() == 211
    assert result.logprobs.item() == pytest.approx(-1.5e38, rel=1e-6)
    backend.close()


@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.cpu_test  # type: ignore[misc]
def test_exhaustion_requires_a_matching_viable_path() -> None:
    device = torch.device("cpu")
    backend = AscendConstraintBackend(
        _table(), device=device, max_top_k=2, max_rows=4, op=_fused_candidate_set_op
    )
    prefix = torch.tensor([[53, 137, 0], [53, 137, 0], [53, 137, 0], [0, 0, 0]], dtype=torch.int32)
    meta = ConstraintMetadata(prefix, torch.ones(1), 2, 2)
    logits = torch.zeros(4, 512)
    banned = [(53, 137, 221)]
    ex = _exclusions(device, banned, banned, [(53, 137, 222)], banned)
    scores = torch.tensor([[0.0], [-torch.inf], [0.0], [0.0]])
    result, emptied = backend.select_excluding(logits, meta, (0,) * 4, ex, scores)
    assert emptied.tolist() == [True, False, False, False]
    assert result.valid_mask.any(1).tolist() == [False, False, True, False]
    backend.close()


@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.cpu_test  # type: ignore[misc]
def test_exclusions_keep_large_ids_and_padded_prompt_indices_separate() -> None:
    large = 1 << 22
    ex = _exclusions(
        torch.device("cpu"),
        [(0, 0, 0), (large, 0, 1), (large, 0, large)],
        [],
        [(large, 0, 2)],
    )
    prefixes = torch.tensor([[0, 0, 0], [large, 0, 0]] * 3, dtype=torch.int32)
    ids = torch.tensor([[0, 1, 2, large]] * 6, dtype=torch.int32)
    groups = ex.lookup(prefixes)
    assert ex.matches(groups, ids).nonzero().tolist() == [[0, 0], [1, 1], [1, 3], [5, 2]]


@pytest.mark.parametrize("compact", [False, True])  # type: ignore[misc]
@pytest.mark.parametrize("overflow", [False, True])  # type: ignore[misc]
@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.cpu_test  # type: ignore[misc]
def test_refill_matches_shared_window_bits(compact: bool, overflow: bool) -> None:
    device = torch.device("cpu")
    paths = [(11, b, c) for b in (7, 8) for c in (101, 211)] + [(11, 9, 221)]
    backend = AscendConstraintBackend(
        _table([paths]), device=device, max_top_k=2, max_rows=2, op=_fused_candidate_set_op
    )
    backend.prepare_stage_vocab(compact)
    n = 1 if overflow else 2
    dtype = torch.float32 if overflow else torch.bfloat16
    logits = torch.zeros(n, 512, dtype=dtype)
    values = (
        [[2.0**126, -(2.0**126), torch.finfo(torch.float32).max]]
        if overflow
        else [[7.6875, 2.75, 16.0], [2.875, 2.75, 16.0]]
    )
    logits[:, [101, 211, 221]] = torch.tensor(values, dtype=dtype)
    if compact:
        vocab = backend.stage_vocab
        assert vocab is not None
        ids = vocab.stage_token_ids[2]
        logits = torch.nn.functional.pad(
            logits.index_select(1, ids), (0, vocab.vocab_size - ids.numel())
        )
    prefix = torch.tensor([[11, 7 + i, 0] for i in range(n)], dtype=torch.int32)
    banned = _exclusions(device, [(11, 7 + i, 101) for i in range(n)])
    temp = torch.tensor([1.25 if overflow else 0.6])
    parents = torch.full((1, n), -2.0)

    def run(k: int) -> torch.Tensor:
        result, empty = backend.select_excluding(
            logits, ConstraintMetadata(prefix, temp, 2, k), (0,) * n, banned, parents
        )
        assert not empty.item()
        assert result.token_ids[result.valid_mask].tolist() == [211] * n
        return result.logprobs[result.valid_mask]

    expected = run(2)
    actual = run(1)
    assert torch.equal(actual, expected)
    if overflow:
        assert actual.item() == torch.finfo(torch.float32).min
    else:
        assert (actual + parents[0]).argmax().item() == 1
    backend.close()


@pytest.mark.parametrize("startup", [False, True])  # type: ignore[misc]
@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.cpu_test  # type: ignore[misc]
def test_profile_keeps_one_exclusion_index_through_sort(
    monkeypatch: pytest.MonkeyPatch, startup: bool
) -> None:
    import sys
    import weakref

    from vllm_ascend_native.worker.model_runner import AscendModelRunner
    from vllm_gr.config.models import DeploymentOptions
    from vllm_gr.platforms.npu.gr.beam import provider, warmup

    device = torch.device("cpu")
    backend = AscendConstraintBackend(
        _table(), device=device, max_top_k=4, max_rows=32, op=_fused_candidate_set_op
    )
    backend.prepare_stage_vocab(True)
    model = SimpleNamespace(
        lm_head=torch.nn.Linear(2, 512, bias=False, dtype=torch.bfloat16),
        logits_processor=SimpleNamespace(scale=1.0, soft_cap=None),
    )
    backend.refresh_stage_projection(cast(Any, model))
    gr = SimpleNamespace(
        enable_sid_exclusions=True,
        beam_max_width=4,
        beam_candidate_width=None,
        deployment=DeploymentOptions(beam_batch_sizes=(8,)),
    )
    indices: list[weakref.ReferenceType[torch.Tensor]] = []
    full = torch.full
    probes: list[str] = []

    def allocate(*args: Any, **kwargs: Any) -> torch.Tensor:
        tensor = full(*args, **kwargs)
        if tensor.shape == (2, 8, 4096) and tensor.dtype == torch.int64:
            indices.append(weakref.ref(tensor))
        return tensor

    def check(probe: str) -> None:
        assert len(indices) == 1 and indices[0]() is not None
        probes.append(probe)

    compile_mode = object()
    runner = SimpleNamespace(
        device=device,
        beam_execution=SimpleNamespace(
            gr_config=gr, constraint_backend=backend, suffix_memory_budget=_no_suffix_budget
        ),
        candidate_workspace=None,
        beam_workspace=object(),
        beam_provider=provider,
        _profile_tokens=lambda n: check(f"tokens {n}"),
        profile_constraint_prefill=lambda _: check("prefill"),
        profile_constraint_decode=lambda _: check("decode"),
        profile_full_logits=lambda n: torch.zeros(n, 512),
        synchronize=lambda: check("sync"),
        vllm_config=SimpleNamespace(
            model_config=SimpleNamespace(dtype=torch.bfloat16, max_model_len=32),
            scheduler_config=SimpleNamespace(max_num_seqs=8, max_num_batched_tokens=32),
            compilation_config=SimpleNamespace(mode=compile_mode, compile_sizes=[4]),
        ),
    )
    profile = backend.profile_exclusions

    def trace(x: torch.Tensor, meta: ConstraintMetadata, batch: int, index: torch.Tensor) -> None:
        assert index.nbytes == 512 * 1024
        assert len(indices) == 1 and indices[0]() is index
        check("selection")
        profile(x, meta, batch, index)

    def sort(runner: Any, batch: int, step: int, selected: Any) -> None:
        if step == 2:
            assert batch == 8
            check("sort")

    monkeypatch.setattr(torch, "full", allocate)
    monkeypatch.setattr(backend, "profile_exclusions", trace)
    monkeypatch.setattr(warmup, "_profile_beam_advance", sort)
    if startup:
        config = Mock(CompilationMode=SimpleNamespace(VLLM_COMPILE=compile_mode))
        monkeypatch.setitem(sys.modules, "vllm.config", config)
        monkeypatch.setattr(warmup, "_warmup_shapes", lambda *_: ())
        AscendModelRunner.profile_run(cast(Any, runner))
        assert probes == ["tokens 32", "tokens 4", "selection", "sort", "selection", "sort", "sync"]
    else:
        # The incoming and leased tables share the same session-sized allocation.
        warmup.validate_constraint_activation(runner, [backend, backend])
        assert probes == ["prefill", "selection", "sort"] * 2 + ["decode", "sync"]
    assert indices[0]() is None
    backend.close()


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])  # type: ignore[misc]
@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.cpu_test  # type: ignore[misc]
def test_interleaved_tries_skip_matching_runs_without_exclusions(
    dtype: torch.dtype, monkeypatch: pytest.MonkeyPatch
) -> None:
    from vllm_gr.platforms.npu.gr.beam.sid_exclusions import SidExclusions

    cpu = torch.device("cpu")
    backend = AscendConstraintBackend(
        _table(), device=cpu, max_top_k=2, max_rows=16, op=_fused_candidate_set_op
    )
    backend.prepare_stage_vocab(True)
    vocab = backend.stage_vocab
    assert vocab is not None
    logits = torch.zeros(16, vocab.vocab_size, dtype=dtype)
    roots = tuple(root for root in (0, 1) * 4 for _ in range(2))
    prefixes = torch.tensor(
        [[11, 7, 0], [53, 137, 0], [11, 7, 0], [237, 399, 0]] * 4, dtype=torch.int32
    )
    meta = ConstraintMetadata(prefixes, torch.ones(1), 2, 2)
    expected = backend.select_for_rows(logits, meta, roots)
    exclusions = _exclusions(cpu, [(11, 7, 101)], *([[]] * 7))
    matches = Mock(wraps=exclusions.matches)
    monkeypatch.setattr(SidExclusions, "matches", matches)
    result, empty = backend.select_excluding(logits, meta, roots, exclusions, torch.zeros(8, 2))
    matches.assert_called_once()
    assert not empty.any()
    assert not (result.token_ids[0][result.valid_mask[0]] == 101).any()
    valid = expected.valid_mask[2:]
    assert torch.equal(result.valid_mask[2:], valid)
    assert torch.equal(result.token_ids[2:][valid], expected.token_ids[2:][valid])
    assert torch.equal(result.logprobs[2:][valid], expected.logprobs[2:][valid])
    backend.close()


@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.cpu_test  # type: ignore[misc]
def test_refill_ignores_duplicate_padding_parents() -> None:
    cpu = torch.device("cpu")
    backend = AscendConstraintBackend(
        _table([[(0, 0, 101), (0, 0, 211)]]),
        device=cpu,
        max_top_k=1,
        max_rows=4,
        op=_fused_candidate_set_op,
    )
    logits = torch.zeros(4, 512)
    logits[:, 101] = 1.0
    meta = ConstraintMetadata(torch.zeros(4, 3, dtype=torch.int32), torch.ones(1), 2, 1)
    result, empty = backend.select_excluding(
        logits,
        meta,
        (0,) * 4,
        _exclusions(cpu, [(0, 0, 101)]),
        torch.tensor([[0.0, -torch.inf, -torch.inf, -torch.inf]]),
    )
    assert not empty.item()
    assert result.token_ids[0, 0].item() == 211
    backend.close()
