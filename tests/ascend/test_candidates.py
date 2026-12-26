# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Host oracles for the Ascend candidate and stage projection contracts."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import Mock

import numpy as np
import pytest
import torch

from tests.ascend.sid_reference import SIDReference
from vllm_gr.constraints.artifact_compiler import ConstraintTableArtifactCompiler
from vllm_gr.constraints.backend import (
    INVALID_LOGIT,
    BackendState,
    ConstraintMetadata,
    HostRoots,
    SelectionRequest,
)
from vllm_gr.constraints.json_compiler import compile_relations_json
from vllm_gr.platforms.npu.candidates import (
    AscendConstraintBackend,
    StageProjection,
    build_sid_stage_vocab,
    npu_trie_arrays,
    select_sid_stage_candidates,
    select_unconstrained_candidates,
)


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


class _SIDTokenizer:
    def get_vocab(self) -> dict[str, int]:
        return {
            "<s_a_8>": 11,
            "<s_a_1>": 6,
            "<s_b_0>": 2,
            "<s_c_0>": 4,
            "<s_c_1>": 8,
            "<s_c_2>": 3,
            "other": 9,
        }


@pytest.mark.parametrize(  # type: ignore[misc]
    "scale,soft_cap", [(1.0, None), (2.0, None), (1.0, 2.0), (0.5, 2.0)]
)
@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.cpu_test  # type: ignore[misc]
def test_sid_stage_projection_and_full_logits_match_without_padding_mass(
    scale: float, soft_cap: float | None
) -> None:
    vocab = build_sid_stage_vocab(_SIDTokenizer(), 16, "cpu")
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
    assert logits.dtype == torch.float32  # BF16 input must be widened.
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
            scores = (logits[row, candidates] / temp).log_softmax(dim=-1)
            order = torch.argsort(scores, descending=True, stable=True)[:top_k]
            count = order.numel()
            token_ids[row, :count] = torch.tensor(candidates, dtype=torch.int32)[order]
            logprobs[row, :count] = scores[order]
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
def test_constraint_profile_widens_full_decode_batch(compact: bool) -> None:
    from vllm_gr.config import GRConfig
    from vllm_gr.platforms.npu.ops.warmup import _profile_constraint_selection

    calls = []

    def observe(logits: torch.Tensor, *args: Any) -> tuple[torch.Tensor, torch.Tensor]:
        calls.append((logits.shape, logits.dtype))
        return _fused_candidate_set_op(logits, *args)

    device = torch.device("cpu")
    backend = AscendConstraintBackend(_table(), device=device, max_top_k=4, max_rows=16, op=observe)
    backend.prepare_stage_vocab(compact)
    if compact:
        model = SimpleNamespace(
            lm_head=torch.nn.Linear(2, 512, bias=False, dtype=torch.bfloat16),
            logits_processor=SimpleNamespace(scale=1.0, soft_cap=None),
        )
        backend.refresh_stage_projection(cast(Any, model))
    calls.clear()
    runner = SimpleNamespace(
        device=device,
        beam_execution=SimpleNamespace(gr_config=GRConfig(beam_max_width=4)),
        vllm_config=SimpleNamespace(
            model_config=SimpleNamespace(
                head_dtype=None, dtype=torch.bfloat16, get_vocab_size=lambda: 512
            )
        ),
    )
    _profile_constraint_selection(runner, backend)
    expected = [((16, 512), torch.float32)]
    if compact:
        expected.append(((16, 128), torch.float32))
    assert calls == expected
    calls.clear()
    runner.beam_workspace = SimpleNamespace(max_batch_size=2)
    runner.beam_execution.gr_config = SimpleNamespace(
        enable_sid_exclusions=True, beam_max_width=4, beam_candidate_width=None
    )
    _profile_constraint_selection(runner, backend)
    # Normal selection, final masking and a narrower refill per projection.
    assert calls == [shape for shape in expected for _ in range(3)]
    backend.close()


@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.cpu_test  # type: ignore[misc]
def test_wider_trie_reload_keeps_active_projection_on_allocation_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pytest.importorskip("vllm")
    from vllm_gr.platforms.npu.beam_runner import prepare_constraint_backend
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


@pytest.mark.parametrize("compact", [False, True])  # type: ignore[misc]
@pytest.mark.parametrize("step", [0, 1, 2])  # type: ignore[misc]
@pytest.mark.parametrize("broadcast_temperature", [False, True])  # type: ignore[misc]
@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.cpu_test  # type: ignore[misc]
def test_mixed_tries_match_legal_set_oracle_in_physical_row_order(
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
    vocab = backend.stage_vocab
    logits = full
    if compact:
        assert vocab is not None
        ids = vocab.stage_token_ids[step]
        logits = torch.nn.functional.pad(
            full.index_select(1, ids), (0, vocab.vocab_size - ids.numel()), value=1000
        )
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
            full, temperatures, roots, [tuple(row[:step]) for row in prefixes.tolist()], 4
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


@pytest.mark.l2  # type: ignore[misc]
@pytest.mark.npu_test  # type: ignore[misc]
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])  # type: ignore[misc]
@pytest.mark.parametrize("k", [1, 4])  # type: ignore[misc]
def test_real_constraint_backend_matches_legal_set_oracle(dtype: torch.dtype, k: int) -> None:
    pytest.importorskip("torch_npu")
    if not torch.npu.is_available():
        pytest.skip("No usable Ascend NPU")

    device = torch.device("npu:0")
    backend = AscendConstraintBackend(_table(), device=device, max_top_k=4, max_rows=2, dtype=dtype)
    prefixes = torch.tensor([[11, 7, 0], [11, 7, 0]], dtype=torch.int32)
    temperatures = torch.tensor([0.5, 1.0])
    row = torch.arange(512, dtype=torch.float32) / 64
    logits = torch.stack((row, -row)).to(dtype)
    roots = (0, 1)
    reference = SIDReference(_ROOTS, depth=3, vocab_size=512)
    try:
        backend.prepare_stage_vocab(False)
        for step in range(3):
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
                logits, temperatures, roots, [tuple(row[:step]) for row in prefixes.tolist()], k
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
    from vllm_gr.platforms.npu.ops import xllm

    table = _table()
    for binding in (None, SimpleNamespace(), SimpleNamespace(rec_constrained_topk=None)):
        monkeypatch.setattr(xllm, "custom_ops", Mock(return_value=binding))
        with pytest.raises(RuntimeError, match="custom_ops_lib"):
            AscendConstraintBackend(table, device=torch.device("cpu"), max_top_k=2, max_rows=2)


@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.cpu_test  # type: ignore[misc]
def test_constrained_topk_native_dispatch(monkeypatch: pytest.MonkeyPatch) -> None:
    from vllm_gr.platforms.npu.ops import xllm

    def reference(logits: torch.Tensor, *args: Any) -> tuple[torch.Tensor, torch.Tensor]:
        return _fused_candidate_set_op(logits.float(), *args)

    op = Mock(side_effect=reference)
    monkeypatch.setattr(xllm, "custom_ops", lambda: SimpleNamespace(rec_constrained_topk=op))
    table = _table()
    backend = AscendConstraintBackend(table, device=torch.device("cpu"), max_top_k=2, max_rows=2)
    try:
        prefixes = torch.tensor([[11, 7, 0]], dtype=torch.int32)
        metadata = ConstraintMetadata(prefixes, torch.ones(1), 2, 1)
        for dtype, op_dtype in ((torch.bfloat16, torch.float32), (torch.float16, torch.float16)):
            logits = torch.zeros(1, 512, dtype=dtype)
            op.reset_mock()
            backend.select_for_rows(logits, metadata, (0,))
            op.assert_called_once()
            args = op.call_args.args
            assert logits.dtype == dtype
            assert args[0].dtype == op_dtype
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
    pytest.importorskip("torch_npu")
    if not torch.npu.is_available():
        pytest.skip("No usable Ascend NPU")
    _check_sid_exclusions(compact, k, torch.device("npu:0"))


def _check_sid_exclusions(compact: bool, k: int, device: torch.device) -> None:
    from vllm_gr.platforms.npu.sid_exclusions import SidExclusions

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
    assert selected[0].item() == pytest.approx(
        torch.tensor([5 / 0.6, 0.0]).log_softmax(0)[1].item(), abs=1e-6
    )
    assert selected[1].item() == pytest.approx(
        torch.tensor([2.0, 0.0]).log_softmax(0)[1].item(), abs=1e-6
    )
    assert torch.isneginf(result.logprobs[~result.valid_mask]).all()
    assert torch.equal(
        result.logprobs[4:][result.valid_mask[4:]], baseline.logprobs[4:][baseline.valid_mask[4:]]
    )
    assert torch.equal(logits, snapshot)
    backend.close()


def _exclusions(device: torch.device, *lists: list[tuple[int, int, int]]) -> Any:
    from vllm_gr.platforms.npu.sid_exclusions import SidExclusions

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
    assert result.logprobs.argmax().item() == 1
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
    backend.profile_exclusions(torch.zeros(6, 512), meta, batch=5)
    refill.assert_called_once()
    assert refill.call_args.args[-2].numel() == 6
    backend.close()


@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.cpu_test  # type: ignore[misc]
def test_reload_rejects_unprofiled_refill_degree(monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("vllm")
    from vllm_gr.platforms.npu.beam_runner import prepare_constraint_backend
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
def test_refill_scales_before_subtracting_opposite_fp32_extremes() -> None:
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
