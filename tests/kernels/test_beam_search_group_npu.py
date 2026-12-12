# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
# Copyright 2025 The xLLM Authors. All Rights Reserved.
# Adapted from https://github.com/xLLM-AI/xllm-ops

"""NPU precision guard tests for the fused ``beam_search_group`` op.

Derived from xllm-ops' ``test_beam_search_group.py``.  The CPU golden is the
package's own ``_beam_search_group_torch`` reference (stable tie-breaking,
global beam indices, prefix sums), whose semantics were already locked down by
``test_onerec_decode_ops.py``.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from vllm_gr.ops.npu import beam_ops
from vllm_gr.ops.onerec_decode import _beam_search_group_torch

# mypy: disable-error-code="misc"


pytestmark = pytest.mark.npu_test


try:
    import torch_npu  # noqa: F401
except (ImportError, RuntimeError) as exc:
    pytest.skip(f"torch-npu is not installed: {exc}", allow_module_level=True)

if not hasattr(torch, "npu") or not torch.npu.is_available():
    pytest.skip("Ascend NPU is not available", allow_module_level=True)

try:
    import custom_ops_lib as custom_ops
except ImportError as exc:
    pytest.skip(f"custom_ops_lib is not installed: {exc}", allow_module_level=True)


DEVICE = torch.device("npu")


def _build_inputs(
    request_num: int, beam_width: int, current_step: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    torch.manual_seed(10)
    log_probs = torch.randn((request_num * beam_width, 1), dtype=torch.float32)
    top_tokens = torch.randint(0, 10000, (request_num * beam_width, beam_width), dtype=torch.int32)
    top_probs = torch.randn((request_num * beam_width, beam_width), dtype=torch.float32)
    sequence = torch.randint(
        0, 10000, (request_num, beam_width, current_step + 1), dtype=torch.int32
    )
    return log_probs, top_tokens, top_probs, sequence


@pytest.mark.parametrize(
    "request_num,beam_width,top_k,current_step",
    [
        (1, 8, 8, 0),
        (1, 8, 8, 1),
        (1, 8, 8, 2),
        (2, 8, 8, 1),
        (2, 16, 16, 2),
        (1, 8, 16, 1),
        (1, 8, 8, 3),
        (2, 16, 16, 3),
        (1, 8, 8, 4),
        (2, 16, 16, 4),
        (1, 8, 8, 5),
        (2, 16, 16, 5),
    ],
)
def test_beam_search_group_npu_matches_torch_reference(
    request_num: int,
    beam_width: int,
    top_k: int,
    current_step: int,
) -> None:
    """Non-final decode steps: tokens/parents/prefix sums vs CPU golden."""
    inputs = _build_inputs(request_num, beam_width, current_step)
    log_probs, top_tokens, top_probs, sequence = inputs

    expected = _beam_search_group_torch(*inputs, current_step, top_k)
    actual = beam_ops.beam_search_group(
        log_probs.to(DEVICE),
        top_tokens.to(DEVICE),
        top_probs.to(DEVICE),
        sequence.to(DEVICE),
        current_step,
        top_k,
    )
    torch.npu.synchronize()
    assert len(actual) == 5

    (
        exp_tokens,
        exp_index,
        exp_logprobs,
        exp_prefix,
        exp_sequence,
    ) = expected
    (
        npu_tokens,
        npu_index,
        npu_logprobs,
        npu_prefix,
        npu_sequence,
    ) = actual

    assert npu_tokens.shape == (request_num, top_k)
    assert npu_index.shape == (request_num, top_k)
    assert npu_logprobs.shape == (request_num, top_k)
    assert npu_prefix.shape == (request_num, beam_width)
    assert npu_sequence.shape == (request_num, top_k, current_step + 1)

    if current_step == 0:
        # Step 0 is a legacy kernel-initialization path (flat rows [0,
        # request_num) get their own first candidate; other outputs stay
        # zero).  The torch reference implements the same contract since the
        # R10 alignment, so compare against it directly.
        torch.testing.assert_close(npu_sequence.cpu(), exp_sequence, rtol=0, atol=0)
        torch.testing.assert_close(npu_tokens.cpu(), exp_tokens, rtol=0, atol=0)
        torch.testing.assert_close(npu_index.cpu(), exp_index, rtol=0, atol=0)
        torch.testing.assert_close(npu_logprobs.cpu(), exp_logprobs, rtol=0, atol=0)
        torch.testing.assert_close(npu_prefix.cpu(), exp_prefix, rtol=0, atol=0)
        return

    torch.testing.assert_close(npu_tokens.cpu(), exp_tokens, rtol=0, atol=0)
    torch.testing.assert_close(npu_index.cpu(), exp_index, rtol=0, atol=0)
    torch.testing.assert_close(npu_logprobs.cpu(), exp_logprobs, rtol=0, atol=1e-5)
    torch.testing.assert_close(npu_prefix.cpu(), exp_prefix, rtol=0, atol=0)
    torch.testing.assert_close(npu_sequence.cpu(), exp_sequence, rtol=0, atol=0)


def _build_small_width_inputs(
    batch: int, width: int, step: int, *, one_per_parent: bool, token_offset: int = 100
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    scores = torch.zeros((batch * width, 1), dtype=torch.float32)
    tokens = torch.arange(token_offset, token_offset + batch * width * width, dtype=torch.int32)
    ranks = torch.arange(width * width, dtype=torch.float32).reshape(width, width)
    if one_per_parent:
        ranks = ranks.t().contiguous()
    # Unique binary fractions make every selection and accumulated score exact.
    probabilities = -(ranks + 1).repeat(batch, 1) / 1024
    history = 10000 + 10 * torch.arange(batch * width, dtype=torch.int32).reshape(batch, width, 1)
    history = history + torch.arange(step + 1, dtype=torch.int32)
    return scores, tokens.reshape(batch * width, width), probabilities, history


@pytest.mark.l2
@pytest.mark.parametrize("batch", [1, 4])
@pytest.mark.parametrize("beam_width", [1, 2, 3, 4])
@pytest.mark.parametrize("step", [0, 1, 2, 5])
@pytest.mark.parametrize("one_per_parent", [False, True])
def test_small_beam_group_history_matches_reference(
    batch: int, beam_width: int, step: int, one_per_parent: bool
) -> None:
    inputs = _build_small_width_inputs(batch, beam_width, step, one_per_parent=one_per_parent)
    expected = _beam_search_group_torch(*inputs, step, beam_width)
    actual = beam_ops.beam_search_group(*(item.to(DEVICE) for item in inputs), step, beam_width)
    for observed, reference in zip(actual, expected, strict=True):
        torch.testing.assert_close(observed.cpu(), reference, rtol=0, atol=0)


@pytest.mark.l2
@pytest.mark.parametrize("batch", [1, 4])
@pytest.mark.parametrize("width", [7, 8, 16])
def test_beam_group_step_zero_boundary(batch: int, width: int) -> None:
    inputs = _build_small_width_inputs(batch, width, 0, one_per_parent=False)
    expected = _beam_search_group_torch(*inputs, 0, width)
    actual = beam_ops.beam_search_group(*(item.to(DEVICE) for item in inputs), 0, width)
    for observed, reference in zip(actual, expected, strict=True):
        torch.testing.assert_close(observed.cpu(), reference, rtol=0, atol=0)


@pytest.mark.l2
@pytest.mark.parametrize("batch", [1, 4])
@pytest.mark.parametrize(
    "beam_width,top_k",
    [
        (2, 4),
        (3, 4),
        (3, 8),
        (3, 16),
        (4, 1),
        (4, 2),
        (4, 3),
        (4, 4),
        (4, 24),
        (8, 7),
        (8, 8),
        (8, 9),
        (8, 16),
        (16, 8),
    ],
)
def test_beam_group_history_with_independent_survivor_count(
    batch: int, beam_width: int, top_k: int
) -> None:
    inputs = _build_small_width_inputs(batch, beam_width, 1, one_per_parent=True)
    expected = _beam_search_group_torch(*inputs, 1, top_k)
    actual = beam_ops.beam_search_group(*(item.to(DEVICE) for item in inputs), 1, top_k)
    for observed, reference in zip(actual, expected, strict=True):
        torch.testing.assert_close(observed.cpu(), reference, rtol=0, atol=0)


@pytest.mark.l2
@pytest.mark.parametrize("batch", [1, 4])
@pytest.mark.parametrize("beam_width", [1, 2, 3, 4])
def test_small_beam_group_reuses_history_across_two_decode_steps(
    batch: int, beam_width: int
) -> None:
    first_inputs = _build_small_width_inputs(batch, beam_width, 1, one_per_parent=False)
    first_expected = _beam_search_group_torch(*first_inputs, 1, beam_width)
    first_actual = beam_ops.beam_search_group(
        *(item.to(DEVICE) for item in first_inputs), 1, beam_width
    )
    for observed, reference in zip(first_actual, first_expected, strict=True):
        torch.testing.assert_close(observed.cpu(), reference, rtol=0, atol=0)

    _, tokens, probabilities, _ = _build_small_width_inputs(
        batch, beam_width, 2, one_per_parent=True, token_offset=1000
    )
    probabilities = probabilities * 16
    # The actual second call consumes the first call's selected scores and
    # history. The CPU oracle follows the same two calls independently.
    history = torch.nn.functional.pad(first_actual[4], (0, 1), value=-1)
    actual = beam_ops.beam_search_group(
        first_actual[2].reshape(-1, 1),
        tokens.to(DEVICE),
        probabilities.to(DEVICE),
        history,
        2,
        beam_width,
    )
    expected = _beam_search_group_torch(
        first_expected[2].reshape(-1, 1),
        tokens,
        probabilities,
        torch.nn.functional.pad(first_expected[4], (0, 1), value=-1),
        2,
        beam_width,
    )
    for observed, reference in zip(actual, expected, strict=True):
        torch.testing.assert_close(observed.cpu(), reference, rtol=0, atol=0)


@pytest.mark.l2
@pytest.mark.parametrize("request_num", [1, 2])
@pytest.mark.parametrize("capacity,current_step", [(4, 2), (6, 2), (6, 4), (6, 5)])
def test_group_compacts_history_from_configured_capacity(
    request_num: int, capacity: int, current_step: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A shorter terminal request must not expose unused history to the op."""
    from vllm_gr.ops.npu import beam_ops
    from vllm_gr.v1.worker.npu.beam_decision import _run_npu_decision

    beam_width = 8
    sentinel = -1234567
    inputs = _build_inputs(request_num, beam_width, current_step)
    log_probs, top_tokens, top_probs, history = inputs
    expected = _beam_search_group_torch(*inputs, current_step, beam_width)
    sequence = torch.full(
        (request_num, beam_width, capacity), sentinel, dtype=torch.int32, device=DEVICE
    )
    sequence[:, :, : current_step + 1].copy_(history.to(DEVICE))
    buffers = SimpleNamespace(
        worker_decode_steps=current_step,
        sequence=sequence,
        beam_scores=log_probs.to(DEVICE).reshape(request_num, beam_width),
        group_token_num=torch.zeros((request_num, beam_width), dtype=torch.int32, device=DEVICE),
    )
    session = SimpleNamespace(
        context=SimpleNamespace(decision=buffers),
        beam_width=beam_width,
        sessions=tuple(
            SimpleNamespace(_state=SimpleNamespace(is_last_step=True)) for _ in range(request_num)
        ),
    )
    native_group = beam_ops.beam_search_group
    native_calls = 0

    def checked_group(
        scores: torch.Tensor,
        tokens: torch.Tensor,
        probabilities: torch.Tensor,
        compact_history: torch.Tensor,
        step: int,
        top_k: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        nonlocal native_calls
        # The raw binding allocates current_step + 1 output slots. Its input
        # history must have the same physical stride before native execution.
        assert compact_history.shape == (request_num, beam_width, current_step + 1)
        assert compact_history.is_contiguous()
        native_calls += 1
        out_tokens, out_index, out_scores, out_prefix, out_sequence = native_group(
            scores, tokens, probabilities, compact_history, step, top_k
        )
        return out_tokens, out_index, out_scores, out_prefix, out_sequence

    monkeypatch.setattr(beam_ops, "beam_search_group", checked_group)
    actual = _run_npu_decision(
        session, top_tokens.to(DEVICE), top_probs.to(DEVICE), True, beam_width
    )
    torch.npu.synchronize()
    assert actual is not None
    assert native_calls == 1
    exp_tokens, exp_index, exp_scores, exp_prefix, exp_sequence = expected
    torch.testing.assert_close(actual["out_token_ids"].cpu(), exp_tokens, rtol=0, atol=0)
    torch.testing.assert_close(actual["out_token_index"].cpu(), exp_index, rtol=0, atol=0)
    torch.testing.assert_close(actual["out_log_probs"].cpu(), exp_scores, rtol=0, atol=1e-5)
    torch.testing.assert_close(actual["out_sequence"].cpu(), exp_sequence, rtol=0, atol=0)
    torch.testing.assert_close(
        buffers.sequence[:, :, : current_step + 1].cpu(), exp_sequence, rtol=0, atol=0
    )
    torch.testing.assert_close(buffers.beam_scores.cpu(), exp_scores, rtol=0, atol=1e-5)
    request_offsets = torch.arange(request_num, dtype=torch.int32).unsqueeze(1) * beam_width
    torch.testing.assert_close(
        buffers.group_token_num.cpu(), exp_prefix - request_offsets, rtol=0, atol=0
    )
    assert buffers.sequence[:, :, current_step + 1 :].eq(sentinel).all().item()
    assert buffers.worker_decode_steps == current_step + 1


@pytest.mark.l2
@pytest.mark.parametrize("request_num", [1, 8])
@pytest.mark.parametrize("beam_width", [32, 64, 128])
@pytest.mark.parametrize("current_step", [1, 5])
def test_beam_search_group_npu_production_widths(
    request_num: int, beam_width: int, current_step: int
) -> None:
    """The deployed width (128) and its dynamic narrowing match the reference."""
    inputs = _build_inputs(request_num, beam_width, current_step)
    expected = _beam_search_group_torch(*inputs, current_step, beam_width)
    actual = custom_ops.beam_search_group(
        *(tensor.to(DEVICE) for tensor in inputs), current_step, beam_width
    )
    torch.npu.synchronize()
    for npu_tensor, exp_tensor in zip(actual, expected, strict=True):
        torch.testing.assert_close(npu_tensor.cpu(), exp_tensor, rtol=0, atol=1e-5)


def _assert_parent_grouping_contract(
    inputs: tuple[torch.Tensor, ...],
    outputs: tuple[torch.Tensor, ...],
    request_num: int,
    beam_width: int,
    current_step: int,
) -> None:
    """Check the invariants the same-step KV reorder relies on.

    ``_reorder_kv_same_step`` feeds ``out_token_index`` and the prefix sums to
    ``select_unshared_kv`` without a sortedness check, so survivors must be
    grouped by source beam ascending and the prefix must encode exactly those
    parents.  The vendor kernel does not reproduce the reference's flat-index
    tie order, so every check here is tie-order independent.
    """
    tokens, parents, _, prefix, sequence = (tensor.cpu() for tensor in outputs)
    tokens = tokens.reshape(request_num, beam_width)
    parents = parents.reshape(request_num, beam_width)
    prefix = prefix.reshape(request_num, beam_width)
    offsets = torch.arange(request_num, dtype=torch.int32).unsqueeze(1) * beam_width
    local_parents = parents - offsets
    assert torch.all(local_parents >= 0) and torch.all(local_parents < beam_width)
    assert torch.all(local_parents[:, 1:] >= local_parents[:, :-1])
    counts = torch.stack(
        [torch.bincount(row.long(), minlength=beam_width) for row in local_parents]
    )
    torch.testing.assert_close(prefix - offsets, counts.cumsum(1).to(torch.int32), rtol=0, atol=0)
    top_tokens = inputs[1].reshape(request_num, beam_width, -1).cpu()
    history = inputs[3].cpu()
    for request in range(request_num):
        for beam in range(beam_width):
            parent = int(local_parents[request, beam])
            token = int(tokens[request, beam])
            assert token in top_tokens[request, parent].tolist()
            assert torch.equal(
                sequence[request, beam, :current_step], history[request, parent, :current_step]
            )
            assert int(sequence[request, beam, current_step]) == token


@pytest.mark.l2
def test_beam_search_group_npu_masked_invalid_candidates() -> None:
    """Invalid candidates reach the op as ``-inf`` columns.

    The NPU stage runner masks ``~valid_mask`` with ``-inf`` before the
    decision.  Requests with some valid candidates match the reference exactly;
    a request whose candidates are all invalid keeps ``-inf`` scores without
    NaN and stays a valid input for the same-step KV reorder.
    """
    request_num, beam_width, current_step = 3, 128, 2
    inputs = list(_build_inputs(request_num, beam_width, current_step))
    top_probs = inputs[2]
    valid = torch.rand(request_num * beam_width, beam_width) > 0.02
    valid[:beam_width, 3:] = False
    valid[beam_width : 2 * beam_width] = False
    top_probs.masked_fill_(~valid, float("-inf"))

    actual = custom_ops.beam_search_group(
        *(tensor.to(DEVICE) for tensor in inputs), current_step, beam_width
    )
    torch.npu.synchronize()
    _assert_parent_grouping_contract(tuple(inputs), actual, request_num, beam_width, current_step)

    expected = _beam_search_group_torch(*inputs, current_step, beam_width)
    kept = [0, 2]
    for exp_tensor, npu_tensor in zip(expected, actual, strict=True):
        exp_rows = exp_tensor.reshape(request_num, beam_width, -1)[kept].reshape(-1)
        npu_rows = npu_tensor.cpu().reshape(request_num, beam_width, -1)[kept].reshape(-1)
        torch.testing.assert_close(npu_rows, exp_rows, rtol=0, atol=1e-5)

    scores = actual[2].cpu().reshape(request_num, beam_width)
    assert torch.isneginf(scores[1]).all()
    assert not scores.isnan().any()


@pytest.mark.l2
def test_beam_search_group_npu_exact_ties_keep_parent_grouping() -> None:
    """Equal scores must not break the parent grouping the KV reorder needs.

    The vendor kernel breaks exact ties in its own order (it does not follow
    the reference's lower-flat-index rule), so only the grouping contract and
    candidate validity are asserted.
    """
    request_num, beam_width, current_step = 2, 128, 2
    inputs = list(_build_inputs(request_num, beam_width, current_step))
    inputs[0].zero_()
    inputs[2].zero_()

    actual = custom_ops.beam_search_group(
        *(tensor.to(DEVICE) for tensor in inputs), current_step, beam_width
    )
    torch.npu.synchronize()
    _assert_parent_grouping_contract(tuple(inputs), actual, request_num, beam_width, current_step)
    assert torch.equal(actual[2].cpu(), torch.zeros(request_num, beam_width))
    assert torch.all(
        actual[3].cpu()[:, -1] == torch.arange(1, request_num + 1, dtype=torch.int32) * beam_width
    )


def test_beam_search_group_npu_output_contract() -> None:
    """Output dtypes/devices follow the xllm contract."""
    request_num, beam_width, top_k, current_step = 2, 8, 8, 1
    inputs = _build_inputs(request_num, beam_width, current_step)

    outputs = custom_ops.beam_search_group(
        inputs[0].to(DEVICE),
        inputs[1].to(DEVICE),
        inputs[2].to(DEVICE),
        inputs[3].to(DEVICE),
        current_step,
        top_k,
    )
    torch.npu.synchronize()

    tokens, index, logprobs, prefix, sequence = outputs
    assert tokens.dtype == torch.int32
    assert index.dtype == torch.int32
    assert logprobs.dtype == torch.float32
    assert prefix.dtype == torch.int32
    assert sequence.dtype == torch.int32
    for tensor in outputs:
        assert tensor.device.type == "npu"
