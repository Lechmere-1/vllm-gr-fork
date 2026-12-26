# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

from __future__ import annotations

import pytest
import torch

from vllm_gr.constraints.scoring import INVALID_LOGIT, score_selected_tokens


@pytest.mark.l2  # type: ignore[misc]
@pytest.mark.cpu_test  # type: ignore[misc]
@pytest.mark.parametrize(  # type: ignore[misc]
    "dtype", [torch.float16, torch.bfloat16, torch.float32]
)
def test_wide_cpu_scores_keep_the_fp64_winning_path(dtype: torch.dtype) -> None:
    from vllm_gr.platforms.npu.beam_state import BeamState, advance_beams

    # Each parent has one legal continuation. Losing part of the first row's
    # 151,935 small contributions makes its child incorrectly outrank 221.
    logits = torch.full((2, 151936), -40.0, dtype=dtype)
    logits[0].fill_(-17)
    logits[0, 101] = logits[1, 221] = 0
    logits[1, 101] = -5.09375
    ids = torch.tensor([[101], [221]], dtype=torch.int32)
    reference = logits.double().log_softmax(1).gather(1, ids.long()).float()
    previous = BeamState(
        torch.tensor([[[11, 7], [53, 137]]], dtype=torch.int32),
        torch.zeros(1, 2),
        torch.zeros(1, 2, 2, dtype=torch.long),
        torch.ones(1, 2, dtype=torch.bool),
    )
    for k in (1, 2):
        tokens = ids.expand(2, k)
        mask = torch.zeros_like(tokens, dtype=torch.bool)
        mask[:, 0] = True
        scores = score_selected_tokens(logits, tokens, mask, torch.ones(1))
        state, _ = advance_beams(previous, tokens, scores, mask, batch_size=1, output_width=1)
        assert state.sequences.tolist() == [[[53, 137, 221]]]
        torch.testing.assert_close(scores[:, :1], reference, atol=1e-8, rtol=1e-6)


@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.cpu_test  # type: ignore[misc]
def test_selected_scores_ignore_float64_default_dtype() -> None:
    logits = torch.tensor([[1.0, 2.0], [4.0, 1.0]], dtype=torch.float32)
    ids = torch.tensor([[0, 1], [0, 1]], dtype=torch.int32)
    temperatures = torch.tensor([0.5, 2.0], dtype=torch.float32)
    expected = (logits / temperatures[:, None]).log_softmax(1)
    previous = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.float64)
        actual = score_selected_tokens(
            logits, ids, torch.ones_like(ids, dtype=torch.bool), temperatures
        )
        assert actual.dtype == torch.float32
        torch.testing.assert_close(actual, expected)
    finally:
        torch.set_default_dtype(previous)


@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.cpu_test  # type: ignore[misc]
def test_opposite_fp32_extremes_have_finite_scaled_gap() -> None:
    limit = torch.finfo(torch.float32).max
    logits = torch.tensor([[limit, -limit], [limit, -limit]])
    ids = torch.tensor([[0, 1], [0, 1]], dtype=torch.int32)
    temperatures = torch.tensor([2.0, limit])
    actual = score_selected_tokens(
        logits, ids, torch.ones_like(ids, dtype=torch.bool), temperatures
    )
    expected = (logits.double() / temperatures[:, None]).log_softmax(1).float()
    assert torch.isfinite(actual).all()
    torch.testing.assert_close(actual, expected)


@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.cpu_test  # type: ignore[misc]
def test_selected_scores_preserve_the_last_finite_fp32_gap() -> None:
    limit = torch.finfo(torch.float32).max
    small = 5 * 2.0**-128
    # The first two gaps round alike before division, but only one overflows
    # after division. Repeat with the larger term on the other side.
    logits = torch.tensor(
        [
            [limit, -(2.0**126)],
            [limit, -(2.0**126 + 2.0**103)],
            [1.0, -(4.0 - 2.0**-22)],
            [1.0, -4.0],
            [1.0, -torch.inf],
        ]
    )
    temperatures = torch.tensor([1.25, 1.25, small, small, 1.25])
    ids = torch.ones((len(logits), 1), dtype=torch.int32)
    scores = score_selected_tokens(
        logits, ids, torch.ones_like(ids, dtype=torch.bool), temperatures
    )
    expected = (logits.double() / temperatures[:, None]).log_softmax(1)[:, 1:].float()
    assert torch.isfinite(expected[:, 0]).tolist() == [True, False, True, False, False]
    torch.testing.assert_close(scores, expected, atol=0, rtol=0)


def test_selected_scores_use_a_shared_domain_across_parent_rows() -> None:
    # Each row has one legal token.  Legal-set normalization would incorrectly
    # return zero for both and erase the model's strong preference for row 1.
    logits = torch.tensor([[0.0, 10.0], [1.0, -10.0]])
    token_ids = torch.tensor([[0], [0]], dtype=torch.int32)
    valid_mask = torch.ones_like(token_ids, dtype=torch.bool)

    actual = score_selected_tokens(logits, token_ids, valid_mask, torch.ones(1))
    expected = torch.log_softmax(logits, dim=1).gather(1, token_ids.long())

    torch.testing.assert_close(actual, expected)
    assert actual[1, 0] > actual[0, 0]


def test_selected_scores_support_vocab_offset_temperature_and_padding() -> None:
    logits = torch.tensor([[1.0, 2.0, 4.0], [4.0, 2.0, 1.0]])
    original = logits.clone()
    token_ids = torch.tensor([[11, 12], [10, 99]], dtype=torch.int32)
    valid_mask = torch.tensor([[True, True], [True, False]])
    temperatures = torch.tensor([0.0, 2.0])

    actual = score_selected_tokens(
        logits,
        token_ids,
        valid_mask,
        temperatures,
        vocab_offset=10,
    )
    scaled = logits / torch.tensor([[1.0], [2.0]])
    expected = torch.log_softmax(scaled, dim=1).gather(
        1,
        torch.tensor([[1, 2], [0, 0]]),
    )
    expected[1, 1] = INVALID_LOGIT

    torch.testing.assert_close(actual, expected)
    assert torch.equal(logits, original)


@pytest.mark.l1  # type: ignore[misc]
def test_all_negative_infinity_preserves_mask_and_no_viable_token() -> None:
    logits = torch.tensor([[-torch.inf, -torch.inf], [-torch.inf, 0.0]])
    token_ids = torch.tensor([[0, 1], [0, 1]], dtype=torch.int32)
    valid_mask = torch.tensor([[True, False], [True, True]])
    actual = score_selected_tokens(logits, token_ids, valid_mask, torch.zeros(1))
    expected = torch.tensor([[-torch.inf, INVALID_LOGIT], [-torch.inf, 0.0]])
    torch.testing.assert_close(actual, expected)


def test_inf_window_surfaces_error_signal_in_shared_reference() -> None:
    # A +inf anywhere in the window must surface as NaN even for finite
    # selected tokens, matching the fused CUDA kernel's beam error signal.
    logits = torch.tensor([[0.0, 1.0, float("inf")]])
    finite_selected = score_selected_tokens(
        logits,
        torch.tensor([[1]], dtype=torch.int32),
        torch.ones(1, 1, dtype=torch.bool),
        torch.ones(1),
    )
    assert torch.isnan(finite_selected).all()

    inf_selected = score_selected_tokens(
        logits,
        torch.tensor([[2]], dtype=torch.int32),
        torch.ones(1, 1, dtype=torch.bool),
        torch.ones(1),
    )
    assert torch.isnan(inf_selected).all()


def test_nan_window_propagates_error_signal() -> None:
    # NaN logits intentionally stay non-finite: a NaN anywhere in the window
    # makes the row's logsumexp NaN, surfacing the engine's protocol error
    # (beam_device_error) exactly as +inf logits do.  This is the fused CUDA
    # kernel behavior and the torch reference must match it.
    all_nan = torch.full((2, 5), float("nan"))
    token_ids = torch.tensor([[1], [3]], dtype=torch.int32)
    valid_mask = torch.tensor([[True], [True]], dtype=torch.bool)
    actual = score_selected_tokens(all_nan, token_ids, valid_mask, torch.zeros(2))
    assert torch.isnan(actual).all()

    mixed = torch.tensor([[0.0, float("nan"), 1.0, 2.0, 3.0]])
    actual = score_selected_tokens(
        mixed,
        torch.tensor([[2]], dtype=torch.int32),
        torch.ones(1, 1, dtype=torch.bool),
        torch.ones(1),
    )
    assert torch.isnan(actual).all()


pytestmark = pytest.mark.cpu_test
