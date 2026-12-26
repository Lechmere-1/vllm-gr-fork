# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Exact full-vocabulary candidate ranking and normalization regressions."""

from __future__ import annotations

import pytest
import torch

from vllm_gr.platforms.npu.candidates import select_unconstrained_candidates


def _reference(
    logits: torch.Tensor, temperatures: torch.Tensor, top_k: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The prior stable full-vocabulary sort is the test oracle only."""
    rows, vocab = logits.shape
    temperature = temperatures.float().reshape(-1, 1)
    divisors = torch.where(temperature == 0, torch.ones_like(temperature), temperature)
    scores = logits.float().masked_fill(~torch.isfinite(logits), -float("inf"))
    scores, ids = torch.sort(scores, dim=-1, descending=True, stable=True)
    maximum = scores[:, :1]
    maximum = torch.where(torch.isfinite(maximum), maximum, torch.zeros_like(maximum))
    large = divisors.clamp_min(1.0)
    centered = scores / large - maximum / large
    scores = torch.where(
        centered == 0, torch.zeros_like(centered), centered / divisors.clamp_max(1.0)
    )
    normalizer = torch.logsumexp(scores, dim=-1, keepdim=True)
    normalizer = torch.where(torch.isfinite(normalizer), normalizer, torch.zeros_like(normalizer))
    count = min(top_k, vocab)
    selected = scores[:, :count]
    valid = torch.isfinite(selected)
    selected_ids = torch.where(valid, ids[:, :count], 0).to(torch.int32)
    logprobs = (selected - normalizer).masked_fill(~valid, -float("inf"))
    if count == top_k:
        return selected_ids, logprobs, valid

    out_ids = torch.zeros((rows, top_k), dtype=torch.int32, device=logits.device)
    out_probs = torch.full((rows, top_k), -float("inf"), dtype=torch.float32, device=logits.device)
    out_valid = torch.zeros((rows, top_k), dtype=torch.bool, device=logits.device)
    out_ids[:, :count] = selected_ids
    out_probs[:, :count] = logprobs
    out_valid[:, :count] = valid
    return out_ids, out_probs, out_valid


def _check(logits: torch.Tensor, temperatures: torch.Tensor, top_k: int) -> None:
    expected = _reference(logits, temperatures, top_k)
    actual = select_unconstrained_candidates(logits, temperatures, top_k)
    assert all(
        t.is_contiguous() for t in (*expected, actual.token_ids, actual.logprobs, actual.valid_mask)
    )
    torch.testing.assert_close(actual.token_ids, expected[0], atol=0, rtol=0)
    torch.testing.assert_close(actual.valid_mask, expected[2], atol=0, rtol=0)
    torch.testing.assert_close(actual.logprobs, expected[1], atol=1e-5, rtol=1.3e-6)


@pytest.fixture  # type: ignore[misc]
def device(request: pytest.FixtureRequest) -> torch.device:
    if request.param == "npu":
        pytest.importorskip("torch_npu")
        if not torch.npu.is_available():
            pytest.skip("NPU required")
    return torch.device(request.param)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])  # type: ignore[misc]
@pytest.mark.parametrize(  # type: ignore[misc]
    "device",
    [
        pytest.param("cpu", marks=[pytest.mark.l1, pytest.mark.cpu_test]),
        pytest.param("npu", marks=[pytest.mark.l2, pytest.mark.npu_test]),
    ],
    indirect=True,
)
def test_exact_candidates_ties_invalid_padding_and_temperature(
    device: torch.device, dtype: torch.dtype
) -> None:
    values = torch.tensor(
        [
            [3.0, 3.0, 0.0, -0.0, float("nan"), float("inf"), -2.0, float("-inf"), 3.0],
            [
                float("nan"),
                float("inf"),
                float("-inf"),
                float("nan"),
                float("inf"),
                float("-inf"),
                float("nan"),
                float("inf"),
                float("-inf"),
            ],
            [0.0, -0.0, 0.0, -1.0, -2.0, -2.0, float("-inf"), 1.0, 1.0],
            # Adjacent FP32 representable scores must not be perturbed for IDs.
            [1.0, 1.0 + 2**-23, 1.0, 1.0 + 2**-23, 1.0 - 2**-24, -1.0, -1.0 - 2**-23, -0.0, 0.0],
        ],
        dtype=dtype,
        device=device,
    )
    # Preserve the accepted arbitrary-stride tensor contract.
    strided = torch.empty((4, 18), dtype=dtype, device=device)
    strided[:, ::2] = values
    for temps in ([0.0, 0.7, 1.0, 1.0], [1e-40, 3e38, 1e-40, 0.5], [3e38]):
        t = torch.tensor(temps, dtype=torch.float32, device=device)
        for k in (1, 3, 5, 12):
            _check(strided[:, ::2], t, k)


@pytest.mark.parametrize(  # type: ignore[misc]
    "device",
    [
        pytest.param("cpu", marks=[pytest.mark.l1, pytest.mark.cpu_test]),
        pytest.param("npu", marks=[pytest.mark.l2, pytest.mark.npu_test]),
    ],
    indirect=True,
)
def test_unconstrained_preserves_finite_fp32_tail(device: torch.device) -> None:
    limit = torch.finfo(torch.float32).max
    logits = torch.tensor([[limit, -(2.0**126)], [limit, -limit]], device=device)
    result = select_unconstrained_candidates(logits, torch.tensor([1.25], device=device), 2)
    assert result.valid_mask.tolist() == [[True, True], [True, False]]
    assert result.token_ids.tolist() == [[0, 1], [0, 0]]
    expected = (logits.cpu().double() / 1.25).log_softmax(1).float()
    torch.testing.assert_close(result.logprobs.cpu(), expected, atol=0, rtol=0)


@pytest.mark.npu_test  # type: ignore[misc]
@pytest.mark.l2  # type: ignore[misc]
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])  # type: ignore[misc]
@pytest.mark.parametrize("rows", [2, 64])  # type: ignore[misc]
def test_exact_candidates_onerec_vocab(rows: int, dtype: torch.dtype) -> None:
    pytest.importorskip("torch_npu")
    if not torch.npu.is_available():
        pytest.skip("NPU required")
    from vllm_gr.platforms.npu.ops.candidate_topk import CandidateWorkspace

    logits = (
        torch.randn((rows, 176384), generator=torch.Generator().manual_seed(23)).to(dtype).to("npu")
    )
    temps = torch.zeros(rows, dtype=torch.float32, device="npu")
    _check(logits, temps, 32)
    # Equal scores on a top-K boundary must choose the smaller global IDs,
    # including across local rank tiles.
    logits[:, :35] = 8
    tile = CandidateWorkspace.tile
    logits[:, tile - 1 : tile + 6] = 8
    logits[:, -6:-1] = 8
    logits[:, 41] = float("nan")
    logits[:, 77] = float("inf")
    temps[::2] = 0.7
    _check(logits, temps, 32)


@pytest.mark.npu_test  # type: ignore[misc]
@pytest.mark.l2  # type: ignore[misc]
def test_candidate_workspace_reuses_bounded_storage_across_beam_shapes() -> None:
    pytest.importorskip("torch_npu")
    if not torch.npu.is_available():
        pytest.skip("NPU required")
    from vllm_gr.platforms.npu.ops.candidate_topk import CandidateWorkspace

    device = torch.device("npu")
    workspace = CandidateWorkspace(512, 176384, 128, device)
    backing_names = (
        "padded",
        "local_values",
        "local_indices",
        "compact_values",
        "merge_values",
        "merge_indices",
        "sums",
        "ids",
        "probs",
        "valid",
    )
    pointers = {name: getattr(workspace, name).data_ptr() for name in backing_names}
    assert workspace.memory_bytes == sum(
        getattr(workspace, name).numel() * getattr(workspace, name).element_size()
        for name in backing_names
    )

    # Prefill rows, B1/2/4*W128 and dynamic narrower stages use the same
    # bounded flat allocations; compare each borrowed output before reuse.
    for rows, vocab, top_k in (
        (1, 176384, 128),
        (128, 176384, 128),
        (256, 176384, 128),
        (512, 176384, 128),
        (64, 4097, 32),
    ):
        logits = (
            torch.randn((rows, vocab), generator=torch.Generator().manual_seed(23))
            .to(torch.bfloat16)
            .to(device)
        )
        logits[:, :3] = 7
        temperatures = torch.zeros(1, dtype=torch.float32, device=device)
        expected = _reference(logits, temperatures, top_k)
        actual = select_unconstrained_candidates(logits, temperatures, top_k, workspace=workspace)
        torch.testing.assert_close(actual.token_ids, expected[0], atol=0, rtol=0)
        torch.testing.assert_close(actual.valid_mask, expected[2], atol=0, rtol=0)
        torch.testing.assert_close(actual.logprobs, expected[1], atol=1e-5, rtol=1.3e-6)
        assert actual.token_ids.data_ptr() == pointers["ids"]
        assert actual.logprobs.data_ptr() == pointers["probs"]
        assert actual.valid_mask.data_ptr() == pointers["valid"]
        assert {name: getattr(workspace, name).data_ptr() for name in backing_names} == pointers


@pytest.mark.npu_test  # type: ignore[misc]
@pytest.mark.l2  # type: ignore[misc]
@pytest.mark.parametrize(  # type: ignore[misc]
    ("steps", "active", "expected_rows"),
    [(1, 8, 8), (1, 2, 2), (2, 8, 24), (3, 8, 24), (3, 2, 8)],
)
def test_candidate_workspace_follows_engine_decode_capacity(
    steps: int, active: int, expected_rows: int
) -> None:
    from types import SimpleNamespace
    from unittest.mock import Mock

    pytest.importorskip("torch_npu")
    if not torch.npu.is_available():
        pytest.skip("NPU required")
    from vllm_gr.config import GRConfig
    from vllm_gr.config.models import DeploymentOptions
    from vllm_gr.platforms.npu.beam_runner import beam_capacity
    from vllm_gr.platforms.npu.model_runner import AscendModelRunner

    gr = GRConfig(
        beam_max_width=4,
        beam_max_decode_steps=steps,
        deployment=DeploymentOptions(beam_batch_sizes=(1, 2, 4, 8)),
    )
    scheduler = SimpleNamespace(
        max_num_seqs=8, max_num_active_seqs=active, max_num_batched_tokens=24
    )
    batch, rows = beam_capacity(gr, scheduler)
    runner = AscendModelRunner(Mock(), torch.device("npu"))
    runner.initialize_postprocessing_workspace(gr, 32, batch=batch, rows=rows)
    candidates, beam = runner.candidate_workspace, runner.beam_workspace
    assert candidates is not None and beam is not None
    assert candidates.max_rows == expected_rows
    assert beam.max_batch_size == active
    assert beam.max_beam_width == 4
    assert runner.postprocessing_memory_bytes() == beam.memory_bytes + candidates.memory_bytes
