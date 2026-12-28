# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Check shared Qwen3.5-0.8B Decode against independent state per Beam."""

from collections.abc import Callable
from typing import TypeVar

import pytest
import torch

_Test = TypeVar("_Test", bound=Callable[..., None])
_parametrize: Callable[..., Callable[[_Test], _Test]] = pytest.mark.parametrize
_inference_mode: Callable[[], Callable[[_Test], _Test]] = torch.inference_mode

pytestmark = [pytest.mark.l2, pytest.mark.npu_test]


@_parametrize("state_dtype", [torch.bfloat16, torch.float32])
@_parametrize(("first_width", "second_width"), [(128, 128), (64, 128), (192, 64)])
@_inference_mode()
def test_onela_matches_native_repeated_parents(
    state_dtype: torch.dtype, first_width: int, second_width: int
) -> None:
    pytest.importorskip("torch_npu")
    if not torch.npu.is_available():
        pytest.skip("Ascend NPU is unavailable")

    from torch_npu import npu_recurrent_gated_delta_rule as recurrent_gated_delta_rule

    from vllm_gr.platforms.npu.ops.qwen35_onela import delta_decode

    heads, dim = 16, 128
    device = torch.device("npu", torch.npu.current_device())
    rng = torch.Generator().manual_seed(1282)

    def inputs(width: int) -> tuple[torch.Tensor, ...]:
        q, k, v = torch.randn(3, width, heads, dim, generator=rng).unbind()
        q = torch.nn.functional.normalize(q, dim=-1)
        k = torch.nn.functional.normalize(k, dim=-1)
        g = -torch.rand(width, heads, generator=rng)
        beta = torch.rand(width, heads, generator=rng)
        return tuple(t.to(device, torch.bfloat16) for t in (q, k, v)) + (
            g.to(device),
            beta.to(device, torch.bfloat16),
        )

    def native(
        args: tuple[torch.Tensor, ...], bank: torch.Tensor, parents: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        q, k, v, g, beta = args
        width = q.shape[0]
        slots = torch.arange(width, dtype=torch.int32, device=device)
        lengths = torch.ones(width + 1, dtype=torch.int32, device=device)
        lengths[0] = 0
        # Materialize private states so the native operator can update in place.
        states = bank.index_select(0, parents)
        output = recurrent_gated_delta_rule(
            q,
            k,
            v,
            states,
            g=g,
            beta=beta,
            scale=dim**-0.5,
            actual_seq_lengths=lengths,
            ssm_state_indices=slots,
        )
        return output, states

    prompt = torch.randn(1, heads, dim, dim, generator=rng).to(device, state_dtype)
    saved_prompt = prompt.clone()
    first, second = inputs(first_width), inputs(second_width)
    parents = torch.zeros(first_width, device=device, dtype=torch.long)
    expected, bank = native(first, prompt, parents)
    actual, record = delta_decode(*first, prompt, parents, step=1)
    torch.testing.assert_close(actual.cpu(), expected.cpu(), atol=0, rtol=0)
    torch.testing.assert_close(prompt.cpu(), saved_prompt.cpu(), atol=0, rtol=0)

    # Parent indices refer to D1, even when D2 has fewer rows than the last parent.
    last = first_width - 1
    pattern = [last, 0, 45, 45, 1, 0, last, 31]
    parents = torch.tensor([pattern[i % len(pattern)] for i in range(second_width)], device=device)
    saved = tuple(t.clone() for t in record)
    expected, _ = native(second, bank, parents)
    actual, _ = delta_decode(*second, record, parents, step=2)
    torch.testing.assert_close(actual.cpu(), expected.cpu(), atol=0, rtol=0)
    for current, original in zip(record, saved, strict=True):
        torch.testing.assert_close(current.cpu(), original.cpu(), atol=0, rtol=0)


@_parametrize("widths", [(3, 5, 4), (47, 71, 109)])
@_inference_mode()
def test_dynamic_beam_advance_matches_cpu(widths: tuple[int, int, int]) -> None:
    pytest.importorskip("torch_npu")
    if not torch.npu.is_available():
        pytest.skip("Ascend NPU is unavailable")

    from vllm_gr.platforms.npu.beam_state import BeamState, advance_beams
    from vllm_gr.platforms.npu.ops.beam_kernel import BeamAdvanceWorkspace

    device = torch.device("npu", torch.npu.current_device())
    workspace = BeamAdvanceWorkspace(1, 128, 128, 3, device)
    workspace.dynamic_widths = True
    expected: BeamState | None = None
    actual: BeamState | None = None
    for step, width in enumerate(widths):
        rows = 1 if expected is None else expected.width
        tokens = torch.arange(1, rows * width + 1, dtype=torch.int32).view(rows, width)
        # Exact ties exercise stable parent-major ordering. One child per parent
        # in D1 leaves invalid slots that must not re-enter the search in D2.
        scores = -((tokens - 1) % width % 3).float()
        valid = torch.ones_like(tokens, dtype=torch.bool)
        if step == 1:
            valid[:, 1:] = False
        expected, parents = advance_beams(
            expected, tokens, scores, valid, batch_size=1, output_width=width
        )
        actual, indices = advance_beams(
            actual,
            tokens.to(device),
            scores.to(device),
            valid.to(device),
            batch_size=1,
            output_width=width,
            workspace=workspace,
        )
        torch.testing.assert_close(indices.cpu(), parents, rtol=0, atol=0)
        for field in ("sequences", "scores", "parent_history", "valid_mask"):
            torch.testing.assert_close(
                getattr(actual, field).cpu(), getattr(expected, field), rtol=0, atol=0
            )
