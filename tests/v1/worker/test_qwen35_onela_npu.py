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
@_parametrize(
    ("first_width", "second_width", "reuse"),
    [(128, 128, False), (64, 128, False), (192, 64, False), (64, 128, True)],
)
@_inference_mode()
def test_onela_matches_native_repeated_parents(
    state_dtype: torch.dtype, first_width: int, second_width: int, reuse: bool
) -> None:
    pytest.importorskip("torch_npu")
    if not torch.npu.is_available():
        pytest.skip("Ascend NPU is unavailable")

    from torch_npu import npu_recurrent_gated_delta_rule as recurrent_gated_delta_rule

    from vllm_ascend_native.ops.triton.qwen35_onela import Transition, delta_decode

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
    destination = None
    if reuse:
        # A narrower request reuses the graph's D1 record from the previous request.
        wide = inputs(128)
        destination = Transition(
            prompt,
            torch.empty_like(wide[1]),
            torch.empty_like(wide[2], dtype=torch.float32),
            torch.empty_like(wide[3]),
        )
        wide_parents = torch.zeros(128, device=device, dtype=torch.long)
        _, previous = delta_decode(*wide, prompt, wide_parents, step=1, destination=destination)
        assert previous is destination
        assert torch.equal(previous.log_decay, wide[3])
        assert not torch.equal(previous.log_decay[:first_width], first[3])

    actual, record = delta_decode(*first, prompt, parents, step=1, destination=destination)
    if reuse:
        assert record is destination
        assert torch.equal(record.key[:first_width], first[1])
        assert torch.equal(record.log_decay[:first_width], first[3])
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
