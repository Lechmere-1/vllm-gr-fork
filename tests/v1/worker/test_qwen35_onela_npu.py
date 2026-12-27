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
@_inference_mode()
def test_onela_matches_native_repeated_parents(state_dtype: torch.dtype) -> None:
    pytest.importorskip("torch_npu")
    if not torch.npu.is_available():
        pytest.skip("Ascend NPU is unavailable")

    from torch_npu import npu_recurrent_gated_delta_rule as recurrent_gated_delta_rule

    from vllm_ascend_native.ops.triton.qwen35_onela import delta_decode

    width, heads, dim = 128, 16, 128
    device = torch.device("npu", torch.npu.current_device())
    rng = torch.Generator().manual_seed(1282)
    slots = torch.arange(width, dtype=torch.int32, device=device)
    lengths = torch.ones(width + 1, dtype=torch.int32, device=device)
    lengths[0] = 0

    def inputs() -> tuple[torch.Tensor, ...]:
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
    first, second = inputs(), inputs()
    parents = torch.zeros(width, device=device, dtype=torch.long)
    expected, bank = native(first, prompt, parents)
    actual, record = delta_decode(*first, prompt, parents, step=1)
    torch.testing.assert_close(actual.cpu(), expected.cpu(), atol=0, rtol=0)
    torch.testing.assert_close(prompt.cpu(), saved_prompt.cpu(), atol=0, rtol=0)

    # Several siblings read each parent, including both endpoints of the bank.
    parents = torch.tensor([127, 0, 45, 45, 1, 0, 127, 31] * 16, device=device)
    saved = tuple(t.clone() for t in record)
    expected, _ = native(second, bank, parents)
    actual, _ = delta_decode(*second, record, parents, step=2)
    torch.testing.assert_close(actual.cpu(), expected.cpu(), atol=0, rtol=0)
    for current, original in zip(record, saved, strict=True):
        torch.testing.assert_close(current.cpu(), original.cpu(), atol=0, rtol=0)
