# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Independent recurrent reference for Qwen3.5 history on native Ascend."""

from collections.abc import Callable
from typing import TypeVar

import pytest
import torch

_Test = TypeVar("_Test", bound=Callable[..., None])
_inference_mode: Callable[[], Callable[[_Test], _Test]] = torch.inference_mode

pytestmark = [pytest.mark.l2, pytest.mark.npu_test]


@_inference_mode()
def test_native_prefill_fp32_checkpoint() -> None:
    pytest.importorskip("torch_npu")
    if not torch.npu.is_available():
        pytest.skip("Ascend NPU is unavailable")
    from vllm_gr.platforms.npu.gr.qwen3_5.recurrence import chunk_prefill

    rng = torch.Generator().manual_seed(119)
    count = 133
    q, k, v = torch.randn(3, 1, count, 16, 128, generator=rng).bfloat16().unbind()
    g = -torch.rand(1, count, 16, generator=rng) * 0.12
    beta = torch.rand(1, count, 16, generator=rng).bfloat16()
    initial = torch.randn(1, 16, 128, 128, generator=rng) * 0.1
    device_args = [t.to("npu") for t in (q, k, v, g, beta)]
    state = initial.to("npu")
    output, final = chunk_prefill(*device_args, state)
    prefix, checkpoint = chunk_prefill(*(x[:, :64] for x in device_args), state)
    suffix, resumed = chunk_prefill(*(x[:, 64:] for x in device_args), checkpoint)
    assert final.dtype is resumed.dtype is checkpoint.dtype is torch.float32
    torch.testing.assert_close(torch.cat((prefix, suffix), 1).cpu(), output.cpu(), rtol=0, atol=0)
    torch.testing.assert_close(resumed.cpu(), final.cpu(), rtol=0, atol=0)
    torch.testing.assert_close(state.cpu(), initial, rtol=0, atol=0)
    # Explicit token-by-token recurrence, independent of chunking or graph execution.
    # Use the same normalized BF16 inputs for both recurrence algorithms.
    # A CPU reduction before the BF16 cast can round a component differently.
    from vllm_gr.platforms.npu.gr.qwen3_5.recurrence import l2norm_fwd

    query = l2norm_fwd(device_args[0]).float().cpu() * 128**-0.5
    keys = l2norm_fwd(device_args[1]).float().cpu()
    matrix = initial.clone()
    expected = []
    for i in range(count):
        key = keys[:, i, :, None, :]
        matrix = matrix * g[:, i, :, None, None].exp()
        error = v[:, i, :, None, :].float() - key @ matrix
        matrix = matrix + key.transpose(-2, -1) @ (error * beta[:, i, :, None, None])
        expected.append(query[:, i, :, None, :] @ matrix)
    expected_output = torch.cat(expected, 2).transpose(1, 2)
    torch.testing.assert_close(final.cpu(), matrix, atol=2e-5, rtol=2e-4)
    torch.testing.assert_close(output.float().cpu(), expected_output, atol=1e-4, rtol=5e-3)
