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
    from vllm_gr.platforms.npu.qwen3_5.recurrence import chunk_prefill

    rng = torch.Generator().manual_seed(119)
    count = 133
    q, k, v = torch.randn(3, 1, count, 16, 128, generator=rng).bfloat16().unbind()
    g = -torch.rand(1, count, 16, generator=rng) * 0.12
    beta = torch.rand(1, count, 16, generator=rng).bfloat16()
    initial = torch.randn(1, 16, 128, 128, generator=rng) * 0.1
    device_args = (q.to("npu"), k.to("npu"), v.to("npu"), g.to("npu"), beta.to("npu"))

    def segment(
        rows: slice,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        a, b, c, d, e = device_args
        return a[:, rows], b[:, rows], c[:, rows], d[:, rows], e[:, rows]

    state = initial.to("npu")
    output, final = chunk_prefill(*device_args, state)
    prefix, checkpoint = chunk_prefill(*segment(slice(None, 64)), state)
    suffix, resumed = chunk_prefill(*segment(slice(64, None)), checkpoint)
    assert final.dtype is resumed.dtype is checkpoint.dtype is torch.float32
    torch.testing.assert_close(torch.cat((prefix, suffix), 1).cpu(), output.cpu(), rtol=0, atol=0)
    torch.testing.assert_close(resumed.cpu(), final.cpu(), rtol=0, atol=0)
    torch.testing.assert_close(state.cpu(), initial, rtol=0, atol=0)
    # A single full-shape forward must expose exactly the state from a
    # standalone prefix, even with a partial final chunk after the checkpoint.
    saved = torch.empty_like(state)
    single, end = chunk_prefill(*device_args, state, checkpoint=(64, saved))
    assert torch.equal(saved.cpu().view(torch.int32), checkpoint.cpu().view(torch.int32))
    assert torch.equal(single.cpu().view(torch.int16), output.cpu().view(torch.int16))
    assert torch.equal(end.cpu().view(torch.int32), final.cpu().view(torch.int32))
    for boundary in (0, 63, 192):
        with pytest.raises(ValueError, match="complete chunk"):
            chunk_prefill(*device_args, state, checkpoint=(boundary, saved))
    with pytest.raises(ValueError, match="FP32 state buffer"):
        chunk_prefill(*device_args, state, checkpoint=(64, saved.bfloat16()))
    # Explicit token-by-token recurrence, independent of chunking or graph execution.
    # Use the same normalized BF16 inputs for both recurrence algorithms.
    # A CPU reduction before the BF16 cast can round a component differently.
    from vllm_gr.platforms.npu.qwen3_5.recurrence import l2norm_fwd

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


@_inference_mode()
def test_native_low_word_correction_round_trip() -> None:
    pytest.importorskip("torch_npu")
    if not torch.npu.is_available():
        pytest.skip("Ascend NPU is unavailable")
    from vllm_gr.platforms.npu.qwen3_5.history_delta import Difference

    words = torch.arange(4096, dtype=torch.int16).view(-1, 2)
    base = words.view(torch.float32).flatten().to("npu")
    words[:1024:5, 0] = -32768
    words[1024:, 0] = 32767
    expected = words.view(torch.float32).flatten().to("npu")
    packed = Difference.encode(base, expected, sparse_prefix=1024)
    assert packed.changed is not None
    out = torch.empty_like(base)
    packed.apply(base, out)
    assert torch.equal(out.cpu().view(torch.int16), words.flatten())
