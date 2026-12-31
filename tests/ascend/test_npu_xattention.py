# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Real xLLM XAttention on the target Ascend stack (no substitute backend)."""

from __future__ import annotations

import pytest

pytestmark = [pytest.mark.l2, pytest.mark.npu_test]


@pytest.mark.parametrize("dtype_name", ["float16", "bfloat16"])  # type: ignore[misc]
@pytest.mark.parametrize(  # type: ignore[misc]
    ("widths", "heads", "kv_heads"),
    [
        ((32, 32), 16, 8),
        ((32, 16), 16, 8),
        ((16, 32), 16, 8),
        pytest.param((50, 50), 12, 2, id="minionerec"),
    ],
)
def test_real_xattention_and_suffix_reorder(
    dtype_name: str, widths: tuple[int, ...], heads: int, kv_heads: int
) -> None:
    pytest.importorskip("torch_npu")
    import torch

    from tests.helpers.attention_reference import (
        dense_attention_reference,
        gather_paged_kv_reference,
    )

    if not torch.npu.is_available():
        pytest.skip("No usable Ascend NPU")
    from vllm_ascend_native.beam.state import PackedSuffixKV
    from vllm_ascend_native.ops.xllm.xattention import (
        is_available,
        xattention_decode,
    )

    assert is_available(), "The target NPU runtime must provide real xLLM XAttention"
    device = torch.device("npu:0")
    dtype = getattr(torch, dtype_name)
    generator = torch.Generator().manual_seed(131)
    batch, dim = 2, 128
    scale = dim**-0.5
    paged = torch.randn((2, 5, 128, kv_heads, dim), generator=generator).to(dtype)
    table = torch.tensor([[2, 0], [4, 1]], dtype=torch.int32)
    lengths = torch.tensor([149, 181], dtype=torch.int32)
    paged_device = paged.to(device)
    table_device, lengths_device = table.to(device), lengths.to(device)

    width = widths[0]
    bank = PackedSuffixKV(("layer",), batch, width, kv_heads, 3, dim, device=device, dtype=dtype)
    # Exercise the real session reset, including nonfinite future slots.
    bank.storage.fill_(float("nan"))
    bank.reset()
    shape = (batch, width, kv_heads, 3, dim)
    cpu_history = [torch.zeros(shape, dtype=dtype) for _ in range(2)]
    for step, width in enumerate(widths):
        if step:
            parents = torch.tensor(
                [[(widths[0] - i - 1) % widths[0] for i in range(width)] for _ in range(batch)],
                dtype=torch.long,
            )
            target = (
                bank
                if width == widths[0]
                else PackedSuffixKV(
                    ("layer",), batch, width, kv_heads, 3, dim, device=device, dtype=dtype
                )
            )
            scratch = bank.new_scratch() if target is bank else None
            bank.reorder_to(target, parents.to(device), scratch)
            bank = target
            # Independent CPU oracle: select each request's parent separately.
            cpu_history = [
                torch.stack([torch.stack([t[b, p] for p in parents[b]]) for b in range(batch)])
                for t in cpu_history
            ]
        banks = bank.caches["layer"]
        q = torch.randn((batch * width, heads, dim), generator=generator).to(dtype)
        k = torch.randn((batch * width, kv_heads, dim), generator=generator).to(dtype)
        v = torch.randn((batch * width, kv_heads, dim), generator=generator).to(dtype)
        actual = xattention_decode(
            q.to(device),
            k.to(device),
            v.to(device),
            paged_device,
            table_device,
            lengths_device,
            banks[0],
            banks[1],
            step,
            scale,
        ).cpu()
        for h, current in zip(cpu_history, (k, v)):
            h[:, :, :, step] = current.reshape(batch, width, kv_heads, dim)
        golden = []
        for i in range(batch):
            prefix = [gather_paged_kv_reference(p, table[i], int(lengths[i])) for p in paged]
            for j in range(width):
                kv = [
                    torch.cat((p, h[i, j, :, : step + 1].transpose(0, 1)), dim=0)
                    for p, h in zip(prefix, cpu_history)
                ]
                expected, _ = dense_attention_reference(
                    q[i * width + j : i * width + j + 1], kv[0], kv[1], scale=scale
                )
                golden.append(expected[0])
        torch.testing.assert_close(actual.float(), torch.stack(golden), atol=0.025, rtol=0.025)
        for actual_bank, expected in zip(banks, cpu_history):
            torch.testing.assert_close(actual_bank.cpu(), expected, atol=0, rtol=0)
        torch.testing.assert_close(paged_device.cpu(), paged, atol=0, rtol=0)
