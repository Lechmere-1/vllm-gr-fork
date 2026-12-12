# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

from types import SimpleNamespace
from typing import Any

import pytest
import torch

from vllm_gr.ops.npu import beam_ops
from vllm_gr.ops.onerec_decode import _beam_search_group_torch


@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.cpu_test  # type: ignore[misc]
@pytest.mark.parametrize(  # type: ignore[misc]
    "width,step,top_k,expect_native",
    [
        (7, 0, 7, False),
        (8, 0, 8, False),
        (16, 0, 16, False),
        (8, 1, 3, False),
        (8, 1, 4, False),
        (8, 1, 7, False),
        (8, 1, 8, True),
        (8, 1, 9, False),
        (8, 2, 16, False),
        (3, 1, 8, False),
        (16, 2, 8, True),
        (3, 1, 16, False),  # The tiler caps 16 requested survivors at 9.
        (4, 1, 24, False),  # Padded output remains 24 wide after the cap at 16.
    ],
)
def test_npu_group_dispatch_boundary(
    monkeypatch: pytest.MonkeyPatch, width: int, step: int, top_k: int, expect_native: bool
) -> None:
    inputs = (
        torch.zeros(width, 1),
        torch.arange(width * width, dtype=torch.int32).reshape(width, width),
        -torch.arange(width * width, dtype=torch.float32).reshape(width, width),
        torch.zeros(1, width, step + 1, dtype=torch.int32),
    )
    calls = []

    def native(*args: Any) -> Any:
        calls.append(True)
        return _beam_search_group_torch(*args)

    monkeypatch.setattr(beam_ops, "_custom_ops", lambda: SimpleNamespace(beam_search_group=native))
    actual = beam_ops.beam_search_group(*inputs, step, top_k)
    assert calls == ([True] if expect_native else [])
    for value, reference in zip(
        actual, _beam_search_group_torch(*inputs, step, top_k), strict=True
    ):
        torch.testing.assert_close(value, reference, rtol=0, atol=0)


@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.cpu_test  # type: ignore[misc]
@pytest.mark.parametrize("top_k", [-1, 0])  # type: ignore[misc]
def test_group_rejects_nonpositive_output_width(top_k: int) -> None:
    with pytest.raises(ValueError, match="top_k must be positive"):
        beam_ops.beam_search_group(
            torch.zeros(8, 1),
            torch.zeros(8, 8, dtype=torch.int32),
            torch.zeros(8, 8),
            torch.zeros(1, 8, 2, dtype=torch.int32),
            1,
            top_k,
        )
