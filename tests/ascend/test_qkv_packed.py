# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Bitwise coverage of packed Ascend QKV loads and the original split-load path."""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest
import torch

Inputs = tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]
Outputs = tuple[torch.Tensor, torch.Tensor, torch.Tensor]


def _a2() -> torch.device:
    pytest.importorskip("torch_npu")
    from vllm_ascend_native.runtime.soc import is_a2_soc

    if not torch.npu.is_available() or not is_a2_soc(torch.npu.get_soc_version()):
        pytest.skip("Requires the Ascend A2 QKV fusion backend")
    return torch.device("npu", torch.npu.current_device())


def _inputs(device: torch.device, rows: int, dtype: torch.dtype, seed: int) -> Inputs:
    rng = torch.Generator().manual_seed(seed)
    x = torch.randn((rows, 4096), generator=rng).to(dtype)
    x[0, :128] = -0.0
    x[-1, 1920:2048] *= 0.001
    x[-1, 2048:2176] *= 8
    x[-1, 3072] = -0.0
    q, k = torch.randn((2, 128), generator=rng).to(dtype)
    phase = torch.randn((4096, 64), generator=rng)
    cache = torch.cat((phase.cos(), phase.sin()), dim=-1).to(dtype)
    positions = torch.randint(0, len(cache), (rows,), generator=rng)
    positions[::5] = 0
    positions[1::5] = positions[2::5] = len(cache) - 1
    return x.to(device), q.to(device), k.to(device), cache.to(device), positions.to(device)


def _packed(inputs: Inputs) -> Outputs:
    from vllm_ascend_native.ops import use_offline_prefill
    from vllm_ascend_native.ops.triton import qkv_kernel as ops

    token = use_offline_prefill.set(True)
    try:
        result: Outputs = ops.fused_qkv_rmsnorm_rope(*inputs, 2048, 1024, 1e-6)
        return result
    finally:
        use_offline_prefill.reset(token)


def _assert_bits(inputs: Inputs, actual: Outputs) -> None:
    from vllm_ascend_native.ops.triton import qkv_kernel as ops

    expected = ops.fused_qkv_rmsnorm_rope(*inputs, 2048, 1024, 1e-6)
    torch.npu.synchronize()
    for name, got, ref in zip(("Q", "K", "V"), actual, expected, strict=True):
        assert got.shape == ref.shape and got.dtype == ref.dtype
        assert torch.equal(got.cpu().view(torch.int16), ref.cpu().view(torch.int16)), name
    # Include the signed zero in the final V row, independent of either kernel.
    assert torch.equal(
        actual[2].cpu().view(torch.int16), inputs[0].cpu()[:, 3072:].view(torch.int16)
    )


@pytest.mark.l2  # type: ignore[misc]
@pytest.mark.npu_test  # type: ignore[misc]
@pytest.mark.parametrize(  # type: ignore[misc]
    ("rows", "dtype", "packed"),
    [
        (2047, torch.bfloat16, False),
        (2048, torch.bfloat16, True),
        (2049, torch.bfloat16, False),
        (2050, torch.bfloat16, True),  # Uneven distribution of complete two-row tiles.
        (2048, torch.float16, False),
    ],
)
def test_packed_qkv_boundary(
    rows: int, dtype: torch.dtype, packed: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    device = _a2()
    from vllm_ascend_native.ops.triton import qkv_kernel as ops

    inputs = _inputs(device, rows, dtype, rows)
    kernel = ops._split_qkv_norm_rope
    spy = MagicMock()
    with monkeypatch.context() as patch:
        launch = MagicMock(
            wraps=kernel[(ops.get_vector_core_count(torch.npu.current_device()), 1, 1)]
        )
        spy.__getitem__.return_value = launch
        patch.setattr(ops, "_split_qkv_norm_rope", spy)
        actual = _packed(inputs)
        launch.assert_called_once()
        assert launch.call_args.kwargs["PACKED_INPUT"] is packed
    _assert_bits(inputs, actual)


@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.npu_test  # type: ignore[misc]
def test_offline_prefill_preserves_950_tiling(monkeypatch: pytest.MonkeyPatch) -> None:
    from vllm_ascend_native.ops.triton import qkv_kernel as ops
    from vllm_ascend_native.runtime.soc import ASCEND_950_SOC

    # Exercise launch selection only. A 950 program owns one tile, not a share of all tiles.
    inputs = _inputs(torch.device("cpu"), 2048, torch.bfloat16, 0)
    monkeypatch.setattr(torch.npu, "current_device", lambda: 0)
    monkeypatch.setattr(ops, "_kernel_config", lambda _: (64, ASCEND_950_SOC))
    spy = MagicMock()
    monkeypatch.setattr(ops, "_split_qkv_norm_rope", spy)
    _packed(inputs)
    tile = ops._tile_rows(ASCEND_950_SOC, 2048, 64, 2048, 1024, 2)
    assert tile > 0
    spy.__getitem__.assert_called_once_with(((2048 + tile - 1) // tile, 1, 1))
    launch = spy.__getitem__.return_value
    launch.assert_called_once()
    assert launch.call_args.kwargs["PACKED_INPUT"] is False


@pytest.mark.l2  # type: ignore[misc]
@pytest.mark.npu_test  # type: ignore[misc]
@pytest.mark.parametrize("rows", [4096, 8192])  # type: ignore[misc]
def test_packed_qkv_replay_refreshes_inputs(rows: int) -> None:
    device = _a2()
    inputs = _inputs(device, rows, torch.bfloat16, rows)
    graph = torch.npu.NPUGraph()
    stream = torch.npu.Stream(device=device)
    stream.wait_stream(torch.npu.current_stream())
    with torch.npu.stream(stream):
        for _ in range(2):
            _packed(inputs)
        stream.synchronize()
        with torch.npu.graph(graph, stream=stream):
            actual = _packed(inputs)
    torch.npu.current_stream().wait_stream(stream)

    # First change only positions, then refresh every captured buffer in place.
    inputs[-1].copy_(inputs[-1].roll(1))
    graph.replay()
    _assert_bits(inputs, actual)
    for dst, src in zip(inputs, _inputs(device, rows, torch.bfloat16, rows + 1), strict=True):
        dst.copy_(src)
    graph.replay()
    _assert_bits(inputs, actual)
