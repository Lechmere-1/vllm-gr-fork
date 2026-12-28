# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Bitwise parity for joint history construction on native Ascend."""

from collections.abc import Callable
from typing import TypeVar

import pytest
import torch

_Test = TypeVar("_Test", bound=Callable[..., None])
_inference_mode: Callable[[], Callable[[_Test], _Test]] = torch.inference_mode
_parametrize: Callable[..., Callable[[_Test], _Test]] = pytest.mark.parametrize
pytestmark = [pytest.mark.l2, pytest.mark.npu_test]


def test_joint_history_gdn_matches_three_independent_histories() -> None:
    _check_branches(pair_shared=0)


def test_joint_history_gdn_delays_second_fork() -> None:
    _check_branches(pair_shared=256)


def test_joint_history_replays_prebound_gdn_buffers() -> None:
    _check_branches(pair_shared=256, capture=True)


@_inference_mode()
def _check_branches(pair_shared: int, *, capture: bool = False) -> None:
    pytest.importorskip("torch_npu")
    if not torch.npu.is_available():
        pytest.skip("Ascend NPU is unavailable")

    from vllm_gr.platforms.npu.qwen3_5.recurrence import (
        chunk_prefill,
        convolve,
        convolve_fork,
        joint_gdn_masks,
        joint_gdn_order,
    )

    rng = torch.Generator().manual_seed(2703)
    boundary, shared, heads = 1024, 128, 16
    span = boundary - shared
    second = pair_shared or shared
    rows = boundary + span + (boundary - second)
    width = 3 * heads * 128
    x = torch.randn(rows, width, generator=rng).bfloat16().to("npu")
    taps = torch.randn(4, width, generator=rng).bfloat16().to("npu")
    window = x.new_zeros((1, 3, width))
    y = convolve_fork(x, window, taps, boundary, shared, pair_shared=pair_shared)
    g = (-torch.rand(1, rows, heads, generator=rng) * 0.08).to("npu")
    beta = torch.rand(1, rows, heads, generator=rng).bfloat16().to("npu")
    state = torch.zeros(1, heads, 128, 128, device="npu", dtype=torch.float32)
    saved = [torch.empty_like(state) for _ in range(3)]

    def unpack(t: torch.Tensor) -> tuple[torch.Tensor, ...]:
        return tuple(
            part.reshape(1, t.shape[0], heads, 128).contiguous() for part in t.chunk(3, dim=-1)
        )

    q, k, v = unpack(y)
    order = joint_gdn_order(y.device, boundary, shared, second) if capture else None
    masks = joint_gdn_masks(y.device) if capture else None

    def run() -> tuple[torch.Tensor, torch.Tensor]:
        result, next_state = chunk_prefill(
            q,
            k,
            v,
            g,
            beta,
            state,
            checkpoint=(boundary, saved[0]),
            fork=(shared, saved[1], saved[2]),
            pair_shared=pair_shared,
            tile_rows=order,
            joint_masks=masks,
        )
        return result, next_state

    if capture:
        stream = torch.npu.Stream()
        stream.wait_stream(torch.npu.current_stream())
        graph = torch.npu.NPUGraph()
        try:
            with torch.npu.stream(stream):
                run()
                stream.synchronize()
                with torch.npu.graph(graph, stream=stream):
                    current, matrix = run()
                # Reuse one graph with different values. Both the output
                # and all three exported FP32 matrices must be overwritten.
                original = v.clone()
                v.zero_()
                graph.replay()
                for t in (current, matrix, *saved):
                    assert not t.cpu().count_nonzero().item()
                v.copy_(original)
                graph.replay()
                output, final = current.clone(), matrix.clone()
        finally:
            stream.synchronize()
            graph.reset()
    else:
        output, final = run()
    assert torch.equal(final.cpu().view(torch.int32), saved[0].cpu().view(torch.int32))
    assert torch.equal(window.cpu(), x[boundary - 3 : boundary].unsqueeze(0).cpu())
    branches = ((shared, shared), (shared, boundary), (second, boundary + span))
    for i, (prefix, start) in enumerate(branches):
        tail = slice(start, start + boundary - prefix)
        independent = convolve(
            torch.cat((x[:prefix], x[tail])), torch.zeros_like(window), taps, prefill=True
        )
        assert torch.equal(
            torch.cat((y[:prefix], y[tail])).cpu().view(torch.int16),
            independent.cpu().view(torch.int16),
        )
        rates = torch.cat((g[:, :prefix], g[:, tail]), dim=1)
        weights = torch.cat((beta[:, :prefix], beta[:, tail]), dim=1)
        qi, ki, vi = unpack(independent)
        expected, end = chunk_prefill(qi, ki, vi, rates, weights, state)
        actual = torch.cat((output[:, :prefix], output[:, tail]), dim=1)
        assert torch.equal(actual.cpu().view(torch.int16), expected.cpu().view(torch.int16))
        assert torch.equal(saved[i].cpu().view(torch.int32), end.cpu().view(torch.int32))
    assert not state.cpu().count_nonzero().item()


@_parametrize("stride", (6144, 8192))
@_inference_mode()
def test_joint_fir_reads_the_correct_three_predecessors(stride: int) -> None:
    """The first three rows of each tail must see its own parent, not the preceding tail."""
    pytest.importorskip("torch_npu")
    if not torch.npu.is_available():
        pytest.skip("Ascend NPU is unavailable")

    from vllm_gr.platforms.npu.ops.qwen35_fir import fork_convolution
    from vllm_gr.platforms.npu.qwen3_5.recurrence import convolve_fork

    rng = torch.Generator().manual_seed(79827)
    data = torch.randn(2688, stride, generator=rng).bfloat16().to("npu")
    x = data[:, :6144]
    w = torch.randn(4, 6144, generator=rng).bfloat16().to("npu")
    original = data.clone()
    stream = torch.npu.Stream()
    graph = torch.npu.NPUGraph()

    def reference() -> torch.Tensor:
        window = x.new_zeros((1, 3, 6144))
        out = convolve_fork(x.contiguous(), window, w, 1024, 128, 256)
        from vllm_gr.platforms.npu.qwen3_5.recurrence import joint_gdn_order

        order = joint_gdn_order(x.device, 1024, 128, 256)
        return (
            torch.stack(out.chunk(3, dim=-1))
            .view(3, 42, 64, 16, 128)
            .index_select(1, order)
            .transpose(2, 3)
            .contiguous()
        )

    def check_bits(value: torch.Tensor) -> None:
        assert value.is_contiguous() and value.shape == (3, 42, 16, 64, 128)
        assert torch.equal(value.view(torch.int16), reference().view(torch.int16))

    check_bits(fork_convolution(x, w, 1024, 128, 256))
    assert torch.equal(original, data)
    torch.npu.synchronize()
    with torch.npu.graph(graph, stream=stream):
        y = fork_convolution(x, w, 1024, 128, 256)
    try:
        graph.replay()
        check_bits(y)
        # Impulses near both split points and at the physical end of every span.
        x.zero_()
        for i, end in enumerate((128, 256, 1024, 1920, 2688)):
            x[end - 3 : end].fill_(i + 1)
            if end < len(x):
                x[end : end + 3].fill_(-i - 1)
        graph.replay()
        check_bits(y)
        data.copy_(original)
        graph.replay()
        check_bits(y)
    finally:
        graph.reset()
    with pytest.raises(ValueError, match="convolution layout"):
        fork_convolution(x, w, 1024, 128, 128)
    with pytest.raises(ValueError, match="convolution layout"):
        fork_convolution(x[:-1], w, 1024, 128, 256)


@_inference_mode()
def test_gdn_tiled_input_guards() -> None:
    pytest.importorskip("torch_npu")
    if not torch.npu.is_available():
        pytest.skip("Ascend NPU is unavailable")

    from vllm_gr.platforms.npu.qwen3_5.recurrence import chunk_prefill

    values = torch.zeros((42, 16, 64, 128), device="npu", dtype=torch.bfloat16)
    st = torch.zeros((1, 16, 128, 128), device="npu", dtype=torch.float32)
    for shared, pair, dtype in ((192, 192, torch.bfloat16), (128, 256, torch.float32)):
        x = values.to(dtype)
        with pytest.raises(ValueError, match="time-major"):
            chunk_prefill(
                x,
                x,
                x,
                None,
                None,
                st,
                checkpoint=(1024, st.clone()),
                fork=(shared, st.clone(), st.clone()),
                pair_shared=pair,
                tiled_qkv=True,
            )


@_inference_mode()
def test_joint_norm_calibration_and_bits() -> None:
    pytest.importorskip("torch_npu")
    if not torch.npu.is_available():
        pytest.skip("Ascend NPU is unavailable")

    from vllm_gr.platforms.npu.ops.qwen35_joint_norm import (
        calibrated,
        gated,
        residual_norm,
    )

    device = torch.device("npu")
    eps = 1.0e-6
    generator = torch.Generator().manual_seed(51274)

    def make(n: int, d: int) -> torch.Tensor:
        return torch.randn(n, d, generator=generator).bfloat16().to(device)

    x, r, w = make(2688, 1024), make(2688, 1024), make(1, 1024).flatten()
    if calibrated(device, eps):
        from vllm_gr.platforms.npu.ops.qwen35_joint_norm import unit_vectors

        tiles = make(43008, 128).view(42, 16, 64, 128)
        tiles[0].zero_()
        before = tiles.clone()
        ref = (
            (tiles.float() * torch.rsqrt(tiles.float().square().sum(-1, keepdim=True) + 1e-6))
            .bfloat16()
            .float()
        )
        for query in (False, True):
            values = unit_vectors(tiles, query=query)
            expected_vectors = ref * 128**-0.5 if query else ref
            assert torch.equal(values.view(torch.int32), expected_vectors.view(torch.int32))
        assert torch.equal(before, tiles)
        for other in [r, -x, r * 2**-11]:
            y, skip = residual_norm(x, other, w, eps)
            a = x.float() + other.float()
            exp = a * torch.rsqrt(a.square().mean(-1, keepdim=True) + eps)
            expected = (exp * (w.float() + 1)).bfloat16()
            assert torch.equal(skip.view(torch.int16), a.bfloat16().view(torch.int16))
            assert torch.equal(y.view(torch.int16), expected.view(torch.int16))
    with pytest.raises(ValueError, match="normalization layout"):
        residual_norm(x, r[:-1], w, eps)
    v, z, gate = make(43008, 128), make(43008, 128), make(1, 128).flatten()
    actual = gated(v, z, gate, eps)
    normal = v.float() * torch.rsqrt(v.float().square().mean(-1, keepdim=True) + eps)
    target = ((normal * gate.float()) * torch.nn.functional.silu(z.float())).bfloat16()
    assert torch.equal(actual.view(torch.int16), target.view(torch.int16))
