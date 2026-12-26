# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Check Torch and fused Triton KV reorder against the same independent gather."""

from __future__ import annotations

import pytest
import torch

from tests.helpers.beam_kv_reference import reorder_kv_reference
from vllm_gr.ops.cuda.beam_kv_reorder import select_unshared_kv_fused
from vllm_gr.v1.beam.reorder import select_unshared_kv

CUDA_OK = torch.cuda.is_available()


def _make_pool(
    max_batch: int,
    W: int,
    H: int,
    max_steps: int,
    D: int,
    dtype: torch.dtype,
    seed: int,
    device: str = "cuda",
) -> tuple[torch.Tensor, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    key = torch.randn(max_batch, W, H, max_steps, D, generator=g, dtype=torch.float32)
    value = torch.randn(max_batch, W, H, max_steps, D, generator=g, dtype=torch.float32)
    return key.to(dtype).to(device), value.to(dtype).to(device)


def _check_reorder(
    pools: list[tuple[torch.Tensor, torch.Tensor]],
    beam_index: torch.Tensor,
    slot: int,
    decode_step: int,
) -> None:
    expected = [
        reorder_kv_reference(k, v, beam_index, slot=slot, decode_step=decode_step) for k, v in pools
    ]
    for path in ("torch", "fused"):
        keys = [k.clone() for k, _ in pools]
        values = [v.clone() for _, v in pools]
        aux_k = keys[0].new_zeros((len(pools), *keys[0].shape[1:]))
        aux_v = torch.zeros_like(aux_k)
        if path == "fused":
            handled = select_unshared_kv_fused(
                beam_index, slot, keys, values, decode_step, aux_key=aux_k, aux_value=aux_v
            )
            assert handled, "fused path declined on CUDA: check guards"
        else:
            select_unshared_kv(
                beam_index,
                slot,
                keys,
                values,
                decode_step,
                aux_key_bufs=list(aux_k.unbind()),
                aux_value_bufs=list(aux_v.unbind()),
            )
        for layer, (key, value) in enumerate(expected):
            context = f"{path} layer={layer} slot={slot} step={decode_step}"
            torch.testing.assert_close(keys[layer], key, rtol=0, atol=0, msg=f"{context} key")
            torch.testing.assert_close(values[layer], value, rtol=0, atol=0, msg=f"{context} value")


BEAM_INDEX_CASES = {
    "identity": [0, 1, 2, 3],
    "permutation": [3, 1, 0, 2],
    "fanout_2from0": [0, 0, 1, 2],
    "fanout_all_from0": [0, 0, 0, 0],
}


@pytest.mark.skipif(not CUDA_OK, reason="requires CUDA + Triton")  # type: ignore
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])  # type: ignore
@pytest.mark.parametrize("case", BEAM_INDEX_CASES.keys())  # type: ignore
def test_fused_matches_reference(dtype: torch.dtype, case: str) -> None:
    W, H, max_steps, D = 4, 2, 3, 16
    slot, max_batch = 0, 1
    pool = _make_pool(max_batch, W, H, max_steps, D, dtype, seed=42)
    beam_index = torch.tensor(BEAM_INDEX_CASES[case], dtype=torch.int32, device="cuda")

    # decode_step 0 → reorder 1 step; decode_step 2 → reorder all 3 steps
    for decode_step in (0, 1, 2):
        _check_reorder([pool], beam_index, slot, decode_step)


@pytest.mark.skipif(not CUDA_OK, reason="requires CUDA + Triton")  # type: ignore
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])  # type: ignore
def test_fused_shrink_beam_count(dtype: torch.dtype) -> None:
    """Reorder only the surviving rows and leave the rest of the pool untouched."""
    W = 8
    H, max_steps, D = 2, 3, 32
    pool = _make_pool(1, W, H, max_steps, D, dtype, seed=7)
    beam_index = torch.tensor([4, 4, 0, 1, 3], dtype=torch.int32, device="cuda")
    decode_step = 1

    _check_reorder([pool], beam_index, 0, decode_step)


@pytest.mark.skipif(not CUDA_OK, reason="requires CUDA + Triton")  # type: ignore
def test_fused_multi_layer_and_slot() -> None:
    """The real call pattern: per-layer pools with distinct data, per-layer
    aux buffers ([L, W, H, S, D]), and a nonzero batch slot — a cross-layer
    staging clobber would be visible here."""
    L, max_batch, W, H, max_steps, D = 3, 2, 6, 2, 3, 16
    pools = [
        _make_pool(max_batch, W, H, max_steps, D, torch.bfloat16, seed=100 + layer)
        for layer in range(L)
    ]
    beam_index = torch.tensor([1, 1, 0, 5, 5, 2], dtype=torch.int32, device="cuda")
    _check_reorder(pools, beam_index, slot=1, decode_step=2)


@pytest.mark.skipif(not CUDA_OK, reason="requires CUDA + Triton")  # type: ignore
def test_fused_returns_false_off_cuda() -> None:
    pool_k, pool_v = _make_pool(1, 4, 2, 3, 16, torch.bfloat16, 1, device="cpu")
    aux = torch.zeros(1, 4, 2, 3, 16, dtype=torch.bfloat16)
    handled = select_unshared_kv_fused(
        torch.tensor([0, 1, 2, 3], dtype=torch.int32),
        0,
        [pool_k],
        [pool_v],
        0,
        aux_key=aux,
        aux_value=aux,
    )
    assert handled is False
