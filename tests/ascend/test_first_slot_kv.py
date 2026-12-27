# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Grouped first-slot reorder versus real xLLM and an independent CPU oracle."""

from __future__ import annotations

import pytest
import torch

pytestmark = [pytest.mark.l2, pytest.mark.npu_test]


def _device() -> torch.device:
    pytest.importorskip("torch_npu")
    from vllm_gr.platforms.npu.soc import is_a2_soc

    if not torch.npu.is_available() or not is_a2_soc(torch.npu.get_soc_version()):
        pytest.skip("Requires an Ascend A2 NPU")
    return torch.device("npu:0")


def test_first_slot_admission(monkeypatch: pytest.MonkeyPatch) -> None:
    device = _device()
    from vllm import envs

    from vllm_gr.config import GRConfig
    from vllm_gr.platforms.npu.beam_state import PackedSuffixKV
    from vllm_gr.platforms.npu.ops.xllm_beam import (
        _can_reorder_first_slot,
        warmup_first_slot_reorder,
    )

    monkeypatch.setitem(vars(envs), "VLLM_ENABLE_V1_MULTIPROCESSING", False)
    for batch, width, heads, slots, dim, dtype, enabled in (
        (1, 128, 8, 2, 128, torch.bfloat16, True),
        (9, 128, 8, 2, 128, torch.bfloat16, False),
        (1, 64, 8, 2, 128, torch.bfloat16, False),
        (1, 128, 4, 2, 128, torch.bfloat16, False),
        (1, 128, 8, 3, 128, torch.bfloat16, False),
        (1, 128, 8, 2, 64, torch.bfloat16, False),
        (1, 128, 8, 2, 128, torch.float16, False),
    ):
        bank = PackedSuffixKV(
            ("layer",), batch, width, heads, slots, dim, device=device, dtype=dtype
        )
        prefix = torch.ones((batch, width), dtype=torch.int32, device=device)
        assert not _can_reorder_first_slot(bank, prefix, 0)
        bank.configure_first_slot_reorder()
        assert not _can_reorder_first_slot(bank, prefix, 0)
        warmup_first_slot_reorder(bank, GRConfig(beam_max_width=width, beam_graph_enabled=True))
        assert _can_reorder_first_slot(bank, prefix, 0) is enabled
        assert not _can_reorder_first_slot(bank, prefix, 1)
        assert not _can_reorder_first_slot(bank, prefix.long(), 0)
        assert not _can_reorder_first_slot(bank, prefix[:, :-1], 0)
        assert not _can_reorder_first_slot(bank, prefix.cpu(), 0)
        strided = prefix.repeat(1, 2)[:, ::2]
        assert not strided.is_contiguous()
        assert not _can_reorder_first_slot(bank, strided, 0)
        with monkeypatch.context() as online:
            online.setitem(vars(envs), "VLLM_ENABLE_V1_MULTIPROCESSING", True)
            assert not _can_reorder_first_slot(bank, prefix, 0)


def test_first_slot_declines_strided_bank(monkeypatch: pytest.MonkeyPatch) -> None:
    device = _device()
    from vllm import envs

    from vllm_gr.platforms.npu.beam_state import PackedSuffixKV

    monkeypatch.setitem(vars(envs), "VLLM_ENABLE_V1_MULTIPROCESSING", False)
    bank = PackedSuffixKV(("layer",), 1, 128, 8, 2, 128, device=device, dtype=torch.bfloat16)
    # The shape is unchanged, but the beam and head-dimension strides differ.
    bank.storage = bank.storage.transpose(3, 6)
    assert not bank.storage.is_contiguous()
    bank.configure_first_slot_reorder()
    assert not bank.first_slot_layout


@pytest.mark.parametrize("batch", [1, 4, 8])  # type: ignore[misc]
def test_first_slot_in_place_grouped_selection(batch: int, monkeypatch: pytest.MonkeyPatch) -> None:
    device = _device()
    from vllm import envs

    from vllm_gr.config import GRConfig
    from vllm_gr.platforms.npu.beam_state import PackedSuffixKV
    from vllm_gr.platforms.npu.ops.xllm_beam import (
        _can_reorder_first_slot,
        reorder_xllm_suffix,
        warmup_first_slot_reorder,
    )

    monkeypatch.setitem(vars(envs), "VLLM_ENABLE_V1_MULTIPROCESSING", False)
    layers = ("layer_0", "layer_1", "layer_2")
    bank = PackedSuffixKV(layers, batch, 128, 8, 2, 128, device=device, dtype=torch.bfloat16)
    bank.configure_first_slot_reorder()
    warmup_first_slot_reorder(bank, GRConfig(beam_max_width=128, beam_graph_enabled=True))
    address = bank.storage.data_ptr()
    rng = torch.Generator().manual_seed(935)
    bits = torch.randint(0, 0x7F80, bank.storage.shape, dtype=torch.int16, generator=rng)
    bits[..., 1, :].zero_()
    for iteration in range(2):
        if iteration == 0:
            # Repeated parents, including one group expanding across all lanes.
            owners = torch.stack(
                [
                    torch.full((128,), 127)
                    if req == 0
                    else torch.randint(0, 128, (128,), generator=rng).sort().values
                    for req in range(batch)
                ]
            )
        else:
            # Both directions of overlap in each plane, no in-place forward
            # or reverse scalar copy can preserve all of these sources.
            owners = torch.arange(128).div(4, rounding_mode="floor").expand(batch, -1) + 48
        prefix = torch.stack([torch.bincount(row, minlength=128).cumsum(0) for row in owners])
        ends = prefix.to(device=device, dtype=torch.int32)
        parents = owners.to(device=device, dtype=torch.int32)
        expected = bits.gather(3, owners[None, None, :, :, None, None, None].expand_as(bits))

        with monkeypatch.context() as native:
            native.setitem(vars(envs), "VLLM_ENABLE_V1_MULTIPROCESSING", True)
            bank.storage.view(torch.int16).copy_(bits)
            reorder_xllm_suffix(bank, parents, ends, decode_step=0)
            assert torch.equal(bank.storage.view(torch.int16).cpu(), expected)

        assert _can_reorder_first_slot(bank, ends, 0)
        bank.storage.view(torch.int16).copy_(bits)
        reorder_xllm_suffix(bank, parents, ends, decode_step=0)
        assert bank.storage.data_ptr() == address
        assert torch.equal(bank.storage.view(torch.int16).cpu(), expected)
