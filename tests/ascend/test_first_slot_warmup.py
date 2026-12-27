# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Graph-bank warmup and grouped Beam selection with sparse real winners."""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import pytest
import torch

from vllm_gr.config import GRConfig
from vllm_gr.config.models import DeploymentOptions
from vllm_gr.platforms.npu.beam_state import BeamState, PackedSuffixKV
from vllm_gr.platforms.npu.ops.xllm_beam import (
    _can_reorder_first_slot,
    reorder_xllm_suffix,
    select_xllm_beams,
    warmup_first_slot_reorder,
)

pytestmark = [pytest.mark.l2, pytest.mark.npu_test]


@pytest.fixture  # type: ignore[misc]
def device(monkeypatch: pytest.MonkeyPatch) -> torch.device:
    pytest.importorskip("torch_npu")
    from vllm import envs

    from vllm_gr.platforms.npu.soc import is_a2_soc

    if not torch.npu.is_available() or not is_a2_soc(torch.npu.get_soc_version()):
        pytest.skip("Requires an Ascend A2 NPU")
    monkeypatch.setitem(vars(envs), "VLLM_ENABLE_V1_MULTIPROCESSING", False)
    return torch.device("npu:0")


def _fixed_config() -> GRConfig:
    return GRConfig(
        beam_graph_enabled=True,
        deployment=DeploymentOptions(beam_width=(128,) * 3, candidate_width=(128,) * 3),
    )


@pytest.mark.parametrize("offline_beam", [False, True])  # type: ignore[misc]
def test_decode_warms_exact_bank_before_capture(
    device: torch.device, monkeypatch: pytest.MonkeyPatch, offline_beam: bool
) -> None:
    from vllm_gr.platforms.npu.acl_graph import AscendGraphManager
    from vllm_gr.platforms.npu.ops import first_slot_kv

    manager: Any = AscendGraphManager.__new__(AscendGraphManager)
    manager.gr = _fixed_config()
    manager.offline_beam = offline_beam
    manager.device = device
    manager.steps = manager.cols = 2
    manager.decode = {}
    cache = torch.zeros((2, 1, 128, 8, 128), dtype=torch.bfloat16, device=device)
    manager.runner = SimpleNamespace(
        kv_cache=SimpleNamespace(caches={"a": cache}),
        vllm_config=SimpleNamespace(model_config=SimpleNamespace(max_model_len=2048)),
    )
    launch = Mock(wraps=first_slot_kv.reorder_first_slot)
    monkeypatch.setattr(first_slot_kv, "reorder_first_slot", launch)

    def capture(entry: Any, metadata: Any) -> None:
        if not offline_beam:
            assert not entry.suffix_bank.first_slot_layout
            assert not entry.suffix_bank.first_slot_ready
            assert torch.equal(metadata.beam_slots.cpu(), torch.arange(2, dtype=torch.int32))
            launch.assert_not_called()
            return
        assert entry.suffix_bank.first_slot_layout
        assert torch.equal(metadata.beam_slots.cpu(), torch.arange(2, dtype=torch.int32))
        assert entry.suffix_bank.first_slot_ready
        launch.assert_called_once()

    manager._capture = capture
    manager._capture_decode(2, 128)
    if not offline_beam:
        launch.assert_not_called()
        return
    bank = manager.decode[(2, 128)].suffix_bank
    warmup_first_slot_reorder(bank, manager.gr)
    launch.assert_called_once()
    storage, prefix = launch.call_args.args
    assert storage is bank.storage
    assert prefix.dtype == torch.int32 and prefix.is_contiguous()
    assert torch.equal(prefix.cpu(), torch.arange(1, 129, dtype=torch.int32).expand(2, -1))
    assert torch.count_nonzero(storage.cpu()).item() == 0


def test_only_successfully_warmed_banks_use_first_slot(
    device: torch.device, monkeypatch: pytest.MonkeyPatch
) -> None:
    from vllm_gr.platforms.npu.ops import first_slot_kv

    bank = PackedSuffixKV(("a",), 2, 128, 8, 2, 128, device=device, dtype=torch.bfloat16)
    gr = _fixed_config()
    launch = Mock(side_effect=RuntimeError("compile failed"))
    monkeypatch.setattr(first_slot_kv, "reorder_first_slot", launch)
    # Fresh eager banks have the same geometry, but no startup compile.
    warmup_first_slot_reorder(bank, gr)
    bank.configure_first_slot_reorder()
    fixed = (128,) * 3
    for cfg in (
        replace(gr, beam_graph_enabled=False),
        replace(gr, npu_xllm_beam_decision=False),
        replace(gr, deployment=replace(gr.deployment, result_width=32)),
        GRConfig(
            beam_graph_enabled=True,
            deployment=DeploymentOptions(beam_width=(128, 64, 128), candidate_width=fixed),
        ),
        GRConfig(
            beam_graph_enabled=True,
            deployment=DeploymentOptions(beam_width=fixed, candidate_width=(128, 4, 128)),
        ),
    ):
        warmup_first_slot_reorder(bank, cfg)
        assert not bank.first_slot_ready
    launch.assert_not_called()
    with pytest.raises(RuntimeError, match="compile failed"):
        warmup_first_slot_reorder(bank, gr)
    assert not bank.first_slot_ready
    assert not _can_reorder_first_slot(
        bank, torch.ones((2, 128), device=device, dtype=torch.int32), 0
    )


def test_real_sparse_group_reorders_physical_parents(device: torch.device) -> None:
    # The second request has only two legal children. Do not derive the
    # physical grouping by sorting masked logical winners or their scores.
    batch, width = 2, 128
    rows = batch * width
    previous = BeamState(
        torch.arange(rows, dtype=torch.int32, device=device).reshape(batch, width, 1),
        torch.zeros(batch, width, dtype=torch.float32, device=device),
        None,
        torch.ones(batch, width, dtype=torch.bool, device=device),
    )
    tokens = torch.arange(rows * width, dtype=torch.int32).reshape(rows, width)
    scores = -(tokens.float().remainder(width) * width + torch.arange(rows)[:, None]) / 1024
    valid = torch.ones_like(tokens, dtype=torch.bool)
    valid[width:] = False
    valid[width + 73, :2] = True
    state, parents, prefix = select_xllm_beams(
        previous,
        tokens.to(device),
        scores.to(device),
        valid.to(device),
        is_last=False,
        track_parents=False,
    )
    assert prefix is not None
    mask = state.valid_mask.cpu()
    assert mask.sum(1).tolist() == [width, 2]
    ends = prefix.cpu()
    assert ends[:, -1].tolist() == [width, width]
    assert torch.all(ends[:, 1:] >= ends[:, :-1])
    lanes = torch.arange(width, dtype=torch.int32).expand(batch, -1).contiguous()
    owners = torch.searchsorted(ends, lanes, right=True)
    assert torch.equal(owners[mask], parents.cpu()[mask].long())

    bank = PackedSuffixKV(("a", "b"), batch, width, 8, 2, 128, device=device, dtype=torch.bfloat16)
    bits = torch.randint(
        0,
        0x7F80,
        bank.storage.shape,
        dtype=torch.int16,
        generator=torch.Generator().manual_seed(52),
    )
    bits[..., 1, :].zero_()
    expected = bits.gather(3, owners[None, None, :, :, None, None, None].expand_as(bits))
    raw = bank.storage.view(torch.int16)
    raw.copy_(bits)
    assert not _can_reorder_first_slot(bank, prefix, 0)
    reorder_xllm_suffix(bank, parents, prefix, 0)
    assert torch.equal(raw.cpu(), expected)
    raw.copy_(bits)
    bank.configure_first_slot_reorder()
    warmup_first_slot_reorder(bank, _fixed_config())
    assert torch.equal(raw.cpu(), bits)
    assert _can_reorder_first_slot(bank, prefix, 0)
    reorder_xllm_suffix(bank, parents, prefix, 0)
    assert torch.equal(raw.cpu(), expected)


def test_fast_path_preserves_distinct_second_slot_bits(
    device: torch.device, monkeypatch: pytest.MonkeyPatch
) -> None:
    from vllm_gr.platforms.npu.ops import first_slot_kv

    bank = PackedSuffixKV(("a",), 1, 128, 8, 2, 128, device=device, dtype=torch.bfloat16)
    bank.configure_first_slot_reorder()
    warmup_first_slot_reorder(bank, _fixed_config())
    launch = Mock(wraps=first_slot_kv.reorder_first_slot)
    monkeypatch.setattr(first_slot_kv, "reorder_first_slot", launch)

    # Distinct per-beam sentinels expose an accidental full two-slot gather.
    bits = torch.empty(bank.storage.shape, dtype=torch.int16)
    lanes = torch.arange(128, dtype=torch.int16).reshape(1, 1, 1, 128, 1, 1)
    bits[..., 0, :].copy_(lanes + 0x3F80)
    bits[..., 1, :].copy_(lanes + 0x4000)
    bank.storage.view(torch.int16).copy_(bits)
    parents = torch.arange(128) // 4 + 48
    prefix = torch.bincount(parents, minlength=128).cumsum(0).reshape(1, 128)
    x = parents.reshape(1, 128).to(device=device, dtype=torch.int32)
    reorder_xllm_suffix(bank, x, prefix.to(device=device, dtype=torch.int32), decode_step=0)
    launch.assert_called_once()
    actual = bank.storage.view(torch.int16).cpu()
    assert torch.equal(actual[..., 0, :], bits[..., 0, :].index_select(3, parents))
    assert torch.equal(actual[..., 1, :], bits[..., 1, :])
