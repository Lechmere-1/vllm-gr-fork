# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Bit-exact joint-history packing and fixed-address restores on Ascend."""

from collections.abc import Callable
from typing import TypeVar

import pytest
import torch

_Test = TypeVar("_Test", bound=Callable[..., None])
_inference_mode: Callable[[], Callable[[_Test], _Test]] = torch.inference_mode
_parametrize: Callable[..., Callable[[_Test], _Test]] = pytest.mark.parametrize

pytestmark = [pytest.mark.l2, pytest.mark.npu_test]


def _require_npu() -> None:
    pytest.importorskip("torch_npu")
    if not torch.npu.is_available():
        pytest.skip("Ascend NPU is unavailable")


@_parametrize("dtype", [torch.bfloat16, torch.float32])
@_parametrize(
    "size, mode, fused",
    [
        (4095, "mixed", False),
        (4097, "mixed", False),
        (4096, "same", True),
        (6144, "wide", True),
        (8192, "rare", True),
        (65536, "mixed", True),
    ],
)
@_inference_mode()
def test_joint_words_match_reference(dtype: torch.dtype, size: int, mode: str, fused: bool) -> None:
    _require_npu()
    from vllm_gr.platforms.npu.qwen3_5.history_delta import Difference

    # Sweep every high word including signed zeros, infinities and NaN payloads.
    i = torch.arange(size, dtype=torch.int32)
    high = i - 32768
    changes = torch.tensor(
        [-32768, -128, -127, -8, -7, 0, 7, 8, 127, 128, 32767], dtype=torch.int32
    )
    shift = (
        changes[i % len(changes)] if mode == "mixed" else {"same": 0, "wide": 8, "rare": -128}[mode]
    )
    other = ((high + shift + 32768) & 65535) - 32768
    if dtype == torch.float32:
        magnitude = high & 32767
        lo = torch.where((magnitude == 0) | (magnitude == 0x7F80), 0, i & 65535)
        changed = lo if mode == "same" else lo ^ 65535
        if mode == "mixed":
            changed = torch.where(i % 5 == 0, changed, lo)
        source = high * 65536 + lo
        target = other * 65536 + changed
    else:
        source = high.short()
        target = other.short()
    reference = Difference.encode(source.view(dtype), target.view(dtype), sparse_prefix=2048)
    base = source.to("npu").view(dtype)
    branch = target.to("npu").view(dtype)
    packed = Difference.encode(base, branch, joint=True, sparse_prefix=2048)
    assert packed.fused is fused
    assert packed.nbytes == reference.nbytes
    for attr in ("high", "overflow", "repair", "low", "changed"):
        expected, actual = getattr(reference, attr), getattr(packed, attr)
        if expected is None:
            assert actual is None
        else:
            assert actual.dtype == expected.dtype
            assert torch.equal(actual.cpu(), expected), attr
    word = source.dtype
    assert torch.equal(branch.view(word).cpu(), target)
    branch.view(word).zero_()  # The next replay may overwrite this export.
    out = torch.empty_like(base)
    packed.apply(base, out)
    assert torch.equal(out.view(word).cpu(), target)
    assert torch.equal(base.view(word).cpu(), source)
    if fused:
        with pytest.raises(ValueError, match="packed history buffers"):
            packed.apply(base[:-1], out[:-1])


@_inference_mode()
def test_joint_restore_keeps_graph_bindings() -> None:
    _require_npu()
    from vllm_gr.platforms.npu.qwen3_5.history_delta import HistoryDelta
    from vllm_gr.platforms.npu.qwen3_5.joint_history import HistoryFork
    from vllm_gr.platforms.npu.qwen3_5.user_cache import (
        GraphHistory,
        History,
        HybridUserCache,
    )
    from vllm_gr.user_kv import UserKVRef, history_token_digest

    def make_history(value: int) -> History:
        ref = UserKVRef("user", "v1", 1024, history_token_digest(range(1024)), "populate")
        conv = torch.full((1, 2048), value, dtype=torch.bfloat16, device="npu")
        matrix = torch.full((1, 16, 16, 16), value + 0.25, device="npu", dtype=torch.float32)
        kv = torch.full((1024, 8), value, dtype=torch.bfloat16)
        kv[:128].zero_()
        gdn = {"a": (torch.zeros_like(conv), torch.zeros_like(matrix)), "b": (conv, matrix)}
        return History(ref, 1088, gdn, {"full": (kv.to("npu"), (-kv).to("npu"))})

    def tensors(history: History | GraphHistory) -> tuple[torch.Tensor, ...]:
        return (*history.gdn["a"], *history.gdn["b"], *history.gqa["full"])

    exported = make_history(0)
    cache = HybridUserCache()
    cache.fork = HistoryFork(frozenset())
    base = cache.stage(exported.ref, None, 1088, exported.gdn, exported.gqa)
    assert base.packed_recurrent is not None
    assert base.packed_recurrent.data_ptr() == base.gdn["b"][1].data_ptr()
    assert base.nbytes == exported.nbytes
    exported.gdn["b"][1].zero_()
    assert torch.all(base.gdn["b"][1] == 0.25)
    slot = GraphHistory.prepare(None, base)
    addresses = [x.data_ptr() for x in tensors(slot)]
    for version in (1, -2, 3):
        target = make_history(version)
        delta = HistoryDelta.encode(base, target.gdn, target.gqa, shared_rows=128)
        assert delta.recurrent.fused and delta.short.fused
        slot.refresh(base, delta)
        for actual, expected in zip(tensors(slot), tensors(target), strict=True):
            assert torch.equal(actual.view(torch.int16).cpu(), expected.view(torch.int16).cpu())
        assert [x.data_ptr() for x in tensors(slot)] == addresses


@_inference_mode()
def test_failed_codec_probe_keeps_reference_format(monkeypatch: pytest.MonkeyPatch) -> None:
    _require_npu()
    from vllm_gr.platforms.npu.ops import qwen35_history
    from vllm_gr.platforms.npu.qwen3_5.history_delta import Difference

    base = torch.zeros(4096, dtype=torch.bfloat16, device="npu")
    assert qwen35_history.warmup(base.device)
    monkeypatch.setattr(qwen35_history, "warmup", lambda _: False)
    target = torch.ones_like(base)
    packed = Difference.encode(base, target, joint=True)
    assert not packed.fused
    out = torch.empty_like(base)
    packed.apply(base, out)
    assert torch.equal(out.view(torch.int16).cpu(), target.view(torch.int16).cpu())
