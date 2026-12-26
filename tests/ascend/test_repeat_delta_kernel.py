# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Device contracts for raw-word history corrections."""

from types import SimpleNamespace

import pytest
import torch

pytestmark = [pytest.mark.l2, pytest.mark.npu_test]


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])  # type: ignore[misc]
def test_history_delta_round_trip(dtype: torch.dtype) -> None:
    pytest.importorskip("torch_npu")
    from vllm_gr.platforms.npu.ops.repeat_delta_kernel import encode, warmup

    device = torch.device("npu")
    gen = torch.Generator().manual_seed(431)
    # Non-monotonic physical IDs, a fully shared first page, an unchanged
    # tile, and escapes at both ends of tiles and across the sign boundary.
    key = SimpleNamespace(blocks=(2, 0, 1))
    shape = (2, 7, 128, 1, 128)
    cache = SimpleNamespace(device=device, num_blocks=3, caches={})
    originals = []
    targets = []
    for layer_id in range(3):
        src = torch.randint(-32768, 32768, shape, dtype=torch.int16, generator=gen)
        target = src[:, list(key.blocks)].clone()
        y = target[:, 1:].flatten(2)
        y.add_(torch.randint(-8, 9, y.shape, dtype=torch.int16, generator=gen))
        y[0, 0, :2048] = src[0, 0].flatten()[:2048]
        y[1, 1, :2048] = torch.arange(2048, dtype=torch.int16)
        y[0, 1, :6] = torch.tensor([0, -32768, 32767, -1, 0x7FC1, 1], dtype=torch.int16)
        y[1, 0, -1] = -32768
        src[:, 4:7] = target
        cache.caches[layer_id] = src.to(device).view(dtype)
        originals.append(src[:, :3].clone())
        targets.append(target)
    warmup(cache, 4)
    for i, layer in cache.caches.items():
        layer[:, 4:7].view(torch.int16).copy_(targets[i].to(device))
    packed = encode(cache, key, 4, 2**22)
    assert packed is not None and packed.shared == 1
    assert packed.nbytes == packed.offsets.nbytes + packed.payload.nbytes
    assert encode(cache, key, 4, packed.nbytes - 1) is None
    for layer in cache.caches.values():
        layer[:, 4:7].zero_()
    packed.restore(cache, key, 4)
    for i, layer in cache.caches.items():
        words = layer.view(torch.int16).cpu()
        assert torch.equal(words[:, :3], originals[i])
        assert torch.equal(words[:, 5:7], targets[i][:, 1:])
        assert not words[:, 4].any()


def test_history_delta_rejects_invalid_source() -> None:
    pytest.importorskip("torch_npu")
    from vllm_gr.platforms.npu.ops.repeat_delta_kernel import encode

    device = torch.device("npu")
    layer = torch.zeros((2, 4, 128, 1, 128), dtype=torch.bfloat16, device=device)
    cache = SimpleNamespace(device=device, num_blocks=2, caches={0: layer})
    with pytest.raises(ValueError, match="page layout"):
        encode(cache, SimpleNamespace(blocks=(2,)), 3, 8192)
    key = SimpleNamespace(blocks=(1,))
    same = encode(cache, key, 3, 8192)
    assert same is not None and same.nbytes < 128
    layer[:, 3].fill_(1)
    same.restore(cache, key, 3)
    assert not layer[:, 3].view(torch.int16).cpu().any()
    layer[:, 3].fill_(1)
    assert encode(cache, key, 3, layer[:, 3].nbytes - 1) is None


def test_deferred_fill_is_exact_and_published_once_after_fence() -> None:
    pytest.importorskip("torch_npu")
    from vllm_gr.platforms.npu.repeat_delta import RepeatDeltas, _Key

    device = torch.device("npu")
    cache = SimpleNamespace(device=device, num_blocks=3, block_size=128, caches={})
    for i in range(3):
        cache.caches[i] = torch.zeros((2, 6, 128, 1, 128), dtype=torch.bfloat16, device=device)
    store = RepeatDeltas(2**20, 1, 2)
    store.warmup(cache)
    key = _Key(1, 300, 400, (2, 0))
    gen = torch.Generator().manual_seed(1901)
    refs = []
    fill = store.stage(cache, key)
    for layer in cache.caches.values():
        raw = torch.randint(-100, 101, (2, 2, 128, 1, 128), dtype=torch.int16, generator=gen)
        layer[:, :3].zero_()
        raw[:, 0].zero_()
        raw[:, 1, :32].fill_(7)
        raw[:, 1, 32:64].fill_(-7)
        refs.append(raw)
        layer[:, 4:].view(torch.int16).copy_(raw.to(device))
    fill.start()
    fill.finish()
    fill.finish()
    assert not store.entries and store.fills == 0
    serving = torch.npu.current_stream(device)
    serving.synchronize()
    fill.publish()
    fill.publish()
    assert store.fills == 1 and store.entries[key].shared == 1
    assert store.nbytes == sum(entry.nbytes for entry in store.entries.values())
    for layer in cache.caches.values():
        layer[:, 4:].zero_()
    store.entries[key].restore(cache, key, 4)
    for layer, expected in zip(cache.caches.values(), refs, strict=True):
        assert torch.equal(layer[:, 4:].view(torch.int16).cpu(), expected)
