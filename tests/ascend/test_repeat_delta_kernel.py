# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Device contracts for raw-word history corrections."""

from types import SimpleNamespace
from unittest.mock import Mock, patch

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
    assert packed.nbytes >= packed.offsets.nbytes + packed.payload.nbytes
    assert packed.nbytes % 512 == 0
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
    assert same is not None and same.nbytes == 1024
    layer[:, 3].fill_(1)
    same.restore(cache, key, 3)
    assert not layer[:, 3].view(torch.int16).cpu().any()
    layer[:, 3].fill_(1)
    assert encode(cache, key, 3, layer[:, 3].nbytes - 1) is None


def test_only_deferred_device_allocation_oom_bypasses_encoding() -> None:
    pytest.importorskip("torch_npu")
    from vllm_gr.platforms.npu.ops.repeat_delta_kernel import _encode_tiles

    layout = SimpleNamespace(
        ids=torch.zeros(1, device="npu"), blocks=(0,), tiles_per_page=1, run=Mock()
    )
    lengths = torch.tensor([512], dtype=torch.int32).numpy()
    staging = torch.empty(2, dtype=torch.int32, pin_memory=True)
    # Older torch-npu allocators raise a plain RuntimeError for the offsets.
    oom = RuntimeError("NPU out of memory. Tried to allocate 512 bytes")
    with patch.object(torch, "empty", side_effect=[staging, oom]):
        assert _encode_tiles(layout, lengths, 4096, deferred=True) is None
    with patch.object(torch, "empty", side_effect=[staging, oom]):
        with pytest.raises(RuntimeError, match="NPU out of memory"):
            _encode_tiles(layout, lengths, 4096)
    with patch.object(torch, "empty", side_effect=[staging, RuntimeError("bad device")]):
        with pytest.raises(RuntimeError, match="bad device"):
            _encode_tiles(layout, lengths, 4096, deferred=True)
    layout.run.assert_not_called()
    layout.run.side_effect = torch.OutOfMemoryError("kernel launch")
    with pytest.raises(torch.OutOfMemoryError, match="kernel launch"):
        _encode_tiles(layout, lengths, 4096, deferred=True)


def test_deferred_fill_is_exact_and_published_once_after_fence() -> None:
    pytest.importorskip("torch_npu")
    from vllm_gr.platforms.npu.repeat_delta import RepeatDeltas, _allocation_bytes, _Key

    device = torch.device("npu")
    cache = SimpleNamespace(device=device, num_blocks=3, block_size=128, caches={})
    for i in range(3):
        cache.caches[i] = torch.zeros((2, 6, 128, 1, 128), dtype=torch.bfloat16, device=device)
    store = RepeatDeltas(2**20, 1, 2)
    store.warmup(cache)
    key = _Key(1, 300, 400, (2, 0))
    gen = torch.Generator().manual_seed(1901)
    refs = []
    reserved = store.activation_reserve_bytes(cache)
    fill = store.stage(cache, key)
    staging = (fill.counts, fill.layout.ids, fill.layout.ptrs)
    assert reserved >= store.budget + sum(_allocation_bytes(t.nbytes) for t in staging)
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


@pytest.mark.parametrize("pages", [8191, 8192, 8193])  # type: ignore[misc]
def test_warmup_at_layer_index_limit(pages: int) -> None:
    pytest.importorskip("torch_npu")
    from vllm_gr.platforms.npu.ops.repeat_delta_kernel import _Layout
    from vllm_gr.platforms.npu.repeat_delta import RepeatDeltas

    # Preserve the real layer geometry without allocating a 32 GiB pool.
    layer = torch.empty((2, pages, 128, 8, 128), dtype=torch.bfloat16, device="meta")
    cache = SimpleNamespace(
        device=torch.device("npu"), num_blocks=pages - 2, caches=dict.fromkeys(range(8), layer)
    )
    with patch.object(_Layout, "run") as launch:
        RepeatDeltas(1 << 20, 1, 1).warmup(cache)
        assert [call.args[0] for call in launch.call_args_list] == (
            [0, 1, 2] if pages == 8191 else []
        )
        # A malformed private page must still fail even on an oversized pool.
        with pytest.raises(ValueError, match="page layout"):
            RepeatDeltas(1 << 20, 2, 1).warmup(cache)


def test_small_packed_entries_fit_the_reserved_npu_memory() -> None:
    pytest.importorskip("torch_npu")
    from vllm_gr.platforms.npu.ops.repeat_delta_kernel import Packed, encode
    from vllm_gr.platforms.npu.repeat_delta import RepeatDeltas, _Key

    device = torch.device("npu")
    cache = SimpleNamespace(device=device, num_blocks=1, caches={})
    for i in range(4):
        cache.caches[i] = torch.zeros((2, 3, 128, 1, 128), dtype=torch.bfloat16, device=device)
    # One changed tile with a single escape. Two independent allocations
    # of 260 and 1,056 bytes consume 512 and 1,536 bytes respectively.
    cache.caches[0][0, 2, 0, 0, 0] = 1
    key = _Key(0, 144, 256, (0,))
    assert encode(cache, key, 2, 2047) is None
    packed = encode(cache, key, 2, 2048)
    assert packed is not None and packed.nbytes == 2048
    assert (packed.offsets.nbytes, packed.payload.nbytes) == (260, 1056)

    store = RepeatDeltas(1 << 20, 1, 1)
    torch.npu.synchronize()
    before = torch.npu.memory_stats(device)["allocated_bytes.all.current"]
    for serial in range(513):
        store.publish(
            _Key(serial, 144, 256, (0,)),
            Packed(packed.offsets.clone(), packed.payload.clone(), 0),
        )
    torch.npu.synchronize()
    used = torch.npu.memory_stats(device)["allocated_bytes.all.current"] - before
    assert key not in store.entries and len(store.entries) == 512 and store.evictions == 1
    assert store.nbytes == store.budget
    assert 0 < used <= store.reserved_bytes(65536, 4)


def test_large_packed_entries_fit_the_reserved_npu_memory() -> None:
    pytest.importorskip("torch_npu")
    from vllm_gr.platforms.npu.ops.repeat_delta_kernel import Packed
    from vllm_gr.platforms.npu.repeat_delta import RepeatDeltas, _Key

    device = torch.device("npu")
    mib = 1 << 20
    store = RepeatDeltas(256 * mib, page_offset=1, pages=1)
    # One page with 32 layers, 8 KV heads and head size 128 gives 4,096
    # tiles. At 896 escapes per tile the payload occupies exactly 11 MiB.
    for serial in range(23):
        store.publish(
            _Key(serial, 144, 256, (0,)),
            Packed(
                torch.empty(4097, dtype=torch.int32, device=device),
                torch.empty(11 * mib // 2, dtype=torch.int16, device=device),
                0,
            ),
        )
    assert len(store.entries) == 21 and store.evictions == 2
    assert store.nbytes <= store.budget
    torch.npu.synchronize()
    before = torch.npu.memory_stats(device)["allocated_bytes.all.current"]
    charged = store.nbytes
    store.clear()
    torch.npu.synchronize()
    resident = before - torch.npu.memory_stats(device)["allocated_bytes.all.current"]
    assert 0 < resident <= charged <= store.reserved_bytes(524288, 32)
