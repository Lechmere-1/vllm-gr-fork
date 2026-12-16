# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Host numerical and native-frame contract tests; NPU operators are test doubles."""

from __future__ import annotations

import importlib
import sys
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from types import ModuleType, SimpleNamespace
from typing import Any

import pytest
import torch
from torch.nn import functional as F

from vllm_gr.platforms.npu.input_batch import RequestState, prepare_input_batch

pytestmark = [pytest.mark.l1, pytest.mark.cpu_test]


def frame(
    *,
    new: tuple[Any, ...] | list[Any] = (),
    cached: Any = None,
    counts: dict[str, int] | None = None,
    finished: Sequence[str] = (),
    zero: list[int] | None = None,
    copies: list[SimpleNamespace] | None = None,
) -> SimpleNamespace:
    counts = counts or {}
    return SimpleNamespace(
        scheduled_new_reqs=list(new),
        scheduled_cached_reqs=cached
        or SimpleNamespace(
            req_ids=[],
            new_token_ids=[],
            new_block_ids=[],
            num_computed_tokens=[],
            num_output_tokens=[],
        ),
        num_scheduled_tokens=counts,
        total_num_scheduled_tokens=sum(counts.values()),
        finished_req_ids=set(finished),
        new_block_ids_to_zero=zero,
        kv_cache_block_copies=copies,
    )


def new_request(req_id: str, prompt: list[int], start: int, blocks: list[int]) -> SimpleNamespace:
    return SimpleNamespace(
        req_id=req_id,
        prefill_token_ids=prompt,
        prompt_token_ids=prompt,
        num_computed_tokens=start,
        block_ids=(blocks,),
        replay_start=0,
    )


def test_v2_input_prefill_hit_and_decode_ids() -> None:
    prompt = list(range(257))
    prefill = frame(
        new=[new_request("hit", prompt, 256, [3, 1, 5, 6]), new_request("fresh", [8, 9], 0, [2])],
        counts={"fresh": 2, "hit": 1},
    )
    states, batch = prepare_input_batch({}, prefill, {}, block_size=128, num_blocks=8)
    assert batch.req_ids == ("fresh", "hit")
    assert batch.token_ids == (8, 9, 256)
    assert batch.positions == (0, 1, 256)
    assert batch.slot_mapping == (256, 257, 640)
    assert batch.query_start_loc == (0, 2, 3)
    assert batch.seq_lens == (2, 257)
    assert batch.logits_indices == (1, 2)
    assert batch.block_tables == ((2,), (3, 1, 5))
    assert states["hit"].block_ids == (3, 1, 5, 6)  # native lookahead reservation
    cached = SimpleNamespace(
        req_ids=["hit"],
        new_token_ids=[],
        new_block_ids=[None],
        num_computed_tokens=[257],
        num_output_tokens=[1],
    )
    decode = frame(cached=cached, counts={"hit": 1}, finished=["fresh"])
    states, batch = prepare_input_batch(states, decode, {"hit": 42}, block_size=128, num_blocks=8)
    assert batch.token_ids == (42,)
    assert batch.positions == (257,)
    assert batch.slot_mapping == (641,)
    assert states == {"hit": RequestState(257, 258, (3, 1, 5, 6))}


def test_partial_prefix_hit_writes_only_uncached_suffix() -> None:
    prompt = list(range(260))
    output = frame(new=[new_request("partial", prompt, 128, [4, 0, 2])], counts={"partial": 132})
    _, batch = prepare_input_batch({}, output, {}, block_size=128, num_blocks=5)
    assert batch.token_ids == tuple(prompt[128:])
    assert batch.positions == tuple(range(128, 260))
    assert batch.slot_mapping == tuple(range(128)) + tuple(range(256, 260))
    assert batch.logits_indices == (131,)


@pytest.mark.parametrize("start", [0, 1, 127, 128, 129, 257])  # type: ignore[misc]
def test_prefill_slots_follow_physical_pages_from_cached_offset(start: int) -> None:
    prompt = list(range(258))
    pages = [4, 0, 2]
    output = frame(
        new=[new_request("partial", prompt, start, pages), new_request("fresh", [8, 9], 0, [3])],
        counts={"fresh": 2, "partial": len(prompt) - start},
    )
    _, batch = prepare_input_batch({}, output, {}, block_size=128, num_blocks=5)
    expected = tuple(pages[pos // 128] * 128 + pos % 128 for pos in range(start, len(prompt)))
    assert batch.slot_mapping == (384, 385) + expected
    assert batch.token_ids == (8, 9, *prompt[start:])


def test_complete_prefill_is_required() -> None:
    output = frame(new=[new_request("chunk", [1, 2, 3], 0, [0])], counts={"chunk": 2})
    with pytest.raises(ValueError, match="complete uncached prompt"):
        prepare_input_batch({}, output, {}, block_size=128, num_blocks=2)


@pytest.fixture  # type: ignore[misc]
def native_attention(monkeypatch: pytest.MonkeyPatch) -> Iterator[SimpleNamespace]:
    """Stub upstream type shells and implement the two public NPU ops in Torch."""

    def module(name: str, **attrs: Any) -> ModuleType:
        result = ModuleType(name)
        result.__dict__.update(attrs)
        monkeypatch.setitem(sys.modules, name, result)
        return result

    class GenericBase:
        @classmethod
        def __class_getitem__(cls, item: Any) -> type[GenericBase]:
            return cls

    module(
        "vllm.v1.attention.backend",
        AttentionBackend=object,
        AttentionImpl=GenericBase,
        AttentionMetadata=object,
        AttentionMetadataBuilder=GenericBase,
        AttentionType=SimpleNamespace(DECODER="decoder"),
    )
    module("vllm.v1.attention.backends.registry", register_backend=lambda name: lambda cls: cls)
    module("vllm.v1.kv_cache_layout", KVCacheLayout=SimpleNamespace(LBNHC="LBNHC"))

    @dataclass
    class FullAttentionSpec:
        block_size: int = 128
        num_kv_heads: int = 8
        head_size: int = 128
        head_size_v: int = 128
        dtype: torch.dtype = torch.bfloat16

        @property
        def page_size_bytes(self) -> int:
            return 2 * self.block_size * self.num_kv_heads * self.head_size * 2

    module("vllm.v1.kv_cache_interface", FullAttentionSpec=FullAttentionSpec)
    calls = []

    def scatter(
        *,
        key: torch.Tensor,
        value: torch.Tensor,
        key_cache: torch.Tensor,
        value_cache: torch.Tensor,
        slot_mapping: torch.Tensor,
        cache_mode: str,
    ) -> None:
        assert cache_mode == "Norm"
        assert slot_mapping.dtype == torch.int32
        assert key_cache.is_contiguous() and value_cache.is_contiguous()
        for i, slot in enumerate(slot_mapping.tolist()):
            block, offset = divmod(slot, key_cache.shape[1])
            key_cache[block, offset].copy_(key[i])
            value_cache[block, offset].copy_(value[i])

    def fia(
        q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, **kwargs: Any
    ) -> tuple[torch.Tensor, None]:
        assert kwargs["input_layout"] == "BNSD"
        seq_len = kwargs["actual_seq_lengths_kv"][0]
        query_len = kwargs["actual_seq_lengths"][0]
        assert q.shape == (1, kwargs["num_heads"], query_len, q.shape[-1])
        if "block_table" in kwargs:
            blocks = kwargs["block_table"].flatten()
            h = kwargs["num_key_value_heads"]
            d = q.shape[-1]
            k = k[blocks.long()].reshape(-1, h, d)[:seq_len].transpose(0, 1).unsqueeze(0)
            v = v[blocks.long()].reshape(-1, h, d)[:seq_len].transpose(0, 1).unsqueeze(0)
        ratio = q.shape[1] // k.shape[1]
        k, v = k.repeat_interleave(ratio, 1), v.repeat_interleave(ratio, 1)
        scores = torch.matmul(q.float(), k.float().transpose(-1, -2)) * kwargs["scale"]
        if query_len > 1:
            assert kwargs["sparse_mode"] == 3
            assert kwargs["atten_mask"].shape == (2048, 2048)
            absolute = torch.arange(seq_len - query_len, seq_len)
            banned = torch.arange(seq_len)[None, :] > absolute[:, None]
            scores.masked_fill_(banned, float("-inf"))
        else:
            assert kwargs["sparse_mode"] == 0 and "atten_mask" not in kwargs
        calls.append((query_len, seq_len))
        return torch.matmul(scores.softmax(-1), v.float()).to(q.dtype), None

    module("torch_npu", npu_scatter_pa_kv_cache=scatter, npu_fused_infer_attention_score=fia)
    package = importlib.import_module("vllm_gr.platforms.npu")
    for name in ("attention", "kv_cache", "model_runner"):
        monkeypatch.delitem(sys.modules, f"vllm_gr.platforms.npu.{name}", raising=False)
        monkeypatch.delattr(package, name, raising=False)
    attn = importlib.import_module("vllm_gr.platforms.npu.attention")
    cache_module = importlib.import_module("vllm_gr.platforms.npu.kv_cache")
    runner_module = importlib.import_module("vllm_gr.platforms.npu.model_runner")
    yield SimpleNamespace(
        attn=attn,
        cache=cache_module,
        runner=runner_module,
        spec=FullAttentionSpec,
        calls=calls,
        module=module,
    )
    for name in ("attention", "kv_cache", "model_runner"):
        sys.modules.pop(f"vllm_gr.platforms.npu.{name}", None)
        if hasattr(package, name):
            delattr(package, name)


def make_cache(native: SimpleNamespace, dtype: torch.dtype = torch.bfloat16) -> Any:
    spec = native.spec(dtype=dtype)
    config = SimpleNamespace(
        num_blocks=6,
        kv_cache_groups=[SimpleNamespace(kv_cache_spec=spec, layer_names=["layer"])],
        kv_cache_tensors=[SimpleNamespace(size=6 * spec.page_size_bytes)],
    )
    return native.cache.PagedKVCache(config, torch.device("cpu"))


def oracle(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    q_len = q.shape[0]
    seq_len = k.shape[0]
    q = q.transpose(0, 1).unsqueeze(0).float()
    ratio = q.shape[1] // k.shape[1]
    k = k.transpose(0, 1).unsqueeze(0).repeat_interleave(ratio, 1).float()
    v = v.transpose(0, 1).unsqueeze(0).repeat_interleave(ratio, 1).float()
    allowed = torch.arange(seq_len)[None, :] <= torch.arange(seq_len - q_len, seq_len)[:, None]
    return (
        F.scaled_dot_product_attention(q, k, v, attn_mask=allowed, scale=128**-0.5)
        .squeeze(0)
        .transpose(0, 1)
    )


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])  # type: ignore[misc]
def test_paged_fia_prefix_suffix_and_mixed_batch(
    native_attention: SimpleNamespace, dtype: torch.dtype
) -> None:
    native = native_attention
    cache = make_cache(native, dtype).caches["layer"]
    gen = torch.Generator().manual_seed(123)
    prefix_k = torch.randn((128, 8, 128), generator=gen).to(dtype)
    prefix_v = torch.randn((128, 8, 128), generator=gen).to(dtype)
    cache[0, 2].copy_(prefix_k)
    cache[1, 2].copy_(prefix_v)
    q = torch.randn((5, 16, 128), generator=gen).to(dtype)
    k = torch.randn((5, 8, 128), generator=gen).to(dtype)
    v = torch.randn((5, 8, 128), generator=gen).to(dtype)
    metadata = native.attn.AscendAttentionMetadata(
        (0, 3, 5),
        (131, 2),
        torch.tensor([[2, 0], [1, 0]], dtype=torch.int32),
        torch.tensor([0, 1, 2, 128, 129], dtype=torch.int32),
        native.attn.create_causal_mask(torch.device("cpu")),
    )
    impl = native.attn.AscendAttentionImpl(16, 128, 128**-0.5, 8)
    out = torch.empty_like(q)
    returned = impl.forward(None, q, k, v, cache, metadata, out)
    assert returned is out
    torch.testing.assert_close(
        out[:3].float(),
        oracle(q[:3], torch.cat((prefix_k, k[:3])), torch.cat((prefix_v, v[:3]))),
        atol=0.02,
        rtol=0.02,
    )
    torch.testing.assert_close(out[3:].float(), oracle(q[3:], k[3:], v[3:]), atol=0.02, rtol=0.02)
    torch.testing.assert_close(cache[0, 2], prefix_k)
    torch.testing.assert_close(cache[1, 2], prefix_v)
    torch.testing.assert_close(cache[0, 0, :3], k[:3])
    assert native.calls == [(3, 131), (2, 2)]
    # Decode from that same cached request, with one query at absolute position 131.
    dq, dk, dv = q[:1], k[:1], v[:1]
    metadata = native.attn.AscendAttentionMetadata(
        (0, 1),
        (132,),
        torch.tensor([[2, 0]], dtype=torch.int32),
        torch.tensor([3], dtype=torch.int32),
    )
    decode = impl.forward(None, dq, dk, dv, cache, metadata, torch.empty_like(dq))
    torch.testing.assert_close(
        decode.float(),
        oracle(dq, torch.cat((prefix_k, k[:3], dk)), torch.cat((prefix_v, v[:3], dv))),
        atol=0.02,
        rtol=0.02,
    )
    assert native.calls[-1] == (1, 132)


def test_native_kv_zero_and_copy_on_write(native_attention: SimpleNamespace) -> None:
    cache = make_cache(native_attention)
    tensor = cache.caches["layer"]
    tensor[:, 1].fill_(1)
    tensor[:, 2].fill_(2)
    tensor[:, 3].fill_(3)
    tensor[:, 4].fill_(4)
    cache.apply_scheduler_updates(
        frame(
            zero=[3, 4],
            copies=[
                SimpleNamespace(src_block_id=1, dst_block_id=2),
                SimpleNamespace(src_block_id=2, dst_block_id=3),
            ],
        )
    )
    assert torch.all(tensor[:, 1] == 1)
    assert torch.all(tensor[:, 2] == 1)
    assert torch.all(tensor[:, 3] == 2)
    assert torch.all(tensor[:, 4] == 0)


def test_unpaged_attention_requires_equal_lengths(native_attention: SimpleNamespace) -> None:
    native = native_attention
    q = torch.zeros((1, 16, 128))
    k = v = torch.zeros((1, 8, 128))
    impl = native.attn.AscendAttentionImpl(16, 128, 128**-0.5, 8)
    metadata = native.attn.AscendAttentionMetadata((0, 1), (2,), None, None)
    with pytest.raises(ValueError, match="equal query and KV lengths"):
        impl.forward(None, q, k, v, torch.empty(0), metadata, torch.empty_like(q))
    assert not native.calls


def test_common_metadata_builder_is_unsupported(native_attention: SimpleNamespace) -> None:
    builder_cls = native_attention.attn.AscendAttentionBackend.get_builder_cls()
    builder = object.__new__(builder_cls)
    with pytest.raises(NotImplementedError, match="exact host lengths"):
        builder.build(0, SimpleNamespace())


@pytest.mark.parametrize("replace_layer", [False, True])  # type: ignore[misc]
def test_runner_shutdown_unbinds_present_cache_layers(
    native_attention: SimpleNamespace, replace_layer: bool
) -> None:
    native = native_attention
    spec = native.spec()
    config = SimpleNamespace(
        num_blocks=2,
        kv_cache_groups=[SimpleNamespace(kv_cache_spec=spec, layer_names=["first", "second"])],
        kv_cache_tensors=[
            SimpleNamespace(size=2 * spec.page_size_bytes),
            SimpleNamespace(size=2 * spec.page_size_bytes),
        ],
    )

    class Layer:
        def bind_kv_cache(self, cache: torch.Tensor) -> None:
            self.kv_cache = cache

    first, second = Layer(), Layer()
    unrelated = Layer()
    context = {"first": first, "second": second, "unrelated": unrelated}

    def bind(caches: dict[str, torch.Tensor], layers: dict[str, Layer]) -> None:
        for name, cache in caches.items():
            layers[name].bind_kv_cache(cache)

    native.module("vllm.v1.worker.utils", bind_kv_cache_to_layers=bind)
    runner = native.runner.AscendModelRunner(
        SimpleNamespace(compilation_config=SimpleNamespace(static_forward_context=context)),
        torch.device("cpu"),
    )
    runner._registered_layers.update(first=first, second=second)
    runner.initialize_kv_cache(config)
    assert first.kv_cache.numel() > 0 and second.kv_cache.numel() > 0
    if replace_layer:
        context["first"] = unrelated
    else:
        del context["first"]
    runner.shutdown()
    assert runner.kv_cache is None
    assert first.kv_cache.numel() == 0 and second.kv_cache.numel() == 0
    assert context == (
        {"first": unrelated, "unrelated": unrelated} if replace_layer else {"unrelated": unrelated}
    )
    assert not hasattr(unrelated, "kv_cache")
    runner.shutdown()


@pytest.mark.parametrize("logical_order", [None, ("a", "b"), ("b", "a")])  # type: ignore[misc]
def test_runner_preserves_order_and_explicit_logits_boundary(
    native_attention: SimpleNamespace,
    logical_order: tuple[str, ...],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    native = native_attention
    observed = {}
    built = []
    build_native = native.attn.AscendMetadataBuilder.build_native

    def build(*args: Any) -> Any:
        metadata = build_native(*args)
        built.append(metadata)
        return metadata

    monkeypatch.setattr(native.attn.AscendMetadataBuilder, "build_native", staticmethod(build))

    @contextmanager
    def current(*args: Any, **kwargs: Any) -> Iterator[None]:
        yield

    @contextmanager
    def forward_context(metadata: Any, config: Any, **kwargs: Any) -> Iterator[None]:
        observed.update(metadata)
        yield

    native.module(
        "vllm.config", CUDAGraphMode=SimpleNamespace(NONE=0), set_current_vllm_config=current
    )
    native.module("vllm.forward_context", set_forward_context=forward_context)
    runner = native.runner.AscendModelRunner(SimpleNamespace(), torch.device("cpu"))
    runner.kv_cache = make_cache(native)

    class Model:
        def __call__(
            self, *, input_ids: torch.Tensor, positions: torch.Tensor, **kwargs: Any
        ) -> torch.Tensor:
            self.hidden = torch.stack((input_ids, positions), dim=1).float()
            return self.hidden

        def compute_logits(self, hidden: torch.Tensor) -> torch.Tensor:
            self.selected = hidden
            return hidden + 1

    runner.model = Model()
    runner._weights_valid = True  # The fixture substitutes the loaded model.
    first = frame(
        new=[new_request("a", [5, 6, 7], 0, [2]), new_request("b", [8], 0, [1])],
        counts={"b": 1, "a": 3},
    )
    result = runner.execute_step(first, decode_token_ids={}, output_request_ids=logical_order)
    assert result.req_ids == (logical_order or ("b", "a"))
    expected = [[9.0, 1.0], [8.0, 3.0]]
    if logical_order == ("a", "b"):
        expected.reverse()
    torch.testing.assert_close(result.logits, torch.tensor(expected))
    assert len(built) == 1 and observed["layer"] is built[0]
    assert built[0].query_start_loc == (0, 1, 4) and built[0].seq_lens == (1, 3)
    assert observed["layer"].slot_mapping.tolist() == [128, 256, 257, 258]
    assert observed["layer"].causal_mask is runner._mask()
    # A full-row Decode must send the original hidden tensor into the head.
    logits = runner._forward((7, 8), torch.tensor([3, 2]), (0, 1), observed["layer"])
    assert runner.model.selected is runner.model.hidden
    torch.testing.assert_close(logits, torch.tensor([[8.0, 4.0], [9.0, 3.0]]))
    retire = runner.execute_step(frame(finished=("a", "b")), decode_token_ids={})
    assert retire.req_ids == () and retire.logits is None and not runner.requests


@pytest.mark.parametrize(  # type: ignore[misc]
    "logical_order,error,match",
    [
        (("a",), ValueError, "permutation"),
        (("a", "a"), ValueError, "permutation"),
        (("a", "unknown"), ValueError, "permutation"),
        (("a", "b"), RuntimeError, "Model weights are invalid"),
    ],
)
def test_invalid_step_fails_before_cache_update(
    native_attention: SimpleNamespace,
    logical_order: tuple[str, ...],
    error: type[Exception],
    match: str,
) -> None:
    runner = native_attention.runner.AscendModelRunner(SimpleNamespace(), torch.device("cpu"))
    runner.kv_cache = make_cache(native_attention)
    cached = runner.kv_cache.caches["layer"]
    cached[:, 2].fill_(1)
    first = frame(
        new=[new_request("a", [5, 6, 7], 0, [2]), new_request("b", [8], 0, [1])],
        counts={"b": 1, "a": 3},
        zero=[2],
    )
    with pytest.raises(error, match=match):
        runner.execute_step(first, decode_token_ids={}, output_request_ids=logical_order)
    assert torch.all(cached[:, 2] == 1)
    assert not runner.requests
