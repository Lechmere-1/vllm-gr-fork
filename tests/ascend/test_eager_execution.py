# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Host numerical and native-frame contract tests; NPU operators are test doubles."""

from __future__ import annotations

import importlib
import sys
from array import array
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from types import ModuleType, SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch

from tests.helpers.attention_reference import dense_attention_reference
from vllm_ascend_native.worker.input_batch import (
    RequestState,
    prepare_input_batch,
)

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


@pytest.mark.parametrize("total", [8191, 8192, 8193])  # type: ignore[misc]
def test_long_prefill_vectors_match_logical_tokens_and_physical_slots(total: int) -> None:
    # The native TokenBuffer exposes an int32 buffer. Exercise plain lists too.
    start = 137
    fresh = list(range(1001))
    prompt = list(range(start + total - len(fresh)))
    pages = list(range(127, 0, -2))
    hit = new_request("hit", prompt, start, pages)
    hit.prefill_token_ids = array("i", prompt)
    head = list(range(0, 16, 2))
    frame_in = frame(
        new=[hit, new_request("fresh", fresh, 0, head)],
        counts={"fresh": len(fresh), "hit": len(prompt) - start},
    )
    states, batch = prepare_input_batch({}, frame_in, {}, block_size=128, num_blocks=128)
    expected_ids = fresh + prompt[start:]
    expected_pos = list(range(len(fresh))) + list(range(start, len(prompt)))
    expected_slots = [
        blocks[pos // 128] * 128 + pos % 128
        for blocks, positions in ((head, range(len(fresh))), (pages, range(start, len(prompt))))
        for pos in positions
    ]
    fresh[0] = hit.prefill_token_ids[start] = -1
    assert batch.req_ids == ("fresh", "hit")
    assert batch.query_start_loc == (0, len(fresh), total)
    assert batch.logits_indices == (len(fresh) - 1, total - 1)
    assert batch.seq_lens == (len(fresh), len(prompt))
    assert batch.block_tables == (tuple(head), tuple(pages[: (len(prompt) + 127) // 128]))
    assert states["hit"] == RequestState(len(prompt), len(prompt), tuple(pages))
    for actual, expected, dtype in (
        (batch.token_ids, expected_ids, np.int64),
        (batch.positions, expected_pos, np.int64),
        (batch.slot_mapping, expected_slots, np.int32),
    ):
        if total < 8192:
            assert isinstance(actual, tuple)
        else:
            assert isinstance(actual, np.ndarray)
            assert actual.dtype == dtype and actual.flags.c_contiguous
        np.testing.assert_array_equal(actual, expected)


def test_mixed_frame_keeps_decode_tokens_on_tuple_path() -> None:
    cached = SimpleNamespace(req_ids=["decode"], num_computed_tokens=[3], new_block_ids=[None])
    prompt = list(range(8192))
    scheduled = frame(
        new=[new_request("new", prompt, 0, list(range(64)))],
        cached=cached,
        counts={"decode": 1, "new": len(prompt)},
    )
    states, batch = prepare_input_batch(
        {"decode": RequestState(3, 3, (64,))},
        scheduled,
        {"decode": 42},
        block_size=128,
        num_blocks=65,
    )
    assert states["decode"] == RequestState(3, 4, (64,))
    assert isinstance(batch.token_ids, tuple)
    assert batch.token_ids == (42, *prompt)
    assert batch.positions == (3, *prompt)
    assert batch.slot_mapping == (8195, *prompt)
    assert batch.logits_indices == (0, 8192)


def test_long_prefill_rejects_inconsistent_total_and_invalid_page() -> None:
    request = new_request("a", list(range(8192)), 0, list(range(64)))
    scheduled = frame(new=[request], counts={"a": 8192})
    scheduled.total_num_scheduled_tokens += 1
    with pytest.raises(ValueError, match="scheduled token count"):
        prepare_input_batch({}, scheduled, {}, block_size=128, num_blocks=64)
    scheduled.total_num_scheduled_tokens -= 1
    request.block_ids[0][-1] = 64
    with pytest.raises(ValueError, match="Invalid KV block ID"):
        prepare_input_batch({}, scheduled, {}, block_size=128, num_blocks=64)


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
    """Stub upstream type shells and implement the public NPU ops in Torch."""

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
    class AttentionSpec:
        block_size: int = 128
        num_kv_heads: int = 8
        head_size: int = 128
        head_size_v: int = 128
        dtype: torch.dtype = torch.bfloat16
        cache_role: str | None = None
        tokens_per_state: int = 1
        kv_quant_mode: int = 0
        num_head_slots: int | None = None
        state_content_bytes: int | None = None
        padding: int = 0

        @property
        def page_size_bytes(self) -> int:
            return (
                2 * self.block_size * self.num_kv_heads * self.head_size * int(self.dtype.itemsize)
                + self.padding
            )

    module(
        "vllm.v1.kv_cache_interface",
        AttentionSpec=AttentionSpec,
        KVQuantMode=SimpleNamespace(NONE=0),
    )
    manager = object()
    module("vllm.v1.core.single_type_kv_cache_manager", FullAttentionManager=manager)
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

    def fia_v2(
        query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, **kwargs: Any
    ) -> tuple[torch.Tensor, None]:
        assert kwargs["input_layout"] == "TND"
        assert kwargs["sparse_mode"] == 3 and kwargs["atten_mask"].shape == (2048, 2048)
        assert kwargs["softmax_scale"] == 128**-0.5
        rows = []
        start = 0
        for end, length, pages in zip(
            kwargs["actual_seq_qlen"],
            kwargs["actual_seq_kvlen"],
            kwargs["block_table"],
            strict=True,
        ):
            shape = (-1, kwargs["num_key_value_heads"], query.shape[-1])
            k = key[pages.long()].reshape(shape)[:length]
            v = value[pages.long()].reshape(shape)[:length]
            rows.append(oracle(query[start:end], k, v))
            start = end
        calls.append((kwargs["actual_seq_qlen"], kwargs["actual_seq_kvlen"]))
        return torch.cat(rows).to(query.dtype), None

    module(
        "torch_npu",
        npu_scatter_pa_kv_cache=scatter,
        npu_fused_infer_attention_score=fia,
        npu_fused_infer_attention_score_v2=fia_v2,
    )
    native_modules = (
        "vllm_ascend_native.attention.metadata",
        "vllm_ascend_native.attention.backend",
        "vllm_ascend_native.attention.kv_cache",
        "vllm_ascend_native.worker.model_runner",
    )
    for module_path in native_modules:
        parent, _, name = module_path.rpartition(".")
        package = importlib.import_module(parent)
        monkeypatch.delitem(sys.modules, module_path, raising=False)
        monkeypatch.delattr(package, name, raising=False)
    attn = importlib.import_module("vllm_ascend_native.attention.backend")
    cache_module = importlib.import_module("vllm_ascend_native.attention.kv_cache")
    runner_module = importlib.import_module("vllm_ascend_native.worker.model_runner")
    yield SimpleNamespace(
        attn=attn,
        metadata=importlib.import_module("vllm_ascend_native.attention.metadata"),
        cache=cache_module,
        runner=runner_module,
        spec=AttentionSpec,
        manager=manager,
        calls=calls,
        module=module,
    )
    for module_path in native_modules:
        parent, _, name = module_path.rpartition(".")
        package = importlib.import_module(parent)
        sys.modules.pop(module_path, None)
        if hasattr(package, name):
            delattr(package, name)


def cache_plan(native: SimpleNamespace, specs: dict[str, Any], blocks: int) -> SimpleNamespace:
    page = next(iter(specs.values())).page_size_bytes
    group = SimpleNamespace(
        kv_cache_specs=specs,
        layer_names=list(specs),
        manager_cls=native.manager,
        host_resident=False,
        block_size=128,
    )
    tensor = SimpleNamespace(
        layers=list(specs),
        size=blocks * page * len(specs),
        layer_stride=blocks * page,
        block_stride=page,
        host_resident=False,
        offset=0,
    )
    return SimpleNamespace(
        num_blocks=blocks,
        kv_cache_layout="LBNHC",
        kv_cache_groups=[group],
        kv_cache_tensors=[tensor],
    )


def make_cache(native: SimpleNamespace, dtype: torch.dtype = torch.bfloat16) -> Any:
    config = cache_plan(native, {"layer": native.spec(dtype=dtype)}, 6)
    return native.cache.PagedKVCache(config, torch.device("cpu"))


@pytest.mark.parametrize(  # type: ignore[misc]
    "changes,mixed",
    [
        ({"dtype": torch.float16}, True),
        ({"num_kv_heads": 4}, True),
        ({"head_size_v": 64}, True),
        ({"head_size_v": 64}, False),
        ({"dtype": torch.float32}, False),
        ({"padding": 128}, False),
        ({"block_size": 64}, False),
        ({"tokens_per_state": 2}, False),
        ({"kv_quant_mode": 1}, False),
    ],
)
def test_rejects_invalid_or_mixed_layer_pages(
    native_attention: SimpleNamespace, changes: dict[str, Any], mixed: bool
) -> None:
    native = native_attention
    changed = native.spec(**changes)
    first = native.spec() if mixed else changed
    plan = cache_plan(native, {"a": first, "b": changed}, 3)
    with pytest.raises(NotImplementedError):
        native.cache.PagedKVCache(plan, torch.device("cpu"))


@pytest.mark.parametrize(  # type: ignore[misc]
    "target,field,value",
    [
        ("plan", "kv_cache_layout", "LBHNC"),
        ("group", "kv_cache_specs", {}),
        ("group", "block_size", 64),
        ("group", "manager_cls", object),
        ("group", "host_resident", True),
        ("tensor", "size", 1),
        ("tensor", "layer_stride", 1),
        ("tensor", "block_stride", 1),
        ("tensor", "layers", ["a"]),
        ("tensor", "offset", 1),
    ],
)
def test_bad_plan_rejected_before_allocation(
    native_attention: SimpleNamespace,
    target: str,
    field: str,
    value: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    native = native_attention
    plan = cache_plan(native, {"a": native.spec(), "b": native.spec()}, 3)
    objects = {"plan": plan, "group": plan.kv_cache_groups[0], "tensor": plan.kv_cache_tensors[0]}
    setattr(objects[target], field, value)
    monkeypatch.setattr(torch, "zeros", lambda *a, **kw: pytest.fail("allocated before validation"))
    with pytest.raises(NotImplementedError):
        native.cache.PagedKVCache(plan, torch.device("cpu"))


@pytest.mark.parametrize("compact", [False, True])  # type: ignore[misc]
@pytest.mark.parametrize("scheduled,expected", [(None, 8192), (4096, 4096)])  # type: ignore[misc]
def test_reload_checks_eager_prefill_before_publishing(
    native_attention: SimpleNamespace, compact: bool, scheduled: int | None, expected: int
) -> None:
    import weakref
    from contextlib import nullcontext
    from unittest.mock import Mock

    from vllm_gr.config import GRConfig
    from vllm_gr.constraints.versioned_table import VersionedConstraintTable
    from vllm_gr.platforms.npu.gr.beam.warmup import validate_constraint_activation

    native_attention.module("vllm.config", set_current_vllm_config=lambda _: nullcontext())
    config = SimpleNamespace(
        scheduler_config=SimpleNamespace(
            max_num_seqs=1, max_num_batched_tokens=8320, max_num_scheduled_tokens=scheduled
        ),
        model_config=SimpleNamespace(max_model_len=8195),
    )
    from vllm_gr.platforms.npu.gr.beam import provider

    runner = native_attention.runner.AscendModelRunner(
        config, torch.device("cpu"), beam_provider=provider
    )
    runner._weights_valid = True
    runner._causal_mask = torch.empty(0)
    runner.synchronize = Mock()
    runner.graph_manager = Mock()
    runner.beam_execution = SimpleNamespace(
        session=object(), gr_config=GRConfig(beam_max_width=4), suffix_memory_budget=Mock()
    )
    storage: Any = None

    def forward(ids: torch.Tensor, positions: torch.Tensor, metadata: Any) -> torch.Tensor:
        nonlocal storage
        assert metadata.slot_mapping is None and metadata.block_table is None
        assert len(ids) == len(positions) == expected
        hidden = torch.zeros(len(ids), 2048, dtype=torch.bfloat16)
        storage = weakref.ref(hidden)
        return hidden

    def project(rows: torch.Tensor, step: int = 0) -> None:
        assert step == 0 and rows.shape == (1, 2048)
        assert storage() is not None and storage().nbytes == expected * 2048 * 2
        raise torch.OutOfMemoryError("prefill headroom")

    runner._forward_hidden = forward
    runner.model = SimpleNamespace(compute_logits=project)
    info = SimpleNamespace(table_metadata=SimpleNamespace(trie_count=1))
    initial = SimpleNamespace(info=info, close=Mock())
    candidate = SimpleNamespace(
        info=info,
        stage_projection=SimpleNamespace(compute_logits=project) if compact else None,
        close=Mock(),
    )
    tables = VersionedConstraintTable(
        initial,
        loader=lambda _: candidate,
        validate_activation=lambda backends: validate_constraint_activation(runner, backends),
    )
    version, leased = tables.acquire()
    with pytest.raises(torch.OutOfMemoryError, match="prefill headroom"):
        tables.reload("next", "v2")
    assert tables.version == version and tables.current is leased is initial
    runner.graph_manager.replay.assert_not_called()
    candidate.close.assert_called_once()
    initial.close.assert_not_called()
    tables.release(version)
    tables.close()


def test_reload_checks_eager_decode_before_publishing(
    native_attention: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    import weakref
    from contextlib import nullcontext
    from unittest.mock import Mock

    from vllm_gr.constraints.versioned_table import VersionedConstraintTable
    from vllm_gr.platforms.npu.gr.beam import warmup

    native_attention.module("vllm.config", set_current_vllm_config=lambda _: nullcontext())
    config = SimpleNamespace(model_config=SimpleNamespace(max_model_len=512))
    from vllm_gr.platforms.npu.gr.beam import provider

    runner = native_attention.runner.AscendModelRunner(
        config, torch.device("cpu"), beam_provider=provider
    )
    runner._weights_valid = True
    runner.synchronize = Mock()
    runner.profile_constraint_prefill = Mock()
    monkeypatch.setattr(warmup, "_profile_constraint_selection", Mock())
    paged = torch.full((2, 2, 128, 1, 128), 2.0, dtype=torch.bfloat16)
    runner.kv_cache = SimpleNamespace(caches={"a": paged, "b": paged}, block_size=128)
    runner.graph_manager = Mock()
    live = torch.ones(8192, dtype=torch.uint8)
    runner.graph_manager.decode_bank.side_effect = lambda b, w, h: live if w == 128 else None
    shapes = {
        (0, 1): (SimpleNamespace(width=1, selection=()),),
        (1, 1): (
            SimpleNamespace(width=128, selection=()),
            SimpleNamespace(width=127, selection=()),
        ),
        (2, 1): (SimpleNamespace(width=127, selection=(262144, 8, 262144)),),
    }
    budget = SimpleNamespace(scratch=live, shapes=shapes, history=2)
    runner.beam_execution = SimpleNamespace(session=object(), suffix_memory_budget=lambda: budget)
    allocations: list[Any] = []
    empty = torch.empty

    def allocate(*args: Any, **kwargs: Any) -> torch.Tensor:
        buf = empty(*args, **kwargs)
        if buf.dtype == torch.uint8:
            allocations.append(weakref.ref(buf))
        return buf

    steps: list[int] = []

    def forward(ids: torch.Tensor, positions: torch.Tensor, metadata: Any) -> torch.Tensor:
        step = metadata.decode_step
        steps.append(step)
        assert len(ids) == 127 and positions.tolist() == [509 + step] * 127
        assert metadata.prefix_lens.tolist() == [509] and metadata.block_table.tolist() == [[0] * 4]
        key, value = metadata.suffix_caches["a"]
        assert key is metadata.suffix_caches["b"][0]
        assert key.shape == value.shape == (1, 127, 1, 2, 128)
        assert not key.any() and not value.any()
        key.fill_(7)
        if step == 1:
            assert [ref().nbytes for ref in allocations if ref() is not None] == [262144, 8, 262144]
            raise torch.OutOfMemoryError("decode headroom")
        return torch.zeros(len(ids), 128)

    monkeypatch.setattr(torch, "empty", allocate)
    runner._forward_hidden = forward
    info = SimpleNamespace(table_metadata=SimpleNamespace(trie_count=1))
    initial = SimpleNamespace(info=info, close=Mock())
    candidate = SimpleNamespace(info=info, close=Mock())
    tables = VersionedConstraintTable(
        initial,
        loader=lambda _: candidate,
        validate_activation=lambda backends: warmup.validate_constraint_activation(
            runner, backends
        ),
    )
    version, leased = tables.acquire()
    with pytest.raises(torch.OutOfMemoryError, match="decode headroom"):
        tables.reload("next", "v2")
    assert steps == [0, 1]
    assert torch.all(paged == 2) and torch.all(live == 1)
    assert tables.version == version and tables.current is leased is initial
    runner.graph_manager.replay.assert_not_called()
    candidate.close.assert_called_once()
    initial.close.assert_not_called()
    tables.release(version)
    tables.close()


def test_runner_collects_only_owned_layer_configs(native_attention: SimpleNamespace) -> None:
    native = native_attention
    config = SimpleNamespace()
    layer = SimpleNamespace(
        kv_sharing_target_layer_name=None,
        get_kv_cache_config=lambda cfg: "raw",
        get_attn_backend=lambda: "backend",
    )
    layers = {
        "owned": layer,
        "shared": SimpleNamespace(kv_sharing_target_layer_name="owned"),
        "empty": SimpleNamespace(
            kv_sharing_target_layer_name=None, get_kv_cache_config=lambda cfg: None
        ),
    }
    native.module("vllm.config", get_layers_from_vllm_config=lambda cfg, cls: layers)
    native.module("vllm.model_executor.layers.attention_layer_base", AttentionLayerBase=object)
    native.module("vllm.v1.worker.utils", customize_layer_config=lambda *args: args)
    runner = native.runner.AscendModelRunner(config, torch.device("cpu"))
    assert runner.get_kv_cache_layer_configs() == {"owned": ("backend", "raw", "owned")}


def oracle(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    expected, _ = dense_attention_reference(q, k, v, scale=128**-0.5)
    return expected


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])  # type: ignore[misc]
def test_fresh_batched_prefill_selects_layout_by_dtype(
    native_attention: SimpleNamespace, dtype: torch.dtype
) -> None:
    native = native_attention
    cache = make_cache(native, dtype).caches["layer"]
    gen = torch.Generator().manual_seed(123)
    q = torch.randn((5, 16, 128), generator=gen).to(dtype)
    k = torch.randn((5, 8, 128), generator=gen).to(dtype)
    v = torch.randn((5, 8, 128), generator=gen).to(dtype)
    table = torch.tensor([[2], [0]], dtype=torch.int32)
    mask = native.metadata.create_causal_mask(torch.device("cpu"))
    metadata = native.metadata.AscendAttentionMetadata(
        (0, 3, 5), (3, 2), table, torch.tensor([256, 257, 258, 0, 1], dtype=torch.int32), mask
    )

    impl = native.attn.AscendAttentionImpl(16, 128, 128**-0.5, 8)
    out = torch.empty_like(q)
    assert impl.forward(None, q, k, v, cache, metadata, out) is out
    if dtype == torch.float16:
        assert native.calls == [([3, 5], [3, 2])]
    else:
        assert native.calls == [(3, 3), (2, 2)]
    expected = torch.cat([oracle(q[:3], k[:3], v[:3]), oracle(q[3:], k[3:], v[3:])])
    torch.testing.assert_close(out, expected.to(dtype), atol=0, rtol=0)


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
    metadata = native.metadata.AscendAttentionMetadata(
        (0, 3, 5),
        (131, 2),
        torch.tensor([[2, 0], [1, 0]], dtype=torch.int32),
        torch.tensor([0, 1, 2, 128, 129], dtype=torch.int32),
        native.metadata.create_causal_mask(torch.device("cpu")),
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
    if dtype == torch.float16:
        assert native.calls == [([3, 5], [131, 2])]
    else:
        assert native.calls == [(3, 131), (2, 2)]
    # Decode from that same cached request, with one query at absolute position 131.
    dq, dk, dv = q[:1], k[:1], v[:1]
    metadata = native.metadata.AscendAttentionMetadata(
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


@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])  # type: ignore[misc]
def test_upload_ints_at_bulk_threshold(
    native_attention: SimpleNamespace, dtype: torch.dtype
) -> None:
    runner = native_attention.runner.AscendModelRunner(SimpleNamespace(), torch.device("cpu"))
    for size in (8191, 8192, 8193):
        values = tuple(range(-1, size - 1))
        actual = runner._upload_ints(values, dtype)
        torch.testing.assert_close(actual, torch.tensor(values, dtype=dtype))


def test_upload_ints_rejects_int32_overflow(native_attention: SimpleNamespace) -> None:
    runner = native_attention.runner.AscendModelRunner(SimpleNamespace(), torch.device("cpu"))
    for values in ((2**31,), (-(2**31) - 1,)):
        with pytest.raises(RuntimeError, match="overflow"):
            runner._upload_ints(values, torch.int32)
    # int64 inputs still upload large values unchanged.
    expected = torch.tensor([2**31], dtype=torch.int64)
    torch.testing.assert_close(runner._upload_ints((2**31,), torch.int64), expected)


def test_upload_ints_short_tuple_avoids_torch_tensor(
    native_attention: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    runner = native_attention.runner.AscendModelRunner(SimpleNamespace(), torch.device("cpu"))
    values = tuple(range(256))

    def fail(*args: object, **kwargs: object) -> torch.Tensor:
        raise AssertionError("tuple upload must not allocate through torch.tensor")

    with monkeypatch.context() as patch:
        patch.setattr(torch, "tensor", fail)
        actual = runner._upload_ints(values, torch.int32)
    assert actual.dtype == torch.int32
    torch.testing.assert_close(actual, torch.tensor(values, dtype=torch.int32))


def test_bulk_prefill_upload_reuses_host_arrays(native_attention: SimpleNamespace) -> None:
    runner = native_attention.runner.AscendModelRunner(SimpleNamespace(), torch.device("cpu"))
    for dtype in (np.int64, np.int32):
        values = np.arange(10240, dtype=dtype)
        expected = torch.from_numpy(values)
        actual = runner._upload_ints(values, expected.dtype)
        assert actual.data_ptr() == expected.data_ptr()
        torch.testing.assert_close(actual, expected)


def test_packed_prefill_preserves_native_pages_and_logical_indices(
    native_attention: SimpleNamespace,
) -> None:
    runner = native_attention.runner.AscendModelRunner(SimpleNamespace(), torch.device("cpu"))
    # One cached page, unequal table widths, an odd slot count and reversed
    # logical request order exercise every boundary in the packed upload.
    _, batch = prepare_input_batch(
        {},
        frame(
            new=[new_request("a", list(range(130)), 128, [5, 2]), new_request("b", [42], 0, [3])],
            counts={"a": 2, "b": 1},
        ),
        {},
        block_size=128,
        num_blocks=6,
    )
    tensors = runner._upload_batch(batch, (2, 1))
    expected = (
        torch.tensor([128, 129, 42]),
        torch.tensor([128, 129, 0]),
        torch.tensor([2, 1]),
        torch.tensor([256, 257, 384], dtype=torch.int32),
        torch.tensor([[5, 2], [3, 0]], dtype=torch.int32),
    )
    torch.testing.assert_close(tensors, expected)
    assert len({t.untyped_storage().data_ptr() for t in tensors}) == 1
    assert all(t.is_contiguous() for t in tensors)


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


@pytest.mark.parametrize("zero,src,dst", [(2, 0, 1), (0, -1, 1), (0, 1, 2)])  # type: ignore[misc]
def test_scheduler_cannot_address_extra_pages(
    native_attention: SimpleNamespace, zero: int, src: int, dst: int
) -> None:
    native = native_attention
    plan = cache_plan(native, {"a": native.spec(), "b": native.spec()}, 2)
    cache = native.cache.PagedKVCache(plan, torch.device("cpu"), extra_blocks=1)
    assert cache.num_blocks == 2
    for tensor in cache.caches.values():
        assert tensor.shape[1] == 3
        tensor.fill_(1)
    copy = SimpleNamespace(src_block_id=src, dst_block_id=dst)
    with pytest.raises(ValueError, match="logical block range"):
        cache.apply_scheduler_updates(frame(zero=[zero], copies=[copy]))
    for tensor in cache.caches.values():
        assert torch.all(tensor == 1)


def test_unpaged_attention_requires_equal_lengths(native_attention: SimpleNamespace) -> None:
    native = native_attention
    q = torch.zeros((1, 16, 128))
    k = v = torch.zeros((1, 8, 128))
    impl = native.attn.AscendAttentionImpl(16, 128, 128**-0.5, 8)
    metadata = native.metadata.AscendAttentionMetadata((0, 1), (2,), None, None)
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
    config = cache_plan(native, {"first": native.spec(), "second": native.spec()}, 2)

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
    for cache in (first.kv_cache, second.kv_cache):
        assert cache.shape == (2, 2, 128, 8, 128)
        assert cache.is_contiguous()
    assert first.kv_cache.data_ptr() != second.kv_cache.data_ptr()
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
    build_native = native.metadata.AscendMetadataBuilder.build_native

    def build(*args: Any) -> Any:
        metadata = build_native(*args)
        built.append(metadata)
        return metadata

    monkeypatch.setattr(native.metadata.AscendMetadataBuilder, "build_native", staticmethod(build))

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


@pytest.mark.l1  # type: ignore[misc]
def test_zero_block_plan_requires_private_profiling_pages(
    native_attention: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    native = native_attention
    plan = cache_plan(native, {"layer": native.spec()}, 3)
    plan.num_blocks = 0
    device = torch.device("cpu")
    with monkeypatch.context() as patch:
        patch.setattr(torch, "zeros", lambda *a, **kw: pytest.fail("allocated before validation"))
        with pytest.raises(ValueError, match="KV profiling"):
            native.cache.PagedKVCache(plan, device, extra_blocks=1)
        plan.kv_cache_tensors = []
        with pytest.raises(ValueError, match="KV profiling"):
            native.cache.PagedKVCache(plan, device)
    cache = native.cache.PagedKVCache(plan, device, extra_blocks=1)
    assert cache.num_blocks == 0 and cache.caches["layer"].shape[1] == 1


@pytest.mark.parametrize("replay", [False, True])  # type: ignore[misc]
@pytest.mark.parametrize("hybrid", [False, True])  # type: ignore[misc]
def test_beam_forward_replay_and_eager_parity(
    native_attention: SimpleNamespace, hybrid: bool, replay: bool
) -> None:
    from contextlib import nullcontext
    from unittest.mock import Mock

    from vllm_gr.platforms.npu.gr.beam.base import BeamStagePlan
    from vllm_gr.platforms.npu.gr.beam.hybrid_runner import HybridModelRunner

    native_attention.module(
        "vllm.config",
        CUDAGraphMode=SimpleNamespace(NONE=None),
        set_current_vllm_config=lambda _: nullcontext(),
    )
    native_attention.module(
        "vllm.forward_context", set_forward_context=lambda *a, **kw: nullcontext()
    )
    cls = HybridModelRunner if hybrid else native_attention.runner.AscendModelRunner
    runner: Any = cls(SimpleNamespace(), torch.device("cpu"))
    runner._weights_valid = True
    runner.beam_execution = SimpleNamespace(session=object())
    runner.kv_cache = SimpleNamespace(caches={})
    hidden = torch.tensor([[2.0], [3.0]])
    model = Mock(return_value=hidden)
    runner.model = model
    model.compute_logits.side_effect = lambda rows: 2 * rows
    runner.graph_manager = Mock()
    runner.graph_manager.replay.return_value = hidden if replay else None
    ids, positions = torch.tensor([5, 6]), torch.tensor([1, 2])
    state = Mock()
    state.forward_hidden.return_value = hidden
    metadata = (
        BeamStagePlan(Mock(), ids, None, "test", state, positions)
        if hybrid
        else SimpleNamespace(slot_mapping=None)
    )
    logits = runner._forward(ids, positions, None, metadata)
    assert torch.equal(logits, 2 * hidden)
    graph_ids, graph_pos, _ = runner.graph_manager.replay.call_args.args
    assert graph_ids.dtype == (torch.int32 if hybrid else torch.long)
    assert graph_pos.dtype == torch.long
    assert model.call_count == int(not hybrid and not replay)
    if hybrid and not replay:
        state.bind.assert_called_once_with(graph_pos, None)
        state.forward_hidden.assert_called_once_with(model, graph_ids, graph_pos)
    else:
        state.bind.assert_not_called()
        state.forward_hidden.assert_not_called()

    last = runner._forward((5, 6), (1, 2), (1,), metadata, logits_projection=lambda rows: rows + 1)
    assert torch.equal(last, hidden[1:] + 1)
    runner.graph_manager.replay.return_value = None
    with pytest.raises(RuntimeError, match="live FULL" if hybrid else "live xllm"):
        runner._forward(ids, positions, None, metadata, require_full_decode=True)
    with pytest.raises(RuntimeError, match="live FULL" if hybrid else "live exact TND"):
        runner._forward(ids, positions, None, metadata, user_kv_prefill=object())
