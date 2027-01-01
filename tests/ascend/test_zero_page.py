# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Read-only page ownership and paged TND graph replay on Ascend."""

from __future__ import annotations

from contextlib import nullcontext
from dataclasses import replace
from itertools import accumulate
from types import SimpleNamespace as NS
from typing import Any
from unittest.mock import Mock

import pytest
import torch


def _manager(m: Any, device: torch.device, blocks: int, protected: bool) -> Any:
    manager = m.AscendGraphManager.__new__(m.AscendGraphManager)
    manager.runner = NS(kv_cache=NS(num_blocks=blocks, block_size=128), _mask=lambda: None)
    manager.device = device
    manager.use_zero_page = protected
    manager.extra_blocks = 1 if protected else 6
    manager.max_batch, manager.cols, manager.max_kvlen = 2, 4, 512
    manager.buckets, manager.bsnd_specs = (512,), ()
    manager.prefill, manager.replays, manager.misses = {}, {"TND": 0}, 0
    manager.repeat_routes = {}
    manager.options = {}
    manager.update_stream = None
    return manager


def _metadata(m: Any, device: torch.device, lens: tuple[int, ...], offset: int = 0) -> Any:
    pages = iter((p + offset) % 8 for p in (7, 2, 4, 0, 6, 1, 5, 3))
    table = torch.zeros(len(lens), max((n + 127) // 128 for n in lens), dtype=torch.int32)
    slots: list[int] = []
    for row, n in enumerate(lens):
        for j in range((n + 127) // 128):
            page = next(pages)
            table[row, j] = page
            slots.extend(page * 128 + i for i in range(min(128, n - j * 128)))
    return m.AscendAttentionMetadata(
        tuple(accumulate(lens, initial=0)),
        lens,
        table.to(device),
        torch.tensor(slots, device=device, dtype=torch.int32),
        fresh_disjoint=True,
    )


@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.cpu_test  # type: ignore[misc]
def test_zero_page_registration(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    pytest.importorskip("vllm")
    from vllm import envs

    from vllm_ascend_native.graph import manager as m
    from vllm_gr.config.parser import gr_config_from_mapping
    from vllm_gr.engine.startup import offline_llm_construction
    from vllm_gr.platforms.npu.gr.graph import build_graph_manager

    monkeypatch.setattr(envs, "VLLM_ENABLE_V1_MULTIPROCESSING", False)
    soc = Mock(return_value=220)
    monkeypatch.setattr(torch, "npu", NS(get_soc_version=soc), raising=False)
    hf = NS(
        model_type="qwen3",
        hidden_size=2048,
        num_attention_heads=16,
        num_key_value_heads=8,
        head_dim=128,
    )
    config: Any = NS(
        additional_config={},
        cache_config=NS(enable_prefix_caching=False, block_size=128, cache_dtype="auto"),
        scheduler_config=NS(
            enable_chunked_prefill=False,
            max_num_batched_tokens=81920,
            max_num_seqs=8,
            max_num_active_seqs=None,
        ),
        parallel_config=NS(world_size=1, data_parallel_size=1, distributed_executor_backend="uni"),
        model_config=NS(
            dtype=torch.bfloat16, quantization=None, hf_text_config=hf, max_model_len=11264
        ),
        lora_config=None,
        speculative_config=None,
        kv_transfer_config=None,
    )
    runner = NS(device=NS(type="npu"), vllm_config=config)
    gr = gr_config_from_mapping(
        {
            "gr": {
                "beam_width": [128] * 3,
                "candidate_width": [128] * 3,
                "beam_batch_sizes": [1, 4, 8],
                "beam_graph_enabled": True,
                "decode_graph_batch_size": 8,
                "prefill_graph_enabled": True,
                "prefill_token_buckets": [81920],
                "npu_bsnd_capture_specs": "",
            }
        }
    )
    gr.write_to_vllm_config(config)

    def check_budget(expected: int, *, constrained: bool = True) -> None:
        mgr = build_graph_manager(runner, gr, {}, constrained=constrained)
        factors = mgr.startup_plan_factors()
        assert mgr.extra_blocks == factors["extra_blocks"] == expected
        assert factors.get("kv_zero_page", False) == (expected == 1)

    check_budget(648)
    with offline_llm_construction(), caplog.at_level("INFO", logger=m.__name__):
        caplog.clear()
        check_budget(1)
        assert [r.getMessage() for r in caplog.records if r.name == m.__name__] == [
            "Ascend Prefill KV padding policy=zero_page extra_blocks=1"
        ]
        # Explicit buckets are aligned, but the KV bound adds a one-token bucket.
        bounded = replace(gr, deployment=replace(gr.deployment, prefill_kv_bound=11264))
        bounded.write_to_vllm_config(config)
        caplog.clear()
        scratch = build_graph_manager(runner, bounded, {}, constrained=True)
        assert scratch.buckets[0] == 1 and scratch.extra_blocks == 648
        messages = [r.getMessage() for r in caplog.records if r.name == m.__name__]
        assert len(messages) == 1
        assert "policy=scratch extra_blocks=648 reason=TND bucket=1 " in messages[0]
        assert "gr.prefill_kv_bound=11264" in messages[0]
        gr.write_to_vllm_config(config)
        check_budget(648, constrained=False)
        manager = build_graph_manager(runner, gr, {}, constrained=True)
        for obj, name, bad in (
            (manager, "bsnd_specs", ((512, 2),)),
            (manager, "buckets", (512, 513)),
            (config.cache_config, "enable_prefix_caching", True),
            (config.cache_config, "cache_dtype", "float16"),
            (config.cache_config, "block_size", 64),
            (config.scheduler_config, "enable_chunked_prefill", True),
            (config.parallel_config, "distributed_executor_backend", "mp"),
            (config.parallel_config, "data_parallel_size", 2),
            (config, "kv_transfer_config", object()),
            (config.model_config, "dtype", torch.float16),
            (hf, "num_key_value_heads", 4),
            (envs, "VLLM_ENABLE_V1_MULTIPROCESSING", True),
        ):
            with monkeypatch.context() as mp:
                mp.setattr(obj, name, bad)
                assert manager._zero_page_fallback(config, constrained=True) is not None
        soc.return_value = 260
        check_budget(648)
    soc.return_value = 220
    check_budget(648)


@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.cpu_test  # type: ignore[misc]
def test_reject_shared_or_incomplete_pages() -> None:
    pytest.importorskip("vllm")
    from vllm_ascend_native.worker.model_runner import _fresh_disjoint

    batch: Any = NS(req_ids=("a", "b"), block_tables=((7, 2), (1,)))
    frame: Any = NS(
        scheduled_new_reqs=[NS(num_computed_tokens=0, replay_start=0) for _ in batch.req_ids],
        scheduled_cached_reqs=NS(req_ids=[]),
        kv_cache_block_copies=[],
    )
    assert _fresh_disjoint(batch, frame)
    batch.block_tables = ((7, 2), (2,))
    assert not _fresh_disjoint(batch, frame)
    batch.block_tables = ((7, 2), (1,))
    frame.scheduled_new_reqs[0].num_computed_tokens = 128
    assert not _fresh_disjoint(batch, frame)
    frame.scheduled_new_reqs[0].num_computed_tokens = 0
    frame.kv_cache_block_copies = [object()]
    assert not _fresh_disjoint(batch, frame)
    frame.kv_cache_block_copies = []
    frame.scheduled_cached_reqs.req_ids = ["b"]
    assert not _fresh_disjoint(batch, frame)


@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.cpu_test  # type: ignore[misc]
def test_zero_page_staging_and_stale_owner() -> None:
    pytest.importorskip("vllm")
    from vllm_ascend_native.graph import manager as m

    device = torch.device("cpu")
    manager = _manager(m, device, 0, True)
    manager._capture = Mock()
    manager._capture_prefill("TND", 512, 2)
    profile = manager.prefill["TND", 512, 0]
    assert profile.zero_cache is manager.runner.kv_cache
    assert (profile.slots == -1).all() and (profile.block_table == 0).all()

    manager.runner.kv_cache = NS(num_blocks=8, block_size=128)
    manager._capture_prefill("TND", 512, 2)
    entry = manager.prefill["TND", 512, 0]
    assert entry.zero_cache is manager.runner.kv_cache and entry.scratch_slots is None
    assert (entry.slots == -1).all() and (entry.block_table == 8).all()
    entry.graph, entry.output, entry.update = Mock(), entry.ids, Mock()
    ids = torch.arange(512)
    for n in (383, 1, 127, 128, 129, 1):
        meta = _metadata(m, device, (129, n), n)
        result = manager._replay_prefill(ids[: 129 + n], ids[: 129 + n], meta)
        assert torch.equal(result, ids[: 129 + n])
        assert torch.equal(entry.slots[: 129 + n], meta.slot_mapping)
        assert (entry.slots[129 + n :] == -1).all()
        used = (n + 127) // 128
        assert torch.equal(entry.block_table[1, :used], meta.block_table[1, :used])
        assert (entry.block_table[1, used:3] == 8).all()
        assert entry.update.call_args.args[1:3] == ([129, 512], [129, 383])
    assert manager.replays == {"TND": 6}
    meta.fresh_disjoint = False
    args = (ids[:130], ids[:130], meta)
    assert manager._replay_prefill(*args) is None
    meta.fresh_disjoint = True
    meta.seq_lens = (129, 129)
    assert manager._replay_prefill(*args) is None
    meta.seq_lens = (129, 1)
    manager.runner.kv_cache = NS(num_blocks=8, block_size=128)
    assert manager._replay_prefill(*args) is None
    assert manager.misses == 3 and entry.graph.replay.call_count == 6


@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.cpu_test  # type: ignore[misc]
def test_zero_page_release_waits_for_sync() -> None:
    import weakref

    pytest.importorskip("vllm")
    from vllm_ascend_native.attention.kv_cache import PagedKVCache
    from vllm_ascend_native.graph import manager as m

    mgr = _manager(m, torch.device("cpu"), 8, True)
    owner: Any = PagedKVCache.__new__(PagedKVCache)
    owner.num_blocks, owner.block_size = 8, 128
    owner.caches = {"layer": torch.zeros((2, 9, 128, 1, 8))}
    for update in (
        NS(new_block_ids_to_zero=[8], kv_cache_block_copies=[]),
        NS(new_block_ids_to_zero=[], kv_cache_block_copies=[NS(src_block_id=0, dst_block_id=8)]),
    ):
        with pytest.raises(ValueError, match="outside the logical block range"):
            owner.apply_scheduler_updates(update)
    mgr.runner.kv_cache = owner
    graph = Mock()
    mgr._capture = lambda e, md: setattr(e, "graph", graph)
    mgr._capture_prefill("TND", 512, 2)
    mgr.runner.synchronize = Mock(side_effect=[RuntimeError("pending work"), None])
    mgr.decode, mgr.pool, mgr.piecewise = {}, object(), None
    mgr._static_kernel_initialized, mgr._profile_cache_restore = False, None
    live = weakref.ref(owner)
    mgr.runner.kv_cache = None
    del owner
    with pytest.raises(RuntimeError, match="pending work"):
        mgr.close()
    graph.reset.assert_not_called()
    assert live() is mgr.prefill["TND", 512, 0].zero_cache
    mgr.close()
    graph.reset.assert_called_once()
    assert live() is None and not mgr.prefill


@pytest.mark.l2  # type: ignore[misc]
@pytest.mark.npu_test  # type: ignore[misc]
def test_zero_page_paged_tnd_graph_bits(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("VLLM_PLUGINS", "vllm_gr_ascend")
    pytest.importorskip("torch_npu")
    if not torch.npu.is_available():
        pytest.skip("No usable Ascend NPU")
    from vllm_ascend_native.runtime.soc import is_a2_soc

    if not is_a2_soc(torch.npu.get_soc_version()):
        pytest.skip("A2-only scatter")
    with torch.inference_mode():
        _check_graph_bits(monkeypatch)


def _check_graph_bits(monkeypatch: pytest.MonkeyPatch) -> None:
    from vllm_ascend_native.attention.backend import AscendAttentionImpl
    from vllm_ascend_native.attention.metadata import create_causal_mask
    from vllm_ascend_native.graph import manager as m

    device = torch.device("npu", torch.npu.current_device())
    mask = create_causal_mask(device)
    impl = AscendAttentionImpl(16, 128, 128**-0.5, 8)
    query, key, value = [
        torch.empty((512, h, 128), dtype=torch.bfloat16, device=device) for h in (16, 8, 8)
    ]
    pool = torch.npu.graph_pool_handle()

    def capture(protected: bool) -> tuple[Any, torch.Tensor]:
        from vllm_ascend_native.attention.kv_cache import PagedKVCache

        mgr = _manager(m, device, 8, protected)
        # Enable the offline fast path only on the protected side. It must
        # still honor the reserved page instead of writing scratch slots.
        mgr.runner.offline_prefill = protected
        owner: Any = PagedKVCache.__new__(PagedKVCache)
        owner.device, owner.num_blocks, owner.block_size = device, 8, 128
        mgr.runner.kv_cache = owner
        cache = torch.zeros(
            (2, 8 + mgr.extra_blocks, 128, 8, 128), dtype=query.dtype, device=device
        )
        mgr.runner.kv_cache.caches = {"layer": cache}
        output = torch.empty_like(query)
        mgr.runner._mask = lambda: mask
        mgr.runner._forward_hidden = lambda ids, pos, md, **kw: impl.forward(
            None, query, key, value, cache, md, output
        )
        mgr.runner.synchronize = torch.npu.synchronize
        mgr.runner.vllm_config = NS(compilation_config=NS())
        mgr.pool, mgr.capture_stream, mgr.update_stream = (
            pool,
            torch.npu.Stream(),
            torch.npu.Stream(),
        )
        mgr._capture_prefill("TND", 512, 2)
        return mgr, cache

    for tensor in (query, key, value):
        tensor.normal_()
    scratch_scatter = Mock(side_effect=AssertionError("unexpected scratch write"))
    monkeypatch.setattr("vllm_ascend_native.ops.triton.paged_scatter.scatter_runs", scratch_scatter)
    runs = [capture(False), capture(True)]
    try:
        assert not runs[1][1].view(torch.int16).any().item()
        ids = torch.arange(512, device=device)
        for i, lens in enumerate(
            ((129, 383), (129, 1), (129, 128), (129, 129), (1, 1), (512,), (129, 1))
        ):
            for tensor in (query, key, value):
                tensor.normal_()
            md = _metadata(m, device, lens, i)
            live = ids[: sum(lens)]
            outputs = []
            for mgr, cache in runs:
                cache[:, :8].fill_(7)
                outputs.append(mgr._replay_prefill(live, live, md))
            assert torch.equal(outputs[0].view(torch.int16), outputs[1].view(torch.int16))
            assert torch.equal(
                runs[0][1][:, :8].contiguous().view(torch.int16),
                runs[1][1][:, :8].contiguous().view(torch.int16),
            )
            assert not runs[1][1][:, 8].contiguous().view(torch.int16).any().item()
        _check_scheduled_replay(runs[1][0], monkeypatch)
    finally:
        torch.npu.synchronize()
        for mgr, _ in runs:
            mgr.prefill["TND", 512, 0].graph.reset()


def _check_scheduled_replay(mgr: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    """Drive the captured attention graph through the real scheduler-to-runner path."""
    import vllm.config
    from vllm.sampling_params import SamplingParams
    from vllm.v1.core.sched.output import NewRequestData, SchedulerOutput
    from vllm.v1.request import Request

    from vllm_ascend_native.worker.model_runner import AscendModelRunner
    from vllm_gr.platforms.npu.gr import output
    from vllm_gr.platforms.npu.gr.beam.runner import AscendBeamExecution

    # Only one attention layer is captured. No model or global model config is loaded.
    monkeypatch.setattr(vllm.config, "set_current_vllm_config", lambda _: nullcontext())
    runner: Any = AscendModelRunner(mgr.runner.vllm_config, mgr.device)
    runner._weights_valid = True
    runner.kv_cache = mgr.runner.kv_cache
    runner._causal_mask = mgr.runner._mask()
    runner.graph_manager = mgr
    mgr.runner = runner
    mgr._task_update_error = None
    beam = runner.beam_execution = AscendBeamExecution(
        runner, NS(beam_sid_stage_vocab=False), {}, output_handler=output
    )
    beam.session = object()
    entry = mgr.prefill["TND", 512, 0]
    # Stop before eager scatter on purpose: the final frame aliases two destinations.
    runner._forward_hidden = Mock(side_effect=RuntimeError("eager fallback"))

    def execute(a: int, b: int, pages_a: list[int], pages_b: list[int]) -> Any:
        frame = SchedulerOutput.make_empty()
        frame.finished_req_ids = set(runner.requests)
        beam.request_ids = ("a", "b")
        for rid, count, pages in (("a", a, pages_a), ("b", b, pages_b)):
            req = Request(rid, [1] * count, SamplingParams(max_tokens=3), None)
            frame.scheduled_new_reqs.append(
                NewRequestData.from_request(req, (pages,), req.prefill_token_ids)
            )
        frame.num_scheduled_tokens = {"b": b, "a": a}
        frame.total_num_scheduled_tokens = a + b
        return runner.execute_step(
            frame,
            decode_token_ids={},
            output_request_ids=beam.request_ids,
            prepare_prefix_table=beam._prepare_prefix_table,
            logits_projection=lambda rows: rows,
        )

    start = mgr.replays["TND"]
    execute(255, 257, [6, 4], [7, 2, 5])
    assert mgr.replays["TND"] == start + 1
    result = execute(5, 129, [3], [6, 1])
    assert mgr.replays["TND"] == start + 2
    assert result.req_ids == ("a", "b")
    assert torch.equal(result.logits, torch.stack((entry.output[133], entry.output[128])))
    assert entry.block_table.tolist() == [[6, 1, 0, 0], [3, 8, 8, 0]]
    assert (entry.slots[134:] == -1).all()
    assert beam._prompt_block_rows == ((3,), (6, 1))
    assert beam._decode_block_table.tolist() == [[3, 0], [6, 1]]
    runner._forward_hidden.assert_not_called()
    misses = mgr.misses
    with pytest.raises(RuntimeError, match="eager fallback"):
        execute(5, 129, [1], [6, 1])
    assert mgr.misses == misses + 1 and mgr.replays["TND"] == start + 2
    runner._forward_hidden.assert_called_once()


@pytest.mark.l2  # type: ignore[misc]
@pytest.mark.npu_test  # type: ignore[misc]
def test_writer_never_touches_reserved_page(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("VLLM_PLUGINS", "vllm_gr_ascend")
    pytest.importorskip("torch_npu")
    if not torch.npu.is_available():
        pytest.skip("No usable Ascend NPU")
    from vllm_ascend_native.runtime.soc import is_a2_soc

    if not is_a2_soc(torch.npu.get_soc_version()):
        pytest.skip("A2-only scatter")
    from vllm_ascend_native.ops.triton.scatter_runs import scatter_bf16_rows
    from vllm_ascend_native.ops.triton.zero_page import write_live_rows

    device = torch.device("npu", torch.npu.current_device())
    # One contiguous tile straddles the boundary. Another mixes a live slot
    # with padding, and the last tile lies entirely inside the reserved page.
    slots = [*range(124, 132), 0, -1, 128, 1, -1, 3, -1, 129, *range(136, 144)]
    mapping = torch.tensor(slots, dtype=torch.int32, device=device)
    key = torch.ones((len(slots), 8, 128), dtype=torch.bfloat16, device=device)
    kc = torch.zeros((2, 128, 8, 128), dtype=key.dtype, device=device)
    vc = torch.zeros_like(kc)
    write_live_rows(key, -key, kc, vc, mapping, reserved=1)
    expected = torch.zeros_like(kc, device="cpu")
    expected[0, [0, 1, 3, 124, 125, 126, 127]] = 1
    assert torch.equal(kc.cpu(), expected)
    assert torch.equal(vc.cpu(), -expected)

    # A scratch-page owner may explicitly opt in to writes on the second page.
    scratch = mapping.clone()
    # Make the formerly masked destinations unique before enabling scratch writes.
    scratch[10], scratch[15] = 132, 133
    scatter_bf16_rows(key, -key, kc, vc, scratch, writable_slots=256)
    expected[1, [*range(6), *range(8, 16)]] = 1
    assert torch.equal(kc.cpu(), expected)
    assert torch.equal(vc.cpu(), -expected)
    with pytest.raises(ValueError, match="physical KV cache"):
        scatter_bf16_rows(key, -key, kc, vc, mapping, writable_slots=257)
