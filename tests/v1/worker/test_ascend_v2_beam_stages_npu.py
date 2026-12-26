# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
# mypy: disallow-untyped-decorators=False
"""Exercise V2 stage transitions through the worker's execute and sample calls."""

from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import numpy as np
import pytest
import torch
from msgspec.structs import replace

from tests.helpers.beam_requests import make_batch_request, make_multi_batch_request
from vllm_gr.config import GRConfig
from vllm_gr.v1.beam.batch_contracts import BeamBatchRequest, BeamSequenceColumns
from vllm_gr.v1.beam.dispatch import (
    GRDeviceStateRef,
    GRRetireMetadata,
    GRStageKind,
    GRStageMetadata,
)

pytestmark = [pytest.mark.l2, pytest.mark.npu_test]


def test_release_failure_cannot_publish_staged_history() -> None:
    pytest.importorskip("vllm_ascend")
    from vllm_gr.v1.worker.npu.v2.beam_runner import AscendBeamExecution

    beam = AscendBeamExecution(SimpleNamespace(requests={}), GRConfig(), {})
    history = Mock()
    beam.history = history
    beam._active_version = "v1"
    beam.constraint_backend = Mock()
    beam.constraint_backend.release.side_effect = RuntimeError("release failed")
    with pytest.raises(RuntimeError, match="release failed"):
        beam._release_after_fence(publish_history=True)
    history.finish_user_history.assert_called_once_with(success=False)


def _frame(request: BeamBatchRequest, stage: int, generation: int = 1) -> SimpleNamespace:
    session = request.batch_id
    ids = tuple(item.request.request_id for item in request.items)
    lengths = tuple(len(item.request.prompt_token_ids) for item in request.items)
    metadata = GRStageMetadata(
        session_id=session,
        dispatch_id=stage,
        stage_index=stage,
        kind=GRStageKind.DECODE if stage else GRStageKind.PREFILL,
        decode_step=stage - 1 if stage else None,
        is_last_stage=stage == request.beam_params.max_tokens - 1,
        input_device_state=GRDeviceStateRef(session, stage - 1) if stage else None,
        output_device_state=GRDeviceStateRef(session, stage),
        beam_params=request.beam_params,
        output_options=request.output_options,
        num_prompt_tokens=sum(lengths),
        session_init=None if stage else request,
        owner_generation=generation,
        request_ids=ids,
        num_prompt_tokens_by_request=lengths,
    )
    scheduled = dict.fromkeys(ids, 1) if stage else dict(zip(ids, lengths))
    return SimpleNamespace(
        gr_stage_metadata={session: metadata},
        num_scheduled_tokens=scheduled,
        total_num_scheduled_tokens=sum(scheduled.values()),
    )


@pytest.mark.parametrize("dynamic", [False, True])
def test_decode_forwards_previous_winners_and_request_local_pages(
    dynamic: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("vllm_ascend")
    from vllm_gr.v1.worker.npu.v2.beam_runner import AscendBeamExecution

    request = make_multi_batch_request()
    request.items[1].request.prompt_token_ids = np.arange(7, dtype=np.int64)
    if dynamic:
        request = replace(
            request,
            beam_params=replace(request.beam_params, dynamic_beam_widths=(4, 2, 1)),
            output_options=replace(request.output_options, num_return_sequences=1),
        )
    short, long = (item.request.request_id for item in request.items)
    logits = torch.arange(16, dtype=torch.float32)

    def prefill(frame: Any, **kwargs: Any) -> SimpleNamespace:
        kwargs["prepare_prefix_table"](
            (long, short), ((7, 8), (3,)), torch.tensor([[7, 8], [3, 0]], dtype=torch.int32)
        )
        return SimpleNamespace(logits=torch.stack((logits, logits.flip(0))))

    def decode_logits(tokens: torch.Tensor, *args: Any, **kwargs: Any) -> torch.Tensor:
        width = tokens.numel() // len(request.items)
        return torch.stack((logits.flip(0), logits)).repeat_interleave(width, dim=0)

    states = {
        short: SimpleNamespace(block_ids=(3, 10)),
        long: SimpleNamespace(block_ids=(7, 8, 11)),
    }
    forward = Mock(side_effect=decode_logits)
    from vllm_gr.v1.worker.npu.v2.execution import AscendBeamRuntime

    runner = SimpleNamespace(
        device=torch.device("cpu"),
        vllm_config=None,
        graph_manager=None,
        beam_workspace=None,
        candidate_workspace=None,
        kv_cache=SimpleNamespace(
            caches={"layer": torch.zeros(2, 12, 4, 1, 8)},
            block_size=4,
            apply_scheduler_updates=Mock(),
        ),
        model_spec=None,
        prepare_inputs=Mock(return_value=(states, None)),
        _forward=forward,
    )
    beam = AscendBeamExecution(runner, GRConfig(npu_xllm_beam_decision=False), {})
    runner.beam_execution = beam
    runner.execute_step = lambda frame, **kw: (
        prefill(frame, **kw)
        if kw["step"].decode_inputs is None
        else AscendBeamRuntime.execute_step(runner, frame, **kw)
    )
    # The packed terminal result is already on the host in this fixture.
    monkeypatch.setattr(beam, "_copy_terminal", lambda packed: (packed.clone(), Mock()))
    beam.execute(_frame(request, 0))
    beam.sample()
    assert beam.beams.latest_token_ids.tolist() == [[15, 14, 13, 12], [0, 1, 2, 3]]
    prefill_table = beam._decode_block_table

    for step, width in enumerate((4, 2 if dynamic else 4)):
        previous = beam.beams.sequences[..., -1].flatten().clone()
        if step:
            states[long].block_ids = (7, 9, 11)
        beam.execute(_frame(request, step + 1))
        forward.assert_called_once()
        tokens, positions, indices, meta = forward.call_args.args
        torch.testing.assert_close(tokens, previous)
        assert positions.tolist() == [3 + step] * width + [7 + step] * width
        assert indices == tuple(range(2 * width))
        assert meta.prefix_lens.tolist() == [3, 7]
        assert meta.decode_step == step
        assert meta.block_table.tolist() == [[3, 0], [7, 8 + step]]
        if step == 0:
            assert meta.block_table is prefill_table
            beam.sample()
            forward.reset_mock()

    output = beam.sample().get_output()
    result = output.gr_worker_results[request.batch_id].terminal_result
    assert result is not None and result.output is not None
    items = result.output.items
    assert [item.request_id for item in items] == [short, long]
    assert [len(item.sequences) for item in items] == ([1, 1] if dynamic else [4, 4])
    assert [item.sequences[0].token_ids for item in items] == [(15, 0, 0), (0, 15, 15)]
    beam.assert_drained()


def test_failed_xllm_reorder_requires_retirement(monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("vllm_ascend")
    from tests.helpers.npu import require_npu
    from vllm_gr.ops.npu import beam_ops
    from vllm_gr.ops.npu.beam_kernel import BeamAdvanceWorkspace
    from vllm_gr.ops.npu.candidate_topk import CandidateWorkspace
    from vllm_gr.v1.worker.npu.v2.beam_runner import AscendBeamExecution
    from vllm_gr.v1.worker.npu.v2.beam_state import PackedSuffixKV

    require_npu()
    pytest.importorskip("custom_ops_lib")
    device = torch.device("npu")
    batch, width, vocab = 2, 64, 128
    request = make_multi_batch_request()
    request = replace(request, beam_params=replace(request.beam_params, beam_width=width))
    states = {
        item.request.request_id: SimpleNamespace(block_ids=(i,))
        for i, item in enumerate(request.items)
    }
    cache = torch.zeros(2, batch, 128, 2, 128, device=device, dtype=torch.bfloat16)
    # Reuse the same bank across owners, as a captured Decode graph does.
    bank = PackedSuffixKV.from_cache({"layer": cache}, batch, width, 2, device)
    graph = SimpleNamespace(decode=True, steps=2, decode_bank=Mock(return_value=bank))
    logits = torch.arange(vocab, dtype=torch.float32, device=device)
    runner = SimpleNamespace(
        device=device,
        vllm_config=SimpleNamespace(_gr_npu_decode_execution="xllm"),
        graph_manager=graph,
        beam_workspace=BeamAdvanceWorkspace(batch, width, width, 3, device),
        candidate_workspace=CandidateWorkspace(batch * width, vocab, width, device),
        kv_cache=SimpleNamespace(
            caches={"layer": cache}, block_size=128, apply_scheduler_updates=Mock()
        ),
        synchronize=torch.npu.synchronize,
        model_spec=None,
        prepare_inputs=Mock(side_effect=lambda *args, **kwargs: (states.copy(), None)),
        _forward=Mock(return_value=logits.repeat(batch * width, 1)),
    )
    from vllm_gr.v1.worker.npu.v2.execution import AscendBeamRuntime

    beam = AscendBeamExecution(runner, GRConfig(npu_xllm_beam_decision=True), {})
    runner.beam_execution = beam
    runner.execute_step = lambda frame, **kw: (
        SimpleNamespace(logits=logits.repeat(batch, 1))
        if kw["step"].decode_inputs is None
        else AscendBeamRuntime.execute_step(runner, frame, **kw)
    )
    beam.execute(_frame(request, 0))
    beam.sample()
    beam.execute(_frame(request, 1))
    assert beam.suffix is bank
    error = RuntimeError("partial KV reorder")

    def partial_write(parents: Any, keys: Any, *args: Any) -> None:
        keys[0][0, 0].fill_(7)
        raise error

    reorder = Mock(side_effect=partial_write)
    fallback = Mock()
    with monkeypatch.context() as fault:
        fault.setattr(beam_ops, "select_unshared_kv", reorder)
        fault.setattr(PackedSuffixKV, "reorder_to", fallback)
        with pytest.raises(RuntimeError) as caught:
            beam.sample()
        assert caught.value is error
        assert bank.storage.max().item() == 7 and bank.storage.min().item() == 0
        assert beam.pending is None and beam.owner_generation == 1
        with pytest.raises(RuntimeError, match="requires retirement"):
            beam.execute(_frame(request, 2))
        runner._forward.assert_called_once()
        reorder.assert_called_once()
        fallback.assert_not_called()

    retire = SimpleNamespace(
        gr_retire_metadata=GRRetireMetadata(request.batch_id, 1, 1),
        num_scheduled_tokens={},
        total_num_scheduled_tokens=0,
        finished_req_ids=set(states),
    )
    assert beam.retire(retire).gr_retire_result.released
    beam.assert_drained()
    assert beam.suffix is None and not runner.requests

    beam.execute(_frame(request, 0, generation=2))
    beam.sample()
    beam.execute(_frame(request, 1, generation=2))
    assert bank.storage.count_nonzero().item() == 0
    assert beam.suffix is bank
    result = beam.sample()
    assert result.gr_worker_results[request.batch_id].owner_generation == 2


def test_advance_rejects_inconsistent_or_insufficient_candidates() -> None:
    from vllm_gr.v1.worker.npu.v2.beam_state import advance_beams

    tokens = torch.zeros((2, 3), dtype=torch.int32)
    scores = torch.zeros((2, 3))
    valid = torch.ones((2, 3), dtype=torch.bool)
    for ids, probs, mask in (
        (tokens[:1], scores[:1], valid[:1]),
        (tokens, scores[:, :2], valid),
        (tokens, scores, valid[:, :2]),
        (tokens, scores, valid.int()),
    ):
        with pytest.raises(ValueError, match="matching"):
            advance_beams(None, ids, probs, mask, batch_size=2, output_width=2)
    with pytest.raises(ValueError, match="Not enough parent candidates"):
        advance_beams(None, tokens, scores, valid, batch_size=2, output_width=4)


@pytest.mark.parametrize(("length", "width"), [(3, 4), (10240, 128)])
def test_hybrid_and_paged_beam_share_search(
    monkeypatch: pytest.MonkeyPatch, length: int, width: int
) -> None:
    """Feed identical local logits through both stage paths without loading a model."""
    pytest.importorskip("vllm_ascend")
    from contextlib import nullcontext

    import vllm.config
    from vllm_ascend import ascend_forward_context

    from vllm_gr.constraints.backend import ConstraintOutput
    from vllm_gr.platforms.ascend.beam.base import BeamStagePlan
    from vllm_gr.v1.worker.npu.v2.beam_runner import AscendBeamExecution
    from vllm_gr.v1.worker.npu.v2.execution import AscendBeamRuntime
    from vllm_gr.v1.worker.npu.v2.qwen3_5.state import HybridState

    monkeypatch.setattr(vllm.config, "set_current_vllm_config", lambda *_: nullcontext())

    context = Mock(return_value=nullcontext())
    monkeypatch.setattr(ascend_forward_context, "set_ascend_forward_context", context)
    prompt = [1] * (length - 1) + [3]
    request = make_batch_request(prompt_token_ids=prompt)
    request = replace(
        request,
        beam_params=replace(request.beam_params, beam_width=width),
        output_options=replace(request.output_options, num_return_sequences=width),
    )
    rid = request.items[0].request.request_id
    config = GRConfig(npu_xllm_beam_decision=False)
    stages: list[BeamStagePlan] = []
    parents: list[torch.Tensor] = []
    state = HybridState(None)
    state.expected_layers = (0, 0, 0)
    monkeypatch.delenv(state.xattention_flag, raising=False)
    monkeypatch.setattr(state, "bind", Mock())
    monkeypatch.setattr(
        state, "forward_hidden", lambda model, ids, pos: state._selected_hidden(ids[:, None])
    )
    original = state.set_parents

    def save_parents(tokens: torch.Tensor, indices: torch.Tensor) -> None:
        parents.append(indices.clone())
        original(tokens, indices)

    monkeypatch.setattr(state, "set_parents", save_parents)

    def select(logits: torch.Tensor, meta: Any, tries: Any) -> ConstraintOutput:
        assert meta.top_k == width
        ids = logits.int() * width + torch.arange(width, dtype=torch.int32)
        # Deliberately retain siblings of the same parent.
        scores = -torch.arange(ids.numel(), dtype=torch.float32).reshape_as(ids)
        return ConstraintOutput(ids, scores, torch.ones_like(ids, dtype=torch.bool))

    def run(hybrid: bool) -> Any:
        model = Mock(side_effect=lambda **kw: kw["input_ids"][:, None])
        model.compute_logits.side_effect = lambda hidden: hidden.float()
        native = SimpleNamespace(
            device=torch.device("cpu"),
            vllm_config=None,
            get_model=lambda: model,
        )
        runtime = AscendBeamRuntime(native, config)
        if hybrid:
            runtime.model_spec = SimpleNamespace(create_state=lambda _: state)
        else:
            blocks = tuple(range((length + 127) // 128))
            states = {rid: SimpleNamespace(block_ids=blocks)}
            batch = SimpleNamespace(
                req_ids=(rid,),
                block_tables=(blocks,),
                slot_mapping=tuple(range(length)),
                query_start_loc=(0, length),
                seq_lens=(length,),
                logits_indices=(length - 1,),
                token_ids=tuple(prompt),
                positions=tuple(range(length)),
            )
            monkeypatch.setattr(runtime, "prepare_inputs", lambda *a, **kw: (states, batch))
            monkeypatch.setattr(runtime, "_mask", Mock(return_value=None))
            runtime.kv_cache = SimpleNamespace(
                caches={"layer": torch.zeros(2, 82, 128, 1, 8)},
                block_size=128,
                apply_scheduler_updates=Mock(),
            )
        backend = SimpleNamespace(
            info=SimpleNamespace(table_metadata=SimpleNamespace(trie_count=1)),
            select_for_rows=select,
        )
        beam = AscendBeamExecution(runtime, config, {}, backend)
        runtime.beam_execution = beam
        context.reset_mock()
        execute = Mock(wraps=runtime.execute_step)
        forward = Mock(wraps=runtime._forward)
        monkeypatch.setattr(runtime, "execute_step", execute)
        monkeypatch.setattr(runtime, "_forward", forward)
        monkeypatch.setattr(beam, "_copy_terminal", lambda packed: (packed.clone(), Mock()))
        for index in range(3):
            frame = _frame(request, index)
            if not index:
                frame.scheduled_new_reqs = [
                    SimpleNamespace(
                        req_id=rid,
                        num_computed_tokens=0,
                        replay_start=0,
                        prompt_token_ids=prompt,
                        prefill_token_ids=prompt,
                    )
                ]
            beam.execute(frame)
            output = beam.sample()
        assert execute.call_count == forward.call_count == 3
        assert [call.kwargs["step"].view.stage_index for call in execute.call_args_list] == [
            0,
            1,
            2,
        ]
        if hybrid:
            assert [c.kwargs["num_tokens"] for c in context.call_args_list] == [
                length,
                width,
                width,
            ]
            assert all(c.args[0].dtype == torch.int32 for c in forward.call_args_list)
            stages.extend(call.args[3] for call in forward.call_args_list)
            runtime.release_cache()
            assert beam.history is None
        else:
            assert runtime.kv_cache.apply_scheduler_updates.call_count == 3
        result = output.get_output().gr_worker_results[request.batch_id].terminal_result
        beam.assert_drained()
        assert result.failure is None
        return result.output.items[0].sequences

    expected = run(False)
    actual = run(True)
    # Beam128 uses the compact transport. Equality also checks the exact FP32 score bytes.
    assert actual == expected
    if isinstance(actual, BeamSequenceColumns):
        assert actual.count == width and actual.steps == 3
        assert actual.cumulative_logprobs is not None and actual.parent_beam_indices is not None
    else:
        assert len(actual) == width
    assert [stage.positions.tolist() for stage in stages] == [
        list(range(length)),
        [length] * width,
        [length + 1] * width,
    ]
    assert [stage.ids.tolist() for stage in stages] == [
        prompt,
        list(range(3 * width, 4 * width)),
        list(range(3 * width**2, 3 * width**2 + width)),
    ]
    assert len(parents) == 2 and not any(t.any() for t in parents)


def _stage_runner(*, adaptive_graph: bool = False) -> tuple[Any, Any]:
    pytest.importorskip("torch_npu")
    if not torch.npu.is_available():
        pytest.skip("Ascend NPU is unavailable")

    from vllm_gr.platforms.ascend.beam.base import BeamStagePlan
    from vllm_gr.v1.worker.npu.v2.acl_graph import AscendGraphManager

    device = torch.device("npu")
    config = SimpleNamespace(
        additional_config={},
        model_config=SimpleNamespace(max_model_len=512),
        scheduler_config=SimpleNamespace(max_num_seqs=4, max_num_batched_tokens=512),
    )
    gr = GRConfig(beam_max_width=4)
    gr.write_to_vllm_config(config)
    runner = SimpleNamespace(
        vllm_config=config,
        device=device,
        kv_cache=None,
        get_model=lambda: None,
        synchronize=lambda: torch.npu.synchronize(device),
    )
    manager = AscendGraphManager(runner, gr, {}, staged=True)
    assert not manager.capture_startup() and manager.extra_blocks == 0

    class History:
        rank = 0
        parents: torch.Tensor | None = None
        value: torch.Tensor | None = None

        def bind(self, positions: torch.Tensor, parents: torch.Tensor | None) -> None:
            self.parents = parents

        def forward_hidden(
            self, model: Any, ids: torch.Tensor, positions: torch.Tensor
        ) -> torch.Tensor:
            x = ids + positions
            if self.parents is not None:
                assert self.value is not None
                x = x + self.value.index_select(0, self.parents)
            self.value = x
            return x

        def snapshot(self) -> torch.Tensor | None:
            return self.value

        def restore(self, history: Any) -> None:
            self.value = history

    state = History()

    def run(
        step: int,
        ids: list[int],
        parents: list[int] | None,
        length: int = 4,
        variant: tuple[str, int] | None = None,
        *,
        deferred: bool = False,
    ) -> list[int]:
        view: Any = SimpleNamespace(
            batch_size=1,
            num_prompt_tokens_by_request=(length,),
            stage_index=step,
            beam_width=4,
        )
        tokens = torch.tensor(ids, device=device, dtype=torch.int32)
        indices = torch.tensor(parents, device=device) if parents is not None else None
        positions = torch.full_like(tokens, step)
        plan = BeamStagePlan(
            view, tokens, indices, "test", state, positions, variant, adaptive_graph=adaptive_graph
        )
        output = manager.replay(tokens, positions, plan)
        assert (output is None) == deferred
        if output is None:
            state.bind(positions, indices)
            output = state.forward_hidden(None, tokens, positions)
        return list(output.tolist())

    return manager, run


def test_split_decode_evicts_dependent_graphs_by_input_widths(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    manager, _ = _stage_runner(adaptive_graph=True)
    monkeypatch.setattr("vllm_gr.v1.worker.npu.v2.acl_graph._MAX_STAGE_CHAINS", 2)
    events: list[str] = []
    manager.runner.synchronize = lambda: events.append("sync")

    def pair(widths: tuple[int, int, int], step: int = 1) -> dict[int, Any]:
        view = SimpleNamespace(stage_index=step, beam_width=128, dynamic_beam_widths=widths)
        return manager._split_pair(SimpleNamespace(view=view, decode_mode="onela"))

    try:
        active = pair((64, 128, 32))
        victim = pair((32, 128, 32))
        assert active is not victim
        victim[1], victim[2] = Mock(), Mock()
        victim[1].graph.reset.side_effect = lambda: events.append("D1")
        victim[2].graph.reset.side_effect = lambda: events.append("D2")

        # Changing only the terminal width reuses both graphs and refreshes their LRU slot.
        assert pair((64, 128, 64), step=2) is active
        assert pair((64, 32, 32)) is not active
        assert events == ["sync", "D2", "D1"]
        assert manager.stage_evictions == 1
        with pytest.raises(RuntimeError, match="matching first step"):
            pair((32, 128, 32), step=2)
    finally:
        manager.close()


def test_shared_decode_widths_evict_only_the_cold_stage(monkeypatch: pytest.MonkeyPatch) -> None:
    from collections import OrderedDict

    manager, _ = _stage_runner(adaptive_graph=True)
    monkeypatch.setattr("vllm_gr.v1.worker.npu.v2.acl_graph._MAX_EXTRA_WIDTHS", 2)
    manager._pinned_rows = {1: {96}, 2: {128}}
    pinned = Mock()
    events: list[str] = []
    manager.runner.synchronize = lambda: events.append("sync")
    first, cold, second = Mock(), Mock(), Mock()
    cold.graph.reset.side_effect = lambda: events.append("reset")
    manager._width_graphs = {
        1: OrderedDict([(96, pinned), (64, first), (128, cold)]),
        2: OrderedDict([(128, second)]),
    }
    try:
        assert manager._width_stage(1, 64)[64] is first
        manager._width_stage(1, 32)[32] = Mock()
        assert events == ["sync", "reset"]
        assert manager.stage_evictions == 1
        assert list(manager._width_graphs[1]) == [96, 64, 32]
        pinned.graph.reset.assert_not_called()
        assert manager._width_stage(2, 128)[128] is second
        first.graph.reset.assert_not_called()
        second.graph.reset.assert_not_called()
    finally:
        manager.close()


def test_shared_decode_parents_respect_current_width() -> None:
    from vllm_gr.v1.worker.npu.v2.qwen3_5.split_decode import SharedDecodeState

    shared = SharedDecodeState.__new__(SharedDecodeState)
    shared.indices = torch.arange(8)
    parents = torch.tensor([3, 0, 3, 1, 2, 0])
    target = torch.empty_like(parents)
    address = target.data_ptr()
    shared.copy_parents(target, parents, active=4)
    assert target.data_ptr() == address
    torch.testing.assert_close(target, parents)

    # Row 3 still exists in the bank but is stale once the active width shrinks.
    with pytest.raises(IndexError):
        shared.copy_parents(target, parents, active=3)


@pytest.mark.parametrize("reject", [None, 65])
def test_decode_routes_only_pad_verified_widths(
    monkeypatch: pytest.MonkeyPatch, reject: int | None
) -> None:
    from vllm_gr.v1.worker.npu.v2.qwen3_5 import split_decode

    monkeypatch.setattr(
        split_decode, "_same_reductions", lambda device, actual, capacity, rows: actual != reject
    )
    routes = split_decode.decode_routes(torch.device("cpu"))
    expected = dict.fromkeys(range(1, 49), 48)
    expected.update(dict.fromkeys(range(49, 80), 79))
    expected.update(dict.fromkeys(range(81, 128), 127))
    expected.update({64: 64, 80: 80, 96: 112, 112: 112, 128: 128})
    if reject is not None:
        del expected[reject]
    assert routes == expected


@pytest.mark.parametrize("shared", [True, False])
def test_split_decode_gqa_uses_active_rows(monkeypatch: pytest.MonkeyPatch, shared: bool) -> None:
    from vllm_gr.v1.worker.npu.v2.qwen3_5 import split_decode

    split = split_decode.SplitDecode()
    split.shared = Mock() if shared else None
    split.graphs = [Mock(), Mock()]
    prefix = torch.zeros(7, 1, 4)
    state = SimpleNamespace(prefix_kv={"gqa": (prefix, prefix)}, total_rows=2, restore=Mock())
    query = torch.zeros(4, 2, 4)
    suffix = torch.zeros(4, 1, 1, 4)
    output = torch.zeros_like(query)
    split.attention = [("gqa", query, suffix, suffix, 0.5, output)]
    rows = 2 if shared else 4
    attention = Mock(return_value=torch.ones_like(query[:rows]))
    monkeypatch.setattr(split_decode, "reference_decode", attention)
    split.replay_into(state, None)

    q, pk, pv, k, v, _ = attention.call_args.args
    assert q.shape[0] == k.shape[0] == v.shape[0] == rows
    assert pk is prefix and pv is prefix
    torch.testing.assert_close(output[:rows], torch.ones_like(query[:rows]))
    assert not output[rows:].any()


def test_failed_hybrid_warmup_releases_partial_graphs(monkeypatch: pytest.MonkeyPatch) -> None:
    from contextlib import nullcontext

    manager, _ = _stage_runner(adaptive_graph=True)
    state = Mock()
    plan = SimpleNamespace(ids=None, positions=None, bucket_prefill=Mock())
    state.warmup_stage.return_value = nullcontext(plan)
    entry = Mock()

    def capture(ids, positions, metadata, capacity):
        if capacity == 128:
            raise RuntimeError("capture failed")
        manager._prefill_groups[capacity] = entry
        return entry

    monkeypatch.setattr(manager, "_capture_bucket", capture)
    with pytest.raises(RuntimeError, match="capture failed"):
        manager.warmup_hybrid(state, (64, 128))
    entry.graph.reset.assert_called_once()
    state.restore.assert_called_once_with(state.snapshot.return_value)
    assert state.parents is state.prefill_tokens is None
    assert not manager._prefill_groups and not manager._startup_routes
    assert not manager.stage_replays and manager.stage_key is None
    assert not manager.captured


@torch.inference_mode()
def test_dependent_graphs_bind_parents_reuse_and_invalidate() -> None:
    """Replay real ACL graphs across two requests with different parent indices."""
    manager, run = _stage_runner()
    try:
        with pytest.raises(RuntimeError, match="preceding"):
            run(1, [1] * 4, [0] * 4)
        for i in range(2):
            prompt = [10 + i, 20 + i, 30 + i, 40 + i]
            assert run(0, prompt, None) == prompt
            if i:
                with pytest.raises(RuntimeError, match="preceding"):
                    run(2, [1] * 4, [0] * 4)
                with pytest.raises(RuntimeError, match="parent indices"):
                    run(1, [1] * 4, None)
            one = run(1, [1, 2, 3, 4], [i] * 4)
            assert one == [prompt[i] + j for j in (2, 3, 4, 5)]
            parents = [3, 3, 0, i]
            assert run(2, [i] * 4, parents) == [one[j] + 2 + i for j in parents]
            if i == 0:
                captured = dict(manager.stages)
        assert all(manager.stages[k] is entry for k, entry in captured.items())
        assert manager.status()["stage_replays"] == {0: 2, 1: 2, 2: 2}
        assert manager.status()["replays"]["decode"] == 4
        for variant in (("populate", 2), ("reuse", 2)):
            prompt = [8, 9] if variant[0] == "reuse" else [2] * 4
            assert run(0, prompt, None, variant=variant) == prompt
            with pytest.raises(RuntimeError, match="preceding"):
                run(1, [1] * 4, [0] * 4)
            assert run(1, [1] * 4, [0] * 4, variant=variant) == [prompt[0] + 2] * 4
            assert run(2, [2] * 4, [0] * 4, variant=variant) == [prompt[0] + 6] * 4
        assert run(0, [3] * 4, None) == [3] * 4
        assert all(manager.stages[k] is entry for k, entry in captured.items())
        assert run(0, [9], None, variant=("reuse", 3)) == [9]
        assert manager.status()["stage_graphs"] == [0]
        assert run(0, [7] * 8, None, 8) == [7] * 8
        assert manager.status()["stage_graphs"] == [0]
        assert manager.status()["decode_shapes"] == []
    finally:
        manager.close()
    assert manager.status()["mode"] == "eager"


@torch.inference_mode()
def test_adaptive_graphs_keep_hot_chains_across_variable_lengths() -> None:
    manager, run = _stage_runner(adaptive_graph=True)

    def request(length: int, value: int, *, deferred: bool = False) -> None:
        prompt = [value] * length
        assert run(0, prompt, None, length, deferred=deferred) == prompt
        for step, offset in ((1, 2), (2, 5)):
            actual = run(step, [1] * 4, [0] * 4, length, deferred=deferred)
            assert actual == [value + offset] * 4

    try:
        captured = {}
        for length in range(4, 8):
            request(length, 1, deferred=True)
            request(length, 2)
            captured[length] = dict(manager.stages)
        request(4, 3)
        assert all(manager.stages[k] is entry for k, entry in captured[4].items())

        # One-time lengths must not displace graphs even as the history window rolls.
        for length in range(10, 42):
            request(length, length, deferred=True)
        for length, chain in captured.items():
            request(length, length + 1)
            assert all(manager.stages[k] is entry for k, entry in chain.items())

        # Each resident has one recent visit. A new shape must win by two visits.
        request(8, 4, deferred=True)
        request(8, 5, deferred=True)
        request(8, 6)
        assert len(manager._stage_chains) == 4
        assert manager.status()["stage_replays"] == {0: 10, 1: 10, 2: 10}
    finally:
        manager.close()
    assert manager.status()["mode"] == "eager"
    assert not manager._stage_chains


@torch.inference_mode()
def test_split_decode_refreshes_gdn_and_variable_prefix() -> None:
    pytest.importorskip("torch_npu")
    if not torch.npu.is_available():
        pytest.skip("Ascend NPU is unavailable")

    from vllm_gr.v1.worker.npu.v2.qwen3_5.beam_state import reference_decode
    from vllm_gr.v1.worker.npu.v2.qwen3_5.split_decode import SplitDecode
    from vllm_gr.v1.worker.npu.v2.qwen3_5.state import HybridState

    state: Any = HybridState(SimpleNamespace())
    state.step, state.expected_layers = 1, (2, 1, 1)
    split = SplitDecode()
    stream = torch.npu.Stream()
    try:
        with torch.npu.stream(stream):
            for i, length in enumerate((7, 31)):
                conv = torch.full((2, 4, 16), 0.25 + i, device="npu")
                matrix = torch.full((2, 1, 2, 16), 0.5 - i, device="npu")
                pk = torch.zeros((length, 2, 16), device="npu")
                pv = torch.full_like(pk, 3.0 + i)
                state.gdn = {"linear": (conv, matrix)}
                state.prefix_kv = {"full": (pk, pv)}
                split.prepare(state)
                expected = reference_decode(conv + 1, pk, pv, matrix, matrix + 2, 0.25) + conv
                if i == 0:
                    stream.synchronize()
                    with split.capture(state, stream):
                        x, y = state.gdn["linear"]
                        actual = state.split_attention("full", x + 1, y, y + 2, 0.25) + x
                    history = split.snapshot(state)
                    assert not history[1]
                split.replay_into(state, history)
                assert state.prefix_kv["full"][0] is pk
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    finally:
        stream.synchronize()
        split.reset()
