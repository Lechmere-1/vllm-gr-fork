# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

from contextlib import nullcontext
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import Mock

import pytest
import torch

from vllm_gr.config import GRConfig
from vllm_gr.config.models import DeploymentOptions

pytestmark = [pytest.mark.l2, pytest.mark.npu_test]


def test_mixed_prefix_hits_keep_v2_beam_rows_in_session_order(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pytest.importorskip("vllm_ascend")
    from vllm_gr.v1.worker.npu.v2.beam_runner import AscendBeamExecution
    from vllm_gr.v1.worker.npu.v2.execution import AscendBeamRuntime

    def request(req_id: str, prompt: list[int], computed: int, pages: list[int]) -> SimpleNamespace:
        return SimpleNamespace(
            req_id=req_id,
            prefill_token_ids=prompt,
            prompt_token_ids=prompt,
            replay_start=0,
            num_computed_tokens=computed,
            block_ids=(pages,),
        )

    frame = SimpleNamespace(
        finished_req_ids=set(),
        scheduled_new_reqs=[
            request("warm", [10, 11, 12, 13], 2, [11, 12]),
            request("cold", [20, 21, 22], 0, [21, 22]),
        ],
        scheduled_cached_reqs=SimpleNamespace(req_ids=()),
        num_scheduled_tokens={"warm": 2, "cold": 3},
        total_num_scheduled_tokens=5,
    )
    runtime = AscendBeamRuntime(
        SimpleNamespace(vllm_config=object(), device=torch.device("cpu")), None
    )
    cache = SimpleNamespace(block_size=2, num_blocks=32, apply_scheduler_updates=Mock())
    monkeypatch.setattr(runtime, "kv_cache", cache)
    monkeypatch.setattr(runtime, "_mask", Mock(return_value=None))
    logits = torch.tensor([[20.0], [10.0]])
    forward = Mock(return_value=logits)
    monkeypatch.setattr(runtime, "_forward", forward)
    beam = object.__new__(AscendBeamExecution)
    beam.request_ids = ("cold", "warm")

    output = runtime.execute_step(
        frame,
        decode_token_ids={},
        output_request_ids=beam.request_ids,
        prepare_prefix_table=beam._prepare_prefix_table,
    )

    assert output.req_ids == ("cold", "warm")
    assert output.logits is logits
    assert forward.call_args.args[:3] == ((12, 13, 20, 21, 22), (2, 3, 0, 1, 2), (4, 1))
    assert beam._prompt_block_rows == ((21, 22), (11, 12))
    assert beam._decode_block_table is not None
    assert beam._decode_block_table.tolist() == [[21, 22], [11, 12]]


@pytest.mark.parametrize(  # type: ignore[misc]
    ("graph_batches", "active_limit", "expected_batch"),
    [((1, 2, 4), None, 8), ((1,), None, 8), ((1,), 2, 2)],
)
def test_eager_workspaces_follow_engine_limit(
    graph_batches: tuple[int, ...], active_limit: int | None, expected_batch: int
) -> None:
    pytest.importorskip("vllm_ascend")
    from vllm_gr.v1.worker.npu.v2.execution import AscendBeamRuntime

    width, vocab = 4, 32
    gr = GRConfig(
        beam_max_width=width,
        deployment=DeploymentOptions(beam_batch_sizes=graph_batches),
    )
    config = SimpleNamespace(
        model_config=SimpleNamespace(
            dtype=torch.bfloat16,
            enforce_eager=True,
            get_vocab_size=lambda: vocab,
            get_head_size=lambda: 16,
            get_num_layers=lambda _: 2,
            get_num_kv_heads=lambda _: 2,
        ),
        parallel_config=object(),
        scheduler_config=SimpleNamespace(
            max_num_seqs=12, max_num_active_seqs=active_limit, max_num_batched_tokens=24
        ),
    )
    runtime = AscendBeamRuntime(SimpleNamespace(vllm_config=config, device=torch.device("cpu")), gr)
    runtime.initialize()
    try:
        beam, candidates = runtime.beam_workspace, runtime.candidate_workspace
        assert beam.max_batch_size == expected_batch
        assert candidates.max_rows == min(expected_batch * width, 24)
        for batch in (2, 5, 8):
            if batch <= expected_batch:
                assert beam.scores_view(batch, 1, width)[0].shape == (batch, width)
            else:
                with pytest.raises(ValueError, match="score capacity"):
                    beam.scores_view(batch, 1, width)
        suffix_bytes = 4 * 2 * expected_batch * width * 2 * 2 * 16 * 2
        assert runtime.reserved_memory_bytes() == beam.memory_bytes + candidates.memory_bytes + (
            suffix_bytes
        )
    finally:
        runtime.close()


def test_v2_candidate_selection_reuses_npu_workspace(monkeypatch: pytest.MonkeyPatch) -> None:
    from tests.helpers.npu import require_npu

    require_npu()
    from vllm_gr.ops.npu import candidate_topk
    from vllm_gr.v1.worker.npu.v2.candidates import select_unconstrained_candidates

    logits = torch.tensor([[3.0, 3.0, 1.0, -float("inf")]])
    temperature = torch.ones(1)
    expected = select_unconstrained_candidates(logits, temperature, 4)
    assert expected.token_ids.tolist() == [[0, 1, 2, 0]]
    assert expected.valid_mask.tolist() == [[True, True, True, False]]

    device = torch.device("npu")
    workspace = candidate_topk.CandidateWorkspace(1, 4, 4, device)
    select = Mock(wraps=candidate_topk.select_npu_candidates)
    monkeypatch.setattr(candidate_topk, "select_npu_candidates", select)

    actual = select_unconstrained_candidates(
        logits.to(device), temperature.to(device), 4, workspace=workspace
    )

    select.assert_called_once()
    assert select.call_args.kwargs["workspace"] is workspace
    assert actual.token_ids.data_ptr() == workspace.ids.data_ptr()
    assert actual.logprobs.data_ptr() == workspace.probs.data_ptr()
    assert actual.valid_mask.data_ptr() == workspace.valid.data_ptr()
    torch.testing.assert_close(actual.token_ids.cpu(), expected.token_ids)
    torch.testing.assert_close(actual.valid_mask.cpu(), expected.valid_mask)
    torch.testing.assert_close(actual.logprobs.cpu(), expected.logprobs, rtol=0, atol=1e-5)


def test_disabled_prefill_profiles_and_captures_full_decode(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pytest.importorskip("vllm_ascend")
    from vllm.v1.kv_cache_interface import FullAttentionSpec

    from vllm_gr.v1.worker.npu.v2.acl_graph import AscendGraphManager

    gr = GRConfig(
        beam_max_width=4,
        npu_decode_execution="xllm",
        deployment=DeploymentOptions(prefill_graph_enabled=False),
    )
    config = SimpleNamespace(
        additional_config={},
        model_config=SimpleNamespace(max_model_len=8192),
        scheduler_config=SimpleNamespace(max_num_seqs=8, max_num_batched_tokens=512),
        compilation_config=SimpleNamespace(
            static_forward_context={"layer": SimpleNamespace(kv_cache=None)}
        ),
    )
    gr.write_to_vllm_config(config)
    runner = SimpleNamespace(
        vllm_config=config, device=torch.device("cpu"), kv_cache=None, synchronize=Mock()
    )
    graph = AscendGraphManager(runner, gr, {"bsnd_capture_specs": "512,4"})
    assert graph.buckets == graph.bsnd_specs == ()
    assert graph.extra_blocks == 0
    assert graph.decode_shapes == ((gr.beam_graph_batch_size, gr.beam_max_width),)
    spec = FullAttentionSpec(block_size=128, num_kv_heads=2, head_size=16, dtype=torch.bfloat16)
    monkeypatch.setattr(
        torch,
        "npu",
        SimpleNamespace(
            graph_pool_handle=Mock(),
            Stream=Mock(),
            empty_cache=Mock(),
            mem_get_info=Mock(side_effect=[(2048, 4096), (1536, 4096)]),
        ),
        raising=False,
    )
    captured = Mock()

    def capture(entry: Any, metadata: Any) -> None:
        captured(entry.ids.shape, metadata.prefix_lens.shape)
        entry.graph = Mock()

    monkeypatch.setattr(graph, "_capture", capture)
    assert graph.reserved_bytes({"layer": spec}) == 0
    assert graph.profile_graph_bytes({"layer": spec}) == 512
    captured.assert_called_once()
    assert runner.kv_cache is None
    assert config.compilation_config.static_forward_context["layer"].kv_cache is None
    assert not graph.decode and not graph.captured

    runtime_cache = SimpleNamespace(
        caches={"layer": (torch.empty(1, 128, 2, 16), torch.empty(1, 128, 2, 16))}
    )
    runner.kv_cache = runtime_cache
    assert graph.capture_startup()
    assert set(graph.decode) == set(graph.decode_shapes)
    assert captured.call_count == 2
    assert captured.call_args_list[0] == captured.call_args_list[1]
    graph.close()


def test_bind_beam_runner_rejects_non_vendor_runner() -> None:
    pytest.importorskip("vllm_ascend")
    from vllm_ascend.worker.v2.model_runner import NPUModelRunner

    from vllm_gr.v1.worker.npu.v2.runner import bind_beam_runner

    with pytest.raises(TypeError, match="GR Beam requires the official Ascend ModelRunner V2"):
        bind_beam_runner(cast(NPUModelRunner, object()), GRConfig())


def test_failed_capture_resets_registered_and_partial_graphs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pytest.importorskip("vllm_ascend")
    from vllm_gr.v1.worker.npu.v2.acl_graph import AscendGraphManager

    gr = GRConfig(
        beam_graph_enabled=False,
        deployment=DeploymentOptions(prefill_graph_enabled=True, prefill_token_buckets=(128, 256)),
    )
    config = SimpleNamespace(
        additional_config={},
        model_config=SimpleNamespace(max_model_len=256),
        scheduler_config=SimpleNamespace(max_num_seqs=4, max_num_batched_tokens=256),
    )
    gr.write_to_vllm_config(config)
    runner = SimpleNamespace(
        vllm_config=config,
        device=torch.device("cpu"),
        kv_cache=SimpleNamespace(num_blocks=4, block_size=128),
        synchronize=Mock(),
        _mask=Mock(),
    )
    graph = AscendGraphManager(runner, gr, {})
    monkeypatch.setattr(
        torch, "npu", SimpleNamespace(graph_pool_handle=Mock(), Stream=Mock()), raising=False
    )
    recorded: list[Any] = []
    descriptor = object()
    native_descriptor = object()
    piecewise_graph = Mock()
    vendor_entries = {
        descriptor: SimpleNamespace(aclgraph=piecewise_graph),
        native_descriptor: SimpleNamespace(aclgraph=Mock()),
    }

    def register_piecewise() -> None:
        graph.piecewise = SimpleNamespace(descriptor=descriptor)

    def synchronize() -> None:
        assert descriptor in vendor_entries

    monkeypatch.setattr(graph, "_capture_piecewise_decode", register_piecewise)
    monkeypatch.setattr(graph, "_piecewise_entries", lambda _: (vendor_entries,))
    runner.synchronize.side_effect = synchronize

    def capture(entry: Any, _metadata: Any) -> None:
        entry.graph = Mock()
        recorded.append(entry.graph)
        if len(recorded) == 2:
            entry.graph.reset.side_effect = RuntimeError("reset failed")
            raise ValueError("capture failed")

    monkeypatch.setattr(graph, "_capture", capture)
    with pytest.raises(ValueError, match="capture failed") as exc:
        graph.capture_startup()
    assert any("reset failed" in note for note in exc.value.__notes__)
    assert len(recorded) == 2
    for npu_graph in recorded:
        npu_graph.reset.assert_called_once()
    piecewise_graph.reset.assert_called_once()
    assert set(vendor_entries) == {native_descriptor}
    vendor_entries[native_descriptor].aclgraph.reset.assert_not_called()
    assert not graph.prefill and not graph.decode and not graph.captured
    assert graph.pool is graph.capture_stream is graph.update_stream is None


def test_failed_synchronization_retains_graph_resources(monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("vllm_ascend")
    from vllm_gr.v1.worker.npu.v2.acl_graph import AscendGraphManager

    gr = GRConfig(beam_graph_enabled=False)
    config = SimpleNamespace(
        additional_config={},
        model_config=SimpleNamespace(max_model_len=256),
        scheduler_config=SimpleNamespace(max_num_seqs=2, max_num_batched_tokens=512),
    )
    gr.write_to_vllm_config(config)
    synchronize = Mock(side_effect=[RuntimeError("synchronization failed"), None])
    graph = AscendGraphManager(
        SimpleNamespace(vllm_config=config, device=torch.device("cpu"), synchronize=synchronize),
        gr,
        {},
    )
    decode, prefill, piecewise = Mock(), Mock(), Mock()
    graph.decode[(1, 4)] = SimpleNamespace(graph=decode)
    graph.prefill[("TND", 128, 0)] = SimpleNamespace(graph=prefill)
    descriptor = object()
    graph.piecewise = SimpleNamespace(descriptor=descriptor)
    entries = {descriptor: SimpleNamespace(aclgraph=piecewise)}
    monkeypatch.setattr(graph, "_piecewise_entries", lambda _: (entries,))
    graph.pool, graph.capture_stream, graph.update_stream = handles = (object(), object(), object())
    graph.captured = True

    with pytest.raises(RuntimeError, match="synchronization failed"):
        graph.close()

    for npu_graph in (decode, prefill, piecewise):
        npu_graph.reset.assert_not_called()
    assert graph.decode[(1, 4)].graph is decode
    assert graph.prefill[("TND", 128, 0)].graph is prefill
    assert graph.piecewise.descriptor is descriptor
    assert entries[descriptor].aclgraph is piecewise
    assert (graph.pool, graph.capture_stream, graph.update_stream) == handles

    graph.close()

    for npu_graph in (decode, prefill, piecewise):
        npu_graph.reset.assert_called_once()
    assert not graph.decode and not graph.prefill and not entries and not graph.captured
    assert graph.piecewise is graph.pool is graph.capture_stream is graph.update_stream is None


@pytest.mark.parametrize("capture_fails", [False, True])  # type: ignore[misc]
def test_failed_profiling_synchronization_retains_temporary_kv(
    monkeypatch: pytest.MonkeyPatch,
    capture_fails: bool,
) -> None:
    pytest.importorskip("vllm_ascend")
    from vllm.v1.kv_cache_interface import FullAttentionSpec

    from vllm_gr.v1.worker.npu.v2.acl_graph import AscendGraphManager

    gr = GRConfig(
        beam_graph_enabled=False,
        deployment=DeploymentOptions(prefill_graph_enabled=True, prefill_token_buckets=(128,)),
    )
    original_kv = object()
    layer = SimpleNamespace(kv_cache=original_kv)
    config = SimpleNamespace(
        additional_config={},
        compilation_config=SimpleNamespace(static_forward_context={"layer": layer}),
        model_config=SimpleNamespace(max_model_len=256),
        scheduler_config=SimpleNamespace(max_num_seqs=2, max_num_batched_tokens=512),
    )
    gr.write_to_vllm_config(config)
    runner = SimpleNamespace(
        vllm_config=config,
        device=torch.device("cpu"),
        kv_cache=None,
        synchronize=Mock(side_effect=RuntimeError("synchronization failed")),
    )
    graph = AscendGraphManager(runner, gr, {})
    npu_graph = Mock()

    def capture() -> None:
        graph.prefill[("TND", 128, 0)] = SimpleNamespace(graph=npu_graph)
        if capture_fails:
            raise ValueError("capture failed")

    monkeypatch.setattr(graph, "_capture_graphs", capture)
    monkeypatch.setattr(
        torch, "npu", SimpleNamespace(empty_cache=Mock(), mem_get_info=lambda _: (100, 200))
    )
    spec = FullAttentionSpec(block_size=128, num_kv_heads=1, head_size=16, dtype=torch.float16)
    error_type = ValueError if capture_fails else RuntimeError
    message = "capture failed" if capture_fails else "synchronization failed"
    with pytest.raises(error_type, match=message) as exc:
        graph.profile_graph_bytes({"layer": spec})
    if capture_fails:
        assert any("synchronization failed" in note for note in exc.value.__notes__)

    npu_graph.reset.assert_not_called()
    assert runner.kv_cache is not None
    assert layer.kv_cache is not original_kv

    runner.synchronize.side_effect = None
    graph.close()

    npu_graph.reset.assert_called_once()
    assert runner.kv_cache is None
    assert layer.kv_cache is original_kv


def test_prefill_graph_preserves_legacy_bsnd_bucket() -> None:
    pytest.importorskip("vllm_ascend")
    from vllm_gr.v1.worker.npu.v2.acl_graph import AscendGraphManager

    gr = GRConfig(
        beam_graph_enabled=False,
        deployment=DeploymentOptions(
            prefill_graph_enabled=True, prefill_token_buckets=(128, 512), beam_batch_sizes=(1, 2)
        ),
    )
    config = SimpleNamespace(
        additional_config={},
        model_config=SimpleNamespace(max_model_len=256),
        scheduler_config=SimpleNamespace(max_num_seqs=2, max_num_batched_tokens=512),
    )
    gr.write_to_vllm_config(config)
    runner = SimpleNamespace(vllm_config=config, device=torch.device("cpu"))

    graph = AscendGraphManager(runner, gr, {"bsnd_capture_specs": "256,1;512,2;512,1"})

    assert graph.buckets == (128, 256, 512)
    assert graph.bsnd_specs == ((256, 1), (512, 2))


@pytest.mark.parametrize("missing", ["graph", "output", "compact"])  # type: ignore[misc]
def test_partial_bsnd_capture_is_not_replayed_or_reported(missing: str) -> None:
    pytest.importorskip("vllm_ascend")
    from vllm_gr.v1.worker.npu.v2.acl_graph import AscendGraphManager, PrefillGraph

    gr = GRConfig(
        beam_graph_enabled=False,
        deployment=DeploymentOptions(prefill_graph_enabled=True, prefill_token_buckets=(128,)),
    )
    config = SimpleNamespace(
        additional_config={},
        model_config=SimpleNamespace(max_model_len=128),
        scheduler_config=SimpleNamespace(max_num_seqs=1, max_num_batched_tokens=128),
    )
    gr.write_to_vllm_config(config)
    runner = SimpleNamespace(vllm_config=config, device=torch.device("cpu"))
    manager = AscendGraphManager(runner, gr, {"bsnd_capture_specs": "128,1"})
    ids = torch.zeros(128, dtype=torch.long)
    entry = PrefillGraph("BSND", 128, 1, ids, ids, ids, ids, ids, 128, Mock(), ids, ids)
    setattr(entry, missing, None)
    manager.prefill[("BSND", 128, 1)] = entry
    metadata = SimpleNamespace(
        query_start_loc=(0, 128), seq_lens=(128,), block_table=ids, slot_mapping=ids
    )

    status = manager.status()
    assert status["prefill_shapes"] == []
    assert status["mode"] == "eager"
    assert manager._replay_prefill(ids, ids, metadata) is None
    assert manager.misses == 1


def test_piecewise_capture_reserves_positions_for_short_context(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pytest.importorskip("vllm_ascend")
    from vllm_gr.v1.worker.npu.v2 import acl_graph

    gr = GRConfig(beam_max_decode_steps=4, beam_graph_enabled=False)
    config = SimpleNamespace(
        additional_config={},
        model_config=SimpleNamespace(max_model_len=64),
        scheduler_config=SimpleNamespace(max_num_seqs=1, max_num_batched_tokens=128),
    )
    gr.write_to_vllm_config(config)
    runner = SimpleNamespace(
        vllm_config=config,
        device=torch.device("cpu"),
        kv_cache=SimpleNamespace(caches={}, block_size=128),
        _forward_hidden=Mock(side_effect=RuntimeError("stop after inspecting capture inputs")),
        synchronize=Mock(side_effect=RuntimeError("cleanup synchronization failed")),
    )
    manager = acl_graph.AscendGraphManager(runner, gr, {})
    manager.piecewise_shape = (1, 4)
    monkeypatch.setattr(
        acl_graph.PackedSuffixKV, "from_cache", Mock(return_value=SimpleNamespace(caches={}))
    )
    monkeypatch.setattr(manager, "_capture_graphs", manager._capture_piecewise_decode)

    with pytest.raises(RuntimeError, match="stop after inspecting capture inputs") as raised:
        manager.capture_startup()

    assert "cleanup synchronization failed" in raised.value.__notes__[0]
    ids, positions, metadata = runner._forward_hidden.call_args.args
    assert positions.tolist() == [61] * 4
    assert manager.piecewise is not None
    status = manager.status()
    assert status["piecewise_decode_shape"] is None
    assert status["mode"] == "eager"
    assert manager.replay(ids, positions, metadata) is None
    runner._forward_hidden.assert_called_once()


@pytest.mark.parametrize("phase", ["group", "update"])  # type: ignore[misc]
@pytest.mark.parametrize("end_fails", [False, True])  # type: ignore[misc]
def test_fia_failure_still_ends_npu_graph_task(
    monkeypatch: pytest.MonkeyPatch,
    phase: str,
    end_fails: bool,
) -> None:
    torch_npu = pytest.importorskip("torch_npu")
    pytest.importorskip("vllm_ascend")
    from vllm_gr.v1.worker.npu.v2.acl_graph import PrefillGraph

    stream = Mock()
    begin = Mock()
    end = Mock(side_effect=RuntimeError("end failed") if end_fails else None)
    fake_npu = SimpleNamespace(current_stream=lambda: stream, stream=lambda _: nullcontext())
    setattr(fake_npu, f"graph_task_{phase}_begin", begin)
    setattr(fake_npu, f"graph_task_{phase}_end", end)
    monkeypatch.setattr(torch, "npu", fake_npu)
    monkeypatch.setattr(torch_npu, "_npu_fused_infer_attention_score_v2_get_max_workspace", Mock())
    monkeypatch.setattr(
        torch_npu,
        "npu_fused_infer_attention_score_v2",
        SimpleNamespace(out=Mock(side_effect=RuntimeError("FIA failed"))),
    )
    tensor = torch.zeros(1)
    entry = PrefillGraph("TND", 1, 1, tensor, tensor, tensor, tensor, tensor, 1, capturing=True)
    with pytest.raises(RuntimeError, match="FIA failed") as exc:
        if phase == "group":
            entry.fia(
                dict(
                    query=tensor,
                    key=tensor,
                    num_query_heads=1,
                    num_key_value_heads=1,
                    softmax_scale=1.0,
                    actual_seq_qlen=[1],
                ),
                tensor,
            )
        else:
            entry.tasks.append(("handle", {}))
            entry.update(stream, [1], [1], tensor)
    begin.assert_called_once()
    end.assert_called_once_with(stream)
    if end_fails:
        assert any("end failed" in note for note in exc.value.__notes__)


@pytest.mark.parametrize("frame_kind", ["stage", "retirement"])  # type: ignore[misc]
def test_beam_frame_releases_native_request_slot(
    monkeypatch: pytest.MonkeyPatch, frame_kind: str
) -> None:
    pytest.importorskip("vllm_ascend")
    from vllm.v1.worker.gpu.states import RequestState
    from vllm_ascend.worker.v2.model_runner import NPUModelRunner

    from vllm_gr.v1.beam.dispatch import GR_RETIRE_OUTPUT_ATTR, GR_STAGE_OUTPUT_ATTR
    from vllm_gr.v1.worker.npu.v2 import runner as runner_module

    runner = cast(Any, object.__new__(NPUModelRunner))
    states = object.__new__(RequestState)
    states.req_id_to_index = {"ordinary": 0}
    states.index_to_req_id = {0: "ordinary"}
    states.free_indices = []
    runner._remove_request = states.remove_request
    runner.pooling_runner = runner.speculator = None
    beam = SimpleNamespace(session=None, execute=Mock(), retire=Mock(), cancel_finished=Mock())
    monkeypatch.setattr(
        runner_module,
        "AscendBeamRuntime",
        lambda _runner, _gr: SimpleNamespace(beam_execution=beam),
    )
    runner = runner_module.bind_beam_runner(runner, GRConfig())
    runner._gr_ready = True
    runner._gr_pending_stage_sample = False
    frame = SimpleNamespace(finished_req_ids={"ordinary"}, preempted_req_ids=set())
    if frame_kind == "stage":
        setattr(frame, GR_STAGE_OUTPUT_ATTR, {"beam": object()})
        handler = beam.execute
    else:
        setattr(
            frame, GR_RETIRE_OUTPUT_ATTR, SimpleNamespace(session_id="beam", owner_generation=1)
        )
        handler = beam.retire
    runner.execute_model(frame)
    handler.assert_called_once_with(frame)
    assert not states.req_id_to_index

    def execute_native(_runner: Any, _frame: Any) -> None:
        states.req_id_to_index["next"] = states.free_indices.pop()

    monkeypatch.setattr(NPUModelRunner, "execute_model", execute_native)
    runner.execute_model(SimpleNamespace(finished_req_ids=set()))
    assert states.req_id_to_index == {"next": 0}


@pytest.mark.parametrize(  # type: ignore[misc]
    ("owns_session", "consume_sample", "malformed"),
    [(False, False, False), (True, False, False), (False, True, False), (False, True, True)],
)
def test_failed_stage_does_not_block_the_next_owner(
    monkeypatch: pytest.MonkeyPatch,
    owns_session: bool,
    consume_sample: bool,
    malformed: bool,
) -> None:
    pytest.importorskip("vllm_ascend")
    from vllm_gr.v1.beam.dispatch import (
        GR_RETIRE_OUTPUT_ATTR,
        GR_STAGE_OUTPUT_ATTR,
        GRStageMetadata,
    )
    from vllm_gr.v1.worker.npu.v2.runner import AscendGRModelRunner

    runner = object.__new__(AscendGRModelRunner)
    runner._gr_pending_stage_sample = False
    runner._gr_ready = True
    error = ValueError("failed stage")
    beam = SimpleNamespace(
        session=SimpleNamespace(session_id="beam") if owns_session else None,
        owner_generation=4 if owns_session else None,
        execute=Mock(side_effect=[error, "next output"]),
        retire=Mock(),
    )
    runner._gr_ascend_beam = cast(Any, SimpleNamespace(beam_execution=beam))
    monkeypatch.setattr(runner, "finish_requests", Mock())
    stage = Mock(spec=GRStageMetadata, session_id="beam", owner_generation=4)
    frame = SimpleNamespace(**{GR_STAGE_OUTPUT_ATTR: {"beam": stage}})
    failed_frame = (
        SimpleNamespace(**{GR_STAGE_OUTPUT_ATTR: {"beam": object()}}) if malformed else frame
    )
    with pytest.raises(ValueError, match="failed stage"):
        runner.execute_model(failed_frame)
    assert cast(bool | Exception, runner._gr_pending_stage_sample) is error

    def retire(generation: int) -> None:
        runner.execute_model(
            SimpleNamespace(
                **{
                    GR_RETIRE_OUTPUT_ATTR: SimpleNamespace(
                        session_id="beam", owner_generation=generation
                    )
                }
            )
        )

    retire(3)
    assert cast(bool | Exception, runner._gr_pending_stage_sample) is error
    if consume_sample:
        with pytest.raises(ValueError, match="failed stage"):
            runner.sample_tokens(None)
        assert runner._gr_pending_stage_sample is False
        assert runner._gr_failed_stage_owner is None
    retire(4)
    assert runner._gr_pending_stage_sample is False
    assert runner._gr_failed_stage_owner is None
    assert runner.execute_model(frame) == "next output"


def test_native_finished_ids_leave_inflight_beam_for_retirement(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pytest.importorskip("vllm_ascend")
    from vllm_ascend.worker.v2.model_runner import NPUModelRunner

    from vllm_gr.v1.beam.dispatch import (
        GR_RETIRE_OUTPUT_ATTR,
        GR_RETIRE_RESULT_ATTR,
        GRRetireMetadata,
    )
    from vllm_gr.v1.worker.npu.v2.beam_runner import AscendBeamExecution
    from vllm_gr.v1.worker.npu.v2.runner import AscendGRModelRunner

    runtime = SimpleNamespace(
        device=torch.device("cpu"),
        requests={"beam": object(), "ordinary": object()},
        synchronize=Mock(),
    )
    beam = AscendBeamExecution(runtime, GRConfig(), {})
    beam.session = SimpleNamespace(session_id="beam")
    beam.owner_generation = 4
    beam.request_ids = ("beam",)
    beam.pending = object()
    runner = object.__new__(AscendGRModelRunner)
    runner._gr_ready = True
    runner._gr_pending_stage_sample = True
    runner._gr_ascend_beam = cast(Any, SimpleNamespace(beam_execution=beam))
    monkeypatch.setattr(NPUModelRunner, "execute_model", Mock(return_value="native output"))
    monkeypatch.setattr(runner, "finish_requests", Mock())

    assert (
        runner.execute_model(SimpleNamespace(finished_req_ids={"beam", "ordinary"}))
        == "native output"
    )
    assert set(runtime.requests) == {"beam"}
    assert beam.pending is not None and beam.session is not None
    assert runner._gr_pending_stage_sample is True
    runtime.synchronize.assert_not_called()

    beam.pending = None
    runner._gr_pending_stage_sample = False
    retirement = SimpleNamespace(
        total_num_scheduled_tokens=0, **{GR_RETIRE_OUTPUT_ATTR: GRRetireMetadata("beam", 4, 1)}
    )
    output = runner.execute_model(retirement)
    assert getattr(output, GR_RETIRE_RESULT_ATTR).released
    runtime.synchronize.assert_called_once()
    assert not runtime.requests and beam.session is None
    assert runner.execute_model(SimpleNamespace(finished_req_ids=set())) == "native output"


@pytest.mark.parametrize("beam_only", [True, False])  # type: ignore[misc]
def test_ascend_sampler_warmup_respects_beam_only(
    monkeypatch: pytest.MonkeyPatch, beam_only: bool
) -> None:
    pytest.importorskip("vllm_ascend")
    from vllm_ascend.worker.v2.model_runner import NPUModelRunner

    from vllm_gr.v1.worker.npu.v2.runner import AscendGRModelRunner

    native_warmup = Mock()
    monkeypatch.setattr(NPUModelRunner, "_dummy_sampler_run", native_warmup)
    runner = object.__new__(AscendGRModelRunner)
    runner._gr_ascend_beam = cast(
        Any,
        SimpleNamespace(
            gr=GRConfig(beam_max_width=4, deployment=DeploymentOptions(beam_only=beam_only))
        ),
    )
    runner._dummy_sampler_run(torch.empty(1))
    assert native_warmup.call_count == int(not beam_only)


@pytest.mark.parametrize("full_decode", [True, False])  # type: ignore[misc]
def test_ascend_graph_plan_follows_active_sequence_limit(
    monkeypatch: pytest.MonkeyPatch, full_decode: bool
) -> None:
    pytest.importorskip("vllm_ascend")
    from vllm.config.compilation import CUDAGraphMode

    from vllm_gr.ops import sliced_logits
    from vllm_gr.v1.worker.npu.v2.acl_graph import AscendGraphManager

    gr = GRConfig(
        beam_max_width=4,
        beam_graph_enabled=full_decode,
        beam_graph_batch_size=4,
        npu_decode_execution="xllm",
        deployment=DeploymentOptions(prefill_token_buckets=(512,), beam_batch_sizes=(1, 2, 4)),
    )
    config = SimpleNamespace(
        additional_config={},
        model_config=SimpleNamespace(max_model_len=512),
        scheduler_config=SimpleNamespace(
            max_num_seqs=8, max_num_active_seqs=1, max_num_batched_tokens=512
        ),
        compilation_config=SimpleNamespace(
            cudagraph_mode=CUDAGraphMode.PIECEWISE,
            is_attention_compiled_piecewise=lambda: True,
            cudagraph_capture_sizes=[16],
        ),
    )
    gr.write_to_vllm_config(config)
    monkeypatch.setattr(sliced_logits, "uses_direct_qwen_logits", lambda _: True)
    runner = SimpleNamespace(vllm_config=config, device=torch.device("cpu"), get_model=lambda: None)
    graph = AscendGraphManager(runner, gr, {"bsnd_capture_specs": "512,1;512,4"})

    assert graph.max_batch == 1
    assert graph.bsnd_specs == ((512, 1),)
    assert graph.decode_shapes == ()
    assert graph.piecewise_shape is None


@pytest.mark.parametrize("wrote_weight", [False, True])  # type: ignore[misc]
def test_ascend_kernel_reload_keeps_ready_only_before_writing(wrote_weight: bool) -> None:
    pytest.importorskip("vllm_ascend")
    from vllm_gr.v1.worker.npu.v2.runner import AscendGRModelRunner

    graph = Mock()
    runner = object.__new__(AscendGRModelRunner)
    runner.model = torch.nn.Linear(1, 1, bias=False).requires_grad_(False)
    runner.model.weight.zero_()
    runner.vllm_config = SimpleNamespace(
        model_config=SimpleNamespace(quantization=None), load_config=object(), lora_config=None
    )
    runner._gr_ascend_beam = SimpleNamespace(beam_execution=None, graph_manager=graph)
    runner._gr_ready = True
    first = [("weight", torch.ones(1, 1))] if wrote_weight else []

    with pytest.raises(AttributeError, match="unknown"):
        runner.reload_weights(iter([*first, ("unknown", torch.ones(1, 1))]), None, False)

    assert runner.model.weight.item() == int(wrote_weight)
    assert runner._gr_ready is not wrote_weight
    assert graph.close.call_count == int(wrote_weight)
    graph.capture_startup.assert_not_called()


def test_ascend_projection_keeps_model_compute_logits_overrides(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pytest.importorskip("vllm_ascend")
    from vllm import config as vllm_config
    from vllm.model_executor.models.qwen2 import Qwen2ForCausalLM

    from vllm_gr.v1.worker.npu import stage_projection
    from vllm_gr.v1.worker.npu.v2.execution import AscendBeamRuntime

    class NormalizedModel(Qwen2ForCausalLM):  # type: ignore[misc]
        def __init__(self) -> None:
            torch.nn.Module.__init__(self)
            self.lm_head = torch.nn.Identity()
            self.logits_processor = SimpleNamespace(logits_as_input=False)

        def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
            return torch.nn.functional.normalize(hidden_states)

    model = NormalizedModel()
    monkeypatch.setattr(
        stage_projection,
        "supported_projection_parts",
        lambda _: (model.lm_head, model.logits_processor),
    )
    monkeypatch.setattr(vllm_config, "set_current_vllm_config", lambda _: nullcontext())
    native = SimpleNamespace(
        vllm_config=object(), device=torch.device("cpu"), get_model=lambda: model
    )
    runtime = AscendBeamRuntime(native, GRConfig())
    hidden = torch.tensor([[3.0, 4.0]])
    monkeypatch.setattr(runtime, "_forward_hidden", lambda *args, **kwargs: hidden)
    assert not runtime._can_project_stage_logits()
    torch.testing.assert_close(runtime._forward((0,), (0,), (0,), None), torch.tensor([[0.6, 0.8]]))
    monkeypatch.setattr(model, "compute_logits", Qwen2ForCausalLM.compute_logits.__get__(model))
    assert runtime._can_project_stage_logits()


@pytest.mark.parametrize(  # type: ignore[misc]
    ("has_graph", "tokens", "graph_hit", "compiled"),
    [
        (True, 8193, False, True),
        (True, 8192, False, False),
        (True, 8192, True, False),
        (False, 8193, False, False),
    ],
)
def test_ascend_prefill_forward_beyond_graph_buckets(
    monkeypatch: pytest.MonkeyPatch,
    has_graph: bool,
    tokens: int,
    graph_hit: bool,
    compiled: bool,
) -> None:
    pytest.importorskip("vllm_ascend")
    from vllm import config as vllm_config

    from vllm_gr.v1.attention.backends.ascend_v2 import AscendAttentionMetadata
    from vllm_gr.v1.worker.npu.v2.execution import AscendBeamRuntime

    monkeypatch.setattr(vllm_config, "set_current_vllm_config", lambda _: nullcontext())
    runtime = AscendBeamRuntime(
        SimpleNamespace(vllm_config=object(), device=torch.device("cpu")), GRConfig()
    )
    ids = tuple(range(tokens))
    hidden = torch.arange(tokens, dtype=torch.float32).view(tokens, 1)
    forward = Mock(return_value=hidden)
    monkeypatch.setattr(runtime, "_forward_hidden", forward)
    runtime.beam_execution = SimpleNamespace(session=object())
    runtime.graph_manager = (
        SimpleNamespace(buckets=(8192,), replay=Mock(return_value=hidden if graph_hit else None))
        if has_graph
        else None
    )
    meta = AscendAttentionMetadata((0, tokens), (tokens,), None, None, None)
    logits = runtime._forward(ids, ids, (tokens - 1,), meta, logits_projection=lambda rows: rows)
    torch.testing.assert_close(logits, hidden[-1:])

    if graph_hit:
        forward.assert_not_called()
    else:
        (input_ids, positions, forwarded_meta), kwargs = forward.call_args
        assert kwargs == {"compile_only": compiled}
        assert forwarded_meta is meta
        expected = torch.arange(tokens, dtype=torch.long)
        torch.testing.assert_close(input_ids, expected)
        torch.testing.assert_close(positions, expected)
        torch.testing.assert_close(runtime._upload_ints(ids, torch.int32), expected.to(torch.int32))


@pytest.mark.parametrize("buckets", [(8192,), ()], ids=["captured", "disabled"])  # type: ignore[misc]
def test_ascend_forward_keeps_eager_fallback_outside_graph_coverage(
    monkeypatch: pytest.MonkeyPatch, buckets: tuple[int, ...]
) -> None:
    """Oversized Decode and disabled Prefill graphs stay on the eager fallback."""
    pytest.importorskip("vllm_ascend")
    from vllm import config as vllm_config

    from vllm_gr.v1.attention.backends.ascend_v2 import (
        AscendAttentionMetadata,
        BeamDecodeMetadata,
    )
    from vllm_gr.v1.worker.npu.v2.execution import AscendBeamRuntime

    monkeypatch.setattr(vllm_config, "set_current_vllm_config", lambda _: nullcontext())
    runtime = AscendBeamRuntime(
        SimpleNamespace(vllm_config=object(), device=torch.device("cpu")), GRConfig()
    )
    tokens = 8193
    ids = tuple(range(tokens))
    hidden = torch.arange(tokens, dtype=torch.float32).view(tokens, 1)
    forward = Mock(return_value=hidden)
    monkeypatch.setattr(runtime, "_forward_hidden", forward)
    runtime.beam_execution = SimpleNamespace(session=object())
    runtime.graph_manager = SimpleNamespace(buckets=buckets, replay=Mock(return_value=None))

    if buckets:
        meta = BeamDecodeMetadata(
            block_table=torch.zeros((1, 1), dtype=torch.int32),
            prefix_lens=torch.tensor([tokens]),
            suffix_caches={},
            decode_step=0,
        )
    else:
        meta = AscendAttentionMetadata((0, tokens), (tokens,), None, None, None)
    logits = runtime._forward(ids, ids, (tokens - 1,), meta, logits_projection=lambda rows: rows)
    torch.testing.assert_close(logits, hidden[-1:])
    _, kwargs = forward.call_args
    assert kwargs == {"compile_only": False}

    # user_kv Prefill still rejects geometry outside the captured buckets. Use
    # Prefill metadata here to match the real user_kv call signature.
    from vllm_gr.v1.worker.model_runner_contracts import UserKVGraphReplayRejected

    forward.reset_mock()
    prefill_meta = AscendAttentionMetadata((0, tokens), (tokens,), None, None, None)
    with pytest.raises(UserKVGraphReplayRejected, match="live exact TND Prefill graph"):
        runtime._forward(ids, ids, (tokens - 1,), prefill_meta, user_kv_prefill_tokens=tokens)
    forward.assert_not_called()


@pytest.mark.parametrize("dtype", [torch.int32, torch.int64], ids=["int32", "int64"])  # type: ignore[misc]
@pytest.mark.parametrize("size", [8191, 8192, 8193])  # type: ignore[misc]
def test_upload_ints_parity_across_bulk_threshold(dtype: torch.dtype, size: int) -> None:
    pytest.importorskip("vllm_ascend")
    from vllm_gr.v1.worker.npu.v2.execution import AscendBeamRuntime

    runtime = AscendBeamRuntime(
        SimpleNamespace(vllm_config=object(), device=torch.device("cpu")), GRConfig()
    )
    values = tuple(range(size))
    actual = runtime._upload_ints(values, dtype)
    expected = torch.tensor(values, dtype=dtype, device=torch.device("cpu"))
    assert actual.dtype == expected.dtype
    torch.testing.assert_close(actual, expected)


def test_upload_ints_rejects_unsupported_dtype() -> None:
    pytest.importorskip("vllm_ascend")
    from vllm_gr.v1.worker.npu.v2.execution import AscendBeamRuntime

    runtime = AscendBeamRuntime(
        SimpleNamespace(vllm_config=object(), device=torch.device("cpu")), GRConfig()
    )
    with pytest.raises(TypeError, match="supports"):
        runtime._upload_ints((1, 2, 3), torch.float16)


def test_ascend_user_kv_rejection_drains_already_issued_stages() -> None:
    pytest.importorskip("vllm_ascend")
    from tests.helpers.beam_requests import make_batch_request
    from vllm_gr.v1.beam.dispatch import (
        GR_RETIRE_OUTPUT_ATTR,
        GR_RETIRE_RESULT_ATTR,
        GR_STAGE_OUTPUT_ATTR,
        GR_WORKER_RESULT_ATTR,
        GRDeviceStateRef,
        GRRetireMetadata,
        GRStageKind,
        GRStageMetadata,
    )
    from vllm_gr.v1.worker.model_runner_contracts import UserKVGraphReplayRejected
    from vllm_gr.v1.worker.npu.v2.beam_runner import AscendBeamExecution

    runner = SimpleNamespace(
        device=torch.device("cpu"),
        requests={},
        synchronize=Mock(),
        execute_step=Mock(side_effect=UserKVGraphReplayRejected("capture unavailable")),
    )
    execution = AscendBeamExecution(runner, GRConfig(), {})
    request = make_batch_request(max_tokens=2)
    session = request.batch_id
    for stage, kind in enumerate((GRStageKind.PREFILL, GRStageKind.DECODE)):
        metadata = GRStageMetadata(
            session_id=session,
            dispatch_id=stage,
            stage_index=stage,
            kind=kind,
            decode_step=0 if stage else None,
            is_last_stage=bool(stage),
            input_device_state=GRDeviceStateRef(session, 0) if stage else None,
            output_device_state=GRDeviceStateRef(session, stage),
            beam_params=request.beam_params,
            output_options=request.output_options,
            num_prompt_tokens=3,
            session_init=None if stage else request,
            owner_generation=1,
            request_ids=(session,),
            num_prompt_tokens_by_request=(3,),
            user_kv_cached_tokens=0,
            user_kv_managed=True,
        )
        count = 1 if stage else 3
        frame = SimpleNamespace(
            num_scheduled_tokens={session: count}, total_num_scheduled_tokens=count
        )
        setattr(frame, GR_STAGE_OUTPUT_ATTR, {session: metadata})
        assert execution.execute(frame) is None
        output = execution.sample()
        receipt = getattr(output, GR_WORKER_RESULT_ATTR)[session]
        assert output.sampled_token_ids == [[]]
        assert receipt.dispatch_id == stage and receipt.finished
        assert receipt.produced_token_count == 0 and not receipt.resources_released
        if stage:
            assert receipt.terminal_result is None
        else:
            assert receipt.terminal_result.failure.code == "user_kv_replay_rejected"
    runner.execute_step.assert_called_once()
    runner.synchronize.assert_not_called()

    retirement = SimpleNamespace(total_num_scheduled_tokens=0)
    setattr(retirement, GR_RETIRE_OUTPUT_ATTR, GRRetireMetadata(session, 1, 0))
    output = execution.retire(retirement)
    assert getattr(output, GR_RETIRE_RESULT_ATTR).released
    runner.synchronize.assert_called_once()
    execution.assert_drained()
