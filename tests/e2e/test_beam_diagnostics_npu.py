# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
# mypy: disable-error-code="misc"
"""CPU-only checks for the opt-in E2E diagnostic observer."""

import ast
import json
from collections.abc import Mapping
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch

from tests.e2e.npu_beam_diagnostics import NPUV2BeamTrace


@pytest.fixture
def prefill_case_helpers() -> dict[str, Any]:
    # Exercise the pure case policy without importing NPU runtime dependencies.
    source = Path(__file__).with_name("test_onerec_public_api_npu.py")
    tree = ast.parse(source.read_text(encoding="utf-8"))
    names = {
        "_padded_prefill_requested",
        "_graph_test_settings",
        "_comparison_prompts",
        "_assert_exact_prefill",
    }
    nodes: list[ast.stmt] = [
        node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in names
    ]
    namespace: dict[str, Any] = {"Any": Any, "Mapping": Mapping}
    namespace["_prompt_tokens"] = lambda tokenizer, length: list(range(1000 - length, 1000))
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(source), "exec"), namespace)
    return namespace


def test_exact_prefill_inputs_and_opt_in_padding(prefill_case_helpers: dict[str, Any]) -> None:
    helpers = prefill_case_helpers
    prompts = helpers["_comparison_prompts"](None, exact_prefill=True)
    assert [len(prompt) + 1 for prompt in prompts] == [128, 128]
    assert prompts[0] != prompts[1]
    legacy = helpers["_comparison_prompts"](None, exact_prefill=False)
    assert [len(prompt) + 1 for prompt in legacy] == [129, 161]
    settings = helpers["_graph_test_settings"]
    assert settings({}) == {"prefill_token_buckets": [128, 5 * (32 + 1), 256]}
    assert settings({"VLLM_GR_TEST_PADDED_PREFILL": "1"}) == {
        "prefill_token_buckets": [384],
    }


def _exact_prefill_event(batch_size: int, total: int) -> dict[str, Any]:
    return dict(
        actual_tokens=total,
        padded_tokens=total,
        input_ids_shape=[total],
        positions_shape=[total],
        attention=dict(
            query_start_loc=[0, 128] if batch_size == 1 else [0, 128, 256],
            seq_lens=[128] * batch_size,
        ),
        enforce_eager=False,
        runtime_mode="FULL",
        prefill_layout="TND",
        gr_prefill_replay_delta={str(total): 1},
    )


@pytest.mark.cpu_test
@pytest.mark.l1
@pytest.mark.parametrize(
    "mutation",
    [
        None,
        {"padded_tokens": 384},
        {"gr_prefill_replay_delta": {}},
        {"gr_prefill_replay_delta": {"384": 1}},
        {"runtime_mode": "NONE"},
    ],
)
@pytest.mark.parametrize(("batch_size", "total"), [(1, 128), (2, 256)])
def test_exact_prefill_requires_real_replay(
    prefill_case_helpers: dict[str, Any],
    mutation: dict[str, Any] | None,
    batch_size: int,
    total: int,
) -> None:
    prefill = _exact_prefill_event(batch_size, total)
    check = prefill_case_helpers["_assert_exact_prefill"]
    if mutation:
        with pytest.raises(AssertionError):
            check(dict(prefill, **mutation), "invalid control", batch_size=batch_size)
    else:
        check(prefill, "compiled exact bucket", batch_size=batch_size)
        check(
            dict(
                prefill,
                enforce_eager=True,
                runtime_mode="NONE",
                prefill_layout=None,
                gr_prefill_replay_delta={},
            ),
            "eager exact input",
            batch_size=batch_size,
        )


@pytest.mark.cpu_test
@pytest.mark.l1
@pytest.mark.parametrize(
    "mutation",
    [{"positions_shape": [129]}, {"prefill_layout": "BSND"}],
    ids=["trailing-position", "bsnd-at-same-capacity"],
)
def test_exact_prefill_rejects_mismatched_metadata(
    prefill_case_helpers: dict[str, Any], mutation: dict[str, Any]
) -> None:
    prefill = _exact_prefill_event(1, 128)
    prefill.update(mutation)
    with pytest.raises(AssertionError):
        prefill_case_helpers["_assert_exact_prefill"](prefill, "invalid metadata", batch_size=1)


@pytest.mark.parametrize(
    ("mode", "batch_size", "layout"),
    [
        ("NONE", 2, "TND"),
        ("PIECEWISE", 2, "TND"),
        ("FULL", 2, "TND"),
        ("FULL", 1, "TND"),
        ("FULL", 2, "BNSD"),
    ],
)
@pytest.mark.parametrize("fails", [False, True])
@pytest.mark.parametrize("packed", [False, True])
def test_forward_probe_observes_real_arguments_and_restores(
    mode: str,
    batch_size: int,
    layout: str,
    fails: bool,
    packed: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from vllm_gr.v1.beam.dispatch import GR_STAGE_OUTPUT_ATTR
    from vllm_gr.v1.beam.execution_batch import BeamBatchExecutionView

    ids = tuple(f"r{i}" for i in range(batch_size))
    view = SimpleNamespace(
        stage_index=0,
        kind="prefill",
        input_width=1,
        output_width=2,
        candidate_top_k=2,
        request_ids=ids,
    )
    monkeypatch.setattr(BeamBatchExecutionView, "from_stage_metadata", lambda _: view)
    bucket = 2 * batch_size if layout == "BNSD" else 8
    graph = SimpleNamespace(
        replays={layout: 0, "piecewise_decode": 0}, last_prefill_replay=(layout, bucket)
    )

    def forward(*args: Any) -> str:
        if fails:
            raise RuntimeError("forward failed")
        if mode != "NONE":
            graph.replays[layout if mode == "FULL" else "piecewise_decode"] += 1
        return "observed"

    lengths = (130 if layout == "BNSD" else 2,) * batch_size
    offsets = tuple(range(0, 2 * batch_size + 1, 2))
    tokens = tuple(range(10, 10 + 2 * batch_size))
    positions = ((128, 129) if layout == "BNSD" else (0, 1)) * batch_size
    attention = SimpleNamespace(query_start_loc=offsets, seq_lens=lengths)
    if batch_size == 1:
        # The probe must report a trailing position independently of input_ids.
        positions += (99,)
    batch = SimpleNamespace(req_ids=ids)
    runtime = SimpleNamespace(
        _forward=forward, graph_manager=graph, prepare_inputs=lambda: ({}, batch)
    )

    def execute(frame: Any) -> Any:
        runtime.prepare_inputs()
        if packed:
            return runtime._forward(torch.tensor(tokens), torch.tensor(positions), (), attention)
        return runtime._forward(tokens, positions, (), attention)

    owner = SimpleNamespace(execute=execute)
    runtime.beam_execution = owner
    runtime.vllm_config = SimpleNamespace(model_config=SimpleNamespace(enforce_eager=False))
    probe = NPUV2BeamTrace(runtime, capture_prefill_inputs=True)
    metadata = SimpleNamespace(
        session_init=None,
        session_id="batch",
        owner_generation=1,
        beam_params=SimpleNamespace(beam_width=2, dynamic_beam_widths=None),
        output_options=SimpleNamespace(num_return_sequences=2),
    )
    frame = SimpleNamespace(**{GR_STAGE_OUTPUT_ATTR: {"batch": metadata}})
    try:
        if fails:
            with pytest.raises(RuntimeError, match="forward failed"):
                owner.execute(frame)
        else:
            assert owner.execute(frame) == "observed"
    finally:
        events = probe.finish()
    assert owner.execute is execute and runtime._forward is forward
    (event,) = events
    assert event["input_request_ids"] == list(ids)
    if not fails:
        assert event["input_ids"] == list(tokens)
        assert event["positions"] == list(positions)
        assert event["positions_shape"] == [len(positions)]
        expected_layout = graph.last_prefill_replay[0] if mode == "FULL" else None
        assert event["prefill_layout"] == expected_layout
        assert event["attention"] == {"query_start_loc": list(offsets), "seq_lens": list(lengths)}
        assert event["runtime_mode"] == mode
        assert event["padded_tokens"] == (bucket if mode == "FULL" else len(tokens))
        assert event["gr_prefill_replay_delta"] == ({str(bucket): 1} if mode == "FULL" else {})
    json.dumps(events, allow_nan=False)


def _user_kv_frame(computed: int, full: int, plan: Any) -> SimpleNamespace:
    from vllm_gr.v1.beam.dispatch import GR_STAGE_OUTPUT_ATTR

    metadata = SimpleNamespace(
        session_id="batch",
        session_init=None,
        owner_generation=1,
        dispatch_id=0,
        stage_index=0,
        kind="prefill",
        decode_step=None,
        produces_output=True,
        request_ids=("r0",),
        num_prompt_tokens_by_request=(full,),
        num_prompt_tokens=full,
        beam_params=SimpleNamespace(beam_width=2, dynamic_beam_widths=None),
        output_options=SimpleNamespace(num_return_sequences=2),
        user_kv_plan=plan,
    )
    return SimpleNamespace(
        scheduled_new_reqs=[SimpleNamespace(num_computed_tokens=computed)],
        **{GR_STAGE_OUTPUT_ATTR: {"batch": metadata}},
    )


@pytest.mark.cpu_test
@pytest.mark.l1
@pytest.mark.parametrize("cached", [None, 0, 128])
def test_user_kv_trace_distinguishes_native_hit_miss_and_repeat(cached: int | None) -> None:
    from vllm_gr.user_kv import UserKVPrefillPlan

    # The native prefix hit and repeated populate schedule the same suffix.
    computed = 0 if cached == 0 else 128
    query = 136 - computed
    graph = SimpleNamespace(replays={"TND": 0}, last_prefill_replay=("TND", query))

    def forward(*args: Any) -> None:
        graph.replays["TND"] += 1
        if cached == 128:
            graph.replays["repeat"] = 1  # Created on the first repeat replay.

    attention = SimpleNamespace(
        query_start_loc=(0, query),
        seq_lens=(136,),
        block_table=torch.tensor([[1, 2]]),
        slot_mapping=torch.arange(128 + computed, 128 + 136),
    )
    runtime = SimpleNamespace(
        graph_manager=graph,
        _forward=forward,
        prepare_inputs=None,
        kv_cache=SimpleNamespace(block_size=128),
        vllm_config=SimpleNamespace(model_config=SimpleNamespace(enforce_eager=False)),
    )
    runtime.beam_execution = SimpleNamespace(
        execute=lambda _: runtime._forward(range(query), range(computed, 136), (), attention)
    )
    source = (1, 136, 0) if cached == 128 else None
    plan = None if cached is None else UserKVPrefillPlan("populate", cached, source)
    frame = _user_kv_frame(computed, 136, plan)
    probe = NPUV2BeamTrace(runtime, capture_user_kv=True)
    try:
        runtime.beam_execution.execute(frame)
    finally:
        (event,) = probe.finish()
    assert event["computed_tokens"] == computed
    assert event["user_kv_managed"] is (cached is not None)
    assert event["user_kv_cached_tokens"] == cached
    assert event["gr_prefill_replay_delta"] == {str(query): 1}


@pytest.mark.cpu_test
@pytest.mark.l1
def test_user_kv_trace_tracks_cross_group_fill_and_hit() -> None:
    from vllm_ascend_native.worker.input_batch import EagerInputBatch
    from vllm_gr.platforms.npu.repeat_delta import RepeatDeltas
    from vllm_gr.user_kv import UserKVPrefillPlan

    # The scheduler always requests the suffix on the original pages.
    source = (1, 1088, 0)
    frame = _user_kv_frame(1024, 1152, UserKVPrefillPlan("populate", 1024, source))
    request = SimpleNamespace(req_id="r0", prefill_token_ids=tuple(range(1152)))
    scheduled = EagerInputBatch(
        req_ids=("r0",),
        token_ids=request.prefill_token_ids[1024:],
        positions=tuple(range(1024, 1152)),
        query_start_loc=(0, 128),
        seq_lens=(1152,),
        block_tables=(tuple(range(1, 10)),),
        slot_mapping=tuple(range(9 * 128, 10 * 128)),
        logits_indices=(127,),
    )
    layer = torch.zeros((2, 28, 128, 1, 2), dtype=torch.bfloat16)
    cache = SimpleNamespace(num_blocks=19, block_size=128, device=layer.device, caches={0: layer})
    deltas = RepeatDeltas(budget=4096, page_offset=1, pages=8)
    runtime = SimpleNamespace(
        graph_manager=None,
        kv_cache=cache,
        prepare_inputs=lambda: ({}, scheduled),
        _forward=lambda tokens, positions, indices, metadata: metadata,
        vllm_config=SimpleNamespace(model_config=SimpleNamespace(enforce_eager=False)),
    )

    def execute(_: Any) -> Any:
        _, original = runtime.prepare_inputs()
        batch, _, key = deltas.prepare(cache, original, request, source, 1152, 1024)
        metadata = SimpleNamespace(
            query_start_loc=batch.query_start_loc,
            seq_lens=batch.seq_lens,
            block_table=torch.tensor(batch.block_tables),
            slot_mapping=torch.tensor(batch.slot_mapping),
        )
        result = runtime._forward(batch.token_ids, batch.positions, batch.logits_indices, metadata)
        if key is not None:
            # A different first page forces the hit to restore private pages too.
            layer[:, 20].view(torch.int16).fill_(1)
            deltas.remember(cache, key)
        return result

    runtime.beam_execution = SimpleNamespace(execute=execute)
    probe = NPUV2BeamTrace(runtime, capture_user_kv=True)
    try:
        forwards = [runtime.beam_execution.execute(frame) for _ in range(2)]
    finally:
        events = probe.finish()
    assert deltas.fills == deltas.hits == 1
    for event, forward, rows in zip(events, forwards, (1152, 128), strict=True):
        attention = event["attention"]
        assert len(attention["slot_mapping"]) == event["rows"] == rows
        assert attention["slot_mapping"] == forward.slot_mapping.tolist()
        assert attention["block_table"] == forward.block_table.tolist()
        assert attention["block_table"][0][0] == 20
    json.dumps(events, allow_nan=False)


@pytest.mark.cpu_test
@pytest.mark.l1
def test_score_trace_snapshots_valid_beams_before_decode() -> None:
    import torch

    from vllm_ascend_native.beam.state import BeamState
    from vllm_gr.v1.beam.dispatch import GR_STAGE_OUTPUT_ATTR

    def decode(frame: Any) -> None:
        # Decode may immediately reuse all three buffers from the previous stage.
        owner.beams.sequences.zero_()
        owner.beams.scores.zero_()
        owner.beams.valid_mask.zero_()

    owner = SimpleNamespace(execute=decode)
    runtime = SimpleNamespace(
        beam_execution=owner,
        _forward=None,
        prepare_inputs=None,
        vllm_config=SimpleNamespace(model_config=SimpleNamespace(enforce_eager=True)),
    )
    request_ids = ("r0", "r1")
    sa = BeamState(
        sequences=torch.tensor([[[101], [102]], [[107], [108]]]),
        scores=torch.tensor([[-0.125, -0.25], [-0.375, -torch.inf]]),
        parent_history=None,
        valid_mask=torch.tensor([[True, True], [True, False]]),
    )
    sb = BeamState(
        sequences=torch.tensor([[[102, 201], [101, 202]], [[107, 203], [107, 204]]]),
        scores=torch.tensor([[-0.5, -torch.inf], [-0.625, -0.75]]),
        parent_history=None,
        valid_mask=torch.tensor([[True, False], [True, True]]),
    )
    probe = NPUV2BeamTrace(runtime, capture_scores=True)
    try:
        for stage, beams in enumerate((sa, sb), start=1):
            owner.beams = beams
            metadata = SimpleNamespace(
                session_id="batch",
                session_init=None,
                owner_generation=1,
                dispatch_id=stage,
                stage_index=stage,
                kind="decode",
                decode_step=stage - 1,
                produces_output=True,
                request_ids=request_ids,
                num_prompt_tokens_by_request=(128, 128),
                num_prompt_tokens=256,
                beam_params=SimpleNamespace(beam_width=2, dynamic_beam_widths=None),
                output_options=SimpleNamespace(num_return_sequences=2),
            )
            owner.execute(SimpleNamespace(**{GR_STAGE_OUTPUT_ATTR: {"batch": metadata}}))
    finally:
        events = probe.finish()

    first, second = events
    assert first["request_ids"] == second["request_ids"] == request_ids
    assert first["previous_beams"] == [[[101, -0.125], [102, -0.25]], [[107, -0.375]]]
    assert second["previous_beams"] == [
        [[102, 201, -0.5]],
        [[107, 203, -0.625], [107, 204, -0.75]],
    ]


pytestmark = pytest.mark.cpu_test
