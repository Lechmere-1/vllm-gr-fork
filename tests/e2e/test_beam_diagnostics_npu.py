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
    ("mode", "batch_size"),
    [("NONE", 2), ("PIECEWISE", 2), ("FULL", 2), ("FULL", 1)],
)
@pytest.mark.parametrize("fails", [False, True])
def test_forward_probe_observes_real_arguments_and_restores(
    mode: str,
    batch_size: int,
    fails: bool,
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
    graph = SimpleNamespace(
        replays={"TND": 0, "piecewise_decode": 0}, last_prefill_replay=("TND", 8)
    )

    def forward(*args: Any) -> str:
        if fails:
            raise RuntimeError("forward failed")
        if mode != "NONE":
            graph.replays["TND" if mode == "FULL" else "piecewise_decode"] += 1
        return "observed"

    lengths = (2,) * batch_size
    offsets = tuple(range(0, 2 * batch_size + 1, 2))
    tokens = tuple(range(10, 10 + 2 * batch_size))
    positions = (0, 1) * batch_size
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
        assert event["padded_tokens"] == (8 if mode == "FULL" else len(tokens))
        assert event["gr_prefill_replay_delta"] == ({"8": 1} if mode == "FULL" else {})
    json.dumps(events, allow_nan=False)


@pytest.mark.cpu_test
@pytest.mark.l1
def test_score_trace_snapshots_valid_beams_before_decode() -> None:
    import torch

    from vllm_gr.platforms.npu.beam_state import BeamState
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
