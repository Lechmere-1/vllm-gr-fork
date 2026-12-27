# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Exercise native paged and hybrid Beam paths and dependent ACL graphs."""

from collections.abc import Callable
from types import SimpleNamespace
from typing import Any, TypeVar
from unittest.mock import Mock

import pytest
import torch
from msgspec.structs import replace

from tests.helpers.beam_requests import make_batch_request
from vllm_gr.config import GRConfig
from vllm_gr.v1.beam.batch_contracts import BeamBatchRequest, BeamSequenceColumns
from vllm_gr.v1.beam.dispatch import (
    GRDeviceStateRef,
    GRStageKind,
    GRStageMetadata,
)

_Test = TypeVar("_Test", bound=Callable[..., None])
_parametrize: Callable[..., Callable[[_Test], _Test]] = pytest.mark.parametrize
_inference_mode: Callable[[], Callable[[_Test], _Test]] = torch.inference_mode

pytestmark = [pytest.mark.l2, pytest.mark.npu_test]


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


@_parametrize(("length", "width"), [(3, 4), (10240, 128)])
def test_hybrid_and_paged_beam_share_search(
    monkeypatch: pytest.MonkeyPatch, length: int, width: int
) -> None:
    """Feed identical local logits through both stage paths without loading a model."""
    from contextlib import nullcontext

    import vllm.config
    import vllm.forward_context

    from vllm_ascend_native.worker.model_runner import AscendModelRunner
    from vllm_gr.constraints.backend import ConstraintOutput
    from vllm_gr.platforms.npu.gr import output as gr_output
    from vllm_gr.platforms.npu.gr.beam import provider
    from vllm_gr.platforms.npu.gr.beam.base import BeamStagePlan
    from vllm_gr.platforms.npu.gr.beam.hybrid_runner import HybridModelRunner
    from vllm_gr.platforms.npu.gr.beam.runner import AscendBeamExecution
    from vllm_gr.platforms.npu.gr.platform import AscendGRPlatform
    from vllm_gr.platforms.npu.gr.qwen3_5.state import HybridState

    monkeypatch.setattr(vllm.config, "set_current_vllm_config", lambda *_: nullcontext())

    context = Mock(return_value=nullcontext())
    monkeypatch.setattr(vllm.forward_context, "set_forward_context", context)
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
        runner_cls = HybridModelRunner if hybrid else AscendModelRunner
        runtime: Any = runner_cls(
            SimpleNamespace(),
            torch.device("cpu"),
            beam_provider=provider,
            stage_adapter=AscendGRPlatform().get_stage_adapter(),
        )
        runtime.model = model
        runtime._weights_valid = True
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
        table = Mock()
        table.acquire.return_value = ("v1", backend)
        beam = AscendBeamExecution(runtime, config, {}, table, output_handler=gr_output)
        runtime.beam_execution = beam
        context.reset_mock()
        forward = Mock(wraps=runtime._forward)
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
        assert forward.call_count == 3
        if hybrid:
            assert [c.kwargs["num_tokens"] for c in context.call_args_list] == [
                length,
                width,
                width,
            ]
            assert all(c.args[0].dtype == torch.int32 for c in forward.call_args_list)
            stages.extend(call.args[3] for call in forward.call_args_list)
            assert [plan.view.stage_index for plan in stages] == [0, 1, 2]
        else:
            assert runtime.kv_cache.apply_scheduler_updates.call_count == 3
        result = output.get_output().gr_worker_results[request.batch_id].terminal_result
        table.release.assert_called_once_with("v1")
        beam.assert_drained()
        if hybrid:
            runtime.shutdown()
            assert beam.history is None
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


@_inference_mode()
def test_dependent_graphs_bind_parents_reuse_and_invalidate() -> None:
    """Replay real ACL graphs across two requests with different parent indices."""
    pytest.importorskip("torch_npu")
    if not torch.npu.is_available():
        pytest.skip("Ascend NPU is unavailable")

    from vllm_gr.platforms.npu.gr.beam.base import BeamStagePlan
    from vllm_gr.platforms.npu.gr.graph import build_graph_manager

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
    manager = build_graph_manager(runner, gr, {}, staged=True)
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

    def run(step: int, ids: list[int], parents: list[int] | None, length: int = 4) -> list[int]:
        view: Any = SimpleNamespace(
            batch_size=1,
            num_prompt_tokens_by_request=(length,),
            stage_index=step,
            beam_width=4,
        )
        tokens = torch.tensor(ids, device=device, dtype=torch.int32)
        indices = torch.tensor(parents, device=device) if parents is not None else None
        positions = torch.full_like(tokens, step)
        plan = BeamStagePlan(view, tokens, indices, "test", state, positions)
        output = manager.replay(
            tokens, positions, plan, user_kv_prefill=None, require_full_decode=False
        )
        return list(output.tolist())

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
        assert run(0, [7] * 8, None, 8) == [7] * 8
        assert manager.status()["stage_graphs"] == [0]
        assert manager.status()["decode_shapes"] == []
    finally:
        manager.close()
    assert manager.status()["mode"] == "eager"
