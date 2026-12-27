# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Regression for identity output selection in a padded, sampled TND graph."""

from contextlib import nullcontext
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import pytest
import torch

pytestmark = [pytest.mark.l1, pytest.mark.cpu_test]


def test_identity_indices_still_replay_tnd() -> None:
    pytest.importorskip("vllm")
    from vllm_ascend_native.graph.manager import AscendGraphManager
    from vllm_ascend_native.graph.prefill import PrefillGraph
    from vllm_ascend_native.ops.final_mlp import TILE, FinalRows
    from vllm_ascend_native.worker.model_runner import AscendModelRunner

    runner = AscendModelRunner.__new__(AscendModelRunner)
    manager = AscendGraphManager.__new__(AscendGraphManager)
    manager.runner = runner
    manager._task_update_error = None
    manager.replays = {"TND": 0}
    manager.misses = 0
    manager.bsnd_specs = ()
    manager.buckets = (1024,)
    manager.max_batch = 8
    manager.max_kvlen = 1024
    manager.cols = 8
    manager.update_stream = object()
    manager.device = runner.device = torch.device("cpu")
    manager.terminal_layer = "model.layers.27.self_attn.attn"
    runner.graph_manager = manager
    runner._weights_valid = True
    runner.requests = {}
    runner.beam_execution = NS(session=object())
    runner.vllm_config = NS()
    runner._mask = lambda: None
    runner.kv_cache = NS(num_blocks=128, block_size=128, apply_scheduler_updates=Mock())
    runner._forward_hidden = Mock(side_effect=lambda ids, *_: ids[:, None].clone())
    rows = FinalRows(1024, "cpu")
    entry = PrefillGraph(
        "TND",
        1024,
        8,
        torch.zeros(1024, dtype=torch.long),
        torch.zeros(1024, dtype=torch.long),
        torch.zeros(1024, dtype=torch.int32),
        torch.arange(128 * 128, 128 * 128 + 1024, dtype=torch.int32),
        torch.zeros(8, 8, dtype=torch.int32),
        1024,
        graph=Mock(),
        output=torch.zeros(1024, 1, dtype=torch.long),
        final_rows=rows,
    )
    manager.prefill = {("TND", 1024, 0): entry}
    entry.update = Mock()

    def run_graph() -> None:
        # Expose live rows only. A stale, padded or missing index returns zero.
        entry.output.copy_(rows.restore(rows.gather(entry.ids[:, None])))

    entry.graph.replay.side_effect = run_graph

    def step(
        lengths: tuple[int, ...], order: tuple[int, ...], stage_head: bool = True
    ) -> list[int]:
        runner.requests = {}
        reqs = []
        offset = 1
        for i, length in enumerate(lengths):
            tokens = tuple(range(1 + i * 2048, 1 + i * 2048 + length))
            end = offset + (length + 127) // 128
            reqs.append(
                NS(
                    req_id=str(i),
                    prompt_token_ids=tokens,
                    prefill_token_ids=tokens,
                    replay_start=0,
                    num_computed_tokens=0,
                    block_ids=(list(range(offset, end)),),
                )
            )
            offset = end
        schedule = NS(
            scheduled_new_reqs=reqs,
            num_scheduled_tokens=dict(zip((r.req_id for r in reqs), lengths, strict=True)),
            total_num_scheduled_tokens=sum(lengths),
            finished_req_ids=(),
            scheduled_cached_reqs=NS(req_ids=()),
            kv_cache_block_copies=(),
        )
        request_ids = tuple(str(i) for i in order)
        selector = Mock(side_effect=lambda x: x + 100)
        runner.model = NS(compute_logits=Mock(side_effect=lambda x: x + 200))
        expected = [reqs[i].prompt_token_ids[-1] for i in order]
        result = runner.execute_step(
            schedule,
            decode_token_ids={},
            output_request_ids=request_ids,
            logits_projection=selector if stage_head else None,
        )
        assert result.req_ids == request_ids
        assert selector.call_count == int(stage_head)
        assert runner.model.compute_logits.call_count == int(not stage_head)
        assert result.logits[:, 0].tolist() == [t + (100 if stage_head else 200) for t in expected]
        return [sum(lengths[: i + 1]) - 1 for i in order]

    cases = (
        ((1,) * 4, (3, 2, 1, 0)),
        ((1,) * 4, (0, 1, 2, 3)),
        ((1,), (0,)),
        ((1,) * 8, tuple(range(8))),
        ((1, 127, 129, 1), (1, 3, 0, 2)),
        ((128, 1, 1, 894), (3, 1, 2, 0)),
        ((1,), (0,)),
    )
    with patch("vllm.config.set_current_vllm_config", nullcontext):
        for count, (lengths, order) in enumerate(cases, 1):
            live = step(lengths, order, stage_head=count % 2 == 1)
            assert manager.replays["TND"] == count, (lengths, order, manager.misses)
            assert entry.graph.replay.call_count == count
            assert rows.indices[: len(live)].tolist() == live
            assert rows.indices[len(live) :].min().item() >= rows.capacity
            assert rows.indices.unique().numel() == TILE
            assert entry.update.call_args.args[1][-1] == 1024
        runner._forward_hidden.assert_not_called()
        assert manager.misses == 0
        # If padding cannot fit the model context, retain the native fallback.
        manager.max_kvlen = 512
        step((1,) * 4, tuple(range(4)))
        assert manager.misses == 1
        assert manager.replays["TND"] == len(cases)
        runner._forward_hidden.assert_called_once()

        # A projection that needs any nonterminal row must run the full model.
        # This also covers duplicated endpoints and incomplete request sets.
        for selected in ((1, 6), (2, 2), (2,)):
            runner._forward_hidden.reset_mock()
            logits = runner._forward(
                torch.arange(7),
                torch.arange(7),
                selected,
                NS(query_start_loc=(0, 3, 7)),
                logits_projection=lambda x: x,
            )
            runner._forward_hidden.assert_called_once()
            assert logits[:, 0].tolist() == list(selected)
            assert entry.graph.replay.call_count == len(cases)
