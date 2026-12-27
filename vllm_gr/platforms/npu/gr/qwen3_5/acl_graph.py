# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Dependent ACL graphs for Qwen3.5 Beam stages on Ascend."""

from __future__ import annotations

from contextlib import ExitStack
from dataclasses import dataclass
from typing import Any

import torch

from vllm_ascend_native.graph import _cleanup_on_graph_error
from vllm_ascend_native.graph.manager import AscendGraphManager
from vllm_gr.logger import init_logger

from ..beam.base import BeamStagePlan

logger = init_logger(__name__)


@dataclass
class StageGraph:
    """One forward with fixed device addresses shared with the next stage."""

    ids: torch.Tensor
    positions: torch.Tensor
    parents: torch.Tensor | None
    bindings: Any = None
    history: Any = None
    graph: Any = None
    output: torch.Tensor | None = None


class HybridGraphManager(AscendGraphManager):
    """Keep each dependent history alive until the last reader completes."""

    requires_recapture = True

    def __init__(self, runner, settings, options, *, gr, constrained=False):
        if gr.beam_graph_active and not gr.deployment.prefill_graph_enabled:
            raise ValueError("Dependent Decode graphs require Prefill graph replay")
        self.gr = gr
        super().__init__(runner, settings, options, constrained=constrained)
        self.stages: dict[int, StageGraph] = {}
        self.stage_key: tuple[int, tuple[int, ...], int, str] | None = None
        self.last_stage = -1
        self.stage_replays: dict[int, int] = {}

    def _capture_stage(self, entry: StageGraph, plan: BeamStagePlan):
        state = plan.state

        def forward():
            return state.forward_hidden(self.runner.get_model(), entry.ids, entry.positions)

        capture_stream = self.capture_stream
        assert capture_stream is not None
        serving = torch.npu.current_stream()
        capture_stream.wait_stream(serving)
        with torch.npu.stream(capture_stream):
            entry.bindings = state.bind(entry.positions, entry.parents)
            history = state.snapshot()
            try:
                forward()
                capture_stream.synchronize()
            finally:
                state.restore(history)
            entry.graph = torch.npu.NPUGraph()
            with torch.npu.graph(entry.graph, stream=capture_stream):
                entry.output = forward()
        serving.wait_stream(capture_stream)

    def replay(self, ids, positions, metadata, *, user_kv_prefill=None, require_full_decode=False):
        if isinstance(metadata, BeamStagePlan):
            return self._replay_stage(ids, positions, metadata)
        return super().replay(
            ids,
            positions,
            metadata,
            user_kv_prefill=user_kv_prefill,
            require_full_decode=require_full_decode,
        )

    def _record_stage_prefill(self, bucket: int) -> None:
        self.replays["stage_prefill"] = self.replays.get("stage_prefill", 0) + 1
        self.last_prefill_replay = ("stage_prefill", bucket)

    @staticmethod
    def _replay_exact(entry, ids, positions):
        """Replay a full-shape forward after its history or page bindings are ready."""
        entry.ids.copy_(ids)
        entry.positions.copy_(positions)
        entry.graph.replay()

    def _replay_stage(self, ids, positions, plan: BeamStagePlan):
        view = plan.view
        step = view.stage_index
        if not (self.gr.beam_graph_active if step else self.gr.deployment.prefill_graph_enabled):
            return None
        key = (
            view.batch_size,
            tuple(view.num_prompt_tokens_by_request),
            view.beam_width,
            plan.decode_mode,
        )
        if step and (key != self.stage_key or self.last_stage != step - 1):
            raise RuntimeError("Decode graph requires its matching preceding Beam stage")
        if key != self.stage_key:
            if self.stages:
                self.close()
            self.stage_key = key

        first = step not in self.stages
        if first:
            with _cleanup_on_graph_error(self.close):
                if self.capture_stream is None:
                    self.capture_stream = torch.npu.Stream(device=self.device)
                # Keep independent pools. Later stages still read earlier outputs.
                parents = plan.parents.clone() if plan.parents is not None else None
                entry = StageGraph(ids.clone(), positions.clone(), parents)
                self.stages[step] = entry
                self._capture_stage(entry, plan)
                entry.history = plan.state.snapshot()
        entry = self.stages[step]
        if entry.parents is not None:
            if plan.parents is None or plan.parents.shape != entry.parents.shape:
                raise RuntimeError("Beam parent indices do not match the captured stage")
            entry.parents.copy_(plan.parents)
        self._replay_exact(entry, ids, positions)
        plan.state.restore(entry.history)
        self.last_stage = step
        self.stage_replays[step] = self.stage_replays.get(step, 0) + 1
        if step:
            self.replays["decode"] += 1
        else:
            self._record_stage_prefill(positions.shape[-1])
        log = logger.info if first else logger.debug
        log(
            "GR_STAGE_GRAPH rank=%d event=replay step=%d global_rows=%d local_rows=%d mode=%s",
            plan.state.rank,
            step,
            positions.shape[-1],
            ids.shape[0],
            plan.decode_mode,
        )
        return entry.output

    def status(self):
        status = super().status()
        decode_shapes = status["decode_shapes"]
        prefill_shapes = status["prefill_shapes"]
        stage_status: dict[str, Any] = {}
        if self.stages:
            assert self.stage_key is not None
            batch, lengths, width, mode = self.stage_key
            prefill_shapes.append(("stage", sum(lengths), batch))
            if 1 in self.stages:
                decode_shapes.append((batch, width))
            stage_status = {
                "stage_graphs": sorted(self.stages),
                "stage_replays": dict(self.stage_replays),
                "stage_decode_mode": mode,
            }
        status.update(stage_status)
        status["decode_mode"] = stage_status.get("stage_decode_mode") or "hybrid"
        if self.stages:
            status["mode"] = "acl_graph"
        return status

    def _has_graph_resources(self) -> bool:
        return super()._has_graph_resources() or bool(self.stages)

    def _reset_graphs(self):
        # The inherited close() synchronizes before releasing any bindings.
        try:
            with ExitStack() as reset:
                reset.callback(super()._reset_graphs)
                for entry in self.stages.values():
                    if entry.graph is not None:
                        reset.callback(entry.graph.reset)
        finally:
            self.stages.clear()
            self.stage_key = None
            self.last_stage = -1
