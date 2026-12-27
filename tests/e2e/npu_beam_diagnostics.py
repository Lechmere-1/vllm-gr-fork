# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
# mypy: disable-error-code="misc"
"""Test-only forward metadata/replay counters; no model-operator instrumentation."""

from __future__ import annotations

from typing import Any


def _trace_ints(values: Any) -> list[int]:
    # Packed Prefill passes device tensors. Snapshot the whole vector before
    # RPC so the trace never contains scalar tensors or NumPy scalars.
    return list(values.tolist() if hasattr(values, "tolist") else values)


class NPUV2BeamTrace:
    """Observe the real GR frame, eager input metadata and graph replay counters."""

    def __init__(
        self,
        runner: Any,
        *,
        capture_prefill_inputs: bool = False,
        capture_user_kv: bool = False,
        capture_scores: bool = False,
    ) -> None:
        from vllm_gr.v1.beam.dispatch import GR_STAGE_OUTPUT_ATTR
        from vllm_gr.v1.beam.execution_batch import BeamBatchExecutionView

        self.runtime = runner
        self.execution = self.runtime.beam_execution
        self.events: list[dict[str, Any]] = []
        capture_inputs = capture_prefill_inputs or capture_user_kv
        execute = self.execution.execute
        forward = self.runtime._forward
        prepare = self.runtime.prepare_inputs
        self._originals = (
            (self.execution, "execute", vars(self.execution).get("execute")),
            (self.runtime, "_forward", vars(self.runtime).get("_forward")),
            (self.runtime, "prepare_inputs", vars(self.runtime).get("prepare_inputs")),
        )
        event: dict[str, Any] | None = None

        def observe_execute(frame: Any) -> Any:
            nonlocal event
            (metadata,) = getattr(frame, GR_STAGE_OUTPUT_ATTR).values()
            view = BeamBatchExecutionView.from_stage_metadata(metadata)
            params = metadata.beam_params
            event = dict(
                stage=view.stage_index,
                session_id=metadata.session_id,
                owner_generation=metadata.owner_generation,
                request_ids=view.request_ids,
                kind=view.kind,
                input_width=view.input_width,
                output_width=view.output_width,
                candidate_top_k=view.candidate_top_k,
                dynamic_state=(
                    metadata.output_options.num_return_sequences < params.beam_width
                    or any(
                        width != params.beam_width for width in (params.dynamic_beam_widths or ())
                    )
                ),
                enforce_eager=runner.vllm_config.model_config.enforce_eager,
            )
            if request := metadata.session_init:
                event["session_items"] = tuple(item.request.request_id for item in request.items)
            if capture_user_kv and view.kind == "prefill":
                (scheduled,) = frame.scheduled_new_reqs
                event["computed_tokens"] = scheduled.num_computed_tokens
                plan = metadata.user_kv_plan
                event["user_kv_managed"] = plan is not None
                event["user_kv_cached_tokens"] = plan.cached_tokens if plan is not None else None
            if capture_scores and view.stage_index:
                # Snapshot the preceding decision before Decode reuses its buffers.
                # Host reads synchronize, so keep them out of normal graph tests.
                state = self.execution.beams
                event["previous_beams"] = [
                    [
                        list(tokens) + [score]
                        for tokens, score, keep in zip(ids, scores, valid, strict=True)
                        if keep
                    ]
                    for ids, scores, valid in zip(
                        state.sequences.tolist(),
                        state.scores.tolist(),
                        state.valid_mask.tolist(),
                        strict=True,
                    )
                ]
            self.events.append(event)
            try:
                return execute(frame)
            finally:
                event = None

        def observe_prepare(*args: Any, **kwargs: Any) -> Any:
            states, batch = prepare(*args, **kwargs)
            if capture_inputs and event is not None and event["kind"] == "prefill":
                event["input_request_ids"] = list(batch.req_ids)
            return states, batch

        def observe_forward(
            input_ids: Any, positions: Any, indices: Any, metadata: Any, **kwargs: Any
        ) -> Any:
            if event is None:
                return forward(input_ids, positions, indices, metadata, **kwargs)
            graph = self.runtime.graph_manager
            before = dict(graph.replays) if graph is not None else {}
            result = forward(input_ids, positions, indices, metadata, **kwargs)
            after = graph.replays if graph is not None else {}
            changed = [mode for mode in after if after[mode] != before.get(mode, 0)]
            num_tokens = len(input_ids)
            replay = {}
            padded = num_tokens
            prefill_layout = None
            if changed and changed[0] in ("TND", "BSND", "BNSD"):
                prefill_layout, padded = graph.last_prefill_replay
                replay[str(padded)] = after[prefill_layout] - before[prefill_layout]
            runtime_mode = "FULL" if changed else "NONE"
            if "piecewise_decode" in changed:
                runtime_mode = "PIECEWISE"
            event.update(
                runtime_mode=runtime_mode,
                rows=num_tokens,
                actual_tokens=num_tokens,
                padded_tokens=padded,
                gr_prefill_replay_delta=replay,
            )
            if capture_scores and not capture_user_kv and event["kind"] == "prefill":
                event["prefill_layout"] = prefill_layout
            if capture_inputs and event["kind"] == "prefill":
                event.update(
                    input_ids=_trace_ints(input_ids),
                    positions=_trace_ints(positions),
                    input_ids_shape=[num_tokens],
                    positions_shape=[len(positions)],
                    prefill_layout=prefill_layout,
                )
                event["attention"] = {
                    "query_start_loc": list(metadata.query_start_loc),
                    "seq_lens": list(metadata.seq_lens),
                }
                if capture_user_kv:
                    # Cross-group replay can replace both the query and its pages after prepare.
                    event["attention"].update(
                        block_size=self.runtime.kv_cache.block_size,
                        block_table=metadata.block_table.tolist(),
                        slot_mapping=_trace_ints(metadata.slot_mapping),
                    )
            if capture_user_kv:
                event["beam_acl_replays"] = after.get("decode", 0) - before.get("decode", 0)
            return result

        self.execution.execute = observe_execute
        self.runtime._forward = observe_forward
        self.runtime.prepare_inputs = observe_prepare

    def finish(self) -> list[dict[str, Any]]:
        for owner, name, previous in self._originals:
            if previous is None:
                delattr(owner, name)
            else:
                setattr(owner, name, previous)
        return self.events
