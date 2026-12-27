# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Convert execution results into GR stage receipts and terminal outputs."""

from __future__ import annotations

import numpy as np

from vllm_gr.v1.beam import batch_contracts
from vllm_gr.v1.beam.batch_contracts import (
    BEAM_BATCH_PROTOCOL_VERSION,
    BeamBatchFailure,
    BeamBatchOutput,
    BeamBatchResult,
    BeamOutputSequence,
    BeamRequestOutput,
    BeamSequenceColumns,
)
from vllm_gr.v1.beam.dispatch import (
    GR_RETIRE_RESULT_ATTR,
    GR_WORKER_RESULT_ATTR,
    GRRetireResult,
    GRWorkerResult,
)
from vllm_gr.v1.worker.outputs import GRModelRunnerOutput

from .beam.sid_exclusions import EMPTIED_BY_EXCLUSIONS

logical_output = GRModelRunnerOutput.logical


def rejected_output(request_ids, metadata, reason: str | None):
    """Report the failed dispatch once while draining any issued successors."""
    failure = None
    if reason is not None:
        failure = BeamBatchResult(
            BEAM_BATCH_PROTOCOL_VERSION,
            metadata.session_id,
            None,
            BeamBatchFailure("user_kv_replay_rejected", reason, None),
        )
    output = logical_output(request_ids, rejected=True)
    return attach_stage_receipt(output, metadata, failure, rejected=True)


def retire_output(metadata):
    output = logical_output()
    result = GRRetireResult(
        metadata.session_id, metadata.owner_generation, metadata.retire_id, True
    )
    setattr(output, GR_RETIRE_RESULT_ATTR, result)
    return output


def attach_stage_receipt(
    output, metadata, terminal=None, *, resources_released=False, rejected=False
):
    receipt = GRWorkerResult(
        metadata.session_id,
        metadata.dispatch_id,
        metadata.stage_index,
        0 if rejected else 1,
        metadata.output_device_state,
        rejected or metadata.is_last_stage,
        terminal,
        resources_released,
        metadata.owner_generation,
    )
    setattr(output, GR_WORKER_RESULT_ATTR, {metadata.session_id: receipt})
    return output


def _format_stopped_rows(tokens, parents, scores, stop_ids, prompt_len, penalty, options):
    ranked = []
    for index, (row, raw_score) in enumerate(zip(tokens, scores, strict=True)):
        stop = next((i for i, token in enumerate(row) if token in stop_ids), None)
        length = len(row) if stop is None else stop + 1
        score = float(raw_score)
        rank = score / (float(prompt_len + length) ** penalty)
        ranked.append((rank, score, index, length, stop))
    ranked.sort(key=lambda item: (item[0], item[1], -item[2]), reverse=True)
    outputs = []
    for _, score, index, length, stop in ranked[: options.num_return_sequences]:
        end = length - (stop is not None and not options.include_stop_token)
        outputs.append(
            BeamOutputSequence(
                tuple(tokens[index, :end].tolist()),
                score if options.include_cumulative_logprob else None,
                tuple(parents[index, :end].tolist()) if parents is not None else (),
                "length" if stop is None else "stop",
                None if stop is None else int(tokens[index, stop]),
            )
        )
    return tuple(outputs)


def _empty_failure(i: int) -> BeamBatchFailure:
    # Use the shared constructor when the public exclusion API is installed.
    shared = getattr(batch_contracts, "emptied_prompt_failure", None)
    if shared is not None:
        return shared(i)
    return BeamBatchFailure(
        "excluded_sids_emptied_prompt",
        f"excluded_sids removed every candidate of prompt {i} at SID step 2",
        i,
    )


def format_terminal(payload, metadata, request_ids, steps):
    """Materialize owned terminal columns/rows after the D2H event completes."""
    options = metadata.output_options
    params = metadata.beam_params
    stop_ids = set(params.stop_token_ids) if not params.ignore_stop_tokens else set()
    prompt_lens = (
        metadata.num_prompt_tokens_by_request or (metadata.num_prompt_tokens,) if stop_ids else ()
    )
    packed = payload.numpy()
    # A generic empty row must not hide an explicit exclusion failure later
    # in the same batch. Keep the first explicit prompt in request order.
    excluded = np.flatnonzero(packed[:, 0, -1] == EMPTIED_BY_EXCLUSIONS)
    if excluded.size:
        return BeamBatchResult(
            BEAM_BATCH_PROTOCOL_VERSION, metadata.session_id, None, _empty_failure(int(excluded[0]))
        )
    items = []
    for i, rid in enumerate(request_ids):
        rows = packed[i, packed[i, :, -1] > 0]
        count = len(rows)
        if not count:
            return BeamBatchResult(
                BEAM_BATCH_PROTOCOL_VERSION,
                metadata.session_id,
                None,
                BeamBatchFailure("no_valid_beams", "No valid Beam candidates", i),
            )
        tokens = rows[:, :steps]
        parents = rows[:, steps : 2 * steps] if options.include_parent_beam_indices else None
        scores = (
            rows[:, -2].view(np.float32) if options.include_cumulative_logprob or stop_ids else None
        )
        sequences: BeamSequenceColumns | tuple[BeamOutputSequence, ...]
        if stop_ids:
            assert scores is not None
            sequences = _format_stopped_rows(
                tokens, parents, scores, stop_ids, prompt_lens[i], params.length_penalty, options
            )
        elif count >= 64:
            # Immutable bytes own their memory independently of the reusable
            # pinned transfer slot and avoid per-path objects in the Worker.
            sequences = BeamSequenceColumns(
                count,
                steps,
                tokens.astype("<i4", copy=False).tobytes(),
                scores.astype("<f4", copy=False).tobytes() if scores is not None else None,
                parents.astype("<i4", copy=False).tobytes() if parents is not None else None,
            )
        else:
            sequences = tuple(
                BeamOutputSequence(
                    tuple(tokens[j].tolist()),
                    float(scores[j]) if scores is not None else None,
                    tuple(parents[j].tolist()) if parents is not None else (),
                    "length",
                    None,
                )
                for j in range(count)
            )
        items.append(BeamRequestOutput(i, rid, sequences))
    return BeamBatchResult(
        BEAM_BATCH_PROTOCOL_VERSION, metadata.session_id, BeamBatchOutput(tuple(items)), None
    )
