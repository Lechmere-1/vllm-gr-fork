# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Translate native V2 scheduler frames into an eager single-rank input batch."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from vllm.v1.core.sched.output import SchedulerOutput


@dataclass(frozen=True)
class RequestState:
    prompt_len: int
    computed_tokens: int
    block_ids: tuple[int, ...]


@dataclass(frozen=True)
class EagerInputBatch:
    req_ids: tuple[str, ...]
    token_ids: tuple[int, ...]
    positions: tuple[int, ...]
    query_start_loc: tuple[int, ...]
    seq_lens: tuple[int, ...]
    block_tables: tuple[tuple[int, ...], ...]
    slot_mapping: tuple[int, ...]
    logits_indices: tuple[int, ...]


def _single_group(block_ids: tuple[list[int], ...]) -> tuple[int, ...]:
    if len(block_ids) != 1:
        raise ValueError("Ascend V2 supports one full-attention KV cache group")
    return tuple(block_ids[0])


def prepare_input_batch(
    requests: Mapping[str, RequestState],
    output: SchedulerOutput,
    decode_token_ids: Mapping[str, int],
    *,
    block_size: int,
    num_blocks: int,
) -> tuple[dict[str, RequestState], EagerInputBatch]:
    """Consume the native logical schedule; the caller owns actual Decode IDs.

    Native cached-request messages do not carry sampled tokens on a single
    rank. The GR integration supplies those IDs, rather than interpreting
    scheduler accounting tokens as model input.
    """
    states = dict(requests)
    for req_id in output.finished_req_ids:
        states.pop(req_id, None)

    scheduled = output.num_scheduled_tokens
    step_tokens: dict[str, tuple[int, ...]] = {}
    for request in output.scheduled_new_reqs:
        req_id = request.req_id
        if req_id in states:
            raise ValueError(f"Duplicate request {req_id}")
        if request.prefill_token_ids is None:
            raise ValueError("Ascend V2 requires native prefill_token_ids")
        prompt = tuple(request.prefill_token_ids)
        if (
            request.replay_start != 0
            or request.prompt_token_ids is None
            or len(prompt) != len(request.prompt_token_ids)
        ):
            raise NotImplementedError("Ascend V2 does not support replayed or preempted requests")
        start = request.num_computed_tokens
        count = scheduled[req_id]
        if not 0 <= start < len(prompt) or count != len(prompt) - start:
            raise ValueError("Ascend V2 requires a complete uncached prompt suffix")
        blocks = _single_group(request.block_ids)
        states[req_id] = RequestState(len(prompt), start, blocks)
        step_tokens[req_id] = prompt[start:]

    cached = output.scheduled_cached_reqs
    for i, req_id in enumerate(cached.req_ids):
        previous = states[req_id]
        start = cached.num_computed_tokens[i]
        if start != previous.computed_tokens or start < previous.prompt_len:
            raise ValueError("Native request progress disagrees with the eager runner")
        if scheduled[req_id] != 1:
            raise NotImplementedError("Ascend V2 Decode requires one token per request")
        allocated = cached.new_block_ids[i]
        blocks = previous.block_ids
        if allocated is not None:
            blocks += _single_group(allocated)
        states[req_id] = RequestState(previous.prompt_len, start, blocks)
        step_tokens[req_id] = (decode_token_ids[req_id],)

    if step_tokens.keys() != scheduled.keys():
        raise ValueError("Native schedule and request updates disagree")

    token_ids: list[int] = []
    positions: list[int] = []
    slots: list[int] = []
    seq_lens: list[int] = []
    tables: list[tuple[int, ...]] = []
    query_starts = [0]
    for req_id in scheduled:
        state = states[req_id]
        tokens = step_tokens[req_id]
        start = state.computed_tokens
        end = start + len(tokens)
        blocks_needed = (end + block_size - 1) // block_size
        if len(state.block_ids) < blocks_needed:
            raise ValueError(f"Insufficient reserved KV blocks for {req_id}")
        table = state.block_ids[:blocks_needed]
        if any(not 0 <= block < num_blocks for block in table):
            raise ValueError(f"Invalid KV block ID for {req_id}")
        token_ids.extend(tokens)
        positions.extend(range(start, end))
        # Slots are contiguous within a page, even when the next page is unrelated.
        pos = start
        while pos < end:
            page, offset = divmod(pos, block_size)
            count = min(block_size - offset, end - pos)
            first_slot = table[page] * block_size + offset
            slots.extend(range(first_slot, first_slot + count))
            pos += count
        seq_lens.append(end)
        tables.append(table)
        query_starts.append(len(token_ids))
        states[req_id] = RequestState(state.prompt_len, end, state.block_ids)

    if len(token_ids) != output.total_num_scheduled_tokens:
        raise ValueError("Native scheduled token count disagrees with the input batch")
    return states, EagerInputBatch(
        req_ids=tuple(scheduled),
        token_ids=tuple(token_ids),
        positions=tuple(positions),
        query_start_loc=tuple(query_starts),
        seq_lens=tuple(seq_lens),
        block_tables=tuple(tables),
        slot_mapping=tuple(slots),
        logits_indices=tuple(end - 1 for end in query_starts[1:]),
    )
