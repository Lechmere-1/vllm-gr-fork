# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Translate native V2 scheduler frames into an eager single-rank input batch."""

from __future__ import annotations

from array import array
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, TypeAlias

import numpy as np
from numpy.typing import NDArray

if TYPE_CHECKING:
    from vllm.v1.core.sched.output import SchedulerOutput


BULK_UPLOAD_MIN_ELEMENTS = 8192
HostVector: TypeAlias = tuple[int, ...] | NDArray[np.int64] | NDArray[np.int32]


@dataclass(frozen=True)
class RequestState:
    prompt_len: int
    computed_tokens: int
    block_ids: tuple[int, ...]


@dataclass(frozen=True)
class EagerInputBatch:
    req_ids: tuple[str, ...]
    token_ids: HostVector
    positions: HostVector
    query_start_loc: tuple[int, ...]
    seq_lens: tuple[int, ...]
    block_tables: tuple[tuple[int, ...], ...]
    slot_mapping: HostVector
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
    resumed_req_ids: Collection[str] = (),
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
    # Only bulk Prefill needs contiguous upload buffers. Keep small frames and
    # Decode on the tuple path, including its int32 overflow checks at upload.
    total = output.total_num_scheduled_tokens
    bulk = (
        total >= BULK_UPLOAD_MIN_ELEMENTS
        and not output.scheduled_cached_reqs.req_ids
        and num_blocks * block_size <= 1 << 31
    )
    step_tokens: dict[str, Sequence[int]] = {}
    for request in output.scheduled_new_reqs:
        req_id = request.req_id
        if req_id in states:
            raise ValueError(f"Duplicate request {req_id}")
        if request.prefill_token_ids is None:
            raise ValueError("Ascend V2 requires native prefill_token_ids")
        prompt = request.prefill_token_ids
        if request.replay_start != 0 or request.prompt_token_ids is None:
            raise NotImplementedError("Ascend V2 requires a token prompt without replay")
        # Only a previously preempted thinking request may include generated IDs.
        prompt_len = len(request.prompt_token_ids)
        if len(prompt) < prompt_len or (len(prompt) > prompt_len and req_id not in resumed_req_ids):
            raise NotImplementedError("Unexpected Ascend V2 Prefill history")
        start = request.num_computed_tokens
        count = scheduled[req_id]
        if not 0 <= start < len(prompt) or count != len(prompt) - start:
            raise ValueError("Ascend V2 requires a complete uncached prompt suffix")
        blocks = _single_group(request.block_ids)
        states[req_id] = RequestState(prompt_len, start, blocks)
        # Slicing a native TokenBuffer would materialize a Python list.
        if bulk and start and isinstance(prompt, array):
            step_tokens[req_id] = memoryview(prompt)[start:]
        else:
            step_tokens[req_id] = prompt[start:] if start else prompt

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

    if bulk:
        if sum(scheduled.values()) != total:
            raise ValueError("Native scheduled token count disagrees with the input batch")
        ids_buffer = np.empty(total, dtype=np.int64)
        pos_buffer = np.empty(total, dtype=np.int64)
        slot_buffer = np.empty(total, dtype=np.int32)
        page_offsets = np.arange(block_size, dtype=np.int32)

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
        if bulk:
            dest = slice(query_starts[-1], query_starts[-1] + len(tokens))
            ids_buffer[dest] = tokens
            pos_buffer[dest] = np.arange(start, end, dtype=np.int64)
            # Expand physical pages in logical order, trimming both partial pages.
            page, offset = divmod(start, block_size)
            bases = np.asarray(table[page:], dtype=np.int32) * block_size
            page_slots = (bases[:, None] + page_offsets).ravel()
            slot_buffer[dest] = page_slots[offset : offset + len(tokens)]
        else:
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
        query_starts.append(query_starts[-1] + len(tokens))
        states[req_id] = RequestState(state.prompt_len, end, state.block_ids)

    if query_starts[-1] != total:
        raise ValueError("Native scheduled token count disagrees with the input batch")
    return states, EagerInputBatch(
        req_ids=tuple(scheduled),
        token_ids=ids_buffer if bulk else tuple(token_ids),
        positions=pos_buffer if bulk else tuple(positions),
        query_start_loc=tuple(query_starts),
        seq_lens=tuple(seq_lens),
        block_tables=tuple(tables),
        slot_mapping=slot_buffer if bulk else tuple(slots),
        logits_indices=tuple(end - 1 for end in query_starts[1:]),
    )
