# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

from types import SimpleNamespace

import pytest

from vllm_gr.v1.worker.npu.v2.input_batch import prepare_input_batch

pytestmark = [pytest.mark.l1, pytest.mark.cpu_test]


@pytest.mark.parametrize("start", [0, 1, 127, 128, 129, 257])  # type: ignore[misc]
def test_prefill_slots_preserve_partial_and_noncontiguous_pages(start: int) -> None:
    prompt = list(range(258))
    pages = [4, 0, 2]
    request = SimpleNamespace(
        req_id="r",
        prefill_token_ids=prompt,
        prompt_token_ids=prompt,
        replay_start=0,
        num_computed_tokens=start,
        block_ids=(pages,),
    )
    frame = SimpleNamespace(
        finished_req_ids=set(),
        scheduled_new_reqs=[request],
        scheduled_cached_reqs=SimpleNamespace(req_ids=[]),
        num_scheduled_tokens={"r": len(prompt) - start},
        total_num_scheduled_tokens=len(prompt) - start,
    )
    _, batch = prepare_input_batch({}, frame, {}, block_size=128, num_blocks=5)
    expected = tuple(pages[pos // 128] * 128 + pos % 128 for pos in range(start, len(prompt)))
    assert batch.slot_mapping == expected
    assert batch.token_ids == tuple(prompt[start:])
