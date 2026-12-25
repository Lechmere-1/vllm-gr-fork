# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Host checks for the repeat Prefill projection cache and its admission guard."""

from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch

from vllm_gr.platforms.npu.repeat_prefill import RepeatProjections, qualify_repeat_graph

pytestmark = [pytest.mark.l1, pytest.mark.cpu_test]


@pytest.mark.parametrize("mismatch", [False, True])  # type: ignore[misc]
def test_shared_projection_plan_requires_all_layers_to_match(mismatch: bool) -> None:
    full, query = 8, 4
    first = torch.eye(2, dtype=torch.bfloat16)
    second = first * 2
    mode = RepeatProjections(full, query)
    sample = torch.ones(query, 2, dtype=first.dtype)
    with patch.object(mode, "_plan", wraps=mode._plan) as plan, mode:
        projected = [sample @ weight for weight in (first, second)]
    plan.assert_called_once()
    assert plan.call_args.args[-1] is first

    # Two scratch pages per layer, with an unchanged final hidden state.
    layers = {i: torch.zeros(2, 2, 4, 2, dtype=first.dtype) for i in range(2)}
    cache = SimpleNamespace(block_size=4, num_blocks=0, caches=layers)
    config = SimpleNamespace(model_config=SimpleNamespace(get_vocab_size=lambda: 512))

    def entry(rows: int) -> SimpleNamespace:
        def replay() -> None:
            for layer, weight in enumerate((first, second)):
                kv = layers[layer].flatten(1, 2)
                if rows == full:
                    kv.copy_(torch.ones(full, 2, dtype=first.dtype) @ weight)
                else:
                    kv[:, -query:].copy_(projected[layer])
            if rows == query and mismatch:
                # Simulate rounding drift on the second weight only.
                layers[1][0, -1, -1, 0] += 1

        return SimpleNamespace(
            capacity=rows,
            ids=torch.empty(rows, dtype=torch.long),
            positions=torch.empty(rows, dtype=torch.long),
            slots=torch.empty(rows, dtype=torch.int32),
            block_table=torch.zeros(1, 2, dtype=torch.int32),
            update=Mock(),
            graph=SimpleNamespace(replay=replay),
            output=torch.ones(rows, 2, dtype=first.dtype),
        )

    manager = SimpleNamespace(
        runner=SimpleNamespace(kv_cache=cache, vllm_config=config),
        device="cpu",
        update_stream=None,
        prefill={("TND", full, 0): entry(full)},
    )
    # None leaves the shape unqualified so repeated populate runs full Prefill.
    group = qualify_repeat_graph(manager, full, query, entry(query), anchor=None)
    assert group == (None if mismatch else full)
