# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Only share branch rows whose input and projection order both agree."""

import pytest
import torch

from vllm_gr.platforms.npu.ops import qwen35_branch
from vllm_gr.platforms.npu.qwen3_5 import projections
from vllm_gr.platforms.npu.qwen3_5.joint_history import HistoryFork

pytestmark = [pytest.mark.cpu_test, pytest.mark.l1]


def _fork() -> HistoryFork:
    fork = HistoryFork(frozenset({(1024, 7168)}))
    # Tile IDs stand for equal ordered reductions. Values above seven
    # identify tiles unique to a branch, rather than executable K indices.
    main = list(range(8))
    out = main + main[1:] + [8, 9] + main[4:]
    down = list(range(14)) + [7, 14, 15] + main[4:]
    for shape, order in [((2048, 1024), out), ((3584, 1024), down)]:
        ids = torch.tensor(order, dtype=torch.int32).view(21, 1, 1)
        fork.compact[shape] = qwen35_branch.Plan(ids.repeat(1, 8, shape[0] // 256), 256)
    return fork


def test_first_layer_compacts_exactly_the_repeated_tiles() -> None:
    fork = _fork()
    fork._unique_rows()
    assert fork.initial_output is not None and fork.initial_down is not None
    assert fork.initial_output.indices[:, 0, 0].tolist() == list(range(10))
    assert fork.initial_down.indices[:, 0, 0].tolist() == list(range(16))
    # Restore all 2688 packed rows without changing the logical branch order.
    packed = torch.arange(2048)
    expanded = projections._expand_block_zero(packed)
    assert torch.equal(expanded[:1024], packed[:1024])
    assert torch.equal(expanded[1024:1792], packed[1024:1792])
    assert torch.equal(expanded[1792:1920], packed[896:1024])
    assert torch.equal(expanded[1920:2176], packed[1792:])
    assert torch.equal(expanded[2176:], packed[512:1024])


def test_one_different_output_column_disables_sharing() -> None:
    for shape, tile in [
        ((2048, 1024), 9),
        ((2048, 1024), 17),
        ((3584, 1024), 14),
        ((3584, 1024), 20),
    ]:
        fork = _fork()
        fork.compact[shape].indices[tile, -1, -1] += 1
        fork._unique_rows()
        assert fork.initial_output is None
        assert fork.initial_down is None
        assert not fork.second_input


def test_dense_probe_can_reject_marker_match(monkeypatch: pytest.MonkeyPatch) -> None:
    fork = HistoryFork(frozenset())
    plan = qwen35_branch.Plan(torch.zeros((1, 40, 4), dtype=torch.int32), 256)
    monkeypatch.setattr(qwen35_branch, "infer_schedule", lambda *args: plan)
    shape = (1024, 5120)
    x = torch.zeros(128, 1, dtype=torch.bfloat16)
    w = torch.zeros(5120, 1, dtype=torch.bfloat16)
    expected = torch.zeros(128, 5120, dtype=torch.bfloat16)
    # Signed zero is safe to compare only via the underlying BF16 bits.
    result = expected.clone()
    monkeypatch.setattr(projections, "fork_mm", lambda x, w, plan: result[:, -w.shape[0] :])
    fork._check_compact(shape, x, w, expected, first_probe=True)
    assert fork.compact[shape] is plan
    assert fork.final_kv is not None
    result[-1, -1] = -0.0
    fork._check_compact(shape, x, w, expected, first_probe=False)
    assert shape not in fork.compact
    assert fork.final_kv is None


def test_noncontiguous_input_falls_back_to_full_rows() -> None:
    fork = HistoryFork(frozenset())
    x = torch.arange(2688 * 8, dtype=torch.float32).view(2688, 8)[:, ::2]
    w = torch.eye(4)
    fork.compact[(4, 4)] = qwen35_branch.Plan(torch.empty(0, dtype=torch.int32), 256)
    assert torch.equal(projections._fork_linear(fork, x, w), x)
