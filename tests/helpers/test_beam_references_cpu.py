# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Hand-computed check for the shared Beam KV reorder reference."""

import pytest
import torch

from tests.helpers.beam_kv_reference import reorder_kv_reference

pytestmark = pytest.mark.cpu_test


def test_kv_reorder_reads_original_parents_and_preserves_unused_regions() -> None:
    before = torch.tensor([[10, 11, 12], [20, 21, 22], [30, 31, 32], [40, 41, 42]])
    after = torch.tensor([[40, 41, 12], [10, 11, 22], [40, 41, 32], [40, 41, 42]])
    original = torch.stack((before + 100, before)).reshape(2, 4, 1, 3, 1)
    expected = torch.stack((before + 100, after)).reshape_as(original)
    key, value = original.clone(), -original

    # Child 1 needs the old row 0, and both other children need the dropped row 3.
    parents = torch.tensor([3, 0, 3], dtype=torch.int32)
    actual = reorder_kv_reference(key, value, parents, slot=1, decode_step=1)

    torch.testing.assert_close(actual, (expected, -expected), rtol=0, atol=0)
    torch.testing.assert_close((key, value), (original, -original), rtol=0, atol=0)
