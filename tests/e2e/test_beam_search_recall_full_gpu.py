# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Run the weekly full-split OneRec Recall@32 gate on GPU."""

from pathlib import Path

import pytest

from tests.e2e.beam_search_recall_full_gate import run_full_recall

pytestmark = [
    pytest.mark.gpu_test,
    pytest.mark.l5,
    pytest.mark.model_test,
    pytest.mark.slow,
    pytest.mark.timeout(0),
]


def test_beam_search_recall_full_gpu(tmp_path: Path) -> None:
    run_full_recall(tmp_path, device="cuda")
