# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Gate native CUDA Beam Recall against fixed OneRec samples."""

from pathlib import Path

import pytest

from tests.e2e.beam_recall_gate import run_recall

pytestmark = [pytest.mark.gpu_test, pytest.mark.slow, pytest.mark.timeout(0)]


@pytest.mark.l2  # type: ignore[misc]
def test_beam_search_recall_gpu_ready(tmp_path: Path) -> None:
    run_recall(tmp_path, device="cuda", tier="ready")


@pytest.mark.l3  # type: ignore[misc]
def test_beam_search_recall_gpu_merge(tmp_path: Path) -> None:
    run_recall(tmp_path, device="cuda", tier="merge")


@pytest.mark.l4  # type: ignore[misc]
def test_beam_search_recall_gpu_nightly(tmp_path: Path) -> None:
    run_recall(tmp_path, device="cuda", tier="nightly")
