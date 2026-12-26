# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

from __future__ import annotations

import sys
from types import SimpleNamespace
from unittest.mock import Mock, call

import pytest

from vllm_gr.platforms.npu import soc

pytestmark = [pytest.mark.l1, pytest.mark.cpu_test]


@pytest.mark.parametrize(  # type: ignore[misc]
    "version,supported,fusion,refine",
    [
        (219, False, False, False),
        (220, True, True, False),
        (225, True, True, False),
        (226, False, False, False),
        (260, True, True, True),
        (261, False, False, False),
    ],
)
def test_soc_capabilities(version: int, supported: bool, fusion: bool, refine: bool) -> None:
    assert soc.is_supported_soc(version) is supported
    assert soc.supports_qkv_fusion(version) is fusion
    assert soc.needs_qkv_rsqrt_refinement(version) is refine


def test_vector_core_count_is_cached_per_device(monkeypatch: pytest.MonkeyPatch) -> None:
    triton = Mock()
    properties = triton.runtime.driver.active.utils.get_device_properties
    properties.side_effect = [{"num_vectorcore": 48}, {"num_vectorcore": 64}]
    monkeypatch.setitem(sys.modules, "vllm.triton_utils", SimpleNamespace(triton=triton))
    soc.get_vector_core_count.cache_clear()
    try:
        assert soc.get_vector_core_count(0) == 48
        assert soc.get_vector_core_count(1) == 64
        assert soc.get_vector_core_count(0) == 48
        assert properties.call_args_list == [call(0), call(1)]
    finally:
        soc.get_vector_core_count.cache_clear()
