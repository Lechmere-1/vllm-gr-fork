# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Exercise the library-only import hook without loading device packages."""

from pathlib import Path

import pytest

from tools.pre_commit.check_runtime_imports import HUB_APIS, main

pytestmark = [pytest.mark.cpu_test, pytest.mark.l1]


def check(tmp_path: Path, source: str, filename: str = "vllm_gr/shared.py") -> int:
    path = tmp_path / filename
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(source, encoding="utf-8")
    result: int = main([filename])
    return result


@pytest.fixture(autouse=True)  # type: ignore[misc]
def checkout(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)


@pytest.mark.parametrize("name", sorted(HUB_APIS) + ["*"])  # type: ignore[misc]
def test_hub_imports(tmp_path: Path, name: str) -> None:
    assert check(tmp_path, f"from huggingface_hub import {name}") == 1


# Keep these cases independent of HUB_APIS so deleting a policy entry fails CI.
@pytest.mark.parametrize("name", ["hf_hub_download", "snapshot_download"])  # type: ignore[misc]
def test_hub_download_apis(tmp_path: Path, capsys: pytest.CaptureFixture[str], name: str) -> None:
    assert check(tmp_path, f"from huggingface_hub import {name} as fetch") == 1
    assert f"huggingface_hub.{name}" in capsys.readouterr().err


def test_aliases_and_locations(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    text = """import os, base64 as b
def load():
    from huggingface_hub import (
        PyTorchModelHubMixin,
        snapshot_download as fetch,
    )
    from triton.language import arange
    import tilelang.language as T
"""
    assert check(tmp_path, text) == 1
    errors = capsys.readouterr().err.splitlines()
    assert len(errors) == 4
    assert any("shared.py:5: huggingface_hub.snapshot_download" in line for line in errors)
    assert check(tmp_path, text, "tests/test_inputs.py") == 0


def test_native_ascend_rejects_reverse_dependencies(tmp_path: Path) -> None:
    path = "vllm_ascend_native/worker/worker.py"
    assert check(tmp_path, "if TYPE_CHECKING:\n    from vllm_gr.config import GRConfig", path) == 1
    assert check(tmp_path, "import vllm_gr as gr", path) == 1
    assert check(tmp_path, "from vllm_ascend_native import platform", path) == 0
    assert check(tmp_path, "import vllm_ascend_native") == 0


def test_kernel_exceptions_are_specific(tmp_path: Path) -> None:
    text = "import triton\nimport triton.language as tl"
    for filename in (
        "vllm_gr/ops/cuda/op.py",
        "vllm_gr/platforms/npu/gr/beam/catalog_scoring.py",
        "vllm_gr/platforms/npu/ops/paired_kv.py",
        "vllm_gr/platforms/npu/ops/repeat_delta_kernel.py",
        "vllm_gr/v1/worker/cuda/beam_final_output.py",
        "vllm_ascend_native/ops/triton/beam_kernel.py",
        "vllm_ascend_native/ops/triton/candidate_topk.py",
        "vllm_ascend_native/ops/triton/qkv_kernel.py",
    ):
        assert check(tmp_path, text, filename) == 0
        assert check(tmp_path, "from base64 import b64encode", filename) == 1
    assert check(tmp_path, text, "vllm_gr/ops/cuda_other/op.py") == 1
    assert check(tmp_path, text, "vllm_gr/platforms/npu/ops/other.py") == 1
    slices = "from triton.language.extra.cann.extension import extract_slice, insert_slice"
    assert check(tmp_path, slices, "vllm_gr/platforms/npu/ops/paired_kv.py") == 0
    assert check(tmp_path, slices, "vllm_gr/platforms/npu/ops/paired_kv_helper.py") == 1
    assert check(tmp_path, text, "vllm_ascend_native/ops/triton/other.py") == 1
    assert check(tmp_path, "from triton import jit", "vllm_gr/v1/worker/cuda/other.py") == 1


def test_unrelated_imports_and_text(tmp_path: Path) -> None:
    assert (
        check(
            tmp_path,
            """# import base64
msg = 'import tilelang'
import pybase64 as base64
import triton_utils
from .triton import helper
from vllm.triton_utils import tl
from vllm.tilelang_utils import T
from huggingface_hub import PyTorchModelHubMixin
from huggingface_hub.constants import HF_HUB_CACHE
raise AssertionError("must not execute")
""",
        )
        == 0
    )
    assert check(tmp_path, "from huggingface_hub.hf_api import HfApi as API") == 1
    assert check(tmp_path, "from tilelang.jit import jit") == 1
    assert check(tmp_path, "import (") == 1


def test_absolute_path(tmp_path: Path) -> None:
    assert check(tmp_path, "import base64", str(tmp_path / "vllm_gr/shared.py")) == 1
