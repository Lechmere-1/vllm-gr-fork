# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

import subprocess
import sys
from pathlib import Path
from types import ModuleType
from typing import Any
from unittest.mock import Mock

import pytest

from tests.helpers.paths import REPO_ROOT
from tools.packaging.apply_gr_cli_patch import apply_cli_patch


@pytest.mark.cpu_test  # type: ignore[misc]
@pytest.mark.l1  # type: ignore[misc]
def test_dispatch_patch_in_nested_environment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    package_root = tmp_path / "venv" / "site-packages"
    cli = package_root / "vllm/entrypoints/cli/main.py"
    cli.parent.mkdir(parents=True)
    cli.write_text(
        "from importlib.util import find_spec\nimport sys\n\n"
        "def maybe_run_omni():\n    return False\n\n"
        "def main():\n    if maybe_run_omni():\n        return\n    return 'native'\n"
    )
    patch = REPO_ROOT / "docs/cli/patches/vllm-0.36.0-gr-cli.patch"
    apply_cli_patch(package_root, patch)
    installed = cli.read_bytes()
    apply_cli_patch(package_root, patch)
    assert cli.read_bytes() == installed

    dispatch = Mock()
    stub_cli = ModuleType("vllm_gr.entrypoints.cli.main")
    monkeypatch.setattr(stub_cli, "dispatch_main", dispatch, raising=False)
    monkeypatch.setitem(sys.modules, stub_cli.__name__, stub_cli)
    namespace: dict[str, Any] = {}
    exec(compile(installed, str(cli), "exec"), namespace)
    monkeypatch.setitem(namespace, "find_spec", lambda name: object())
    monkeypatch.setattr(sys, "argv", ["vllm", "check-env", "--gr"])
    namespace["main"]()
    dispatch.assert_called_once_with()
    monkeypatch.setattr(sys, "argv", ["vllm", "serve", "--", "--gr"])
    assert namespace["main"]() == "native"

    cli.write_text("def incompatible_entry_point():\n    pass\n")
    with pytest.raises(subprocess.CalledProcessError):
        apply_cli_patch(package_root, patch)
