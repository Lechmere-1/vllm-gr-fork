# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""The ops-rec wheel of a CI image registers the operators of its chip family."""

import os
import subprocess
import sys
from pathlib import Path

import pytest

from tests.helpers.paths import REPO_ROOT

pytestmark = [pytest.mark.l1, pytest.mark.npu_test]

# ops-rec names the chip family of the Ascend 910B series atlas_a2 and the one
# of the Ascend 950 series atlas_950.
FAMILIES = {"ascend910b": "atlas_a2", "ascend950": "atlas_950"}
OTHER_CHIP = {"ascend910b": "Ascend950DT_9572", "ascend950": "Ascend910B1"}
# ops-rec selects its chip family from OPS_REC_FORCE_BUILD_VER, SOC_VERSION and
# acl.get_soc_name() in that order. The two cases below disagree with the
# image in everything after the first source.
SOURCES = {
    "conflicting-soc": (
        "acl = types.ModuleType('acl')\n"
        "acl.get_soc_name = lambda: {chip!r}\n"
        "sys.modules['acl'] = acl\n"
    ),
    "acl-unavailable": "sys.modules['acl'] = None\n",
}
CHILD = """\
import sys
import types

import torch
import torch_npu

{source}
import ops_rec
from vllm_ascend_native.ops.xllm.loader import REQUIRED_OPS, require_ops

require_ops(*REQUIRED_OPS)
print(ops_rec._variant)
"""


@pytest.mark.skipif(  # type: ignore[misc]
    not os.environ.get("OPS_REC_BUILT_SOC"),
    reason="OPS_REC_BUILT_SOC is set only in the CI images",
)
@pytest.mark.parametrize("case", sorted(SOURCES))  # type: ignore[misc]
def test_ops_rec_registers_the_operators_of_the_image_chip(tmp_path: Path, case: str) -> None:
    # The image records the chip it built for independently of the variable
    # that selects the family, so a missing or wrong selection fails here.
    built_soc = os.environ["OPS_REC_BUILT_SOC"]
    assert os.environ.get("OPS_REC_FORCE_BUILD_VER") == built_soc
    family = FAMILIES[built_soc]
    script = tmp_path / "child.py"
    source = SOURCES[case].format(chip=OTHER_CHIP[built_soc])
    script.write_text(CHILD.format(source=source), encoding="utf-8")
    env = dict(os.environ)
    if case == "conflicting-soc":
        env["SOC_VERSION"] = OTHER_CHIP[built_soc]
    else:
        env.pop("SOC_VERSION", None)
    # The checkout provides the loader under test; the image provides the wheel.
    existing = filter(None, env.get("PYTHONPATH", "").split(os.pathsep))
    env["PYTHONPATH"] = os.pathsep.join([REPO_ROOT.as_posix(), *existing])
    result = subprocess.run(
        [sys.executable, script.as_posix()],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=600,
        check=False,
    )
    # Importing ops_rec succeeds without an operator when it selects a family
    # that the image does not carry; require_ops fails in that case.
    assert result.returncode == 0, result.stderr
    assert result.stdout.split()[-1] == family
