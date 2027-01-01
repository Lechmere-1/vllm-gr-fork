#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

# Build a wheel, install it into an isolated target directory, and smoke-test
# the installed artifact without importing the source checkout.

set -euo pipefail

PYTHON="python3"

usage() {
    echo "Usage: $0 [--python PYTHON]"
}

while [[ $# -gt 0 ]]; do
    case $1 in
        --python)
            [[ $# -ge 2 ]] || {
                echo "Error: --python requires a value" >&2
                exit 1
            }
            PYTHON="$2"
            shift 2
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            echo "Unknown option: $1" >&2
            usage >&2
            exit 1
            ;;
    esac
done

PYTHON="$("$PYTHON" -c 'import sys; print(sys.executable)')"
ROOT_DIR="$(cd "$(dirname "$0")/../.." && pwd)"
SMOKE_ROOT="$(mktemp -d)"
INSTALL_DIR="$SMOKE_ROOT/site-packages"

cleanup() {
    rm -rf "$SMOKE_ROOT"
}
trap cleanup EXIT

cd "$ROOT_DIR"

echo "Building wheel for ${VLLM_GR_TARGET_DEVICE:-auto-detected device}"
bash scripts/build_wheel.sh --python "$PYTHON"

# Use the same sdist/env rules as setup.py. The smoke interpreter's hardware
# can differ from the isolated build environment's hardware.
WHEEL_TARGET_DEVICE="$("$PYTHON" -c '
from runpy import run_path

print(run_path("setup.py")["configured_target_device"]() or "")
')"

shopt -s nullglob
wheels=(dist/*.whl)
if [[ ${#wheels[@]} -ne 1 ]]; then
    echo "Error: expected exactly one wheel in dist/, found ${#wheels[@]}" >&2
    exit 1
fi

echo "Installing wheel into isolated directory: ${wheels[0]}"
"$PYTHON" -m pip install --no-deps --target "$INSTALL_DIR" "${wheels[0]}"

echo "Importing installed wheel outside the source checkout"
(
    cd "$SMOKE_ROOT"
    export PYTHONPATH="$INSTALL_DIR"
    export INSTALL_DIR
    export SOURCE_DIR="$ROOT_DIR"
    export WHEEL_TARGET_DEVICE
    export VLLM_GR_EXPECTED_VERSION="${VLLM_GR_EXPECTED_VERSION:-}"
    "$PYTHON" - <<'PY'
import os
import tarfile
from email.parser import BytesParser, Parser
from importlib import metadata
from pathlib import Path
from runpy import run_path

from packaging.version import Version

import vllm_gr

install_dir = Path(os.environ["INSTALL_DIR"]).resolve()
origin = Path(vllm_gr.__file__).resolve()
if not origin.is_relative_to(install_dir):
    raise SystemExit(f"vllm_gr imported outside wheel target: {origin}")

# Resolving dotted module specs imports parent packages, which can require PyTorch.
for path in (
    "vllm_gr/v1/worker/model_runner_patch.py",
    "vllm_gr/v1/worker/cuda/gpu_stage_hooks.py",
    "vllm_gr/v1/worker/cuda/v2/gpu_model_runner_v2_patch.py",
    "vllm_gr/v1/worker/cuda/v2/gpu_model_runner_v2_resources.py",
    "vllm_gr/v1/worker/mlu/worker.py",
    "vllm_gr/platforms/npu/gr/platform.py",
    "vllm_gr/platforms/npu/gr/worker.py",
    "vllm_ascend_native/__init__.py",
    "vllm_ascend_native/UPSTREAM.md",
    "vllm_ascend_native/platform.py",
    "vllm_ascend_native/device/hardware.py",
    "vllm_ascend_native/worker/worker.py",
    "vllm_ascend_native/worker/model_runner.py",
    "vllm_ascend_native/graph/manager.py",
    "vllm_ascend_native/ops/xllm/loader.py",
    "vllm_ascend_native/ops/xllm/xattention.py",
    "vllm_ascend_native/ops/xllm/ops_rec_loader.py",
):
    if not (install_dir / path).is_file():
        raise SystemExit(f"file missing from installed wheel: {path}")

version = metadata.version("vllm-gr")
source_dir = Path(os.environ["SOURCE_DIR"])
(sdist,) = (source_dir / "dist").glob("*.tar.gz")
with tarfile.open(sdist) as archive:
    info = archive.extractfile(f"{sdist.name.removesuffix('.tar.gz')}/PKG-INFO")
    if info is None or BytesParser().parsebytes(info.read())["Version"] != version:
        raise SystemExit(f"{sdist.name} PKG-INFO disagrees with installed version {version}")
expected = os.environ["VLLM_GR_EXPECTED_VERSION"]
if expected and version != expected:
    raise SystemExit(f"expected vllm-gr {expected}, found {version}")
if vllm_gr.__version__ != version:
    raise SystemExit(
        f"module/distribution version mismatch: {vllm_gr.__version__} != {version}"
    )

wheel_checks = run_path(str(source_dir / "tools/packaging/wheel_requirements.py"))
requirements = wheel_checks["unconditional_specifiers"](metadata.requires("vllm-gr") or [])
target = os.environ["WHEEL_TARGET_DEVICE"]
overridden = any(os.environ.get(name) for name in (
    "VLLM_GR_VERSION_OVERRIDE",
    "SETUPTOOLS_SCM_PRETEND_VERSION_FOR_VLLM_GR",
    "SETUPTOOLS_SCM_PRETEND_VERSION",
))
sdist_metadata = source_dir / "PKG-INFO"
if not overridden and sdist_metadata.is_file():
    source_version = Parser().parsestr(sdist_metadata.read_text(encoding="utf-8"))["Version"]
    if version != source_version:
        raise SystemExit(f"sdist/wheel version mismatch: {source_version} != {version}")
elif not overridden:
    local = Version(version).local
    suffix = local.split(".")[-1] if local else None
    if target in {"cpu", "mlu", "musa", "npu"} and suffix != target:
        raise SystemExit(f"{target} wheel has wrong version suffix: {version}")
    if target == "cuda" and suffix in {"cpu", "mlu", "musa", "npu"}:
        raise SystemExit(f"CUDA wheel has wrong version suffix: {version}")
if "regex" not in requirements:
    raise SystemExit("wheel is missing its direct regex dependency")
if target in {"cuda", "npu"}:
    pin = next(
        line.split("#", 1)[0].strip()
        for line in (source_dir / f"requirements/{target}.txt").read_text().splitlines()
        if line.startswith("vllm==")
    )
    if requirements.get("vllm") != {pin.removeprefix("vllm")}:
        raise SystemExit(f"{target} wheel has wrong vLLM requirement: {requirements.get('vllm')}")
if target == "npu":
    if "vllm-ascend" in requirements or "triton-ascend" in requirements:
        raise SystemExit("NPU wheel depends on the legacy provider or a pinned Triton overlay")
    if not any(ep.group == "vllm.platform_plugins" and ep.name == "vllm_gr_ascend"
               and ep.value == "vllm_gr.platforms.npu:register"
               for ep in metadata.distribution("vllm-gr").entry_points):
        raise SystemExit("native Ascend platform entry point missing from installed wheel")
if target in {"cpu", "mlu", "musa"} and "vllm" in requirements:
    raise SystemExit(f"{target} wheel unexpectedly depends on vLLM")
if target == "mlu":
    for name in ("vllm-mlu", "torch", "torch-mlu", "torch-mlu-ops", "triton"):
        if name in requirements:
            raise SystemExit(f"MLU wheel unexpectedly depends on vendor runtime {name}")
if target in {"mlu", "npu"}:
    load_requirements = run_path(str(source_dir / "setup.py"))["load_requirements"]
    target_requirements = load_requirements(source_dir / f"requirements/{target}.txt")
    try:
        wheel_checks["check_exact_pins"](target_requirements, requirements)
    except ValueError as error:
        raise SystemExit(str(error)) from None


# The numpy pin moved across requirements files and majors over time
# (common.txt -> per-device files, 1.26.4 -> 2.2.6 on NPU). Assert the
# wheel's frozen numpy requirement against the current per-device file
# to guard against packaging/metadata-generation regressions, in the
# same spirit as the vllm pin check above. The expectation reuses
# setup.py:load_requirements and wheel_requirements.unconditional_specifiers
# so the comparison always mirrors what the build consumed (including -r
# includes and PEP 503 name normalization). Skip the check when no target
# resolves (unset env, no sdist metadata) instead of guessing a device.
if target:
    load_requirements = run_path(str(source_dir / "setup.py"))["load_requirements"]
    target_specs = wheel_checks["unconditional_specifiers"](
        load_requirements(source_dir / f"requirements/{target}.txt")
    )
    expected_numpy = target_specs.get("numpy")
    actual_numpy = requirements.get("numpy")
    if expected_numpy is None:
        if actual_numpy is not None:
            raise SystemExit(f"{target} wheel unexpectedly depends on numpy")
    elif actual_numpy != expected_numpy:
        raise SystemExit(
            f"{target} wheel has wrong numpy requirement: "
            f"{actual_numpy} (expected {expected_numpy})"
        )

print(f"vllm-gr {version} from {origin}")
PY
)

echo "Running packaging metadata tests"
"$PYTHON" -m pytest --confcutdir=tests/packaging tests/packaging/test_install_metadata.py -q
if [[ "$WHEEL_TARGET_DEVICE" == "mlu" ]]; then
    echo "Running MLU packaging metadata tests"
    "$PYTHON" -m pytest --confcutdir=tests/mlu/packaging tests/mlu/packaging/test_mlu_wheel_requirements.py -q
fi

echo "Wheel smoke test completed successfully."
