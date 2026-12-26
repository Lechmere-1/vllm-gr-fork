# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Host contracts for the opt-in CUDA image and its installed wheel."""

import os
import runpy
import shutil
import subprocess
import sys
import sysconfig
from importlib import metadata
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from tests.helpers.paths import REPO_ROOT
from tools.packaging import check_cuda_ci

pytestmark = [pytest.mark.cpu_test, pytest.mark.l1]


def test_canary_and_baseline_push_and_pull_distinct_images(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    bash = "C:/Program Files/Git/bin/bash.exe" if sys.platform == "win32" else "bash"
    if not shutil.which(bash):
        pytest.skip("Bash is required to run build-ci-image.sh")
    docker = tmp_path / "docker"
    docker.write_text('#!/bin/sh\nprintf "%s\\n" "$@"\n', newline="\n")
    docker.chmod(0o755)
    monkeypatch.setenv("PATH", str(tmp_path) + os.pathsep + os.environ["PATH"])
    commit = "a" * 40
    repository = "registry.invalid/ci"
    monkeypatch.setenv("BUILDKITE_COMMIT", commit)
    monkeypatch.setenv("VLLM_GR_CI_IMAGE_REPOSITORY", repository)
    monkeypatch.delenv("VLLM_GR_CUDA_CACHE_REPOSITORY", raising=False)
    directory = REPO_ROOT / ".buildkite"
    scripts = directory / "common/scripts"
    uploader = runpy.run_path(str(scripts / "upload_pipeline.py"))
    presets = yaml.safe_load(uploader["HARDWARE_PATH"].read_text())["mirror_hardwares"]

    # Reuse the presets across a baseline retry to catch in-place mutations.
    for flag, suffix in (("0", ""), ("1", "-layered"), ("0", "")):
        monkeypatch.setenv("VLLM_GR_CUDA_CI_LAYERED", flag)
        args = subprocess.check_output(
            [bash, ".buildkite/common/scripts/build-ci-image.sh"], cwd=REPO_ROOT, text=True
        ).splitlines()
        pushed = args[args.index("--tag") + 1]
        assert pushed == f"{repository}:vllm-gr-{commit}{suffix}"
        expected_file = "docker/Dockerfile.ci" + (".candidate" if suffix else "")
        assert args[args.index("--file") + 1] == expected_file
        assert ("--cache-from" in args) == ("--cache-to" in args) == (not suffix)

        steps = yaml.safe_load((directory / "l1-parity.yml").read_text())["steps"]
        steps.append({"mirror_hardwares": "a2b3_npu_1", "command": "pytest"})
        uploader["expand_steps"](steps, presets)
        cpu, l4, _, npu = steps
        for step in (cpu, l4, npu):
            pod = step["plugins"][0]["kubernetes"]["podSpec"]
            image = pod["containers"][0]["image"]
            ref = image.replace(
                "${VLLM_GR_CI_IMAGE_REPOSITORY:-public.ecr.aws/q9t5s3a7/vllm-ci-test-repo}",
                repository,
            ).replace("${BUILDKITE_COMMIT?}", commit)
            assert ref == (f"{repository}:vllm-gr-npu-{commit}-a2" if step is npu else pushed)


def test_layered_recipe_keeps_source_out_of_dependency_stage() -> None:
    docker = REPO_ROOT / "docker"
    original = (docker / "Dockerfile.ci").read_text()
    candidate = (docker / "Dockerfile.ci.candidate").read_text()
    deps, app = candidate.split("FROM cuda-deps AS cuda-ci")
    for line in original.splitlines():
        if line.startswith("FROM "):
            assert line.replace("FROM ", "ARG CUDA_BASE=") in deps
            assert "FROM ${CUDA_BASE} AS cuda-deps" in deps
    for recipe in (original, candidate):
        assert "VLLM_WHEEL" not in recipe
    assert "VLLM_GR_TARGET_DEVICE=cuda" in original
    assert ".[dev,grpc]" in original
    assert "-r requirements/cuda.txt" in deps
    for source in ("vllm_gr/", "benchmarks/open_one_rec/"):
        assert f"COPY {source}" not in deps
        assert f"COPY {source}" in app
    assert "flashinfer download-kernels" in deps
    assert "requirements/ci-cpu-monitor.txt" in deps
    assert "--no-deps ." in app
    assert (
        "!tools/packaging/check_cuda_ci.py"
        in (docker / "Dockerfile.ci.candidate.dockerignore").read_text().splitlines()
    )


@pytest.fixture  # type: ignore[misc]
def installed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    root = tmp_path / "site-packages"
    info = root / "vllm_gr-1.dist-info"
    info.mkdir(parents=True)
    (info / "METADATA").write_text(
        "Metadata-Version: 2.1\nName: vllm-gr\nVersion: 1\n"
        "Provides-Extra: dev\nProvides-Extra: grpc\n"
        "Requires-Dist: vllm==0.36.0\n"
        'Requires-Dist: pytest>=7; extra == "dev"\n'
        'Requires-Dist: grpcio<2; extra == "grpc"\n'
        'Requires-Dist: ignored; extra == "other"\n',
        encoding="utf-8",
    )
    dist = metadata.Distribution.at(info)
    monkeypatch.setattr(metadata, "distribution", lambda _: dist)
    monkeypatch.setattr(sysconfig, "get_path", lambda _: str(root))
    module = SimpleNamespace(__file__=str(root / "vllm_gr/__init__.py"), __version__="1")
    monkeypatch.setitem(sys.modules, "vllm_gr", module)
    generated = SimpleNamespace(__file__=str(root / "vllm_gr/_version.py"), __version__="1")
    monkeypatch.setitem(sys.modules, "vllm_gr._version", generated)
    return root


@pytest.mark.parametrize(  # type: ignore[misc]
    ("name", "version"), [("vllm", "0.35"), ("pytest", None), ("grpcio", "2")]
)
def test_wheel_checks_active_requirements(
    installed: Path, monkeypatch: pytest.MonkeyPatch, name: str, version: str | None
) -> None:
    versions = {"vllm": "0.36.0", "pytest": "8", "grpcio": "1.84"}

    def lookup(package: str) -> str:
        if package not in versions:
            raise metadata.PackageNotFoundError(package)
        return versions[package]

    monkeypatch.setattr(metadata, "version", lookup)
    check_cuda_ci.main()
    if version is None:
        del versions[name]
    else:
        versions[name] = version
    with pytest.raises(SystemExit, match=name):
        check_cuda_ci.main()


def test_checkout_cannot_mask_installed_wheel(
    installed: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(check_cuda_ci, "check_requirements", lambda _: None)
    monkeypatch.setattr(sys.modules["vllm_gr"], "__file__", str(REPO_ROOT / "vllm_gr/__init__.py"))
    with pytest.raises(SystemExit, match="Unexpected vllm_gr import"):
        check_cuda_ci.main()


@pytest.mark.parametrize("generated", [None, "2"])  # type: ignore[misc]
def test_fallback_version_cannot_mask_invalid_generated_module(
    installed: Path, monkeypatch: pytest.MonkeyPatch, generated: str | None
) -> None:
    monkeypatch.setattr(check_cuda_ci, "check_requirements", lambda _: None)
    # The public fallback still equals the distribution version.
    if generated is None:
        monkeypatch.setitem(sys.modules, "vllm_gr._version", None)
    else:
        monkeypatch.setattr(sys.modules["vllm_gr._version"], "__version__", generated)
    with pytest.raises(SystemExit, match="_version|Generated version"):
        check_cuda_ci.main()
