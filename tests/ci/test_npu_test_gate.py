# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Exercise the shell gate without selecting real accelerator devices."""

import base64
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
import zipfile
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest
import regex as re

from tests.helpers.paths import REPO_ROOT

ROOT = REPO_ROOT


@unittest.skipUnless(shutil.which("bash"), "Bash is required for shell-gate controls")
class TestNPUGateRuntime(unittest.TestCase):
    def run_gate(
        self,
        *,
        npu: bool,
        runtime_status: int = 0,
        extra_args: list[str] | None = None,
    ) -> tuple[int, str, list[str]]:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            trace = root / "trace"
            files = {
                "tools/run_test.sh": (ROOT / "tools/run_test.sh").read_text(),
                "tools/devices/resource.sh": (
                    f"npu_state={'true' if npu else 'false'}\n"
                    'get_gpu() { echo device >> "$GATE_TRACE"; echo 0; }\n'
                    # run_test.sh runs the visibility parser check on every path,
                    # so the stand-in must honor the same parsing contract.
                    "_cuda_device_indices() {\n"
                    # One event per gate run: the first call is the parser check.
                    '    [ -e "$GATE_TRACE.indices" ] || {\n'
                    '        echo indices >> "$GATE_TRACE"\n'
                    '        : > "$GATE_TRACE.indices"\n'
                    "    }\n"
                    "    local n=$1\n"
                    '    if [ -z "${CUDA_VISIBLE_DEVICES+x}" ]; then\n'
                    "        seq 0 $((n - 1))\n"
                    "        return 0\n"
                    "    fi\n"
                    '    [ -n "$CUDA_VISIBLE_DEVICES" ] || return 1\n'
                    "    case $CUDA_VISIBLE_DEVICES in *[!0-9,]*) return 1 ;; esac\n"
                    "    local IFS=',' i\n"
                    "    for i in $CUDA_VISIBLE_DEVICES; do\n"
                    '        [ "$i" -lt "$n" ] && echo "$i"\n'
                    "    done\n"
                    "    return 0\n"
                    "}\n"
                    'python3() { echo "runtime:$*" >> "$GATE_TRACE"; '
                    'return "$RUNTIME_STATUS"; }\n'
                    'pre-commit() { echo cuda-tests >> "$GATE_TRACE"; }\n'
                ),
                "tests/development/test_resource.sh": (
                    '#!/bin/bash\necho resources >> "$GATE_TRACE"\n'
                ),
                "tools/pre_commit/run_tests.sh": (
                    '#!/bin/bash\necho "pytest:$VLLM_GR_TARGET_DEVICE" >> "$GATE_TRACE"\n'
                ),
                "tools/ci/run_native_npu_tests.sh": (
                    "#!/bin/bash\n"
                    '[[ "$VLLM_GR_TARGET_DEVICE" == npu && '
                    '"$VLLM_PLUGINS" == vllm_gr,vllm_gr_ascend ]] || exit 1\n'
                    'echo "native:$1:${ASCEND_RT_VISIBLE_DEVICES:-}" >> "$GATE_TRACE"\n'
                    'if [[ "$RUNTIME_STATUS" != 0 ]]; then\n'
                    '    echo "matching native environment required" >&2\n'
                    '    exit "$RUNTIME_STATUS"\n'
                    "fi\n"
                ),
                "tools/packaging/run_wheel_smoke_test.sh": (
                    "#!/bin/bash\n"
                    'if [[ "$VLLM_GR_TARGET_DEVICE" == npu ]]; then\n'
                    '    device="$ASCEND_RT_VISIBLE_DEVICES"\n'
                    "else\n"
                    '    device="$CUDA_VISIBLE_DEVICES"\n'
                    "fi\n"
                    'echo "wheel:$VLLM_GR_TARGET_DEVICE:$device:$*" >> "$GATE_TRACE"\n'
                ),
            }
            for name, contents in files.items():
                path = root / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(contents, encoding="utf-8", newline="\n")
                path.chmod(0o755)
            env = os.environ.copy()
            env.pop("CONDA_PREFIX", None)
            env.pop("VLLM_GR_TARGET_DEVICE", None)
            env.pop("VLLM_PLUGINS", None)
            env.pop("ASCEND_RT_VISIBLE_DEVICES", None)
            env.pop("LD_LIBRARY_PATH", None)
            env.pop("ASCEND_HOME_PATH", None)
            env.update(
                GATE_TRACE=trace.as_posix(),
                RUNTIME_STATUS=str(runtime_status),
                ASCEND_TOOLKIT_HOME=(root / "toolkit").as_posix(),
            )
            result = subprocess.run(
                ["bash", "tools/run_test.sh", *(extra_args or [])],
                cwd=root,
                env=env,
                capture_output=True,
                text=True,
                check=False,
                timeout=20,
            )
            events = trace.read_text().splitlines() if trace.exists() else []
            return result.returncode, result.stderr, events

    def test_wrong_npu_runtime_stops_before_resources_and_pytest(self) -> None:
        code, error, events = self.run_gate(npu=True, runtime_status=1)
        self.assertNotEqual(code, 0)
        self.assertIn("matching native environment", error)
        self.assertEqual(events, ["native:ready:"])

    def test_matching_npu_runtime_reaches_tests_with_explicit_target(self) -> None:
        code, error, events = self.run_gate(npu=True)
        self.assertEqual(code, 0, error)
        self.assertEqual(events, ["native:ready:"])

    def test_cuda_gate_does_not_require_an_ascend_runtime(self) -> None:
        code, error, events = self.run_gate(npu=False, runtime_status=1)
        self.assertEqual(code, 0, error)
        self.assertEqual(events, ["indices", "resources", "device", "cuda-tests"])

    def test_explicit_device_still_runs_the_parser_check(self) -> None:
        code, error, events = self.run_gate(npu=False, extra_args=["--device-id", "3"])
        self.assertEqual(code, 0, error)
        # The parser check runs, auto-detection does not.
        self.assertEqual(events, ["indices", "cuda-tests"])

    @pytest.mark.l1  # type: ignore[misc]
    def test_wheel_smoke_runs_after_tests_on_selected_device(self) -> None:
        for npu, target, gate in ((True, "npu", "pytest:npu"), (False, "cuda", "cuda-tests")):
            with self.subTest(target=target):
                code, error, events = self.run_gate(
                    npu=npu, extra_args=["--device-id", "3", "--wheel"]
                )
                self.assertEqual(code, 0, error)
                if npu:
                    self.assertEqual(events, ["native:merge:3"])
                else:
                    self.assertEqual(events[-2:], [gate, f"wheel:{target}:3:--python python3"])

    def test_empty_device_id_is_rejected(self) -> None:
        for args in (["--device-id="], ["--device-id", ""]):
            code, error, events = self.run_gate(npu=False, extra_args=args)
            self.assertNotEqual(code, 0)
            self.assertIn("requires a non-empty value", error)


if __name__ == "__main__":
    unittest.main()


pytestmark = pytest.mark.cpu_test


@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.skipif(shutil.which("bash") is None, reason="Bash required")  # type: ignore[misc]
def test_ops_rec_env_tolerates_a_missing_package(tmp_path: Path) -> None:
    env = os.environ.copy()
    env.pop("OPS_REC_PKG_DIR", None)
    env.pop("PYTHONPATH", None)
    env.update(PATH=str(tmp_path) + os.pathsep + env["PATH"])
    # A stand-in interpreter that cannot locate an ops-rec package.
    (tmp_path / "python3").write_text("#!/bin/bash\nexit 1\n", newline="\n")
    (tmp_path / "python3").chmod(0o755)
    script = (ROOT / "tools/npu/ops_rec_env.sh").as_posix()
    strict = subprocess.run(
        ["bash", "-c", f'source "{script}"; load_ops_rec_env'],
        env=env,
        capture_output=True,
        text=True,
        check=False,
        timeout=20,
    )
    assert strict.returncode != 0
    assert "Cannot find env_setup.sh of an installed ops-rec package" in strict.stderr
    tolerant = subprocess.run(
        ["bash", "-c", f'source "{script}"; load_ops_rec_env --if-installed'],
        env=env,
        capture_output=True,
        text=True,
        check=False,
        timeout=20,
    )
    assert tolerant.returncode == 0, tolerant.stderr


@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.skipif(shutil.which("bash") is None, reason="Bash required")  # type: ignore[misc]
def test_ops_rec_env_locates_an_installed_package(tmp_path: Path) -> None:
    site_packages = tmp_path / "site-packages"
    package_dir = site_packages / "ops_rec"
    package_dir.mkdir(parents=True)
    (package_dir / "__init__.py").write_text("", encoding="utf-8")
    (package_dir / "env_setup.sh").write_text(
        'export VLLM_GR_OPS_REC_ENV_SOURCE="$BASH_SOURCE"\n',
        encoding="utf-8",
    )
    env = os.environ.copy()
    for name in ("OPS_REC_PKG_DIR", "OPS_REC_SOCS", "OPS_REC_FORCE_BUILD_VER"):
        env.pop(name, None)
    env["PYTHONPATH"] = site_packages.as_posix()
    script = (ROOT / "tools/npu/ops_rec_env.sh").as_posix()
    result = subprocess.run(
        [
            "bash",
            "-c",
            f'source "{script}" && load_ops_rec_env && '
            'printf "%s\\n%s\\n" "$(ops_rec_package_dir)" "$VLLM_GR_OPS_REC_ENV_SOURCE"',
        ],
        env=env,
        capture_output=True,
        text=True,
        check=False,
        timeout=20,
    )
    assert result.returncode == 0, result.stderr
    discovered, env_source = result.stdout.splitlines()
    assert Path(discovered) == package_dir
    assert Path(env_source) == package_dir / "env_setup.sh"


# Mirrors env_setup.sh of the upstream wheel: errexit stays on, an existing
# ASCEND_CUSTOM_OPP_PATH is read without a default, and every vendor directory
# and variant root is prepended unless it is already present.
UPSTREAM_ENV_SETUP = r"""set -e
_pkg_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
_opp_dir="${_pkg_dir}/opp"
for _variant_dir in "${_opp_dir}"/*/; do
    if [ -d "${_variant_dir}vendors" ]; then
        for _vendor_dir in "${_variant_dir}vendors/"*/; do
            if [ -d "${_vendor_dir}" ]; then
                if [ -z "${ASCEND_CUSTOM_OPP_PATH}" ]; then
                    export ASCEND_CUSTOM_OPP_PATH="${_vendor_dir%/}"
                else
                    case ":${ASCEND_CUSTOM_OPP_PATH}:" in
                        *":${_vendor_dir%/}:"*) ;;
                        *) ASCEND_CUSTOM_OPP_PATH="${_vendor_dir%/}:${ASCEND_CUSTOM_OPP_PATH}" ;;
                    esac
                    export ASCEND_CUSTOM_OPP_PATH
                fi
            fi
        done
        _variant_root="${_variant_dir%/}"
        case ":${ASCEND_CUSTOM_OPP_PATH}:" in
            *":${_variant_root}:"*) ;;
            *) ASCEND_CUSTOM_OPP_PATH="${_variant_root}:${ASCEND_CUSTOM_OPP_PATH}" ;;
        esac
        export ASCEND_CUSTOM_OPP_PATH
    fi
done
unset _pkg_dir _opp_dir _variant_dir _vendor_dir _variant_root
"""


def run_bash(command: str, env: dict[str, str], *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["bash", "-c", command, "bash", *args],
        env=env,
        capture_output=True,
        text=True,
        check=False,
        timeout=20,
    )


def _read_build_marker(marker: Path) -> dict[str, object]:
    """Return the provenance record and check that it carries a file digest."""
    record: dict[str, object] = json.loads(marker.read_text(encoding="utf-8"))
    digest = record.pop("payload_sha256")
    assert isinstance(digest, str) and re.fullmatch(r"[0-9a-f]{64}", digest), digest
    return record


def install_ops_rec_wheel_env(package_dir: Path) -> list[str]:
    """Create the package layout of the wheel and return its operator paths."""
    package_dir.mkdir(parents=True)
    (package_dir / "env_setup.sh").write_text(UPSTREAM_ENV_SETUP, encoding="utf-8", newline="\n")
    paths = []
    for variant in ("atlas_a2", "atlas_950"):
        root = package_dir / "opp" / variant
        (root / "vendors" / "config").mkdir(parents=True)
        paths += [root.as_posix(), (root / "vendors" / "config").as_posix()]
    return paths


@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.skipif(shutil.which("bash") is None, reason="Bash required")  # type: ignore[misc]
@pytest.mark.parametrize("existing", [None, "/pre/existing/opp"])  # type: ignore[misc]
def test_ops_rec_env_loads_with_an_unset_custom_opp_path(
    tmp_path: Path, existing: str | None
) -> None:
    package_dir = tmp_path / "ops_rec"
    paths = install_ops_rec_wheel_env(package_dir)
    env = os.environ.copy()
    # Only the environment loading is under test; a chip request inherited
    # from the host would need adapter files this fixture does not create.
    for name in ("OPS_REC_PKG_DIR", "OPS_REC_SOCS", "OPS_REC_FORCE_BUILD_VER"):
        env.pop(name, None)
    env.pop("ASCEND_CUSTOM_OPP_PATH", None)
    env_setup = (package_dir / "env_setup.sh").as_posix()
    helper = (ROOT / "tools/npu/ops_rec_env.sh").as_posix()
    # The wheel's own script, run without `set -u`, is the reference.
    reference = run_bash(f'source "{env_setup}" && printf "%s" "$ASCEND_CUSTOM_OPP_PATH"', env)
    assert reference.returncode == 0, reference.stderr
    assert sorted(reference.stdout.split(":")) == sorted(paths)
    strict = run_bash(f'set -u; source "{env_setup}"', env)
    assert strict.returncode != 0
    assert "ASCEND_CUSTOM_OPP_PATH: unbound variable" in strict.stderr
    if existing is not None:
        env["ASCEND_CUSTOM_OPP_PATH"] = existing
    loaded = run_bash(
        f'set -u; source "{helper}" && OPS_REC_PKG_DIR="{package_dir}" load_ops_rec_env '
        '&& printf "%s\\n%s\\n" "$-" "$ASCEND_CUSTOM_OPP_PATH"',
        env,
    )
    assert loaded.returncode == 0, loaded.stderr
    flags, custom_opp = loaded.stdout.splitlines()
    assert "e" not in flags
    assert custom_opp == reference.stdout + (f":{existing}" if existing else "")


@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.skipif(shutil.which("bash") is None, reason="Bash required")  # type: ignore[misc]
@pytest.mark.parametrize("status", [0, 7])  # type: ignore[misc]
def test_ops_rec_env_restores_errexit_when_setup_disables_it(tmp_path: Path, status: int) -> None:
    (tmp_path / "env_setup.sh").write_text(f"set +e\ncd /\nreturn {status}\n", encoding="utf-8")
    env = dict(os.environ, OPS_REC_PKG_DIR=str(tmp_path))
    helper = ROOT / "tools/npu/ops_rec_env.sh"
    result = run_bash(
        f'set -e; source "{helper}"; start=$PWD; status=0; '
        "load_ops_rec_env --no-select || status=$?; "
        '[[ $PWD == "$start" && $- == *e* ]] && echo "$status"',
        env,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == str(status)


@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.skipif(shutil.which("bash") is None, reason="Bash required")  # type: ignore[misc]
def test_ops_rec_env_restores_the_caller_after_a_failing_environment_script(tmp_path: Path) -> None:
    package_dir = tmp_path / "ops_rec"
    package_dir.mkdir()
    # The wheel's script enables errexit, changes directory and then fails.
    (package_dir / "env_setup.sh").write_text("set -e\ncd /\nreturn 1\n", newline="\n")
    env = os.environ.copy()
    for name in ("OPS_REC_PKG_DIR", "OPS_REC_SOCS", "OPS_REC_FORCE_BUILD_VER"):
        env.pop(name, None)
    env["OPS_REC_PKG_DIR"] = package_dir.as_posix()
    helper = (ROOT / "tools/npu/ops_rec_env.sh").as_posix()
    report = 'printf "%s\\n%s\\n" "$-" "$PWD"'

    # A caller without errexit that catches the failure keeps its mode and directory.
    caught = run_bash(
        f'cd "{tmp_path}"; source "{helper}"; '
        f'{{ load_ops_rec_env; printf "status=%s\\n" "$?"; }}; {report}',
        env,
    )
    assert caught.returncode == 0, caught.stderr
    flags, workdir = caught.stdout.splitlines()[-2:]
    assert "status=1" in caught.stdout
    assert "e" not in flags
    assert workdir == tmp_path.as_posix()

    # A caller with errexit exits on the failure, after the cleanup ran.
    strict = run_bash(
        f"set -e; cd '{tmp_path}'; trap '{report} >&2' EXIT; source '{helper}'; "
        "load_ops_rec_env; echo unreachable",
        env,
    )
    assert strict.returncode == 1, strict.stderr
    assert "unreachable" not in strict.stdout
    flags, workdir = strict.stderr.splitlines()[-2:]
    assert "e" in flags
    assert workdir == tmp_path.as_posix()


@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.skipif(shutil.which("bash") is None, reason="Bash required")  # type: ignore[misc]
@pytest.mark.skipif(hasattr(os, "geteuid") and os.geteuid() == 0, reason="root writes anywhere")  # type: ignore[misc]
@pytest.mark.parametrize(  # type: ignore[misc]
    ("ancestor", "target", "user", "user_site_enabled", "expected"),
    [
        # An existing target that can be written to is used even when its
        # parent cannot; the parent only decides while the target is missing.
        (0o555, 0o755, 0o755, True, "target"),
        (0o755, 0o555, 0o755, True, "user"),
        (0o755, 0o555, 0o555, True, None),
        # A missing target is created inside its nearest existing ancestor.
        (0o555, None, 0o755, True, "user"),
        (0o755, None, 0o555, True, "target"),
        (0o555, None, 0o555, True, None),
        # A writable user directory is not used when the interpreter's policy
        # disables the user site, as in an isolated environment.
        (0o755, 0o555, 0o755, False, None),
        (0o555, None, 0o755, False, None),
        # The installer's interpreter runs with -S, which leaves the flag
        # unset; the policy then comes from the interpreter itself.
        (0o755, 0o555, 0o755, None, "user"),
        (0o755, 0o555, 0o555, None, None),
    ],
)
def test_ops_rec_install_target_needs_write_access_to_the_target_itself(
    tmp_path: Path,
    ancestor: int,
    target: int | None,
    user: int,
    user_site_enabled: bool | None,
    expected: str | None,
) -> None:
    platlib_parent = tmp_path / "lib" / "python3.12"
    platlib = platlib_parent / "site-packages"
    user_site = tmp_path / "user" / "site-packages"
    for path in (platlib if target is not None else platlib_parent, user_site):
        path.mkdir(parents=True)
    platlib_parent.chmod(ancestor)
    user_site.chmod(user)
    if target is not None:
        platlib.chmod(target)
    # The eligibility of the user site is a property of the interpreter, not
    # of the host that runs the test: this interpreter stands in for the one
    # the installer finds, whatever python3 is on PATH.
    env = os.environ.copy()
    env.pop("PYTHONNOUSERSITE", None)
    if user_site_enabled is False:
        env["PYTHONNOUSERSITE"] = "1"
    if user_site_enabled is True:
        # A standard venv disables the user site on its own; enable it after
        # site initialization, as an interpreter that allows it would.
        (tmp_path / "sitecustomize.py").write_text(
            "import site\nsite.ENABLE_USER_SITE = True\n", encoding="utf-8", newline="\n"
        )
        env["PYTHONPATH"] = tmp_path.as_posix()
    command = f'source "{ROOT / "tools/npu/ops_rec_env.sh"}"; ops_rec_install_target "$@"'
    # The installer's interpreter runs with -S when the policy is the
    # interpreter's own; the other cases keep the interpreter's startup.
    flags = "-S" if user_site_enabled is None else ""
    command = f'python3() {{ "{sys.executable}" {flags} "$@"; }}; {command}'
    try:
        result = run_bash(command, env, platlib.as_posix(), user_site.as_posix())
        if expected is None:
            # The installer stops before it removes the installed wheel.
            assert result.returncode != 0
            assert "be written to" in result.stderr
            return
        assert result.returncode == 0, result.stderr
        assert result.stdout.strip() == (platlib if expected == "target" else user_site).as_posix()
    finally:
        for path in (platlib_parent, platlib, user_site):
            if path.exists():
                path.chmod(0o755)


@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.skipif(shutil.which("bash") is None, reason="Bash required")  # type: ignore[misc]
@pytest.mark.parametrize(  # type: ignore[misc]
    "existing", ["", "/pre/existing/opp", "one-entry", "complete"]
)
def test_ops_rec_profile_snippet_only_exports_the_custom_opp_path(
    tmp_path: Path, existing: str
) -> None:
    package_dir = tmp_path / "ops_rec"
    paths = install_ops_rec_wheel_env(package_dir)
    env = os.environ.copy()
    env.pop("OPS_REC_PKG_DIR", None)
    env.pop("ASCEND_CUSTOM_OPP_PATH", None)
    helper = (ROOT / "tools/npu/ops_rec_env.sh").as_posix()
    snippet = tmp_path / "ops-rec-env.sh"
    generated = run_bash(
        f'source "{helper}" && OPS_REC_PKG_DIR="{package_dir}" ops_rec_profile_snippet '
        f'> "{snippet}"',
        env,
    )
    assert generated.returncode == 0, generated.stderr
    text = snippet.read_text(encoding="utf-8")
    # Login shells keep their options: the snippet only assigns variables.
    assert not re.search(r"^\s*(set|source|cd|\.)\s", text, re.MULTILINE)
    env_setup = (package_dir / "env_setup.sh").as_posix()
    reference = run_bash(f'source "{env_setup}" && printf "%s" "$ASCEND_CUSTOM_OPP_PATH"', env)
    assert reference.returncode == 0, reference.stderr
    preexisting = {
        "": "",
        "/pre/existing/opp": "/pre/existing/opp",
        "one-entry": reference.stdout.split(":")[0],
        "complete": reference.stdout,
    }[existing]
    if preexisting:
        env["ASCEND_CUSTOM_OPP_PATH"] = preexisting
    snippet_path = snippet.as_posix()
    for mode in ("set +e", "set -e", "set -eu"):
        loaded = run_bash(
            f'{mode}; source "{snippet_path}" || exit 7\n'
            'first="$ASCEND_CUSTOM_OPP_PATH"\n'
            f'source "{snippet_path}" || exit 7\n'
            '[[ "$first" == "$ASCEND_CUSTOM_OPP_PATH" ]] || exit 8\n'
            'printf "%s\\n%s\\n" "$-" "$ASCEND_CUSTOM_OPP_PATH"\n'
            "false\n"
            "echo unreachable",
            env,
        )
        lines = loaded.stdout.splitlines()
        if mode == "set +e":
            # Errexit stays off, so the trailing ``false`` does not stop the shell.
            assert "unreachable" in lines
            assert loaded.returncode == 0, loaded.stderr
        else:
            assert "unreachable" not in lines
            assert loaded.returncode != 0
        flags, custom_opp = lines[:2]
        assert ("e" in flags) == (mode != "set +e")
        if preexisting in ("", "/pre/existing/opp"):
            assert custom_opp == reference.stdout + (f":{preexisting}" if preexisting else "")
        else:
            assert sorted(custom_opp.split(":")) == sorted(paths)


@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.skipif(shutil.which("bash") is None, reason="Bash required")  # type: ignore[misc]
def test_ops_rec_image_defaults_respect_a_selected_wheel(tmp_path: Path) -> None:
    env, _, site = _real_pip_env(tmp_path)
    image = _write_ops_rec_adapter_wheel(tmp_path / "image", ("atlas_a2",))
    image = image.rename(site / "ops_rec")
    other = _write_ops_rec_adapter_wheel(tmp_path / "other", ("atlas_a2",))
    env.update(OPS_REC_FORCE_BUILD_VER="ascend910b", TEST_SITE=str(site))
    generated = _run_in_venv(
        "ops_rec_profile_snippet > profile && source ./profile && "
        'ops_rec_write_image_pth "$TEST_SITE"',
        env,
        tmp_path,
    )
    assert generated.returncode == 0, generated.stderr
    # Importing ops_rec would repair the path too late for torch_npu.
    probe = """python3 - <<'PY'
import importlib.util, os, sys
print(importlib.util.find_spec("ops_rec").origin)
print(os.environ["ASCEND_CUSTOM_OPP_PATH"].split(os.pathsep)[0])
assert "ops_rec" not in sys.modules
PY"""
    stale = str(tmp_path / "removed/ops_rec/opp/atlas_a2")
    for login in ("", "source ./profile && "):
        for initial in (env, dict(env, ASCEND_CUSTOM_OPP_PATH=stale)):
            fresh = _run_in_venv(login + probe, initial, tmp_path)
            assert fresh.returncode == 0, fresh.stderr
            assert fresh.stdout.splitlines() == [
                str(image / "__init__.py"),
                str(image / "opp/atlas_a2"),
            ]

        selected = _run_in_venv(
            "load_ops_rec_env && " + login + 'echo "${ASCEND_CUSTOM_OPP_PATH%%:*}" && ' + probe,
            dict(env, PYTHONPATH=str(other.parent)),
            tmp_path,
        )
        assert selected.returncode == 0, selected.stderr
        root = str(other / "opp/atlas_a2")
        assert selected.stdout.splitlines() == [root, str(other / "__init__.py"), root]


# The selection order of the pinned ops-rec loader: the forced family, then
# SOC_VERSION, then the ACL device name, then a default. The adapter file
# holds the names that the real library would register.
OPS_REC_LOADER = """\
import os

import torch


def normalize(value):
    low = (value or "").strip().lower()
    if low.startswith("atlas_"):
        return low
    # The aliases the wheel's loader accepts, as the shell normalizes them.
    aliases = {"a5": "atlas_950", "a2": "atlas_a2", "a3": "atlas_a3"}
    if low in aliases:
        return aliases[low]
    for prefix, family in (
        ("ascend910b", "atlas_a2"),
        ("ascend950", "atlas_950"),
        ("ascend910_93", "atlas_a3"),
    ):
        if low.startswith(prefix):
            return family
    return None


variant = None
for variable in ("OPS_REC_FORCE_BUILD_VER", "SOC_VERSION"):
    variant = normalize(os.environ.get(variable))
    if variant:
        break
if variant is None:
    try:
        import acl

        variant = normalize(acl.get_soc_name())
    except Exception:
        variant = None
_variant = variant or "atlas_950"
adapter = os.path.join(os.path.dirname(os.path.abspath(__file__)), f"ops_rec_atlas_{_variant[6:]}.so")
if os.path.isfile(adapter):
    torch.ops.load_library(adapter)
"""
# GRLLM calls initialize_runtime() before any worker binds a device. The
# vLLM patches it applies afterwards are not under test.
GR_STARTUP = """\
import sys
import types
from types import SimpleNamespace


# Host doubles for the runtime that check_runtime() inspects.
class _Namespace:
    def __getattr__(self, name):
        if name not in REGISTERED:
            raise AttributeError(name)
        return lambda *args: None


REGISTERED = set()


def load_library(path):
    with open(path, encoding="utf-8") as handle:
        REGISTERED.update(line.strip() for line in handle if line.strip())


torch = types.ModuleType("torch")
torch.__version__ = "2.14.0+cpu"
torch.ops = SimpleNamespace(ops_rec=_Namespace(), load_library=load_library)
torch.npu = SimpleNamespace(is_available=lambda: True)
torch.distributed = SimpleNamespace(is_backend_available=lambda name: True)
torch_npu = types.ModuleType("torch_npu")
torch_npu.__version__ = "2.14.0"
utils = types.ModuleType("torch_npu.utils")
utils.get_cann_version = lambda name: "9.3.0"
vllm = types.ModuleType("vllm")
vllm.__version__ = "0.36.0+empty"
vllm.__path__ = []
platforms = types.ModuleType("vllm.platforms")
platforms.__path__ = []
interface = types.ModuleType("vllm.platforms.interface")
interface.Platform = type(
    "Platform", (), {"logical_device_id_to_visible_device_id": classmethod(lambda cls, rank: rank)}
)
interface.PlatformEnum = SimpleNamespace(OOT="OOT")
interface.set_assigned_physical_gpu_ids = lambda *args: None
sys.modules.update(
    torch=torch,
    torch_npu=torch_npu,
    **{"torch_npu.utils": utils, "vllm": vllm, "vllm.platforms": platforms},
    **{"vllm.platforms.interface": interface, "acl": None},
)

import ops_rec  # noqa: E402
import vllm_gr.patch  # noqa: E402
import vllm_gr.platforms  # noqa: E402
import vllm_gr.plugin  # noqa: E402
from vllm_gr.platforms.npu.gr.platform import AscendGRPlatform  # noqa: E402
from vllm_ascend_native.ops.xllm.loader import REQUIRED_OPS, require_ops  # noqa: E402

vllm_gr.platforms.get_current_gr_platform = lambda **kwargs: AscendGRPlatform()
vllm_gr.patch.re_apply_patches = lambda **kwargs: 0
vllm_gr.patch.get_last_beam_patch_report = lambda: None

try:
    vllm_gr.plugin.initialize_runtime()
except RuntimeError as error:
    sys.exit(f"{error}")
require_ops(*REQUIRED_OPS)
print(ops_rec._variant)
"""


REGISTERED_OPS = [
    "cache_unshared_kv",
    "select_unshared_kv",
    "x_attention",
    "beam_search_group",
    "onerec_final_beam_select",
    "rec_constrained_top_k",
]


def _write_ops_rec_vendors(package: Path, family: str) -> None:
    for name in REGISTERED_OPS:
        lib = package / "opp" / family / "vendors" / name / "op_api/lib/libcust_opapi.so"
        lib.parent.mkdir(parents=True)
        lib.write_bytes(b"vendor library")


def _write_ops_rec_adapter_wheel(
    tmp_path: Path, families: tuple[str, ...] = ("atlas_a2", "atlas_a3", "atlas_950")
) -> Path:
    package = tmp_path / "wheel_package/ops_rec"
    package.mkdir(parents=True)
    (package / "env_setup.sh").write_text(UPSTREAM_ENV_SETUP, newline="\n")
    registered = "\n".join(REGISTERED_OPS) + "\n"
    for family in families:
        # Only files reach the wheel; the operator directory must too.
        _write_ops_rec_vendors(package, family)
        (package / f"ops_rec_{family}.so").write_text(registered, newline="\n")
    (package / "__init__.py").write_text(
        "import os\n"
        "import torch\n"
        "\n"
        "# Like the loader, register the operators of the forced family's adapter.\n"
        '_variant = os.environ["OPS_REC_FORCE_BUILD_VER"]\n'
        "_here = os.path.dirname(os.path.abspath(__file__))\n"
        'with open(os.path.join(_here, "ops_rec_" + _variant + ".so"), encoding="utf-8") as _adapter:\n'
        "    torch.REGISTERED.update(line.strip() for line in _adapter if line.strip())\n"
        'with open("probe-variants.log", "a", encoding="utf-8") as _record:\n'
        '    _record.write(_variant + "\\n")\n',
        newline="\n",
    )
    return package


def run_gr_startup_with_wheel(
    tmp_path: Path,
    adapters: dict[str, str],
    *,
    hints: dict[str, str] | None = None,
    acl: str | None = None,
    setup: str = "load_ops_rec_env",
    without_operators: tuple[str, ...] = (),
) -> subprocess.CompletedProcess[str]:
    """Load the environment of a fake wheel, then start GR in that shell.

    The shell setup is the only step before GR starts, and no device is bound
    while GR imports ops_rec for the first time, so the loader on its own picks
    the forced family, SOC_VERSION, the ACL chip name or its default.
    ``adapters`` maps each family to the operators its library registers;
    ``acl`` is the source of an ``acl`` module that the shell's probe imports;
    ``setup`` is the shell command that prepares the environment, by default
    one call of ``load_ops_rec_env``. ``without_operators`` names families
    whose adapter is packaged without its operator directory.
    """
    site_dir = tmp_path / "site"
    site_dir.mkdir()
    package_dir = site_dir / "ops_rec"
    package_dir.mkdir()
    (package_dir / "__init__.py").write_text(OPS_REC_LOADER, newline="\n")
    (package_dir / "env_setup.sh").write_text(UPSTREAM_ENV_SETUP, newline="\n")
    for family, registered in adapters.items():
        if family not in without_operators:
            _write_ops_rec_vendors(package_dir, family)
        (package_dir / f"ops_rec_{family}.so").write_text(registered, newline="\n")
    if acl is not None:
        (site_dir / "acl.py").write_text(acl, newline="\n")
    child = tmp_path / "gr_startup.py"
    child.write_text(GR_STARTUP, newline="\n")
    env = os.environ.copy()
    for name in (
        "OPS_REC_FORCE_BUILD_VER",
        "OPS_REC_AUTO_BUILD_VER",
        "SOC_VERSION",
        "OPS_REC_BUILT_SOC",
        "OPS_REC_PKG_DIR",
    ):
        env.pop(name, None)
    env.pop("OPS_REC_SOCS", None)
    # GR imports its own third-party dependencies; they stay reachable after
    # the fake wheel and the checkout, which take precedence.
    dependency_paths = [
        path for path in sys.path if path.endswith(("site-packages", "dist-packages"))
    ]
    env.update(
        PYTHONPATH=os.pathsep.join([site_dir.as_posix(), ROOT.as_posix(), *dependency_paths]),
        **(hints or {}),
    )
    helper = (ROOT / "tools/npu/ops_rec_env.sh").as_posix()
    return subprocess.run(
        [
            sys.executable,
            "-S",
            "-c",
            "import subprocess, sys; sys.exit(subprocess.run(sys.argv[1:]).returncode)",
            "bash",
            "-c",
            f'source "{helper}" && {setup} && exec "$0" "$1"',
            sys.executable,
            child.as_posix(),
        ],
        env=env,
        capture_output=True,
        text=True,
        check=False,
        timeout=120,
    )


@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.skipif(shutil.which("bash") is None, reason="Bash required")  # type: ignore[misc]
@pytest.mark.parametrize(  # type: ignore[misc]
    ("family", "other"),
    [
        ("atlas_a2", ""),
        ("atlas_950", ""),
        ("atlas_a2", "atlas_950"),
        ("atlas_950", "atlas_a2"),
    ],
)
def test_ops_rec_env_selects_the_adapter_of_the_requested_chip(
    tmp_path: Path, family: str, other: str
) -> None:
    # A manual install with OPS_REC_SOCS builds a wheel for one family or for
    # the requested families.
    registered = "\n".join(REGISTERED_OPS) + "\n"
    adapters = {family: registered}
    if other:
        adapters[other] = "other_chip_only\n"
    result = run_gr_startup_with_wheel(tmp_path, adapters, hints={"OPS_REC_SOCS": family})
    assert result.returncode == 0, result.stderr
    assert result.stdout.split()[-1] == family


@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.skipif(shutil.which("bash") is None, reason="Bash required")  # type: ignore[misc]
@pytest.mark.parametrize(  # type: ignore[misc]
    ("hints", "acl", "expected"),
    [
        # Every adapter registers the operators, so only the bound device
        # would notice a wrong family. Without a request, the chip itself
        # selects the family in the loader's order.
        ({}, 'def get_soc_name():\n    return "Ascend910B1"\n', "atlas_a2"),
        (
            {"SOC_VERSION": "Ascend950DT_9572"},
            'def get_soc_name():\n    return "Ascend910B1"\n',
            "atlas_950",
        ),
        # An undetectable chip needs an explicit family instead of a default.
        ({}, "raise ImportError('ACL unavailable')\n", None),
    ],
)
def test_ops_rec_env_selects_the_adapter_of_an_unrequested_multi_chip_wheel(
    tmp_path: Path, hints: dict[str, str], acl: str, expected: str | None
) -> None:
    registered = "\n".join(REGISTERED_OPS) + "\n"
    result = run_gr_startup_with_wheel(
        tmp_path,
        {"atlas_a2": registered, "atlas_950": registered},
        hints=hints,
        acl=acl,
    )
    if expected is None:
        assert result.returncode != 0
        assert "Export OPS_REC_SOCS with one of" in result.stderr
        assert "atlas_a2" in result.stderr and "atlas_950" in result.stderr
        return
    assert result.returncode == 0, result.stderr
    assert result.stdout.split()[-1] == expected


@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.skipif(shutil.which("bash") is None, reason="Bash required")  # type: ignore[misc]
@pytest.mark.parametrize(  # type: ignore[misc]
    ("socs", "soc", "expected"),
    [
        # The installer builds one wheel for the families a request names
        # after resolving aliases and dropping repeats. A wheel with several
        # adapters serves the one family that remains, whether or not the
        # chip of this host is another one.
        (" A2 ,ascend910B4, A2 ", "Ascend950DT_9572", "atlas_a2"),
        ("Ascend950DT_9572, a5 ,ATLAS_950", "Ascend910B1", "atlas_950"),
        # A request that still names several families, like one that names
        # none, leaves the choice to the chip, among the families named.
        ("atlas_a2,atlas_950", "Ascend950DT_9572", "atlas_950"),
        ("atlas_a2,atlas_950", "Ascend910B1", "atlas_a2"),
        ("atlas_a2,atlas_a3", "Ascend950DT_9572", "atlas_a2"),
        # A wheel with one adapter serves the request only when it names that
        # family.
        ("a2", "Ascend950DT_9572", "atlas_a2"),
    ],
)
def test_ops_rec_env_reads_the_chip_request_like_the_installer(
    tmp_path: Path, socs: str, soc: str, expected: str
) -> None:
    registered = "\n".join(REGISTERED_OPS) + "\n"
    adapters = (
        {"atlas_a2": registered}
        if socs == "a2"
        else {"atlas_a2": registered, "atlas_950": registered}
    )
    result = run_gr_startup_with_wheel(
        tmp_path,
        adapters,
        hints={"OPS_REC_SOCS": socs, "SOC_VERSION": soc},
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.split()[-1] == expected


@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.skipif(shutil.which("bash") is None, reason="Bash required")  # type: ignore[misc]
@pytest.mark.parametrize(  # type: ignore[misc]
    ("socs", "error"),
    [
        # An item that names no family is an error, as it is for the installer.
        ("atlas_a2,typo", "unknown chip variant 'typo' in OPS_REC_SOCS"),
        ("bogus", "unknown chip variant 'bogus' in OPS_REC_SOCS"),
        # A family the wheel holds no adapter for is an error, not a fallback.
        ("atlas_a3", "holds no adapter for atlas_a3"),
        ("a3", "holds no adapter for atlas_a3"),
        # A request that names no family at all is not left to the chip.
        (" , ", "names no chip variant"),
        # A wheel with one adapter is not served when the request names
        # another family, even though the chip of the host would select it.
        ("atlas_a2", "holds no adapter for atlas_a2"),
    ],
)
def test_ops_rec_env_rejects_an_explicit_chip_request_it_cannot_serve(
    tmp_path: Path, socs: str, error: str
) -> None:
    registered = "\n".join(REGISTERED_OPS) + "\n"
    adapters = (
        {"atlas_950": registered}
        if socs == "atlas_a2"
        else {"atlas_a2": registered, "atlas_950": registered}
    )
    result = run_gr_startup_with_wheel(
        tmp_path,
        adapters,
        # The chip of the host would select a family; the request must not
        # fall back to it.
        hints={"OPS_REC_SOCS": socs, "SOC_VERSION": "Ascend950DT_9572"},
    )
    assert result.returncode != 0
    assert error in result.stderr
    assert "atlas_" not in result.stdout


@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.skipif(shutil.which("bash") is None, reason="Bash required")  # type: ignore[misc]
@pytest.mark.parametrize(  # type: ignore[misc]
    ("first", "second"), [("atlas_950", "atlas_a2"), ("atlas_a2", "atlas_950")]
)
def test_ops_rec_env_reselects_the_chip_when_the_launch_shell_is_reused(
    tmp_path: Path, first: str, second: str
) -> None:
    registered = "\n".join(REGISTERED_OPS) + "\n"
    result = run_gr_startup_with_wheel(
        tmp_path,
        {"atlas_a2": registered, "atlas_950": registered},
        # The chip of the host names the family that the first request
        # excluded; the second request must still win over it and over the
        # selection the first call exported.
        acl='def get_soc_name():\n    return "Ascend910B1"\n',
        setup=(f"OPS_REC_SOCS={first} load_ops_rec_env && OPS_REC_SOCS={second} load_ops_rec_env"),
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.split()[-1] == second


@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.skipif(shutil.which("bash") is None, reason="Bash required")  # type: ignore[misc]
@pytest.mark.parametrize("conflict", [False, True])  # type: ignore[misc]
def test_ops_rec_env_honors_an_override_back_to_the_first_automatic_chip(
    tmp_path: Path, conflict: bool
) -> None:
    registered = "\n".join(REGISTERED_OPS) + "\n"
    request = "OPS_REC_SOCS=atlas_950 " if conflict else ""
    result = run_gr_startup_with_wheel(
        tmp_path,
        {"atlas_a2": registered, "atlas_950": registered},
        hints={"SOC_VERSION": "Ascend950DT_9572"},
        setup=(
            "OPS_REC_SOCS=atlas_a2 load_ops_rec_env && "
            "export OPS_REC_FORCE_BUILD_VER=atlas_950 && load_ops_rec_env && "
            f"export OPS_REC_FORCE_BUILD_VER=atlas_a2 && {request}load_ops_rec_env"
        ),
    )
    if conflict:
        assert result.returncode != 0 and "conflicts with OPS_REC_SOCS" in result.stderr
    else:
        assert result.returncode == 0, result.stderr
        assert result.stdout.split()[-1] == "atlas_a2"


@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.skipif(shutil.which("bash") is None, reason="Bash required")  # type: ignore[misc]
@pytest.mark.parametrize("complete", [False, True])  # type: ignore[misc]
def test_ops_rec_env_validates_and_loads_with_noglob(tmp_path: Path, complete: bool) -> None:
    package = _write_ops_rec_adapter_wheel(tmp_path, ("atlas_a2",))
    vendor = package / "opp/atlas_a2/vendors/rec_constrained_top_k"
    if not complete:
        (vendor / "op_api/lib/libcust_opapi.so").unlink()
    env = _ops_rec_installer_env(tmp_path)
    env.update(OPS_REC_PKG_DIR=str(package), OPS_REC_SOCS="atlas_a2")
    result = _run_in_venv(
        "set -f; status=0; load_ops_rec_env || status=$?; "
        '[[ $- == *f* ]] || exit 99; echo "$ASCEND_CUSTOM_OPP_PATH"; exit "$status"',
        env,
        tmp_path,
    )
    if complete:
        assert result.returncode == 0, result.stderr
        assert str(vendor) in result.stdout.strip().split(":")
    else:
        assert result.returncode == 1 and str(vendor) in result.stderr


@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.skipif(shutil.which("bash") is None, reason="Bash required")  # type: ignore[misc]
def test_ops_rec_env_globignore_cannot_hide_a_broken_adapter(tmp_path: Path) -> None:
    package = _write_ops_rec_adapter_wheel(tmp_path, ("atlas_a2",))
    library = package / "opp/atlas_a2/vendors/rec_constrained_top_k/op_api/lib/libcust_opapi.so"
    library.unlink()
    env = _ops_rec_installer_env(tmp_path)
    env.update(OPS_REC_PKG_DIR=str(package), OPS_REC_SOCS="A2")
    result = _run_in_venv(
        'GLOBIGNORE="$OPS_REC_PKG_DIR/*.so"; shopt -u dotglob; '
        "status=0; load_ops_rec_env || status=$?; "
        '[[ $GLOBIGNORE == "$OPS_REC_PKG_DIR/*.so" ]] && ! shopt -q dotglob || exit 99; '
        'exit "$status"',
        env,
        tmp_path,
    )
    assert result.returncode == 1 and str(library) in result.stderr


@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.skipif(shutil.which("bash") is None, reason="Bash required")  # type: ignore[misc]
def test_ops_rec_env_restores_failglob_on_optional_load(tmp_path: Path) -> None:
    result = _run_in_venv(
        "set -efu; shopt -s failglob dotglob; load_ops_rec_env --if-installed; "
        "shopt -q failglob dotglob && [[ $- == *f* && -z ${ASCEND_CUSTOM_OPP_PATH+x} ]]",
        _ops_rec_installer_env(tmp_path),
        tmp_path,
    )
    assert result.returncode == 0, result.stderr


@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.skipif(shutil.which("bash") is None, reason="Bash required")  # type: ignore[misc]
def test_ops_rec_env_exports_a_shell_only_override(tmp_path: Path) -> None:
    env = _ops_rec_installer_env(tmp_path)
    env.update(
        OPS_REC_PKG_DIR=str(_write_ops_rec_adapter_wheel(tmp_path, ("atlas_a2", "atlas_950"))),
        SOC_VERSION="Ascend950DT_9572",
    )
    result = _run_in_venv(
        "OPS_REC_FORCE_BUILD_VER=A2; load_ops_rec_env && "
        """python3 -c 'import os; print(os.environ["OPS_REC_FORCE_BUILD_VER"])'""",
        env,
        tmp_path,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "A2"


@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.skipif(shutil.which("bash") is None, reason="Bash required")  # type: ignore[misc]
@pytest.mark.parametrize("initial_load", [False, True])  # type: ignore[misc]
def test_ops_rec_env_preserves_opp_paths_after_failed_selection(
    tmp_path: Path, initial_load: bool
) -> None:
    first = _write_ops_rec_adapter_wheel(tmp_path / "first", ("atlas_a2",))
    second = _write_ops_rec_adapter_wheel(tmp_path / "second", ("atlas_a2",))
    env = _ops_rec_installer_env(tmp_path)
    env.update(PYTHONPATH=str(first.parent), OTHER_SITE=str(second.parent))
    setup = "load_ops_rec_env || exit 1; " if initial_load else ""
    result = _run_in_venv(
        setup + "before=${ASCEND_CUSTOM_OPP_PATH-unset}; "
        'if PYTHONPATH="$OTHER_SITE" OPS_REC_SOCS=atlas_950 load_ops_rec_env; then exit 2; fi; '
        '[[ ${ASCEND_CUSTOM_OPP_PATH-unset} == "$before" ]] || exit 3; '
        'load_ops_rec_env && echo "$ASCEND_CUSTOM_OPP_PATH"',
        env,
        tmp_path,
    )
    assert result.returncode == 0, result.stderr
    assert str(first) in result.stdout and str(second) not in result.stdout


@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.skipif(shutil.which("bash") is None, reason="Bash required")  # type: ignore[misc]
@pytest.mark.parametrize(  # type: ignore[misc]
    ("hints", "error"),
    [
        # A forced family that the caller exported itself stands: it is
        # normalized, and it may be one of several requested families.
        ({"OPS_REC_FORCE_BUILD_VER": "A2"}, None),
        ({"OPS_REC_FORCE_BUILD_VER": "atlas_950", "OPS_REC_SOCS": "atlas_a2,atlas_950"}, None),
        ({"OPS_REC_FORCE_BUILD_VER": "atlas_950", "SOC_VERSION": "Ascend910B1"}, None),
        # It has to name a family, one the wheel holds an adapter for, and
        # one that the request allows; the shell reports that before Python.
        ({"OPS_REC_FORCE_BUILD_VER": "bogus"}, "names no chip variant"),
        ({"OPS_REC_FORCE_BUILD_VER": "a3"}, "holds no adapter for it"),
        (
            {"OPS_REC_FORCE_BUILD_VER": "A5", "OPS_REC_SOCS": "atlas_a2"},
            "conflicts with OPS_REC_SOCS",
        ),
    ],
)
def test_ops_rec_env_validates_an_explicit_chip_override(
    tmp_path: Path, hints: dict[str, str], error: str | None
) -> None:
    registered = "\n".join(REGISTERED_OPS) + "\n"
    result = run_gr_startup_with_wheel(
        tmp_path, {"atlas_a2": registered, "atlas_950": registered}, hints=hints
    )
    if error is None:
        assert result.returncode == 0, result.stderr
        family = "atlas_a2" if "A2" in hints.values() else "atlas_950"
        assert result.stdout.split()[-1] == family
        return
    assert result.returncode != 0
    assert "OPS_REC_FORCE_BUILD_VER" in result.stderr and error in result.stderr
    assert "atlas_" not in result.stdout


@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.skipif(shutil.which("bash") is None, reason="Bash required")  # type: ignore[misc]
@pytest.mark.parametrize(  # type: ignore[misc]
    "hints",
    [
        # Automatic selection: the chip names the complete family, which must
        # not hide that the other adapter cannot serve its chip.
        {"SOC_VERSION": "Ascend950DT_9572"},
        # The request and the override name the incomplete family, which the
        # loader would otherwise serve with the vendor paths it already has.
        {"OPS_REC_SOCS": "atlas_a2", "SOC_VERSION": "Ascend950DT_9572"},
        {"OPS_REC_FORCE_BUILD_VER": "atlas_a2"},
        # They name the complete one: the wheel is incomplete either way.
        {"OPS_REC_FORCE_BUILD_VER": "atlas_950"},
    ],
)
def test_ops_rec_env_rejects_an_adapter_without_its_operator_directory(
    tmp_path: Path, hints: dict[str, str]
) -> None:
    registered = "\n".join(REGISTERED_OPS) + "\n"
    result = run_gr_startup_with_wheel(
        tmp_path,
        {"atlas_a2": registered, "atlas_950": registered},
        hints=hints,
        without_operators=("atlas_a2",),
    )
    assert result.returncode != 0
    assert "is incomplete" in result.stderr and "opp/atlas_a2/vendors" in result.stderr
    assert "atlas_" not in result.stdout


@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.skipif(shutil.which("bash") is None, reason="Bash required")  # type: ignore[misc]
@pytest.mark.parametrize("operator", REGISTERED_OPS)  # type: ignore[misc]
def test_ops_rec_env_checks_vendor_libraries_before_sourcing(tmp_path: Path, operator: str) -> None:
    package = tmp_path / "ops_rec"
    _write_ops_rec_vendors(package, "atlas_a2")
    (package / "ops_rec_atlas_a2.so").touch()
    (package / "env_setup.sh").write_text("echo sourced\n", encoding="utf-8")
    helper = ROOT / "tools/npu/ops_rec_env.sh"
    env = dict(os.environ, OPS_REC_PKG_DIR=str(package))
    library = package / "opp/atlas_a2/vendors" / operator / "op_api/lib/libcust_opapi.so"
    library.unlink()
    for empty in (False, True):
        if empty:
            library.touch()
        result = run_bash(f'source "{helper}" && load_ops_rec_env --no-select', env)
        assert result.returncode != 0 and str(library) in result.stderr
        assert "sourced" not in result.stdout


@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.skipif(shutil.which("bash") is None, reason="Bash required")  # type: ignore[misc]
def test_ops_rec_build_marker_matches_revision_and_variants(tmp_path: Path) -> None:
    helper = (ROOT / "tools/npu/ops_rec_env.sh").as_posix()
    package_dir = tmp_path / "ops_rec"
    package_dir.mkdir()
    marker = package_dir / ".vllm-gr-build.json"
    env = os.environ.copy()
    revision, other = "a" * 40, "b" * 40
    matches = f'source "{helper}"; ops_rec_stamp_matches "$@"'
    build = f'source "{helper}"; ops_rec_stamp_build "$@"'

    def covers(*socs: str) -> bool:
        return run_bash(matches, env, package_dir.as_posix(), revision, *socs).returncode == 0

    def stamp(*socs: str) -> None:
        built = run_bash(build, env, package_dir.as_posix(), revision, *socs)
        assert built.returncode == 0, built.stderr

    assert not covers()
    stamp()
    assert _read_build_marker(marker) == {
        "source_revision": revision,
        "socs": None,
        "ops": "all",
    }
    # Without a variant list the wheel was built for every variant.
    assert covers()
    assert covers("atlas_a2")
    assert covers("atlas_950")
    assert run_bash(matches, env, package_dir.as_posix(), other).returncode == 1
    stamp("atlas_a2")
    assert json.loads(marker.read_text(encoding="utf-8"))["socs"] == "atlas_a2"
    # A wheel built for one chip does not vouch for another one, for a wider
    # request or for an unknown host, which needs every variant.
    assert covers("atlas_a2")
    assert not covers("atlas_950")
    assert not covers("atlas_a2,atlas_950")
    assert not covers()
    stamp("atlas_a2, atlas_950")
    assert covers("atlas_950")
    assert covers("atlas_a2")
    assert covers(" atlas_950 ")

    # pip removes only the files that a wheel's RECORD lists, so a reinstall
    # of another wheel at the same version keeps the marker. The marker
    # vouches for the files beside it only while its digest can be reproduced.
    stamp()
    adapter = package_dir / "ops_rec_atlas_a2.so"
    adapter.write_bytes(b"adapter")
    assert run_bash(matches, env, package_dir.as_posix(), revision).returncode == 2
    stamp()
    assert covers()
    adapter.write_bytes(b"replaced adapter")
    assert run_bash(matches, env, package_dir.as_posix(), revision).returncode == 2
    # Another revision is reported before the digest, and a marker written
    # before digests were recorded cannot vouch for the installed files.
    assert run_bash(matches, env, package_dir.as_posix(), other).returncode == 1
    stamp()
    record = json.loads(marker.read_text(encoding="utf-8"))
    del record["payload_sha256"]
    marker.write_text(json.dumps(record), encoding="utf-8")
    assert run_bash(matches, env, package_dir.as_posix(), revision).returncode == 2

    # Generated caches do not affect reuse, but standalone bytecode is importable.
    stamp()
    (package_dir / "__pycache__").mkdir()
    (package_dir / "__pycache__" / "env_setup.cpython-311.pyc").write_bytes(b"bytecode")
    (package_dir / ".vllm-gr-build.json.tmp").write_text("partial", encoding="utf-8")
    assert covers()
    (package_dir / ".vllm-gr-build.json.tmp").unlink()
    legacy = package_dir / "autograd/legacy.pyc"
    legacy.parent.mkdir()
    legacy.write_bytes(b"standalone module")
    assert run_bash(matches, env, package_dir.as_posix(), revision).returncode == 2
    legacy.unlink()
    assert covers()

    # Python follows a linked plugin package that os.walk would silently skip.
    plugin = tmp_path / "extra"
    plugin.mkdir()
    (plugin / "__init__.py").write_text("VALUE = 42\n", encoding="utf-8")
    link = package_dir / "experimental/extra"
    link.parent.mkdir()
    link.symlink_to(plugin, target_is_directory=True)
    assert not covers()
    assert run_bash(build, env, package_dir.as_posix(), revision).returncode != 0
    link.unlink()
    assert covers()

    # A single module is hashed on its own: the modules installed next to it
    # belong to other distributions.
    site_dir = tmp_path / "site"
    site_dir.mkdir()
    (site_dir / "ops_rec.py").write_text("VALUE = 1\n", encoding="utf-8", newline="\n")
    site_marker = site_dir / ".vllm-gr-build.json"
    assert run_bash(build, env, site_dir.as_posix(), revision).returncode == 0
    (site_dir / "torch.py").write_text("VALUE = 2\n", encoding="utf-8", newline="\n")
    assert run_bash(matches, env, site_dir.as_posix(), revision).returncode == 0
    (site_dir / "ops_rec.py").write_text("VALUE = 3\n", encoding="utf-8", newline="\n")
    assert run_bash(matches, env, site_dir.as_posix(), revision).returncode == 2
    assert _read_build_marker(site_marker)["socs"] is None

    marker.write_text("{", encoding="utf-8")
    assert run_bash(matches, env, package_dir.as_posix(), revision).returncode != 0
    assert list(package_dir.glob("*.tmp")) == []


def _write_fake_ops_rec_runtime(tmp_path: Path) -> dict[str, list[str]]:
    # Simulate torch and the operator package offline. ``torch.ops.ops_rec.<name>``
    # resolves only for registered operators; each variant registers its own.
    (tmp_path / "torch.py").write_text(
        "REGISTERED = set()\n"
        "class _Ops:\n"
        "    def __getattr__(self, name):\n"
        "        return _Namespace()\n"
        "class _Namespace:\n"
        "    def __getattr__(self, name):\n"
        "        if name not in REGISTERED:\n"
        "            raise AttributeError(name)\n"
        "        return lambda *args: None\n"
        "ops = _Ops()\n",
        newline="\n",
    )
    fused = ['"cache_unshared_kv"', '"select_unshared_kv"', '"x_attention"', '"beam_search_group"']
    variants = {
        "ready": fused + ['"onerec_final_beam_select"', '"rec_constrained_top_k"'],
        "legacy-names": fused + ['"beam_search_rec_final_select"', '"rec_constrained_topk"'],
        "missing-topk": fused + ['"onerec_final_beam_select"'],
        "missing-op": ['"cache_unshared_kv"'],
    }
    for name, registered in variants.items():
        (tmp_path / f"{name}.py").write_text(
            "import os\n"
            "import torch\n"
            '_variant = os.environ.get("OPS_REC_FORCE_BUILD_VER") or "atlas_950"\n'
            f"torch.REGISTERED.update({{{', '.join(registered)}}})\n"
            f"open('{name}', 'w').close()\n",
            newline="\n",
        )
    return variants


def _installer_site(env: dict[str, str]) -> Path:
    """The site-packages that the installer under test installs into."""
    return Path(env["TEST_SITE"])


def _ops_rec_installer_env(tmp_path: Path) -> dict[str, str]:
    # No setting of the host that runs the test may reach the installer. Its
    # ``python3`` is this interpreter behind a minimal venv: an empty
    # site-packages of its own, which the installer writes to and imports
    # from like a real installation, and no site package of the host.
    env = {
        name: value
        for name, value in os.environ.items()
        if not name.startswith(("OPS_REC_", "ASCEND_", "PIP_")) and name != "SOC_VERSION"
    }
    base = subprocess.check_output(
        [sys.executable, "-c", "import sys; print(sys._base_executable)"], text=True
    ).strip()
    prefix = tmp_path / "prefix"
    site = (
        prefix
        / "lib"
        / f"python{sys.version_info.major}.{sys.version_info.minor}"
        / "site-packages"
    )
    (prefix / "bin").mkdir(parents=True, exist_ok=True)
    site.mkdir(parents=True, exist_ok=True)
    link = prefix / "bin" / "python3"
    link.unlink(missing_ok=True)
    os.symlink(base, link)
    (prefix / "pyvenv.cfg").write_text(
        f"home = {os.path.dirname(base)}\ninclude-system-site-packages = false\n",
        newline="\n",
    )
    interpreter = tmp_path / "python3"
    interpreter.write_text('#!/bin/bash\nexec "$TEST_PYTHON" -s "$@"\n', newline="\n")
    interpreter.chmod(0o755)
    env.update(
        PATH=str(tmp_path) + os.pathsep + env["PATH"],
        TEST_PYTHON=(prefix / "bin" / "python3").as_posix(),
        TEST_SITE=site.as_posix(),
        # The fake torch, pip and acl modules of the test; -s keeps the user
        # site of the host out.
        PYTHONPATH=str(tmp_path),
        OPS_REC_SKIP_NPU_CHECK="1",
    )
    env.pop("LD_LIBRARY_PATH", None)
    env.pop("PYTHONNOUSERSITE", None)
    return env


def _write_ops_rec_default_build(tmp_path: Path) -> Path:
    # Fake the built-in build path: a source checkout whose build.sh zips
    # ``ready.py`` into a wheel, or the package directory ``wheel_package/ops_rec``
    # when the test provides one, a toolkit environment, and a pip that records
    # its arguments and applies what a real run changes.
    checkout = tmp_path / "upstream"
    subprocess.run(["git", "init", "-q", str(checkout)], check=True)
    # Exercise the wheel build instructions without a device or network:
    # build.sh only produces the wheel, and the installer installs it.
    (checkout / "build.sh").write_text(
        "[[ -n ${ASCEND_HOME_PATH:-} ]] || exit 1\n"
        'socs=""; [[ $1 == --socs ]] && { socs=$2; shift 2; }\n'
        '[[ $# -eq 0 && $socs == "$EXPECTED_SOCS" ]] || exit 1\n'
        'touch "$TEST_ROOT/built"; rm -rf dist; mkdir -p dist\n'
        "if [[ ${BUILD_WHEEL:-1} == 1 ]]; then\n"
        "    if [[ -d $TEST_ROOT/wheel_package/ops_rec ]]; then\n"
        '        cp -r "$TEST_ROOT/wheel_package/ops_rec" dist/\n'
        # Like a wheel built by setuptools, the archive lists the files of
        # the package and no directory entries.
        "        (cd dist\n"
        '        "$TEST_PYTHON" - ops_rec ops_rec-0.0.0-py3-none-manylinux_2_39_aarch64.whl <<"PY"\n'
        "import os, sys, zipfile\n"
        "package, wheel = sys.argv[1:3]\n"
        "with zipfile.ZipFile(wheel, 'w') as archive:\n"
        "    for base, dirs, names in os.walk(package):\n"
        "        dirs.sort()\n"
        "        for name in sorted(names):\n"
        "            archive.write(os.path.join(base, name), os.path.join(base, name))\n"
        "PY\n"
        "        )\n"
        "    else\n"
        '        cp "$TEST_ROOT/ready.py" dist/ops_rec.py\n'
        '        (cd dist && "$TEST_PYTHON" -m zipfile -c ops_rec-0.0.0-py3-none-manylinux_2_39_aarch64.whl ops_rec.py)\n'
        "    fi\n"
        "fi\n",
        newline="\n",
    )
    commit = [
        "git",
        "-C",
        str(checkout),
        "-c",
        "user.name=Test",
        "-c",
        "user.email=test@example.com",
    ]
    # The upstream checkout ignores its build outputs like the pinned one.
    (checkout / ".gitignore").write_text("/build/\n/dist/\n", newline="\n")
    subprocess.run([*commit, "add", "build.sh", ".gitignore"], check=True)
    subprocess.run([*commit, "commit", "-qm", "test"], check=True)
    toolkit_env = tmp_path / "toolkit/set_env.sh"
    toolkit_env.parent.mkdir(parents=True)
    # Like the CANN script, it expands variables that a fresh shell has not set.
    toolkit_env.write_text(
        'export ASCEND_HOME_PATH="$TEST_ROOT/toolkit"\n'
        'export LD_LIBRARY_PATH="$TEST_ROOT/toolkit/lib:$LD_LIBRARY_PATH"\n'
        'export PYTHONPATH="$TEST_ROOT/toolkit/python${PYTHONPATH:+:$PYTHONPATH}"\n',
        newline="\n",
    )
    fake_pip = tmp_path / "pip"
    fake_pip.mkdir()
    (fake_pip / "__init__.py").write_text("", newline="\n")
    (fake_pip / "__main__.py").write_text(
        "import os\n"
        "import shutil\n"
        "import sys\n"
        "import zipfile\n"
        "from pathlib import Path\n"
        "\n"
        "args = sys.argv[1:]\n"
        "root = Path(os.environ['TEST_ROOT'])\n"
        "if args[0] == 'uninstall':\n"
        "    if os.environ.get('PIP_UNINSTALL_FAILS'):\n"
        "        sys.exit(1)\n"
        "    site = Path(os.environ['TEST_SITE'])\n"
        "    (site / 'ops_rec.py').unlink(missing_ok=True)\n"
        "    shutil.rmtree(site / 'ops_rec', ignore_errors=True)\n"
        "    raise SystemExit(0)\n"
        "assert args[0] == 'install', args\n"
        "(root / 'pip-install.txt').write_text('\\n'.join(args), encoding='utf-8')\n"
        "if os.environ.get('PIP_REFUSES'):\n"
        "    sys.exit(1)\n"
        "with zipfile.ZipFile(args[-1]) as wheel:\n"
        "    for name in wheel.namelist():\n"
        "        if not name.endswith('/'):\n"
        "            wheel.extract(name, args[args.index('--target') + 1])\n",
        newline="\n",
    )
    return checkout


@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.skipif(shutil.which("bash") is None, reason="Bash required")  # type: ignore[misc]
@pytest.mark.parametrize(  # type: ignore[misc]
    ("initial", "after_build", "built", "ok", "soc"),
    [
        # Only a marker for the pinned revision whose wheel covers the chip
        # this run builds for reuses the installed wheel.
        ("stamped", "fail", False, True, "a2"),
        ("stamped-all", "fail", False, True, ""),
        ("stamped-all", "fail", False, True, "950"),
        ("stamped", "rebuild", True, True, "a2"),
        ("stamped-legacy", "fail", False, True, "a2"),
        # Registered operators alone do not prove the source of the wheel.
        ("ready", "ready", True, True, ""),
        ("ready", "fail", True, False, ""),
        ("stamped-stale", "ready", True, True, "a2"),
        # A wheel built from the pinned revision for another chip, or for one
        # chip on a host whose chip is unknown, is rebuilt.
        ("stamped", "fail", True, False, ""),
        ("stamped", "fail", True, False, "950"),
        ("stamped", "ready", True, True, "950"),
        # pip reinstalled other files at the same version after the marker was
        # written; they register the same operators and are still not the
        # wheel the marker vouches for. The run pins no revision, so only the
        # digest can tell that the wheel must be rebuilt.
        ("stamped-replaced", "ready", True, True, "a2"),
        ("missing", "ready", True, True, ""),
        ("missing-op", "ready", True, True, ""),
        ("missing-topk", "ready", True, True, ""),
        ("missing", "missing-topk", True, False, ""),
        ("broken", "broken", True, False, ""),
        ("missing", "fail", True, False, ""),
        ("missing", "default-a2", True, True, "a2"),
        ("missing", "default-acl-950", True, True, "950"),
        ("missing", "default-all", True, True, ""),
        # The installer installs the built wheel itself and needs exactly one.
        ("missing", "default-no-wheel", True, False, ""),
        ("missing", "default-pip-refuses", True, False, ""),
        # A build that ends before the wheel is replaced keeps the marker of
        # the installed wheel.
        ("stamped", "default-no-wheel", True, False, "950"),
        # A refused uninstall leaves the previous package in place unstamped.
        ("ready", "default-uninstall-refuses", True, False, ""),
        # An install target that cannot be written to stops before the marker
        # of the installed wheel is removed, so that wheel stays reusable.
        ("stamped", "default-target-refuses", True, False, "950"),
        ("stamped", "wrong-pin", False, False, ""),
        ("ready", "custom-pin", False, False, ""),
    ],
)
def test_install_ops_rec_checks_registered_ops(
    tmp_path: Path, initial: str, after_build: str, built: bool, ok: bool, soc: str
) -> None:
    variants = _write_fake_ops_rec_runtime(tmp_path)
    env = _ops_rec_installer_env(tmp_path)
    site = _installer_site(env)
    # The wheel installed earlier, which this run reuses or replaces.
    package = site / "ops_rec.py"
    if initial in variants:
        package.write_text((tmp_path / f"{initial}.py").read_text(), newline="\n")
    elif initial == "broken":
        package.write_text("raise ImportError('unresolved library')\n", newline="\n")
    elif initial.startswith("stamped"):
        # An earlier built-in build left its provenance marker in the package.
        variant = "legacy-names" if initial == "stamped-legacy" else "ready"
        package.write_text((tmp_path / f"{variant}.py").read_text(), newline="\n")
        pin = re.search(
            r'OPS_REC_PIN="\$\{OPS_REC_REVISION:-([0-9a-f]{40})\}"',
            (ROOT / "tools/npu/install_ops_rec.sh").read_text(encoding="utf-8"),
        )
        assert pin is not None, "install_ops_rec.sh must pin a full ops-rec revision"
        stamped_revision = "f" * 40 if initial == "stamped-stale" else pin.group(1)
        # "stamped-all" records a wheel built for every variant.
        stamped = run_bash(
            f'source "{ROOT / "tools/npu/ops_rec_env.sh"}"; ops_rec_stamp_build "$@"',
            env,
            site.as_posix(),
            stamped_revision,
            "" if initial == "stamped-all" else "atlas_a2",
        )
        assert stamped.returncode == 0, stamped.stderr
        if initial == "stamped-replaced":
            package.write_text(
                package.read_text(encoding="utf-8") + "# reinstalled by pip at the same version\n",
                encoding="utf-8",
                newline="\n",
            )
    if soc == "950":
        # The installer falls back to acl.get_soc_name() without SOC_VERSION.
        (tmp_path / "acl.py").write_text(
            'def get_soc_name():\n    return "Ascend950DT_9572"\n', newline="\n"
        )
    build = tmp_path / "build.sh"
    build.write_text(
        'touch built\ncase "$BUILD_RESULT" in\n'
        "  ready) cp ready.py ops_rec.py ;;\n"
        "  missing-topk) cp missing-topk.py ops_rec.py ;;\n"
        "  fail) exit 7 ;;\nesac\n",
        newline="\n",
    )
    env.update(
        OPS_REC_BUILD_SCRIPT=build.as_posix(),
        BUILD_RESULT=after_build,
        OPS_REC_FORCE_REBUILD="1" if after_build == "rebuild" else "0",
    )
    # The chip this run detects decides the variant that is built.
    expected_socs = {"a2": "atlas_a2", "950": "atlas_950"}.get(soc, "")
    if soc == "a2":
        env["SOC_VERSION"] = "Ascend910B1"
    if after_build in (
        "default-a2",
        "default-acl-950",
        "default-all",
        "default-no-wheel",
        "default-pip-refuses",
        "default-uninstall-refuses",
        "default-target-refuses",
        "wrong-pin",
        "custom-pin",
    ):
        checkout = _write_ops_rec_default_build(tmp_path)
        toolkit_env = tmp_path / "toolkit/set_env.sh"
        if after_build != "custom-pin":
            env.pop("OPS_REC_BUILD_SCRIPT")
        env.update(
            OPS_REC_DIR=checkout.as_posix(),
            ASCEND_TOOLKIT_ENV=toolkit_env.as_posix(),
            TEST_ROOT=tmp_path.as_posix(),
            EXPECTED_SOCS=expected_socs,
        )
        if after_build == "default-all":
            _write_ops_rec_adapter_wheel(tmp_path)
        elif after_build in ("default-a2", "default-acl-950"):
            _write_ops_rec_adapter_wheel(tmp_path, (expected_socs,))
        if after_build == "default-no-wheel":
            env["BUILD_WHEEL"] = "0"
        if after_build == "default-pip-refuses":
            env["PIP_REFUSES"] = "1"
        if after_build == "default-uninstall-refuses":
            env["PIP_UNINSTALL_FAILS"] = "1"
        if after_build == "default-target-refuses":
            # The interpreter rejects the install-target check, as on a host
            # whose platform and user site are both read-only.
            (tmp_path / "python3").write_text(
                "#!/bin/bash\n"
                "if [[ $1 == - ]]; then program=$(cat); "
                'if grep -q "locate where pip installs" <<<"$program"; then exit 1; fi; '
                'exec "$TEST_PYTHON" -s "$@" <<<"$program"; fi\n'
                'exec "$TEST_PYTHON" -s "$@"\n',
                newline="\n",
            )
        if after_build.startswith("default-"):
            env["OPS_REC_REVISION"] = subprocess.check_output(
                ["git", "-C", str(checkout), "rev-parse", "HEAD"], text=True
            ).strip()
    if after_build in ("wrong-pin", "custom-pin"):
        env["OPS_REC_REVISION"] = "unavailable-test-revision"
    result = subprocess.run(
        ["bash", (ROOT / "tools/npu/install_ops_rec.sh").as_posix()],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=20,
        check=False,
    )
    assert (result.returncode == 0) == ok, result.stderr
    assert (tmp_path / "built").exists() == built
    # The marker sits beside the module, or inside the package directory.
    marker = site / ".vllm-gr-build.json"
    if (site / "ops_rec").is_dir():
        marker = site / "ops_rec" / ".vllm-gr-build.json"
    if ok and not built:
        # The early exit keeps the marker that vouched for the installed wheel.
        assert "already installed" in result.stdout
        record = _read_build_marker(marker)
        assert record["source_revision"] == stamped_revision
    elif after_build == "default-no-wheel" and initial.startswith("stamped"):
        # The build for another chip ended before the installed wheel was
        # replaced, so the marker that vouches for that wheel stays as it was.
        assert _read_build_marker(marker) == {
            "source_revision": stamped_revision,
            "socs": "atlas_a2",
            "ops": "all",
        }
        assert "expected exactly one ops_rec wheel" in result.stderr
    elif after_build == "default-target-refuses":
        # The target is checked before the marker of the installed wheel is
        # removed, so the wheel stays reusable; pip was not asked to install.
        assert "could not install" in result.stderr
        assert _read_build_marker(marker) == {
            "source_revision": stamped_revision,
            "socs": "atlas_a2",
            "ops": "all",
        }
        assert not (tmp_path / "pip-install.txt").exists()
    elif initial == "stamped" and soc == "950":
        # The pinned revision is rebuilt when the wheel lacks this run's chip.
        assert "for atlas_950; rebuilding it" in result.stdout
    elif after_build in (
        "default-no-wheel",
        "default-pip-refuses",
        "default-uninstall-refuses",
    ):
        # A build without a wheel or a refused pip step stops before stamping.
        assert not marker.exists()
        expected_error = {
            "default-no-wheel": "expected exactly one ops_rec wheel",
            "default-pip-refuses": "could not install",
            "default-uninstall-refuses": "could not remove the installed ops_rec package",
        }[after_build]
        assert expected_error in result.stderr
    elif after_build == "wrong-pin":
        # The checkout cannot serve this run, so the installed wheel keeps the
        # marker that vouches for it.
        record = _read_build_marker(marker)
        assert record["source_revision"] == stamped_revision
    elif after_build.startswith("default-"):
        assert _read_build_marker(marker) == {
            "source_revision": env["OPS_REC_REVISION"],
            "socs": expected_socs or None,
            "ops": "all",
        }
        # The installer passes the wheel's own platform tag instead of letting
        # pip compare it with the host glibc, and targets the directory pip
        # itself would choose for the package.
        recorded = (tmp_path / "pip-install.txt").read_text(encoding="utf-8").split("\n")
        assert recorded[:8] == [
            "install",
            "--force-reinstall",
            "--no-deps",
            "--only-binary=:all:",
            "--platform",
            "manylinux_2_39_aarch64",
            # A user-install default of the host must not reject the target.
            "--no-user",
            "--target",
        ]
        # The wheel is unpacked into a staging directory inside the target,
        # and moved into place only once it matched.
        assert Path(recorded[8]).parent == site
        assert Path(recorded[8]).name.startswith(".ops-rec-stage.")
        assert list(site.glob(".ops-rec-*")) == []
        (wheel,) = recorded[9:]
        assert Path(wheel).name == "ops_rec-0.0.0-py3-none-manylinux_2_39_aarch64.whl"
        snapshot = Path(wheel).parents[2]
        assert snapshot.name.startswith("ops-rec-build.") and not snapshot.exists()
    else:
        # A custom build script replaces the wheel by its own means and leaves
        # no marker behind, whether it succeeds or fails.
        assert not marker.exists(), marker.read_text(encoding="utf-8") if marker.exists() else ""
    if initial == "stamped-replaced":
        assert "differs from the wheel its build marker" in result.stdout
        assert "already installed" not in result.stdout
    if after_build == "missing-topk":
        assert "missing registered operators: rec_constrained_topk" in result.stderr
    if after_build == "wrong-pin":
        assert "is missing from this checkout" in result.stderr
    if after_build == "custom-pin":
        assert "OPS_REC_REVISION requires the built-in build path" in result.stderr
    if after_build == "default-all":
        assert "Could not determine SOC" in result.stdout


@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.skipif(shutil.which("bash") is None, reason="Bash required")  # type: ignore[misc]
def test_install_ops_rec_rejects_each_operator_required_by_the_runtime(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The installer probe and ``require_ops(*REQUIRED_OPS)`` must agree on the operators.

    The installer keeps its own copy of the six operators so that it stays
    independent of a GR import. Dropping an entry from that copy must not let
    a wheel without the operator pass the installer, so each runtime operator
    is removed in turn from a wheel that registers every other spelling.
    """
    torch = pytest.importorskip("torch")
    from vllm_ascend_native.ops.xllm import loader as xllm
    from vllm_ascend_native.ops.xllm import ops_rec_loader as loader

    spellings = {name: set(loader._SCHEMA_NAMES[name]) for name in xllm.REQUIRED_OPS}
    every_spelling = set().union(*spellings.values())
    rejected = []
    for operator, removed in spellings.items():
        # The wheel built in this case registers everything but ``operator``.
        registered = sorted(every_spelling - removed)
        _write_fake_ops_rec_runtime(tmp_path)
        registered_text = ", ".join(f'"{name}"' for name in registered)
        (tmp_path / "without.py").write_text(
            "import torch\n"
            f"torch.REGISTERED.update({{{registered_text}}})\n"
            "open('without', 'w').close()\n",
            newline="\n",
        )
        (tmp_path / "ops_rec.py").write_text(
            (tmp_path / "ready.py").read_text(encoding="utf-8"), newline="\n"
        )
        build = tmp_path / "build.sh"
        build.write_text("cp without.py ops_rec.py\n", newline="\n")
        env = _ops_rec_installer_env(tmp_path)
        env.update(OPS_REC_BUILD_SCRIPT=build.as_posix(), OPS_REC_FORCE_REBUILD="1")
        result = subprocess.run(
            ["bash", (ROOT / "tools/npu/install_ops_rec.sh").as_posix()],
            cwd=tmp_path,
            env=env,
            capture_output=True,
            text=True,
            timeout=20,
            check=False,
        )
        if result.returncode == 0 or f"missing registered operators: {operator}" not in (
            result.stdout + result.stderr
        ):
            rejected.append(f"installer accepted a wheel without {operator}")

        # The same namespace seen by GR's own gate.
        namespace = SimpleNamespace()
        for name in registered:
            setattr(namespace, name, lambda *args: None)
        wheel = ModuleType("ops_rec")
        wheel.__file__ = (tmp_path / "ops_rec" / "__init__.py").as_posix()
        monkeypatch.setenv("ASCEND_CUSTOM_OPP_PATH", "/opt/ascend/opp/vendors/ops_rec")
        monkeypatch.setitem(sys.modules, "ops_rec", wheel)
        monkeypatch.setattr(torch.ops, "ops_rec", namespace, raising=False)
        loader.reset()
        try:
            xllm.require_ops(*xllm.REQUIRED_OPS)
        except RuntimeError:
            pass
        else:
            rejected.append(f"require_ops accepted a namespace without {operator}")
        loader.reset()
    assert not rejected, rejected


@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.skipif(shutil.which("bash") is None, reason="Bash required")  # type: ignore[misc]
@pytest.mark.parametrize(  # type: ignore[misc]
    ("forced", "soc", "acl_soc", "expected"),
    [
        ("ascend910b", "Ascend950DT_9572", "Ascend950DT_9572", "atlas_a2"),
        ("A5", "Ascend910B1", "Ascend910B1", "atlas_950"),
        ("", " Ascend910B1 ", "Ascend950DT_9572", "atlas_a2"),
        ("", "unknown", "A2", "atlas_a2"),
        (" ATLAS_A3 ", "Ascend950DT_9572", "Ascend950DT_9572", "atlas_a3"),
        ("", "A3", "Ascend950DT_9572", "atlas_a3"),
    ],
)
def test_install_ops_rec_matches_loader_chip_selection(
    tmp_path: Path, forced: str, soc: str, acl_soc: str, expected: str
) -> None:
    _write_fake_ops_rec_runtime(tmp_path)
    env = _ops_rec_installer_env(tmp_path)
    (tmp_path / "ops_rec.py").write_text((tmp_path / "ready.py").read_text(), newline="\n")
    (tmp_path / "acl.py").write_text(f"def get_soc_name():\n    return {acl_soc!r}\n", newline="\n")
    pin = re.search(
        r'OPS_REC_PIN="\$\{OPS_REC_REVISION:-([0-9a-f]{40})\}"',
        (ROOT / "tools/npu/install_ops_rec.sh").read_text(encoding="utf-8"),
    )
    assert pin is not None
    build = tmp_path / "build.sh"
    build.write_text("touch built\nexit 7\n", newline="\n")
    env.update(
        OPS_REC_FORCE_BUILD_VER=forced,
        SOC_VERSION=soc,
        OPS_REC_BUILD_SCRIPT=build.as_posix(),
    )
    stamp = run_bash(
        f'source "{ROOT / "tools/npu/ops_rec_env.sh"}" && ops_rec_stamp_build "$@"',
        env,
        tmp_path.as_posix(),
        pin.group(1),
        expected,
    )
    assert stamp.returncode == 0, stamp.stderr

    result = subprocess.run(
        ["bash", (ROOT / "tools/npu/install_ops_rec.sh").as_posix()],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=20,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    assert "already installed" in result.stdout
    assert not (tmp_path / "built").exists()


@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.skipif(shutil.which("bash") is None, reason="Bash required")  # type: ignore[misc]
@pytest.mark.parametrize(  # type: ignore[misc]
    ("requested", "stamped", "available", "expected_probes", "ok"),
    [
        # With no other chip hint or ACL, the loader defaults to atlas_950.
        # The explicit A2 request must reach its import probe.
        ("atlas_a2", "atlas_a2", ("atlas_a2",), ["atlas_a2"], True),
        # Each family needs a fresh interpreter because ops_rec registers its
        # operators as an import side effect.
        (
            "atlas_a2,atlas_950",
            "atlas_a2,atlas_950",
            ("atlas_a2", "atlas_950"),
            ["atlas_a2", "atlas_950"],
            True,
        ),
        # Empty items do not trigger an extra unforced probe.
        (
            "atlas_a2,,atlas_950",
            "atlas_a2,atlas_950",
            ("atlas_a2", "atlas_950"),
            ["atlas_a2", "atlas_950"],
            True,
        ),
        # A later successful import must not hide an earlier failed variant.
        ("atlas_950,atlas_a2", "atlas_950,atlas_a2", ("atlas_a2",), ["atlas_950"], False),
        # Chip names, surrounding spaces, case and duplicates select the same
        # canonical variants that the marker records.
        (" A2 ,ascend910B4, A2 ", "atlas_a2", ("atlas_a2",), ["atlas_a2"], True),
        (
            "Ascend950DT_9572,atlas_a2",
            "atlas_a2,atlas_950",
            ("atlas_a2", "atlas_950"),
            ["atlas_950", "atlas_a2"],
            True,
        ),
    ],
)
def test_install_ops_rec_probes_each_requested_variant(
    tmp_path: Path,
    requested: str,
    stamped: str,
    available: tuple[str, ...],
    expected_probes: list[str],
    ok: bool,
) -> None:
    variants = _write_fake_ops_rec_runtime(tmp_path)
    registrations = {
        variant: sorted(name.strip('"') for name in variants["ready"])
        if variant in available
        else []
        for variant in ("atlas_a2", "atlas_950")
    }
    (tmp_path / "ops_rec.py").write_text(
        "import os\n"
        "import torch\n\n"
        f"registrations = {registrations!r}\n"
        "def select(value):\n"
        "    value = value.strip().lower()\n"
        "    if value in ('a2', 'atlas_a2') or value.startswith('ascend910b'):\n"
        "        return 'atlas_a2'\n"
        "    if value in ('a5', 'atlas_950') or value.startswith('ascend950'):\n"
        "        return 'atlas_950'\n"
        "    return None\n\n"
        "selected = select(os.environ.get('OPS_REC_FORCE_BUILD_VER', ''))\n"
        "if selected is None:\n"
        "    selected = select(os.environ.get('SOC_VERSION', ''))\n"
        "if selected is None:\n"
        "    try:\n"
        "        import acl\n"
        "    except ImportError:\n"
        "        selected = 'atlas_950'\n"
        "    else:\n"
        "        selected = select(acl.get_soc_name()) or 'atlas_950'\n"
        "_variant = selected\n"
        "torch.REGISTERED.update(registrations.get(selected, ()))\n"
        "with open('probe-variants.log', 'a') as record:\n"
        "    record.write(selected + '\\n')\n",
        newline="\n",
    )
    (tmp_path / "acl.py").write_text("raise ImportError('ACL unavailable')\n", newline="\n")
    env = _ops_rec_installer_env(tmp_path)
    (tmp_path / "python3").write_text(
        "#!/bin/bash\n"
        "if [[ ${1:-} == -m && ${2:-} == pip ]]; then\n"
        '    printf "%s\\n" "$*" >> "$PIP_RECORD_FILE"\n'
        "fi\n"
        'exec "$TEST_PYTHON" -S "$@"\n',
        newline="\n",
    )
    (tmp_path / "python3").chmod(0o755)
    env["PIP_RECORD_FILE"] = (tmp_path / "pip-calls.log").as_posix()
    env["OPS_REC_SOCS"] = requested
    assert "OPS_REC_FORCE_BUILD_VER" not in env
    assert "SOC_VERSION" not in env

    pin = re.search(
        r'OPS_REC_PIN="\$\{OPS_REC_REVISION:-([0-9a-f]{40})\}"',
        (ROOT / "tools/npu/install_ops_rec.sh").read_text(encoding="utf-8"),
    )
    assert pin is not None
    stamping = run_bash(
        f'source "{ROOT / "tools/npu/ops_rec_env.sh"}"; ops_rec_stamp_build "$@"',
        env,
        tmp_path.as_posix(),
        pin.group(1),
        stamped,
    )
    assert stamping.returncode == 0, stamping.stderr
    build = tmp_path / "build.sh"
    build.write_text("touch built\nexit 7\n", newline="\n")
    env["OPS_REC_BUILD_SCRIPT"] = build.as_posix()

    result = subprocess.run(
        ["bash", (ROOT / "tools/npu/install_ops_rec.sh").as_posix()],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=20,
        check=False,
    )

    assert (result.returncode == 0) == ok, result.stderr
    assert (tmp_path / "probe-variants.log").read_text().splitlines() == expected_probes
    assert (tmp_path / "built").exists() is not ok
    # A reusable stamped wheel must not reach pip uninstall either.
    assert not Path(env["PIP_RECORD_FILE"]).exists()
    if ok:
        assert "already installed" in result.stdout


@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.skipif(shutil.which("bash") is None, reason="Bash required")  # type: ignore[misc]
@pytest.mark.parametrize("requested", ["atlas_a2,atlas_950", ""])  # type: ignore[misc]
def test_install_ops_rec_installs_a_multi_chip_wheel_without_a_chip_selection(
    tmp_path: Path, requested: str
) -> None:
    # A wheel built for several families, on request or by default, holds one
    # adapter per family, and no chip may select one while the installer runs:
    # no worker has bound a device and ACL may be unavailable. The installer
    # verifies each family in a subprocess that names it and leaves the choice
    # to the launch shell, both when it builds the wheel and when it reuses one.
    _write_fake_ops_rec_runtime(tmp_path)
    probes = requested.split(",") if requested else ["atlas_a2", "atlas_a3", "atlas_950"]
    package = _write_ops_rec_adapter_wheel(tmp_path, tuple(probes))
    # CANN can cache the vendor list while torch imports, before ops_rec
    # can correct the order in its own initialization.
    with (tmp_path / "torch.py").open("a", encoding="utf-8") as torch_stub:
        torch_stub.write(
            "import os\n"
            "family = os.environ['OPS_REC_FORCE_BUILD_VER']\n"
            "first = os.environ['ASCEND_CUSTOM_OPP_PATH'].split(os.pathsep)[0]\n"
            "expected = os.path.join(os.environ['TEST_SITE'], 'ops_rec', 'opp', family)\n"
            "assert os.path.samefile(first, expected), (first, expected)\n"
        )
    (tmp_path / "acl.py").write_text("raise ImportError('ACL unavailable')\n", newline="\n")
    env = _ops_rec_installer_env(tmp_path)
    checkout = _write_ops_rec_default_build(tmp_path)
    env.update(
        OPS_REC_DIR=checkout.as_posix(),
        ASCEND_TOOLKIT_ENV=(tmp_path / "toolkit/set_env.sh").as_posix(),
        TEST_ROOT=tmp_path.as_posix(),
        EXPECTED_SOCS=requested,
        OPS_REC_REVISION=subprocess.check_output(
            ["git", "-C", str(checkout), "rev-parse", "HEAD"], text=True
        ).strip(),
    )
    if requested:
        env["OPS_REC_SOCS"] = requested
    assert "SOC_VERSION" not in env and "OPS_REC_FORCE_BUILD_VER" not in env
    command = ["bash", (ROOT / "tools/npu/install_ops_rec.sh").as_posix()]

    built = subprocess.run(
        command, cwd=tmp_path, env=env, capture_output=True, text=True, timeout=20, check=False
    )

    assert built.returncode == 0, built.stderr
    assert "installation verified successfully" in built.stdout
    assert (tmp_path / "built").exists()
    # Every family of the wheel was probed once, each with its own forced import.
    assert (tmp_path / "probe-variants.log").read_text().splitlines() == probes
    marker = Path(env["TEST_SITE"]) / "ops_rec/.vllm-gr-build.json"
    assert _read_build_marker(marker) == {
        "source_revision": env["OPS_REC_REVISION"],
        "socs": requested or None,
        "ops": "all",
    }

    # A wheel built from the default pin for these families is reused: the
    # probe of every family passes and nothing is built again.
    pin = re.search(
        r'OPS_REC_PIN="\$\{OPS_REC_REVISION:-([0-9a-f]{40})\}"',
        (ROOT / "tools/npu/install_ops_rec.sh").read_text(encoding="utf-8"),
    )
    assert pin is not None
    del env["OPS_REC_REVISION"]
    stamping = run_bash(
        f'source "{ROOT / "tools/npu/ops_rec_env.sh"}"; ops_rec_stamp_build "$@"',
        env,
        (Path(env["TEST_SITE"]) / "ops_rec").as_posix(),
        pin.group(1),
        requested,
    )
    assert stamping.returncode == 0, stamping.stderr
    (tmp_path / "built").unlink()
    reused = subprocess.run(
        command, cwd=tmp_path, env=env, capture_output=True, text=True, timeout=20, check=False
    )

    assert reused.returncode == 0, reused.stderr
    assert "already installed" in reused.stdout
    assert not (tmp_path / "built").exists()
    assert (tmp_path / "probe-variants.log").read_text().splitlines() == probes * 2

    before = _ops_rec_tree(_installer_site(env))
    if requested:
        # A wrong adapter can register all six operators too.
        loader = package / "__init__.py"
        loader.write_text(
            loader.read_text(encoding="utf-8").replace(
                'os.environ["OPS_REC_FORCE_BUILD_VER"]', '"atlas_950"'
            ),
            encoding="utf-8",
        )
        error = "ops_rec selected atlas_950 instead of the requested atlas_a2"
    else:
        # Disabling detection requires every pinned family, even when a
        # broken replacement contains no trace of one of them.
        (package / "ops_rec_atlas_950.so").unlink()
        shutil.rmtree(package / "opp/atlas_950")
        error = "missing ops_rec_atlas_950.so"
    env["OPS_REC_REVISION"] = subprocess.check_output(
        ["git", "-C", str(checkout), "rev-parse", "HEAD"], text=True
    ).strip()
    rejected = _install_built_in_wheel(tmp_path, env)
    assert rejected.returncode != 0 and error in rejected.stderr, rejected.stderr
    assert "Rolled back" in rejected.stdout
    assert _ops_rec_tree(_installer_site(env)) == before


@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.skipif(shutil.which("bash") is None, reason="Bash required")  # type: ignore[misc]
def test_install_ops_rec_builds_each_default_pin_in_its_own_checkout(tmp_path: Path) -> None:
    # The default checkout lives under the installer's own repository, so the
    # scripts run from a copy of the workspace.
    site_dir = tmp_path / "site"
    site_dir.mkdir()
    scripts = tmp_path / "workspace/tools/npu"
    scripts.mkdir(parents=True)
    for name in ("install_ops_rec.sh", "ops_rec_env.sh"):
        shutil.copy(ROOT / "tools/npu" / name, scripts / name)
    _write_fake_ops_rec_runtime(site_dir)
    _write_ops_rec_adapter_wheel(site_dir)
    checkout = _write_ops_rec_default_build(site_dir)
    commit = [
        "git",
        "-C",
        str(checkout),
        "-c",
        "user.name=Test",
        "-c",
        "user.email=test@example.com",
    ]
    subprocess.run([*commit, "commit", "-qm", "second", "--allow-empty"], check=True)
    pins = subprocess.check_output(
        ["git", "-C", str(checkout), "rev-list", "HEAD"], text=True
    ).split()
    env = _ops_rec_installer_env(site_dir)
    env.update(
        OPS_REC_REPOSITORY=checkout.as_posix(),
        ASCEND_TOOLKIT_ENV=(site_dir / "toolkit/set_env.sh").as_posix(),
        TEST_ROOT=site_dir.as_posix(),
        EXPECTED_SOCS="",
    )
    marker = _installer_site(env) / "ops_rec/.vllm-gr-build.json"
    third_party = tmp_path / "workspace/third_party"
    for pin in reversed(pins):
        # Each pin is installed into the workspace the previous one used.
        env["OPS_REC_REVISION"] = pin
        result = subprocess.run(
            ["bash", (scripts / "install_ops_rec.sh").as_posix()],
            cwd=scripts.parent.parent,
            env=env,
            capture_output=True,
            text=True,
            timeout=20,
            check=False,
        )
        assert result.returncode == 0, result.stderr
        assert _read_build_marker(marker) == {
            "source_revision": pin,
            "socs": None,
            "ops": "all",
        }
    assert sorted(path.name for path in third_party.iterdir()) == sorted(
        f"ops-rec-{pin[:12]}" for pin in pins
    )
    for pin in pins:
        installed = third_party / f"ops-rec-{pin[:12]}"
        assert (
            subprocess.check_output(
                ["git", "-C", str(installed), "rev-parse", "HEAD"], text=True
            ).strip()
            == pin
        )


@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.skipif(shutil.which("bash") is None, reason="Bash required")  # type: ignore[misc]
@pytest.mark.parametrize("home", ["ASCEND_TOOLKIT_HOME", "ASCEND_HOME_PATH"])  # type: ignore[misc]
def test_install_ops_rec_probes_with_the_toolkit_home_of_the_build(
    tmp_path: Path, home: str
) -> None:
    _write_fake_ops_rec_runtime(tmp_path)
    env = _ops_rec_installer_env(tmp_path)
    # Like the CANN libraries, the wheel imports only after set_env.sh ran.
    package = _write_ops_rec_adapter_wheel(tmp_path, ("atlas_a2",))
    with (package / "__init__.py").open("a", encoding="utf-8") as loader:
        loader.write("assert os.environ.get('ASCEND_HOME_PATH'), 'libascendcl.so missing'\n")
    checkout = _write_ops_rec_default_build(tmp_path)
    # The acl module that names an A2 chip becomes importable through
    # set_env.sh alone, as in a toolkit: neither this shell nor SOC_VERSION
    # names the chip.
    (tmp_path / "toolkit/python").mkdir()
    (tmp_path / "toolkit/python/acl.py").write_text(
        'def get_soc_name():\n    return "Ascend910B1"\n', newline="\n"
    )
    # Only the toolkit home is set. CANN is not sourced in this shell.
    env[home] = (tmp_path / "toolkit").as_posix()
    env.update(
        OPS_REC_DIR=checkout.as_posix(),
        TEST_ROOT=tmp_path.as_posix(),
        EXPECTED_SOCS="atlas_a2",
        OPS_REC_REVISION=subprocess.check_output(
            ["git", "-C", str(checkout), "rev-parse", "HEAD"], text=True
        ).strip(),
    )
    installer = (ROOT / "tools/npu/install_ops_rec.sh").as_posix()

    def run() -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            ["bash", installer],
            cwd=tmp_path,
            env=env,
            capture_output=True,
            text=True,
            timeout=20,
            check=False,
        )

    # The chip lookup before the build and the import probe after it both see
    # the toolkit environment, so the wheel is built for A2 only.
    installed = run()
    assert installed.returncode == 0, installed.stderr
    assert "installation verified successfully" in installed.stdout
    marker = _installer_site(env) / "ops_rec/.vllm-gr-build.json"
    assert _read_build_marker(marker)["source_revision"] == env["OPS_REC_REVISION"]
    # The chip lookup sees it as well on the next run, so the A2 wheel is
    # reused instead of being rebuilt for every variant. The test checkout is
    # not at the built-in pin, so the marker names the pin.
    record = json.loads(marker.read_text(encoding="utf-8"))
    pin = re.search(
        r'OPS_REC_PIN="\$\{OPS_REC_REVISION:-([0-9a-f]{40})\}"',
        (ROOT / "tools/npu/install_ops_rec.sh").read_text(encoding="utf-8"),
    )
    assert pin is not None
    record["source_revision"] = pin.group(1)
    marker.write_text(json.dumps(record), encoding="utf-8")
    env.pop("OPS_REC_REVISION")
    (tmp_path / "built").unlink()
    reused = run()
    assert reused.returncode == 0, reused.stderr
    assert "already installed" in reused.stdout
    assert not (tmp_path / "built").exists()


@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.skipif(shutil.which("bash") is None, reason="Bash required")  # type: ignore[misc]
def test_install_ops_rec_checks_the_npu_with_the_toolkit_home_of_the_build(tmp_path: Path) -> None:
    # Without npu-smi, the installer's first NPU check imports torch_npu, which
    # loads the CANN libraries: it needs the toolkit environment the caller
    # named with its home, before any build or probe runs.
    _write_fake_ops_rec_runtime(tmp_path)
    env = _ops_rec_installer_env(tmp_path)
    env.pop("OPS_REC_SKIP_NPU_CHECK")
    # The NPU check is the Python branch: no npu-smi of the host is reachable.
    env["PATH"] = os.pathsep.join(
        path
        for path in env["PATH"].split(os.pathsep)
        if not os.path.exists(os.path.join(path, "npu-smi"))
    )
    package = _write_ops_rec_adapter_wheel(tmp_path, ("atlas_a2",))
    with (package / "__init__.py").open("a", encoding="utf-8") as loader:
        loader.write("assert os.environ.get('ASCEND_HOME_PATH'), 'libascendcl.so missing'\n")
    checkout = _write_ops_rec_default_build(tmp_path)
    (tmp_path / "toolkit/python").mkdir()
    # Like torch_npu, the module loads the CANN libraries at import.
    (tmp_path / "toolkit/python/torch_npu.py").write_text(
        "import os\n"
        "import torch\n"
        "assert os.environ.get('ASCEND_HOME_PATH'), 'libascendcl.so: cannot open shared object file'\n"
        "torch.npu = type('NPU', (), {'is_available': staticmethod(lambda: True)})\n",
        newline="\n",
    )
    (tmp_path / "toolkit/python/acl.py").write_text(
        'def get_soc_name():\n    return "Ascend910B1"\n', newline="\n"
    )
    env.update(
        OPS_REC_DIR=checkout.as_posix(),
        ASCEND_TOOLKIT_HOME=(tmp_path / "toolkit").as_posix(),
        TEST_ROOT=tmp_path.as_posix(),
        EXPECTED_SOCS="atlas_a2",
        OPS_REC_REVISION=subprocess.check_output(
            ["git", "-C", str(checkout), "rev-parse", "HEAD"], text=True
        ).strip(),
    )

    def run() -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            ["bash", (ROOT / "tools/npu/install_ops_rec.sh").as_posix()],
            cwd=tmp_path,
            env=env,
            capture_output=True,
            text=True,
            timeout=20,
            check=False,
        )

    installed = run()
    assert installed.returncode == 0, installed.stderr
    assert "installation verified successfully" in installed.stdout
    # The same check runs before the reuse decision, so the installed wheel
    # is reused on the next run instead of being rejected as not ready.
    marker = _installer_site(env) / "ops_rec/.vllm-gr-build.json"
    record = json.loads(marker.read_text(encoding="utf-8"))
    pin = re.search(
        r'OPS_REC_PIN="\$\{OPS_REC_REVISION:-([0-9a-f]{40})\}"',
        (ROOT / "tools/npu/install_ops_rec.sh").read_text(encoding="utf-8"),
    )
    assert pin is not None
    record["source_revision"] = pin.group(1)
    marker.write_text(json.dumps(record), encoding="utf-8")
    env.pop("OPS_REC_REVISION")
    (tmp_path / "built").unlink()
    reused = run()
    assert reused.returncode == 0, reused.stderr
    assert "already installed" in reused.stdout
    assert not (tmp_path / "built").exists()


@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.skipif(shutil.which("bash") is None, reason="Bash required")  # type: ignore[misc]
def test_install_ops_rec_keeps_stamp_when_default_build_fails(tmp_path: Path) -> None:
    # The marker of an installed wheel is removed only when the wheel is about
    # to be replaced, so a later build that fails leaves the wheel reusable.
    # The installer reuses a wheel only for the revision it pins by default, so
    # the scripts run from a copy whose pin names the commit of the test
    # checkout, which lives under the workspace like a real clone.
    site_dir = tmp_path / "site"
    site_dir.mkdir()
    scripts = tmp_path / "workspace/tools/npu"
    scripts.mkdir(parents=True)
    for name in ("install_ops_rec.sh", "ops_rec_env.sh"):
        shutil.copy(ROOT / "tools/npu" / name, scripts / name)
    _write_fake_ops_rec_runtime(site_dir)
    _write_ops_rec_adapter_wheel(site_dir, ("atlas_a2",))
    checkout = _write_ops_rec_default_build(site_dir)
    pin = subprocess.check_output(
        ["git", "-C", str(checkout), "rev-parse", "HEAD"], text=True
    ).strip()
    installer = scripts / "install_ops_rec.sh"
    installer.write_text(
        re.sub(
            r'OPS_REC_PIN="\$\{OPS_REC_REVISION:-[0-9a-f]{40}\}"',
            f'OPS_REC_PIN="${{OPS_REC_REVISION:-{pin}}}"',
            installer.read_text(encoding="utf-8"),
        ),
        encoding="utf-8",
        newline="\n",
    )
    env = _ops_rec_installer_env(site_dir)
    env.update(
        OPS_REC_REPOSITORY=checkout.as_posix(),
        ASCEND_TOOLKIT_ENV=(site_dir / "toolkit/set_env.sh").as_posix(),
        TEST_ROOT=site_dir.as_posix(),
    )
    marker = _installer_site(env) / "ops_rec/.vllm-gr-build.json"
    built = site_dir / "built"
    chips = {"a2": ("Ascend910B1", "atlas_a2"), "950": ("Ascend950DT_9572", "atlas_950")}

    def install(chip: str) -> subprocess.CompletedProcess[str]:
        env["SOC_VERSION"], env["EXPECTED_SOCS"] = chips[chip]
        return subprocess.run(
            ["bash", installer.as_posix()],
            cwd=scripts.parent.parent,
            env=env,
            capture_output=True,
            text=True,
            timeout=20,
            check=False,
        )

    first = install("a2")
    assert first.returncode == 0, first.stderr
    stamped = marker.read_bytes()
    assert _read_build_marker(marker)["socs"] == "atlas_a2"
    built.unlink()
    # The build for the other chip produces no wheel.
    env["BUILD_WHEEL"] = "0"
    failed = install("950")
    assert failed.returncode != 0
    assert "expected exactly one ops_rec wheel" in failed.stderr
    assert "missing ops_rec_atlas_950.so" in failed.stderr
    assert marker.read_bytes() == stamped
    # The installed wheel still serves the chip it was built for.
    built.unlink()
    env["BUILD_WHEEL"] = "1"
    again = install("a2")
    assert again.returncode == 0, again.stderr
    assert "already installed" in again.stdout
    assert not built.exists()


@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.skipif(shutil.which("bash") is None, reason="Bash required")  # type: ignore[misc]
@pytest.mark.parametrize(  # type: ignore[misc]
    ("changed", "untracked"),
    [
        ("build.sh", False),
        ("dep/build.sh", False),
        ("local_experiment.py", True),
        ("dep/new_plugin.cpp", True),
    ],
)
def test_install_ops_rec_rejects_a_locally_modified_checkout(
    tmp_path: Path, changed: str, untracked: bool
) -> None:
    # The marker names the pinned revision. A tracked file that differs from
    # HEAD or an untracked file that Git does not ignore, in the checkout or
    # in a submodule, must therefore stop the build before the installed wheel
    # is replaced, and the next clean run must still find the wheel of the
    # pinned revision installed. Build outputs that the pinned tree ignores
    # stay allowed.
    site_dir = tmp_path / "site"
    site_dir.mkdir()
    scripts = tmp_path / "workspace/tools/npu"
    scripts.mkdir(parents=True)
    for name in ("install_ops_rec.sh", "ops_rec_env.sh"):
        shutil.copy(ROOT / "tools/npu" / name, scripts / name)
    _write_fake_ops_rec_runtime(site_dir)
    _write_ops_rec_adapter_wheel(site_dir)
    checkout = _write_ops_rec_default_build(site_dir)
    dependency = tmp_path / "dependency"
    dependency.mkdir()
    (dependency / "build.sh").write_text("exit 0\n", newline="\n")
    git = ["git", "-c", "user.name=Test", "-c", "user.email=test@example.com"]
    subprocess.run([*git, "-C", str(dependency), "init", "-q"], check=True)
    # At the older commit a caller's ignored build.sh may hold local work.
    # Updating to the gitlink in the parent would overwrite that file.
    (dependency / ".gitignore").write_text("build.sh\n", encoding="utf-8")
    subprocess.run([*git, "-C", str(dependency), "add", ".gitignore"], check=True)
    subprocess.run([*git, "-C", str(dependency), "commit", "-qm", "older"], check=True)
    (dependency / ".gitignore").unlink()
    subprocess.run([*git, "-C", str(dependency), "add", "-u"], check=True)
    subprocess.run([*git, "-C", str(dependency), "add", "build.sh"], check=True)
    subprocess.run([*git, "-C", str(dependency), "commit", "-qm", "dep"], check=True)
    subprocess.run(
        [
            *git,
            "-c",
            "protocol.file.allow=always",
            "-C",
            str(checkout),
            "submodule",
            "add",
            "-q",
            str(dependency),
            "dep",
        ],
        check=True,
    )
    subprocess.run([*git, "-C", str(checkout), "commit", "-qm", "dep"], check=True)
    pin = subprocess.check_output(
        ["git", "-C", str(checkout), "rev-parse", "HEAD"], text=True
    ).strip()
    installer = scripts / "install_ops_rec.sh"
    installer.write_text(
        re.sub(
            r'OPS_REC_PIN="\$\{OPS_REC_REVISION:-[0-9a-f]{40}\}"',
            f'OPS_REC_PIN="${{OPS_REC_REVISION:-{pin}}}"',
            installer.read_text(encoding="utf-8"),
        ),
        encoding="utf-8",
        newline="\n",
    )
    env = _ops_rec_installer_env(site_dir)
    env.update(
        OPS_REC_REPOSITORY=checkout.as_posix(),
        ASCEND_TOOLKIT_ENV=(site_dir / "toolkit/set_env.sh").as_posix(),
        TEST_ROOT=site_dir.as_posix(),
        EXPECTED_SOCS="",
        # The installer clones the checkout and updates the submodule from
        # this local path.
        GIT_CONFIG_COUNT="1",
        GIT_CONFIG_KEY_0="protocol.file.allow",
        GIT_CONFIG_VALUE_0="always",
    )
    marker = _installer_site(env) / "ops_rec/.vllm-gr-build.json"
    installed = _installer_site(env) / "ops_rec/__init__.py"

    def install() -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            ["bash", installer.as_posix()],
            cwd=scripts.parent.parent,
            env=env,
            capture_output=True,
            text=True,
            timeout=20,
            check=False,
        )

    first = install()
    assert first.returncode == 0, first.stderr
    stamped, wheel = marker.read_bytes(), installed.read_bytes()
    # Only the temporary snapshot initializes the dependency. Prepare a
    # caller-owned submodule before editing it for the rejection cases.
    cached = scripts.parent.parent / "third_party" / f"ops-rec-{pin[:12]}"
    assert not (cached / "dep/.git").exists()
    if changed.startswith("dep/") or changed == "build.sh":
        subprocess.run(
            ["git", "-C", str(cached), "submodule", "update", "--init"], env=env, check=True
        )
    submodule = [*git, "-C", str(cached / "dep")]
    local_file = cached / "dep/build.sh"
    if changed == "build.sh":
        subprocess.run([*submodule, "checkout", "-q", "--detach", "HEAD^"], check=True)
        previous = subprocess.check_output([*submodule, "rev-parse", "HEAD"])
        local_file.write_text("local work\n", encoding="utf-8")
    changed_path = cached / changed
    if untracked:
        changed_path.parent.mkdir(parents=True, exist_ok=True)
        changed_path.write_text("# local change\n", encoding="utf-8")
    else:
        changed_path.write_text(
            changed_path.read_text(encoding="utf-8") + "# local change\n", encoding="utf-8"
        )
    (site_dir / "built").unlink()
    # The next build of the pin would compile the change and stamp the result
    # with the pin.
    env["OPS_REC_FORCE_REBUILD"] = "1"
    rejected = install()
    assert rejected.returncode != 0
    assert "local changes" in rejected.stderr
    if changed == "build.sh":
        assert subprocess.check_output([*submodule, "rev-parse", "HEAD"]) == previous
        assert local_file.read_text(encoding="utf-8") == "local work\n"
    assert changed in rejected.stderr
    assert "Building ops-rec" not in rejected.stdout
    assert not (site_dir / "built").exists()
    assert marker.read_bytes() == stamped and installed.read_bytes() == wheel
    if untracked:
        changed_path.unlink()
    else:
        subprocess.run(
            ["git", "-C", str(changed_path.parent), "checkout", "--", changed_path.name], check=True
        )
    env.pop("OPS_REC_FORCE_REBUILD")
    clean = install()
    assert clean.returncode == 0, clean.stderr
    assert "already installed" in clean.stdout and not (site_dir / "built").exists()


@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.skipif(shutil.which("bash") is None, reason="Bash required")  # type: ignore[misc]
def test_install_ops_rec_rejects_unready_npu_environment(tmp_path: Path) -> None:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    for name in ("bash", "dirname"):
        source = shutil.which(name)
        assert source is not None
        (bin_dir / name).symlink_to(source)
    fake_python = bin_dir / "python3"
    fake_python.write_text("#!/bin/bash\nexit 1\n", newline="\n")
    fake_python.chmod(0o755)
    env = os.environ.copy()
    for name in (
        "OPS_REC_SKIP_NPU_CHECK",
        "OPS_REC_FORCE_REBUILD",
        "OPS_REC_REVISION",
        "OPS_REC_PKG_DIR",
    ):
        env.pop(name, None)
    env["PATH"] = bin_dir.as_posix()
    env["ASCEND_HOME_PATH"] = (tmp_path / "toolkit").as_posix()
    result = subprocess.run(
        ["bash", (ROOT / "tools/npu/install_ops_rec.sh").as_posix()],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=20,
        check=False,
    )
    assert result.returncode != 0
    assert "NPU environment is not ready" in result.stderr


def _write_ops_rec_wheel(
    path: Path,
    version: str,
    value: str,
    *,
    package: str = "ops_rec",
    with_helper: bool = False,
    single_module: bool = False,
) -> Path:
    """Write an installable wheel whose package records ``value``."""
    files = {
        "ops_rec/__init__.py": f'VALUE = "{value}"\n',
        # Like the pinned package, the wheel holds nested packages, whose
        # bytecode lands in __pycache__ directories below the top level.
        "ops_rec/nested/__init__.py": "",
        "ops_rec/nested/sub.py": f'VALUE = "{value}"\n',
        f"ops_rec-{version}.dist-info/METADATA": (
            f"Metadata-Version: 2.1\nName: ops-rec\nVersion: {version}\n"
        ),
        f"ops_rec-{version}.dist-info/WHEEL": (
            "Wheel-Version: 1.0\nGenerator: test\nRoot-Is-Purelib: true\n"
            "Tag: py3-none-manylinux_2_39_aarch64\n"
        ),
    }
    if single_module:
        files = {
            name: content for name, content in files.items() if not name.startswith("ops_rec/")
        }
        files["ops_rec.py"] = f'VALUE = "{value}"\n'
    if with_helper:
        files["ops_rec_support.py"] = files["ops_rec/__init__.py"]
        files["ops_rec/__init__.py"] = "from ops_rec_support import VALUE\n"
    if package != "ops_rec":
        files = {
            name.replace("ops_rec", package): content.replace("ops-rec", package.replace("_", "-"))
            for name, content in files.items()
        }
    record = []
    for name, content in files.items():
        digest = base64.urlsafe_b64encode(hashlib.sha256(content.encode()).digest())
        record.append(f"{name},sha256={digest.rstrip(b'=').decode()},{len(content.encode())}")
    files[f"{package}-{version}.dist-info/RECORD"] = "\n".join(
        [*record, f"{package}-{version}.dist-info/RECORD,,\n"]
    )
    with zipfile.ZipFile(path, "w") as archive:
        for name, content in files.items():
            archive.writestr(name, content)
    return path


def _real_pip_env(tmp_path: Path) -> tuple[dict[str, str], Path, Path]:
    """Return the environment, interpreter and site-packages of a venv."""
    venv = tmp_path / "venv"
    try:
        created = subprocess.run(
            [sys.executable, "-m", "venv", str(venv)],
            capture_output=True,
            text=True,
            timeout=300,
            check=False,
        )
    except subprocess.TimeoutExpired:
        pytest.skip("python -m venv timed out")
    if created.returncode != 0:
        pytest.skip(f"python -m venv failed: {created.stderr.strip()}")
    interpreter = (
        venv
        / ("Scripts" if os.name == "nt" else "bin")
        / ("python.exe" if os.name == "nt" else "python3")
    )
    env = os.environ.copy()
    for name in list(env):
        if name.startswith(("OPS_REC_", "PIP_", "ASCEND_")):
            env.pop(name)
    for name in (
        "SOC_VERSION",
        "PYTHONPATH",
        "PYTHONNOUSERSITE",
        "PYTHONUSERBASE",
        "PYTHONDONTWRITEBYTECODE",
    ):
        env.pop(name, None)
    env.update(
        PATH=os.pathsep.join([str(interpreter.parent), *env["PATH"].split(os.pathsep)]),
        # No pip configuration of the host may select a user install or an
        # index; the wheels are local files.
        PIP_CONFIG_FILE=os.devnull,
        PIP_NO_INDEX="1",
        PIP_DISABLE_PIP_VERSION_CHECK="1",
    )
    located = subprocess.run(
        [
            interpreter.as_posix(),
            "-c",
            "import sysconfig; print(sysconfig.get_paths()['purelib'])",
        ],
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert located.returncode == 0, located.stderr
    site_packages = Path(located.stdout.strip())
    return env, interpreter, site_packages


def _run_in_venv(command: str, env: dict[str, str], cwd: Path) -> subprocess.CompletedProcess[str]:
    helper = (ROOT / "tools/npu/ops_rec_env.sh").as_posix()
    return subprocess.run(
        ["bash", "-c", f'source "{helper}" && {command}'],
        cwd=cwd,
        env=env,
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )


@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.skipif(shutil.which("bash") is None, reason="Bash required")  # type: ignore[misc]
def test_ops_rec_install_wheel_replaces_a_bytecode_only_remnant(tmp_path: Path) -> None:
    # pip leaves the bytecode behind that Python wrote for an optimized import
    # of the old package. That directory has no importable code, yet Python
    # finds it as a namespace package; the upgrade must not mistake it for a
    # package that pip failed to remove. A user-install default of the host
    # must not reject the explicit target either.
    env, interpreter, site_packages = _real_pip_env(tmp_path)
    old = _write_ops_rec_wheel(
        tmp_path / "ops_rec-1.0-py3-none-manylinux_2_39_aarch64.whl", "1.0", "old"
    )
    new = _write_ops_rec_wheel(
        tmp_path / "ops_rec-2.0-py3-none-manylinux_2_39_aarch64.whl", "2.0", "new"
    )
    platform = "manylinux_2_39_aarch64"
    installed = subprocess.run(
        [
            interpreter.as_posix(),
            "-m",
            "pip",
            "install",
            "--no-deps",
            "--only-binary=:all:",
            "--platform",
            platform,
            "--target",
            site_packages.as_posix(),
            old.as_posix(),
        ],
        env=env,
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )
    assert installed.returncode == 0, installed.stderr
    env["PYTHONPATH"] = site_packages.as_posix()
    optimized = subprocess.run(
        [
            interpreter.as_posix(),
            "-O",
            "-c",
            "import ops_rec, ops_rec.nested.sub; print(ops_rec.VALUE, ops_rec.nested.sub.VALUE)",
        ],
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert optimized.returncode == 0 and optimized.stdout.split() == ["old", "old"], (
        optimized.stderr
    )
    uninstalled = subprocess.run(
        [interpreter.as_posix(), "-m", "pip", "uninstall", "-y", "ops-rec"],
        env=env,
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )
    assert uninstalled.returncode == 0, uninstalled.stderr
    remnant = [
        path.relative_to(site_packages).as_posix()
        for path in (site_packages / "ops_rec").rglob("*")
        if path.is_file()
    ]
    # pip removed what it installed; only the bytecode of the optimized
    # import is left, under the package and under its nested packages, which
    # Python still finds as a namespace package.
    assert remnant and all("__pycache__/" in name and name.endswith(".pyc") for name in remnant), (
        remnant
    )
    assert any(name.startswith("ops_rec/nested/") for name in remnant), remnant
    assert list(site_packages.glob("ops_rec-*.dist-info")) == []

    def imported_value() -> str:
        result = subprocess.run(
            [interpreter.as_posix(), "-c", "import ops_rec; print(ops_rec.VALUE)"],
            env=env,
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
        assert result.returncode == 0, result.stderr
        return result.stdout.strip()

    # Before the fix the guard stopped here: the remnant is importable as a
    # namespace package, so the upgrade never ran.
    env["PIP_USER"] = "1"
    upgraded = _run_in_venv(
        f'ops_rec_install_wheel "{new.as_posix()}"',
        env,
        tmp_path,
    )
    assert upgraded.returncode == 0, upgraded.stderr
    assert imported_value() == "new"
    assert not list(site_packages.glob("*.vllm-gr-stale.*"))
    # The bytecode of the imports since then is a remnant of the same kind:
    # installing again must replace the package as the first upgrade did.
    again = _run_in_venv(f'ops_rec_install_wheel "{new.as_posix()}"', env, tmp_path)
    assert again.returncode == 0, again.stderr
    assert imported_value() == "new"
    assert not list(site_packages.glob("*.vllm-gr-stale.*"))


@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.skipif(shutil.which("bash") is None, reason="Bash required")  # type: ignore[misc]
def test_ops_rec_install_wheel_refuses_a_shadowing_checkout_before_uninstalling(
    tmp_path: Path,
) -> None:
    # A source checkout ahead of the wheel on sys.path hides the installed
    # distribution from the installer, while pip would still remove that
    # distribution. The refusal must come before the marker or the wheel
    # changes, so that clearing PYTHONPATH exposes the original wheel again.
    env, interpreter, site_packages = _real_pip_env(tmp_path)
    old = _write_ops_rec_wheel(
        tmp_path / "ops_rec-1.0-py3-none-manylinux_2_39_aarch64.whl", "1.0", "wheel"
    )
    new = _write_ops_rec_wheel(
        tmp_path / "ops_rec-2.0-py3-none-manylinux_2_39_aarch64.whl", "2.0", "new"
    )
    platform = "manylinux_2_39_aarch64"
    installed = subprocess.run(
        [
            interpreter.as_posix(),
            "-m",
            "pip",
            "install",
            "--no-deps",
            "--only-binary=:all:",
            "--platform",
            platform,
            "--target",
            site_packages.as_posix(),
            old.as_posix(),
        ],
        env=env,
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )
    assert installed.returncode == 0, installed.stderr
    stamped = _run_in_venv(
        f'ops_rec_stamp_build "{(site_packages / "ops_rec").as_posix()}" {"a" * 40} atlas_a2',
        env,
        tmp_path,
    )
    assert stamped.returncode == 0, stamped.stderr
    marker = site_packages / "ops_rec" / ".vllm-gr-build.json"
    assert marker.is_file()
    checkout = tmp_path / "checkout"
    (checkout / "ops_rec").mkdir(parents=True)
    (checkout / "ops_rec" / "__init__.py").write_text('VALUE = "checkout"\n', newline="\n")
    env["PYTHONPATH"] = checkout.as_posix()
    refused = _run_in_venv(f'ops_rec_install_wheel "{new.as_posix()}"', env, tmp_path)
    assert refused.returncode != 0
    assert checkout.as_posix() in refused.stderr and site_packages.as_posix() in refused.stderr
    # The wheel and its marker are as they were.
    env.pop("PYTHONPATH")
    located = _run_in_venv("ops_rec_package_dir", env, tmp_path)
    assert located.returncode == 0 and Path(located.stdout.strip()) == site_packages / "ops_rec"
    assert marker.is_file()
    imported = subprocess.run(
        [interpreter.as_posix(), "-c", "import ops_rec; print(ops_rec.VALUE)"],
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert imported.returncode == 0 and imported.stdout.strip() == "wheel", imported.stderr


def _pip_install_wheel(
    interpreter: Path, env: dict[str, str], site_packages: Path, wheel: Path
) -> None:
    installed = subprocess.run(
        [
            interpreter.as_posix(),
            "-m",
            "pip",
            "install",
            "--no-deps",
            "--only-binary=:all:",
            "--platform",
            "manylinux_2_39_aarch64",
            "--target",
            site_packages.as_posix(),
            wheel.as_posix(),
        ],
        env=env,
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )
    assert installed.returncode == 0, installed.stderr


def _imported_ops_rec(interpreter: Path, env: dict[str, str]) -> tuple[str, str]:
    """The value and the file that a fresh interpreter imports ops_rec from."""
    imported = subprocess.run(
        [interpreter.as_posix(), "-c", "import ops_rec; print(ops_rec.VALUE, ops_rec.__file__)"],
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert imported.returncode == 0, imported.stderr
    value, _, location = imported.stdout.strip().rpartition(" ")
    return value, location


def _ops_rec_tree(root: Path) -> dict[str, bytes]:
    """The content of every file under ROOT that belongs to ops-rec."""
    tree = {}
    for path in sorted(root.rglob("*")):
        if path.is_file() and (
            path.relative_to(root).parts[0].startswith("ops_rec")
            or "ops_rec" in path.relative_to(root).parts[:-1]
        ):
            tree[path.relative_to(root).as_posix()] = path.read_bytes()
    return tree


@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.skipif(shutil.which("bash") is None, reason="Bash required")  # type: ignore[misc]
@pytest.mark.parametrize("source", ["PYTHONPATH", "OPS_REC_PKG_DIR"])  # type: ignore[misc]
def test_ops_rec_install_wheel_keeps_an_external_bytecode_package_intact(
    tmp_path: Path, source: str
) -> None:
    # ops_rec_package_dir names a directory anywhere on sys.path. One outside
    # the target that holds bytecode only imports without a distribution, so
    # pip would leave it alone; it is not what an uninstall of the target
    # leaves behind, and nothing of it may be moved or removed.
    env, interpreter, site_packages = _real_pip_env(tmp_path)
    new = _write_ops_rec_wheel(
        tmp_path / "ops_rec-2.0-py3-none-manylinux_2_39_aarch64.whl", "2.0", "new"
    )
    external = tmp_path / "external/ops_rec"
    external.mkdir(parents=True)
    module = external / "__init__.py"
    module.write_text('VALUE = "external"\n', newline="\n")
    compiled = subprocess.run(
        [interpreter.as_posix(), "-m", "compileall", "-q", "-b", module.as_posix()],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert compiled.returncode == 0, compiled.stderr
    module.unlink()
    assert [path.name for path in external.iterdir()] == ["__init__.pyc"]
    env["PYTHONPATH"] = external.parent.as_posix()
    assert _imported_ops_rec(interpreter, env)[0] == "external"
    if source == "OPS_REC_PKG_DIR":
        env.pop("PYTHONPATH")
        env[source] = external.as_posix()
        (external / ".vllm-gr-build.json").write_text("{}\n", encoding="utf-8")
    before = _ops_rec_tree(external.parent)
    located = _run_in_venv("ops_rec_package_dir", env, tmp_path)
    assert located.returncode == 0 and Path(located.stdout.strip()) == external

    refused = _run_in_venv(f'ops_rec_install_wheel "{new.as_posix()}"', env, tmp_path)
    assert refused.returncode != 0
    expected = "Python would import ops_rec from" if source == "PYTHONPATH" else "Cannot back up"
    assert expected in refused.stderr
    assert external.parent.as_posix() in refused.stderr
    # The external package is as it was, and nothing reached the target.
    assert _ops_rec_tree(external.parent) == before
    assert list(site_packages.glob("ops_rec*")) == []
    assert list(site_packages.glob(".ops-rec-*")) == []


@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.skipif(shutil.which("bash") is None, reason="Bash required")  # type: ignore[misc]
def test_ops_rec_install_wheel_creates_missing_site_packages(tmp_path: Path) -> None:
    env, interpreter, _ = _real_pip_env(tmp_path)
    wheel = _write_ops_rec_wheel(
        tmp_path / "ops_rec-1.0-py3-none-manylinux_2_39_aarch64.whl", "1.0", "new"
    )
    # A writable user site need not exist until the first installation.
    target = tmp_path / "user/lib/site-packages"
    env["PYTHONPATH"] = target.as_posix()
    installed = _run_in_venv(
        f'ops_rec_install_target() {{ echo "$PYTHONPATH"; }}; ops_rec_install_wheel "{wheel}"',
        env,
        tmp_path,
    )
    assert installed.returncode == 0, installed.stderr
    assert _imported_ops_rec(interpreter, env) == ("new", str(target / "ops_rec/__init__.py"))
    assert not list(target.glob(".ops-rec-*"))


@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.skipif(shutil.which("bash") is None, reason="Bash required")  # type: ignore[misc]
@pytest.mark.parametrize(  # type: ignore[misc]
    "obstacle", ["pip-constraint", "source-tree", "metadata-backup", "verification", "extra-file"]
)
def test_ops_rec_install_wheel_keeps_the_previous_wheel_when_the_replacement_fails(
    tmp_path: Path, obstacle: str
) -> None:
    # pip can refuse the replacement for reasons the target check cannot
    # see, and a source tree behind the wheel on sys.path shows once pip
    # removed the wheel. In both cases the previous wheel, its distribution
    # metadata and its marker must stay as they were.
    env, interpreter, site_packages = _real_pip_env(tmp_path)
    old = _write_ops_rec_wheel(
        tmp_path / "ops_rec-1.0-py3-none-manylinux_2_39_aarch64.whl",
        "1.0",
        "wheel",
        with_helper=obstacle == "extra-file",
    )
    new = _write_ops_rec_wheel(
        tmp_path / "ops_rec-2.0-py3-none-manylinux_2_39_aarch64.whl", "2.0", "new"
    )
    _pip_install_wheel(interpreter, env, site_packages, old)
    stamped = _run_in_venv(
        f'ops_rec_stamp_build "{(site_packages / "ops_rec").as_posix()}" {"a" * 40} atlas_a2',
        env,
        tmp_path,
    )
    assert stamped.returncode == 0, stamped.stderr
    env["PYTHONPATH"] = site_packages.as_posix()
    value, location = _imported_ops_rec(interpreter, env)
    assert value == "wheel" and Path(location) == site_packages / "ops_rec/__init__.py"
    before = _ops_rec_tree(site_packages)
    assert "ops_rec/.vllm-gr-build.json" in before
    assert any(name.endswith(".dist-info/METADATA") for name in before)
    command = f'ops_rec_install_wheel "{new}"'
    if obstacle == "pip-constraint":
        constraint = tmp_path / "constraints.txt"
        constraint.write_text("ops-rec==0.0.1\n", encoding="utf-8")
        env["PIP_CONSTRAINT"] = constraint.as_posix()
        expected_error = "could not install"
    elif obstacle == "source-tree":
        checkout = tmp_path / "checkout"
        (checkout / "ops_rec").mkdir(parents=True)
        (checkout / "ops_rec" / "__init__.py").write_text('VALUE = "checkout"\n', newline="\n")
        env["PYTHONPATH"] = os.pathsep.join([site_packages.as_posix(), checkout.as_posix()])
        expected_error = f"Python would import ops_rec from {checkout}"
    elif obstacle == "metadata-backup":
        expected_error = "metadata copy failed"
        command = (
            'cp() { case "$*" in *.dist-info*) echo "metadata copy failed" >&2; return 1;; '
            '*) command cp "$@";; esac; }; ' + command
        )
    elif obstacle == "extra-file":
        # pip would remove a sibling module that the package backup cannot restore.
        expected_error = "outside the installation backup"
        command += " false"
    else:
        # Fail after pip has removed the old distribution and the replacement
        # is already importable. Both the package and metadata must roll back.
        expected_error = "verification failed"
        command = (
            "verify() { python3 -c 'import ops_rec; assert ops_rec.VALUE == \"new\"' || return 1; "
            'echo "verification failed" >&2; return 1; }; ' + command + " verify"
        )

    refused = _run_in_venv(command, env, tmp_path)
    assert refused.returncode != 0
    if obstacle == "extra-file":
        assert "Rolled back" not in refused.stdout
    assert expected_error in refused.stderr
    # The package, its metadata and its marker are byte for byte as they were.
    assert _ops_rec_tree(site_packages) == before
    assert not list(site_packages.glob(".ops-rec-*"))
    value, location = _imported_ops_rec(interpreter, env)
    assert value == "wheel" and Path(location) == site_packages / "ops_rec/__init__.py"


@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.skipif(shutil.which("bash") is None, reason="Bash required")  # type: ignore[misc]
@pytest.mark.parametrize(  # type: ignore[misc]
    ("automatic", "forced", "expected"),
    [
        # The launch helper exported its own A2 selection to both variables;
        # the installer of a 950 host must probe the chip of the host.
        ("atlas_a2", "atlas_a2", "atlas_950"),
        # Without that record the forced family is the caller's override.
        ("", "atlas_a2", "atlas_a2"),
        ("atlas_a2", "atlas_950", "atlas_950"),
    ],
)
def test_install_ops_rec_probes_the_host_chip_after_an_automatic_selection(
    tmp_path: Path, automatic: str, forced: str, expected: str
) -> None:
    variants = _write_fake_ops_rec_runtime(tmp_path)
    # The ACL chip name would select A2 as well: SOC_VERSION names the host.
    (tmp_path / "acl.py").write_text(
        'def get_soc_name():\n    return "Ascend910B1"\n', newline="\n"
    )
    # The build installs a wheel that registers every operator and records the
    # family the installer names to the probe that verifies the build.
    (tmp_path / "probe_ops_rec.py").write_text(
        "import torch\n"
        "import os\n"
        '_variant = os.environ["OPS_REC_FORCE_BUILD_VER"]\n'
        f"torch.REGISTERED.update({{{', '.join(variants['ready'])}}})\n"
        "with open('probe-variants.log', 'a') as _record:\n"
        "    _record.write(os.environ['OPS_REC_FORCE_BUILD_VER'] + '\\n')\n",
        newline="\n",
    )
    env = _ops_rec_installer_env(tmp_path)
    if automatic:
        env["OPS_REC_AUTO_BUILD_VER"] = automatic
    env.update(
        OPS_REC_FORCE_BUILD_VER=forced,
        SOC_VERSION="Ascend950DT_9572",
        TEST_ROOT=tmp_path.as_posix(),
    )
    build = tmp_path / "build.sh"
    build.write_text('cp "$TEST_ROOT/probe_ops_rec.py" "$TEST_SITE/ops_rec.py"\n', newline="\n")
    env["OPS_REC_BUILD_SCRIPT"] = build.as_posix()
    result = subprocess.run(
        ["bash", (ROOT / "tools/npu/install_ops_rec.sh").as_posix()],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert (tmp_path / "probe-variants.log").read_text().splitlines() == [expected]


@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.skipif(shutil.which("bash") is None, reason="Bash required")  # type: ignore[misc]
def test_install_ops_rec_resolves_a_relative_toolkit_script_of_the_launch_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The launch shell names set_env.sh relative to its working directory,
    # which differs from the checkout the build changes into.
    # A custom build script exported by the host must not replace the built-in build.
    monkeypatch.setenv("OPS_REC_BUILD_SCRIPT", "unused-host-build.sh")
    _write_fake_ops_rec_runtime(tmp_path)
    (tmp_path / "acl.py").write_text(
        'def get_soc_name():\n    return "Ascend910B1"\n', newline="\n"
    )
    env = _ops_rec_installer_env(tmp_path)
    _write_ops_rec_adapter_wheel(tmp_path, ("atlas_a2",))
    checkout = _write_ops_rec_default_build(tmp_path)
    (tmp_path / "cann").mkdir()
    shutil.move(tmp_path / "toolkit/set_env.sh", tmp_path / "cann/set_env.sh")
    env.update(
        OPS_REC_DIR=checkout.as_posix(),
        ASCEND_TOOLKIT_ENV="./cann/set_env.sh",
        TEST_ROOT=tmp_path.as_posix(),
        EXPECTED_SOCS="atlas_a2",
        OPS_REC_REVISION=subprocess.check_output(
            ["git", "-C", str(checkout), "rev-parse", "HEAD"], text=True
        ).strip(),
    )
    installed = _install_built_in_wheel(tmp_path, env)
    assert installed.returncode == 0, installed.stderr
    assert "installation verified successfully" in installed.stdout
    assert (_installer_site(env) / "ops_rec/.vllm-gr-build.json").is_file()


def _install_built_in_wheel(
    tmp_path: Path, env: dict[str, str]
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["bash", (ROOT / "tools/npu/install_ops_rec.sh").as_posix()],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )


@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.skipif(shutil.which("bash") is None, reason="Bash required")  # type: ignore[misc]
@pytest.mark.parametrize("single_module", [False, True])  # type: ignore[misc]
def test_install_ops_rec_rolls_back_after_a_failed_operator_probe(
    tmp_path: Path, single_module: bool
) -> None:
    _write_fake_ops_rec_runtime(tmp_path)
    env = _ops_rec_installer_env(tmp_path)
    checkout = _write_ops_rec_default_build(tmp_path)
    env.update(
        OPS_REC_DIR=checkout.as_posix(),
        ASCEND_TOOLKIT_HOME=(tmp_path / "toolkit").as_posix(),
        TEST_ROOT=tmp_path.as_posix(),
        OPS_REC_SOCS="atlas_a2",
        EXPECTED_SOCS="atlas_a2",
        OPS_REC_REVISION=subprocess.check_output(
            ["git", "-C", str(checkout), "rev-parse", "HEAD"], text=True
        ).strip(),
    )
    site = _installer_site(env)
    package = _write_ops_rec_adapter_wheel(tmp_path, ("atlas_a2",))
    if single_module:
        # A previous standalone install must also be restored on a failed upgrade.
        shutil.copy(tmp_path / "ready.py", site / "ops_rec.py")
        installed = _run_in_venv(
            'ops_rec_stamp_build "$TEST_SITE" "$OPS_REC_REVISION" atlas_a2', env, tmp_path
        )
    else:
        installed = _install_built_in_wheel(tmp_path, env)
    assert installed.returncode == 0, installed.stderr
    before = _ops_rec_tree(site)
    marker = (site if single_module else site / "ops_rec") / ".vllm-gr-build.json"
    stamped = marker.read_bytes()

    adapter = package / "ops_rec_atlas_a2.so"
    adapter.write_text(adapter.read_text().replace("rec_constrained_top_k\n", ""), encoding="utf-8")
    rejected = _install_built_in_wheel(tmp_path, env)
    assert rejected.returncode != 0
    assert "missing registered operators: rec_constrained_topk" in rejected.stderr
    assert _ops_rec_tree(site) == before
    assert marker.read_bytes() == stamped
    assert not list(site.glob(".ops-rec-*"))


@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.skipif(shutil.which("bash") is None, reason="Bash required")  # type: ignore[misc]
def test_install_ops_rec_refuses_to_verify_another_copy_of_ops_rec(tmp_path: Path) -> None:
    # The wheel lacks constrained Top-K. A second copy under the toolkit's
    # python path, which set_env.sh puts first, registers every operator:
    # the probe must not vouch for the wheel with the operators of the copy.
    _write_fake_ops_rec_runtime(tmp_path)
    (tmp_path / "acl.py").write_text(
        'def get_soc_name():\n    return "Ascend910B1"\n', newline="\n"
    )
    env = _ops_rec_installer_env(tmp_path)
    package = _write_ops_rec_adapter_wheel(tmp_path, ("atlas_a2",))
    adapter = package / "ops_rec_atlas_a2.so"
    adapter.write_text(adapter.read_text().replace("rec_constrained_top_k\n", ""), encoding="utf-8")
    checkout = _write_ops_rec_default_build(tmp_path)
    other = tmp_path / "toolkit/python/ops_rec"
    other.mkdir(parents=True)
    shutil.copy(tmp_path / "ready.py", other / "__init__.py")
    env.update(
        OPS_REC_DIR=checkout.as_posix(),
        ASCEND_TOOLKIT_HOME=(tmp_path / "toolkit").as_posix(),
        TEST_ROOT=tmp_path.as_posix(),
        EXPECTED_SOCS="atlas_a2",
        OPS_REC_REVISION=subprocess.check_output(
            ["git", "-C", str(checkout), "rev-parse", "HEAD"], text=True
        ).strip(),
    )
    rejected = _install_built_in_wheel(tmp_path, env)
    assert rejected.returncode != 0
    assert "another copy of ops_rec is on sys.path" in rejected.stderr
    installed = _installer_site(env) / "ops_rec"
    # Both copies are named. Only the failed first installation is removed.
    assert other.as_posix() in rejected.stderr and installed.as_posix() in rejected.stderr
    assert (other / "__init__.py").read_bytes() == (tmp_path / "ready.py").read_bytes()
    assert not installed.exists()
    assert "installation verified successfully" not in rejected.stdout


@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.skipif(shutil.which("bash") is None, reason="Bash required")  # type: ignore[misc]
def test_install_ops_rec_refuses_an_adapter_without_its_operator_directory(tmp_path: Path) -> None:
    # The probe registers the operators of another chip when the adapter of
    # the requested family has no operator directory beside it.
    _write_fake_ops_rec_runtime(tmp_path)
    env = _ops_rec_installer_env(tmp_path)
    (tmp_path / "acl.py").write_text(
        'def get_soc_name():\n    return "Ascend910B1"\n', newline="\n"
    )
    package = tmp_path / "wheel_package/ops_rec"
    package.mkdir(parents=True)
    shutil.copy(tmp_path / "ready.py", package / "__init__.py")
    checkout = _write_ops_rec_default_build(tmp_path)
    (package / "ops_rec_atlas_a2.so").write_text("", newline="\n")
    env.update(
        OPS_REC_DIR=checkout.as_posix(),
        ASCEND_TOOLKIT_HOME=(tmp_path / "toolkit").as_posix(),
        TEST_ROOT=tmp_path.as_posix(),
        EXPECTED_SOCS="atlas_a2",
        OPS_REC_REVISION=subprocess.check_output(
            ["git", "-C", str(checkout), "rev-parse", "HEAD"], text=True
        ).strip(),
    )
    rejected = _install_built_in_wheel(tmp_path, env)
    assert rejected.returncode != 0
    installed = _installer_site(env) / "ops_rec"
    assert "is incomplete" in rejected.stderr
    assert (installed / "opp/atlas_a2/vendors").as_posix() in rejected.stderr
    assert not installed.exists()


@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.skipif(shutil.which("bash") is None, reason="Bash required")  # type: ignore[misc]
@pytest.mark.parametrize(  # type: ignore[misc]
    "missing",
    [
        "env_setup.sh",
        "opp/atlas_950/vendors",
        "opp/atlas_a2/vendors/rec_constrained_top_k/op_api/lib/libcust_opapi.so",
        "opp/atlas_950/vendors/x_attention/op_api/lib/libcust_opapi.so",
    ],
)
def test_install_ops_rec_rolls_back_an_incomplete_wheel(tmp_path: Path, missing: str) -> None:
    _write_fake_ops_rec_runtime(tmp_path)
    env = _ops_rec_installer_env(tmp_path)
    checkout = _write_ops_rec_default_build(tmp_path)
    env.update(
        OPS_REC_DIR=checkout.as_posix(),
        ASCEND_TOOLKIT_HOME=(tmp_path / "toolkit").as_posix(),
        TEST_ROOT=tmp_path.as_posix(),
        OPS_REC_SOCS="A2",
        EXPECTED_SOCS="atlas_a2",
        OPS_REC_REVISION=subprocess.check_output(
            ["git", "-C", str(checkout), "rev-parse", "HEAD"], text=True
        ).strip(),
    )
    package = _write_ops_rec_adapter_wheel(tmp_path, ("atlas_a2", "atlas_950"))

    installed = _install_built_in_wheel(tmp_path, env)
    assert installed.returncode == 0, installed.stderr
    site = _installer_site(env)
    before = _ops_rec_tree(site)
    # A2 still registers all operators, but the launch shell needs both
    # adapters to be complete and the environment script to be present.
    if (package / missing).is_dir():
        shutil.rmtree(package / missing)
    else:
        (package / missing).unlink()
    broken_env = dict(env, OPS_REC_PKG_DIR=str(package))
    launch = _run_in_venv("load_ops_rec_env", broken_env, tmp_path)
    assert launch.returncode != 0 and missing in launch.stderr, launch.stderr
    rejected = _install_built_in_wheel(tmp_path, env)
    assert rejected.returncode != 0 and missing in rejected.stderr, rejected.stderr
    assert _ops_rec_tree(site) == before
    loaded = _run_in_venv("load_ops_rec_env", env, tmp_path)
    assert loaded.returncode == 0, loaded.stderr


@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.skipif(shutil.which("bash") is None, reason="Bash required")  # type: ignore[misc]
@pytest.mark.parametrize(  # type: ignore[misc]
    ("soc", "selected"),
    [("Ascend910B1", None), ("Ascend910B1", "atlas_950"), ("Ascend910B1", "atlas_a2"), ("", None)],
)
def test_install_ops_rec_checks_the_variant_of_a_custom_module(
    tmp_path: Path, soc: str, selected: str | None
) -> None:
    _write_fake_ops_rec_runtime(tmp_path)
    env = _ops_rec_installer_env(tmp_path)
    module = tmp_path / "custom.py"
    module.write_text(
        "import torch\n"
        f"torch.REGISTERED.update({REGISTERED_OPS!r})\n"
        + (f"_variant = {selected!r}\n" if selected else ""),
        encoding="utf-8",
    )
    build = tmp_path / "build.sh"
    build.write_text('cp custom.py "$TEST_SITE/ops_rec.py"\n', encoding="utf-8")
    env.update(OPS_REC_BUILD_SCRIPT=str(build), SOC_VERSION=soc, OPS_REC_FORCE_REBUILD="1")
    result = _install_built_in_wheel(tmp_path, env)
    if selected == "atlas_a2":
        assert result.returncode == 0, result.stderr
    elif soc:
        assert result.returncode != 0
        assert f"ops_rec selected {selected} instead of the requested atlas_a2" in result.stderr
    else:
        assert result.returncode != 0 and "valid chip family in _variant" in result.stderr


@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.skipif(shutil.which("bash") is None, reason="Bash required")  # type: ignore[misc]
@pytest.mark.parametrize("detected", [False, True])  # type: ignore[misc]
def test_install_ops_rec_rejects_a_wheel_without_any_adapter(
    tmp_path: Path, detected: bool
) -> None:
    _write_fake_ops_rec_runtime(tmp_path)
    env = _ops_rec_installer_env(tmp_path)
    checkout = _write_ops_rec_default_build(tmp_path)
    env.update(
        OPS_REC_DIR=str(checkout),
        ASCEND_TOOLKIT_HOME=str(tmp_path / "toolkit"),
        TEST_ROOT=str(tmp_path),
        EXPECTED_SOCS="atlas_a2",
        OPS_REC_REVISION=subprocess.check_output(
            ["git", "-C", str(checkout), "rev-parse", "HEAD"], text=True
        ).strip(),
    )
    if detected:
        env["SOC_VERSION"] = "Ascend910B1"
    else:
        env["OPS_REC_SOCS"] = "A2"
    package = _write_ops_rec_adapter_wheel(tmp_path, ("atlas_a2",))
    installed = _install_built_in_wheel(tmp_path, env)
    assert installed.returncode == 0, installed.stderr
    site = _installer_site(env)
    before = _ops_rec_tree(site)

    # Even successful registrations cannot replace the adapter a worker needs.
    (package / "ops_rec_atlas_a2.so").unlink()
    shutil.rmtree(package / "opp")
    shutil.copy(tmp_path / "ready.py", package / "__init__.py")
    rejected = _install_built_in_wheel(tmp_path, env)
    assert rejected.returncode != 0 and "missing ops_rec_atlas_a2.so" in rejected.stderr
    assert "Rolled back" in rejected.stdout
    assert _ops_rec_tree(site) == before
    assert _run_in_venv("load_ops_rec_env", env, tmp_path).returncode == 0


@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.skipif(shutil.which("bash") is None, reason="Bash required")  # type: ignore[misc]
@pytest.mark.parametrize("option", ["", "--if-installed"])  # type: ignore[misc]
@pytest.mark.parametrize(  # type: ignore[misc]
    ("layout", "toolkit"),
    [
        ("module", None),
        ("module", "ASCEND_TOOLKIT_HOME"),
        ("module", "ASCEND_TOOLKIT_ENV"),
        ("package", None),
        ("package-with-setup", None),
    ],
)
def test_ops_rec_launches_a_standalone_module_for_the_verified_chip(
    tmp_path: Path, option: str, layout: str, toolkit: str | None
) -> None:
    _write_fake_ops_rec_runtime(tmp_path)
    env = _ops_rec_installer_env(tmp_path)
    build = tmp_path / "build.sh"
    if layout == "module":
        command = 'cp ready.py "$TEST_SITE/ops_rec.py"\n'
    else:
        command = 'mkdir -p "$TEST_SITE/ops_rec"\ncp ready.py "$TEST_SITE/ops_rec/__init__.py"\n'
        if layout == "package-with-setup":
            command += 'echo : > "$TEST_SITE/ops_rec/env_setup.sh"\n'
    build.write_text(command, encoding="utf-8")
    env.update(OPS_REC_BUILD_SCRIPT=str(build), OPS_REC_FORCE_REBUILD="1")
    if toolkit is None:
        env["OPS_REC_SOCS"] = "A2, atlas_a2"
    else:
        # Only sourcing the toolkit makes the ACL chip name available.
        home = tmp_path / "toolkit"
        (home / "python").mkdir(parents=True)
        (home / "python/acl.py").write_text(
            'def get_soc_name():\n    return "Ascend910B1"\n', encoding="utf-8"
        )
        script = home / "set_env.sh"
        script.write_text(
            'export PYTHONPATH="$PWD/toolkit/python:$PYTHONPATH"\n'
            'export LD_LIBRARY_PATH="$PWD/toolkit/lib:$LD_LIBRARY_PATH"\n'
            'echo "Toolkit loaded"\n',
            encoding="utf-8",
        )
        env[toolkit] = str(script if toolkit == "ASCEND_TOOLKIT_ENV" else home)
    installed = _install_built_in_wheel(tmp_path, env)
    assert installed.returncode == 0, installed.stderr
    # A new launch has only the original settings. Without selection, the
    # fixture would default to atlas_950.
    (tmp_path / "check.py").write_text(
        "import sys, torch, ops_rec\n"
        "from types import SimpleNamespace\n"
        f"sys.path.insert(0, {str(ROOT)!r})\n"
        "from vllm_ascend_native.runtime.runtime import check_device\n"
        "torch.npu = SimpleNamespace(get_soc_version=lambda: 220)\n"
        "check_device()\n"
        "print(ops_rec._variant)\n",
        encoding="utf-8",
    )
    command = f"set -u; load_ops_rec_env {option}"
    launched = _run_in_venv(
        f"{command} && "
        '[[ "$PYTHONPATH" == "$PWD" && -z ${LD_LIBRARY_PATH+x} ]] && python3 check.py',
        env,
        tmp_path,
    )
    assert launched.returncode == 0, launched.stderr
    assert launched.stdout.strip() == "atlas_a2"
    if toolkit is not None:
        return
    env["OPS_REC_FORCE_BUILD_VER"] = "atlas_950"
    conflict = _run_in_venv(command, env, tmp_path)
    assert conflict.returncode != 0 and "conflicts with OPS_REC_SOCS" in conflict.stderr


@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.skipif(shutil.which("bash") is None, reason="Bash required")  # type: ignore[misc]
@pytest.mark.parametrize("second", ["invalid", "atlas_950"])  # type: ignore[misc]
def test_ops_rec_rejects_multiline_requests_before_build_and_launch(
    tmp_path: Path, second: str
) -> None:
    env = _ops_rec_installer_env(tmp_path)
    build = tmp_path / "build.sh"
    build.write_text("touch built\n", encoding="utf-8")
    env.update(
        OPS_REC_PKG_DIR=str(_write_ops_rec_adapter_wheel(tmp_path)),
        OPS_REC_SOCS=f"atlas_a2,\n {second}",
        SOC_VERSION="Ascend950DT_9572",
        OPS_REC_BUILD_SCRIPT=str(build),
        OPS_REC_FORCE_REBUILD="1",
    )
    for result in (
        _install_built_in_wheel(tmp_path, env),
        _run_in_venv("load_ops_rec_env", env, tmp_path),
    ):
        assert result.returncode != 0 and "single comma-separated line" in result.stderr
    assert not (tmp_path / "built").exists()


@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.skipif(shutil.which("bash") is None, reason="Bash required")  # type: ignore[misc]
def test_install_ops_rec_rejects_conflicting_explicit_chip_before_build(tmp_path: Path) -> None:
    _write_fake_ops_rec_runtime(tmp_path)
    env = _ops_rec_installer_env(tmp_path)
    build = tmp_path / "build.sh"
    build.write_text('touch built\ncp ready.py "$TEST_SITE/ops_rec.py"\n', newline="\n")
    env.update(
        OPS_REC_BUILD_SCRIPT=build.as_posix(),
        OPS_REC_SOCS="A2",
        OPS_REC_FORCE_BUILD_VER="atlas_950",
    )
    rejected = _install_built_in_wheel(tmp_path, env)
    assert rejected.returncode != 0 and "conflicts with OPS_REC_SOCS" in rejected.stderr
    assert not (tmp_path / "built").exists()

    # A previous automatic selection must not constrain the new request.
    env["OPS_REC_AUTO_BUILD_VER"] = "atlas_950"
    installed = _install_built_in_wheel(tmp_path, env)
    assert installed.returncode == 0, installed.stderr
    assert (tmp_path / "built").exists()


@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.skipif(shutil.which("bash") is None, reason="Bash required")  # type: ignore[misc]
def test_install_ops_rec_builds_only_committed_python_sources(tmp_path: Path) -> None:
    _write_fake_ops_rec_runtime(tmp_path)
    checkout = _write_ops_rec_default_build(tmp_path)
    package = checkout / "ops_rec"
    shutil.copytree(_write_ops_rec_adapter_wheel(tmp_path, ("atlas_a2",)), package)
    source = package / "autograd/__init__.py"
    source.parent.mkdir(parents=True)
    source.write_text("VALUE = 'pinned'\n", encoding="utf-8")
    (checkout / ".gitignore").write_text("torch_compile_debug/\n", encoding="utf-8")
    # Package the checkout's Python tree, including anything Git ignores.
    build = checkout / "build.sh"
    build.write_text(
        build.read_text(encoding="utf-8").replace("$TEST_ROOT/wheel_package/ops_rec", "ops_rec"),
        encoding="utf-8",
    )
    git = ["git", "-C", str(checkout), "-c", "user.name=Test", "-c", "user.email=t@example.com"]
    subprocess.run([*git, "add", "-f", "ops_rec", "build.sh", ".gitignore"], check=True)
    subprocess.run([*git, "commit", "-qm", "package Python sources"], check=True)
    pin = subprocess.check_output([*git, "rev-parse", "HEAD"], text=True).strip()
    subprocess.run(
        [*git, "update-index", "--assume-unchanged", "ops_rec/autograd/__init__.py"], check=True
    )
    source.write_text("VALUE = 'local'\n", encoding="utf-8")
    ignored = source.parent / "torch_compile_debug/__init__.py"
    ignored.parent.mkdir()
    ignored.write_text("VALUE = 'ignored'\n", encoding="utf-8")
    (checkout / ".git/info/exclude").write_text(".idea/\nlocal_*.py\n", encoding="utf-8")
    local = source.parent / "local_experiment.py"
    local.write_text("VALUE = 'local'\n", encoding="utf-8")
    assert not subprocess.check_output([*git, "status", "--porcelain"])

    env = _ops_rec_installer_env(tmp_path)
    env.update(
        OPS_REC_DIR=checkout.as_posix(),
        OPS_REC_REVISION=pin,
        ASCEND_TOOLKIT_HOME=(tmp_path / "toolkit").as_posix(),
        TEST_ROOT=tmp_path.as_posix(),
        OPS_REC_SOCS="atlas_a2",
        EXPECTED_SOCS="atlas_a2",
    )
    result = _install_built_in_wheel(tmp_path, env)
    assert result.returncode == 0, result.stderr
    installed = _installer_site(env) / "ops_rec"
    assert _read_build_marker(installed / ".vllm-gr-build.json")["source_revision"] == pin
    assert (installed / "autograd/__init__.py").read_text() == "VALUE = 'pinned'\n"
    assert not (installed / "autograd/torch_compile_debug").exists()
    assert local.exists() and not (installed / "autograd/local_experiment.py").exists()
    assert source.read_text() == "VALUE = 'local'\n" and ignored.exists()


@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.skipif(shutil.which("bash") is None, reason="Bash required")  # type: ignore[misc]
@pytest.mark.parametrize("single_module", [False, True])  # type: ignore[misc]
def test_ops_rec_upgrade_after_staging_with_an_external_cache(
    tmp_path: Path, single_module: bool
) -> None:
    env, interpreter, site = _real_pip_env(tmp_path)
    tag = "py3-none-manylinux_2_39_aarch64.whl"
    old = _write_ops_rec_wheel(
        tmp_path / f"ops_rec-1.0-{tag}", "1.0", "old", single_module=single_module
    )
    new = _write_ops_rec_wheel(tmp_path / f"ops_rec-2.0-{tag}", "2.0", "new")
    env["PYTHONPYCACHEPREFIX"] = str(tmp_path / "cache")
    installed = _run_in_venv(f'ops_rec_install_wheel "{old}"', env, tmp_path)
    assert installed.returncode == 0, installed.stderr
    record = (site / "ops_rec-1.0.dist-info/RECORD").read_text(encoding="utf-8")
    del env["PYTHONPYCACHEPREFIX"]
    upgraded = _run_in_venv(f'ops_rec_install_wheel "{new}"', env, tmp_path)
    assert upgraded.returncode == 0, upgraded.stderr
    assert "pip-target-" not in record
    assert _imported_ops_rec(interpreter, env)[0] == "new"


@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.skipif(shutil.which("bash") is None, reason="Bash required")  # type: ignore[misc]
@pytest.mark.parametrize("origin", ["target", "alias"])  # type: ignore[misc]
def test_ops_rec_upgrade_from_pip_with_an_external_cache(tmp_path: Path, origin: str) -> None:
    env, interpreter, site = _real_pip_env(tmp_path)
    old = _write_ops_rec_wheel(tmp_path / "ops_rec-1.0-py3-none-any.whl", "1.0", "old")
    new = _write_ops_rec_wheel(tmp_path / "ops_rec-2.0-py3-none-any.whl", "2.0", "new")
    env["PYTHONPYCACHEPREFIX"] = str(tmp_path / "cache")
    if origin == "target":
        _pip_install_wheel(interpreter, env, site, old)
    else:
        alias = tmp_path / "alias"
        alias.symlink_to(interpreter.parent.parent, target_is_directory=True)
        alias_python = alias / interpreter.parent.name / interpreter.name
        subprocess.run(
            [alias_python, "-m", "pip", "install", "--no-deps", old],
            env=env,
            capture_output=True,
            check=True,
            timeout=60,
        )
    del env["PYTHONPYCACHEPREFIX"]
    record = site / "ops_rec-1.0.dist-info/RECORD"
    original = record.read_bytes()
    # A matching filename under another site is still outside the backup.
    unrelated = tmp_path / "other/ops_rec" / f"__init__.{sys.implementation.cache_tag}.pyc"
    unrelated.parent.mkdir(parents=True)
    unrelated.write_bytes(b"unrelated")
    record.write_bytes(original + f"{os.path.relpath(unrelated, site)},,\n".encode())
    command = f'ops_rec_install_wheel "{new}"'
    rejected = _run_in_venv(command, env, tmp_path)
    assert rejected.returncode != 0 and "outside the installation backup" in rejected.stderr
    assert unrelated.read_bytes() == b"unrelated"
    record.write_bytes(original)
    upgraded = _run_in_venv(command, env, tmp_path)
    assert upgraded.returncode == 0, upgraded.stderr
    assert _imported_ops_rec(interpreter, env)[0] == "new"


@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.skipif(shutil.which("bash") is None, reason="Bash required")  # type: ignore[misc]
def test_ops_rec_refreshes_unchecked_external_bytecode_only_after_success(tmp_path: Path) -> None:
    env, interpreter, site = _real_pip_env(tmp_path)
    old = _write_ops_rec_wheel(tmp_path / "ops_rec-1.0-py3-none-any.whl", "1.0", "old")
    new = _write_ops_rec_wheel(tmp_path / "ops_rec-2.0-py3-none-any.whl", "2.0", "new")
    _pip_install_wheel(interpreter, env, site, old)
    env["PYTHONPYCACHEPREFIX"] = str(tmp_path / "cache")
    alias = tmp_path / "site-alias"
    alias.symlink_to(site, target_is_directory=True)
    env["PYTHONPATH"] = str(alias)
    compiled = _run_in_venv(
        "python3 -m compileall -q -f -o 0 -o 1 -o 2 --invalidation-mode=unchecked-hash "
        f'"{site}/ops_rec" "{alias}/ops_rec"',
        env,
        tmp_path,
    )
    assert compiled.returncode == 0, compiled.stderr
    command = f'ops_rec_install_wheel "{new}"'
    for verify, expected in (("false", "old"), ("true", "new")):
        result = _run_in_venv(f"{command} {verify}", env, tmp_path)
        if verify == "false":
            assert result.returncode != 0 and "Rolled back" in result.stdout
        else:
            assert result.returncode == 0, result.stderr
        for level in ("0", "1", "2"):
            imported = _run_in_venv(
                "python3 -c 'import ops_rec.nested.sub as sub, ops_rec; print(ops_rec.VALUE, sub.VALUE)'",
                dict(env, PYTHONOPTIMIZE=level, PYTHONPATH=str(alias if level == "1" else site)),
                tmp_path,
            )
            assert imported.returncode == 0, imported.stderr
            assert imported.stdout.strip() == f"{expected} {expected}"


@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.skipif(shutil.which("bash") is None, reason="Bash required")  # type: ignore[misc]
@pytest.mark.parametrize("upgrade", [False, True])  # type: ignore[misc]
def test_ops_rec_install_wheel_with_package_directory_override(
    tmp_path: Path, upgrade: bool
) -> None:
    env, interpreter, site = _real_pip_env(tmp_path)
    old = _write_ops_rec_wheel(
        tmp_path / "ops_rec-1.0-py3-none-manylinux_2_39_aarch64.whl", "1.0", "old"
    )
    new = _write_ops_rec_wheel(
        tmp_path / "ops_rec-2.0-py3-none-manylinux_2_39_aarch64.whl", "2.0", "new"
    )
    if upgrade:
        _pip_install_wheel(interpreter, env, site, old)
    env["OPS_REC_PKG_DIR"] = str(site / "ops_rec")
    upgraded = _run_in_venv(f'ops_rec_install_wheel "{new}"', env, tmp_path)
    assert upgraded.returncode == 0, upgraded.stderr
    assert _imported_ops_rec(interpreter, env) == ("new", str(site / "ops_rec/__init__.py"))
    assert not list(site.glob(".ops-rec-*"))


@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.skipif(shutil.which("bash") is None, reason="Bash required")  # type: ignore[misc]
@pytest.mark.parametrize("optimize", ["0", "1", "2"])  # type: ignore[misc]
def test_ops_rec_upgrade_accepts_only_the_single_modules_own_cache(
    tmp_path: Path, optimize: str
) -> None:
    env, interpreter, site = _real_pip_env(tmp_path)
    env.pop("PYTHONPYCACHEPREFIX", None)
    tag = "py3-none-manylinux_2_39_aarch64.whl"
    old = _write_ops_rec_wheel(tmp_path / f"ops_rec-1.0-{tag}", "1.0", "old", single_module=True)
    new = _write_ops_rec_wheel(tmp_path / f"ops_rec-2.0-{tag}", "2.0", "new")
    _pip_install_wheel(interpreter, dict(env, PYTHONOPTIMIZE=optimize), site, old)
    record = site / "ops_rec-1.0.dist-info/RECORD"
    original = record.read_bytes()
    assert b"__pycache__/ops_rec." in original
    # The cache directory is shared. Only ops_rec.py's generated entry is safe.
    other = f"__pycache__/ops_rec_support.{sys.implementation.cache_tag}.pyc"
    record.write_bytes(original + f"{other},,\n".encode())
    command = f'set -f; ops_rec_install_wheel "{new}"'
    rejected = _run_in_venv(command, env, tmp_path)
    assert rejected.returncode != 0 and other in rejected.stderr
    record.write_bytes(original)
    rolled_back = _run_in_venv(f"{command} false", env, tmp_path)
    assert rolled_back.returncode != 0 and "Rolled back" in rolled_back.stdout
    assert _imported_ops_rec(interpreter, env) == ("old", str(site / "ops_rec.py"))
    upgraded = _run_in_venv(command, env, tmp_path)
    assert upgraded.returncode == 0, upgraded.stderr
    assert _imported_ops_rec(interpreter, env) == ("new", str(site / "ops_rec/__init__.py"))


@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.skipif(shutil.which("bash") is None, reason="Bash required")  # type: ignore[misc]
@pytest.mark.parametrize("scenario", ["config", "rollback", "extra"])  # type: ignore[misc]
def test_ops_rec_upgrade_leaves_unrelated_distribution_intact(
    tmp_path: Path, scenario: str
) -> None:
    env, interpreter, site = _real_pip_env(tmp_path)
    tag = "py3-none-manylinux_2_39_aarch64.whl"
    old = _write_ops_rec_wheel(tmp_path / f"ops_rec-1.0-{tag}", "1.0", "old")
    new = _write_ops_rec_wheel(tmp_path / f"ops_rec-2.0-{tag}", "2.0", "new")
    helper = _write_ops_rec_wheel(
        tmp_path / f"helper_fixture-1.0-{tag}", "1.0", "original", package="helper_fixture"
    )
    for wheel in (old, helper):
        _pip_install_wheel(interpreter, env, site, wheel)
    requirements = tmp_path / "requirements.txt"
    requirements.write_text("helper-fixture==1.0\n", encoding="utf-8")
    env.update(PIP_NO_INDEX="1", PIP_FIND_LINKS=str(tmp_path))
    command = f'ops_rec_install_wheel "{new}"'
    if scenario == "config":
        config = tmp_path / "pip.conf"
        config.write_text(f"[uninstall]\nrequirement = {requirements}\n", encoding="utf-8")
        env["PIP_CONFIG_FILE"] = str(config)
    elif scenario == "rollback":
        env["PIP_REQUIREMENT"] = str(requirements)
        command += " false"
    else:
        # Even if pip leaves extra metadata, reject it before any uninstall.
        command = (
            "python3() { if [[ $1 == -m && $2 == pip ]]; then "
            "if [[ $3 == uninstall ]]; then touch uninstall-called; fi; "
            'if [[ $3 == install ]]; then command python3 "$@" || return 1; '
            'mkdir "${@: -2:1}/helper_fixture-2.0.dist-info"; return; fi; fi; '
            'command python3 "$@"; }; ' + command
        )
    result = _run_in_venv(command, env, tmp_path)
    if scenario == "config":
        assert result.returncode == 0, result.stderr
    else:
        assert result.returncode != 0
        if scenario == "rollback":
            assert "Rolled back" in result.stdout, result.stderr
        else:
            assert "unexpected staged entry" in result.stderr
            assert not (tmp_path / "uninstall-called").exists()
    assert _imported_ops_rec(interpreter, env)[0] == ("new" if scenario == "config" else "old")
    subprocess.run(
        [
            str(interpreter),
            "-c",
            "import helper_fixture, importlib.metadata as m; "
            "assert helper_fixture.VALUE == 'original' and m.version('helper-fixture') == '1.0'",
        ],
        env=env,
        check=True,
    )


@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.skipif(shutil.which("bash") is None, reason="Bash required")  # type: ignore[misc]
def test_install_ops_rec_rejects_invalid_override_without_socs(tmp_path: Path) -> None:
    _write_fake_ops_rec_runtime(tmp_path)
    env = _ops_rec_installer_env(tmp_path)
    checkout = _write_ops_rec_default_build(tmp_path)
    _write_ops_rec_adapter_wheel(tmp_path, ("atlas_a2",))
    env.update(
        OPS_REC_DIR=str(checkout),
        ASCEND_TOOLKIT_HOME=str(tmp_path / "toolkit"),
        TEST_ROOT=str(tmp_path),
        EXPECTED_SOCS="atlas_a2",
        SOC_VERSION="Ascend910B1",
        OPS_REC_REVISION=subprocess.check_output(
            ["git", "-C", str(checkout), "rev-parse", "HEAD"], text=True
        ).strip(),
    )
    installed = _install_built_in_wheel(tmp_path, env)
    assert installed.returncode == 0, installed.stderr
    (tmp_path / "built").unlink()
    env["OPS_REC_FORCE_BUILD_VER"] = "A22"
    for rejected in (
        _install_built_in_wheel(tmp_path, env),
        _run_in_venv("load_ops_rec_env", env, tmp_path),
    ):
        assert rejected.returncode != 0 and "names no chip variant" in rejected.stderr
    assert not (tmp_path / "built").exists()
    del env["OPS_REC_FORCE_BUILD_VER"]
    assert _run_in_venv("load_ops_rec_env", env, tmp_path).returncode == 0


def _assert_ops_rec_version(interpreter: Path, env: dict[str, str], version: str) -> None:
    result = subprocess.run(
        [
            str(interpreter),
            "-c",
            "import ops_rec, importlib.metadata as m; print(ops_rec.VALUE, m.version('ops-rec'))",
        ],
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
        check=True,
    )
    assert result.stdout.split() == [version, version]


@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.skipif(shutil.which("bash") is None, reason="Bash required")  # type: ignore[misc]
@pytest.mark.parametrize("rollback", [False, True])  # type: ignore[misc]
def test_ops_rec_pip_python_cannot_redirect_an_upgrade(tmp_path: Path, rollback: bool) -> None:
    env, interpreter, site = _real_pip_env(tmp_path / "active")
    other_env, other_python, other_site = _real_pip_env(tmp_path / "other")
    tag = "py3-none-manylinux_2_39_aarch64.whl"
    old = _write_ops_rec_wheel(tmp_path / f"ops_rec-1.0-{tag}", "1.0", "1.0")
    new = _write_ops_rec_wheel(tmp_path / f"ops_rec-2.0-{tag}", "2.0", "2.0")
    _pip_install_wheel(other_python, other_env, other_site, old)
    before = _ops_rec_tree(other_site)
    if rollback:
        _pip_install_wheel(interpreter, env, site, old)
    env["PIP_PYTHON"] = str(other_python)
    verify = "false" if rollback else "true"
    result = _run_in_venv(f'ops_rec_install_wheel "{new}" {verify}', env, tmp_path)
    if rollback:
        assert result.returncode != 0 and "Rolled back" in result.stdout, result.stderr
    else:
        assert result.returncode == 0, result.stderr
    assert _ops_rec_tree(other_site) == before
    _assert_ops_rec_version(other_python, other_env, "1.0")
    _assert_ops_rec_version(interpreter, env, "1.0" if rollback else "2.0")


@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.skipif(shutil.which("bash") is None, reason="Bash required")  # type: ignore[misc]
def test_ops_rec_upgrade_excludes_writers_until_rollback_finishes(tmp_path: Path) -> None:
    env, interpreter, site = _real_pip_env(tmp_path)
    old, first, second = [
        _write_ops_rec_wheel(tmp_path / f"ops_rec-{v}-py3-none-manylinux_2_39_aarch64.whl", v, v)
        for v in ("1.0", "2.0", "3.0")
    ]
    _pip_install_wheel(interpreter, env, site, old)
    helper = ROOT / "tools/npu/ops_rec_env.sh"
    ready = tmp_path / "verifying"
    command = (
        f'source "{helper}" && '
        "verify_first() { touch verifying; read -r -t 90 release; return 1; }; "
        f'ops_rec_install_wheel "{first}" verify_first'
    )
    upgrade = f'ops_rec_install_wheel "{second}"'
    with subprocess.Popen(
        ["bash", "-c", command],
        cwd=tmp_path,
        env=env,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    ) as writer:
        try:
            deadline = time.monotonic() + 60
            while not ready.exists() and writer.poll() is None and time.monotonic() < deadline:
                time.sleep(0.05)
            assert ready.exists()
            busy = _run_in_venv(upgrade, env, tmp_path)
            assert busy.returncode != 0 and "another ops-rec installation" in busy.stderr
            _assert_ops_rec_version(interpreter, env, "2.0")
        finally:
            output, _ = writer.communicate("release\n", timeout=60)
    assert writer.returncode != 0 and "Rolled back" in output, output
    _assert_ops_rec_version(interpreter, env, "1.0")
    retried = _run_in_venv(upgrade, env, tmp_path)
    assert retried.returncode == 0, retried.stderr
    _assert_ops_rec_version(interpreter, env, "3.0")
