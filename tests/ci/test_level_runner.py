# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Hardware-free checks of the level runner's subprocess and exit handling."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path, PurePosixPath
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

from tests.helpers.paths import REPO_ROOT
from tools.ci.inproc_test_selection import pytest_collection_modifyitems

pytestmark = pytest.mark.cpu_test

ROOT = REPO_ROOT
RUNNER = ROOT / "tools/ci/run_test_level.sh"
INPROC = "tests/kernels/test_dynamic_beam_model_gpu.py"


@pytest.mark.l1
class TestLevelRunner(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.directory = Path(self.temp.name)
        fake_python = self.directory / "python3"
        fake_python.write_text(
            "#!/usr/bin/env bash\n"
            'printf \'cwd=%s\\nmodel=%s\\npath=%s\\n\' "$PWD" "${ONEREC_MODEL-}" "${PYTHONPATH%%:*}" >> "$CALL_LOG"\n'
            'printf \'multiproc=%s\\n\' "${VLLM_ENABLE_V1_MULTIPROCESSING-unset}" >> "$CALL_LOG"\n'
            'printf \'selection=%s\\n\' "${VLLM_GR_INPROC_TEST_SELECTION-unset}" >> "$CALL_LOG"\n'
            'printf \'arg=%s\\n\' "$@" >> "$CALL_LOG"\n'
            "printf '%s\\n' END >> \"$CALL_LOG\"\n"
            'if [[ "$*" == *test_beam_search_recall_npu.py* ]]; then exit "$RECALL_EXIT"; fi\n'
            'if [[ ${VLLM_GR_INPROC_TEST_SELECTION-unset} == include ]]; then exit "$INPROC_EXIT"; fi\n'
            'exit "$MAIN_EXIT"\n',
            encoding="utf-8",
            newline="\n",
        )
        fake_python.chmod(0o755)

    def run_level(
        self,
        level: str,
        *,
        smoke: bool,
        main: int = 0,
        inproc: int = 0,
        device: str | None = None,
        exclude_migrated_gpu: bool = False,
        checkpoint: str | None = None,
        recall: int | None = None,
        full_recall: bool = False,
        pytest_args: tuple[str, ...] = (),
    ) -> tuple[subprocess.CompletedProcess[str], list[str]]:
        bash = os.environ.get("TEST_BASH") or shutil.which("bash")
        self.assertIsNotNone(bash)
        assert bash is not None
        log = self.directory / "calls.log"
        env = {
            **os.environ,
            "PATH": f"{self.directory}{os.pathsep}{os.environ['PATH']}",
            "TMPDIR": str(self.directory),
            "CALL_LOG": str(log),
            "MAIN_EXIT": str(main),
            "INPROC_EXIT": str(inproc),
            "RECALL_EXIT": str(main if recall is None else recall),
        }
        env.pop("VLLM_ENABLE_V1_MULTIPROCESSING", None)
        env.pop("VLLM_GR_TARGET_DEVICE", None)
        env.pop("VLLM_GR_EXCLUDE_MIGRATED_GPU_TESTS", None)
        env.pop("V1_FULL_RECALL_OUTPUT_DIR", None)
        env.pop("ONEREC_MODEL", None)
        env.pop("V1_RECALL_OUTPUT_DIR", None)
        if recall is not None:
            env["V1_RECALL_OUTPUT_DIR"] = str(self.directory / "recall")
        if full_recall:
            env["V1_FULL_RECALL_OUTPUT_DIR"] = str(self.directory / "recall")
        if checkpoint is not None:
            env["ONEREC_MODEL"] = checkpoint
        if exclude_migrated_gpu:
            env["VLLM_GR_EXCLUDE_MIGRATED_GPU_TESTS"] = "1"
        if device is not None:
            env["VLLM_GR_TARGET_DEVICE"] = device
        if smoke:
            env["VLLM_GR_RUN_MODEL_SMOKE"] = "1"
        else:
            env.pop("VLLM_GR_RUN_MODEL_SMOKE", None)
        result = subprocess.run(
            [bash, str(RUNNER), level, "-k", "chosen", *pytest_args],
            cwd=ROOT,
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        calls = log.read_text(encoding="utf-8").strip().split("END\n") if log.exists() else []
        return result, calls

    def test_smoke_splits_in_process_tests_and_preserves_options(self) -> None:
        result, calls = self.run_level("l4", smoke=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(len(calls), 2)
        self.assertIn("multiproc=unset", calls[0])
        self.assertIn("selection=exclude", calls[0])
        self.assertIn("multiproc=0", calls[1])
        self.assertIn("selection=include", calls[1])
        for call in calls:
            self.assertIn("arg=l4", call)
            self.assertIn("arg=-k\narg=chosen", call)
            self.assertIn("arg=tools.ci.inproc_test_selection", call)
            self.assertIn("arg=tests", call)

    def test_without_smoke_runs_once_in_original_environment(self) -> None:
        result, calls = self.run_level("pr", smoke=False)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(len(calls), 1)
        self.assertIn("multiproc=unset", calls[0])
        self.assertIn("arg=l1 or l2", calls[0])

    def test_npu_l4_uses_root_system_tests(self) -> None:
        result, calls = self.run_level("l4", smoke=False, device="npu")
        self.assertEqual(result.returncode, 0, result.stderr)
        (call,) = calls
        self.assertNotIn("tests/ascend", call)
        self.assertIn("arg=--run-slow", call)
        self.assertIn("arg=-k\narg=chosen", call)
        for name in (
            "test_beam_search_recall_npu",
            "test_onerec_video_benchmark",
            "test_onerec_public_api_npu",
            "test_dynamic_beam_npu",
        ):
            self.assertIn(f"arg=tests/e2e/{name}.py", call)

    def test_full_recall_l5_requires_cuda_or_npu_before_running_pytest(self) -> None:
        for device in (None, "cpu", "mlu"):
            with self.subTest(device=device):
                result, calls = self.run_level("l5", smoke=False, device=device, full_recall=True)
                self.assertEqual(result.returncode, 2, result.stderr)
                self.assertIn("VLLM_GR_TARGET_DEVICE", result.stderr)
                self.assertEqual(calls, [])

    def test_full_recall_l5_fails_when_no_test_matches(self) -> None:
        for device in ("cuda", "npu"):
            with self.subTest(device=device):
                result, _ = self.run_level(
                    "l5", smoke=False, device=device, full_recall=True, main=5
                )
                self.assertEqual(result.returncode, 5, result.stderr)

    def test_full_recall_l5_can_collect_both_devices(self) -> None:
        result, calls = self.run_level(
            "l5", smoke=False, full_recall=True, pytest_args=("--collect-only",)
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        (call,) = calls
        self.assertIn("arg=-m\narg=l5\n", call)
        self.assertIn("arg=--collect-only", call)

    def test_cuda_l5_excludes_npu_recall(self) -> None:
        result, calls = self.run_level("l5", smoke=False, device="cuda", full_recall=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        (call,) = calls
        self.assertIn("arg=(l5) and", call)
        self.assertIn("or gpu_test", call)
        self.assertNotIn("or npu_test", call)

    def test_npu_l5_uses_root_full_recall_test(self) -> None:
        result, calls = self.run_level("l5", smoke=False, device="npu", full_recall=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        (call,) = calls
        self.assertNotIn("tests/ascend", call)
        self.assertIn("arg=tests/e2e/test_beam_search_recall_full_npu.py", call)
        self.assertIn("arg=--run-slow", call)
        self.assertIn("arg=--strict-test-levels", call)
        self.assertIn("arg=(l5) and", call)
        self.assertIn("or npu_test", call)
        self.assertIn("arg=-k\narg=chosen", call)

    def test_npu_recall_uses_root_config_once_per_level(self) -> None:
        for level in ("l2", "l3", "l4"):
            with self.subTest(level=level):
                (self.directory / "calls.log").unlink(missing_ok=True)
                result, calls = self.run_level(level, smoke=False, device="npu", recall=0)
                self.assertEqual(result.returncode, 0, result.stderr)
                if level != "l4":
                    self.assertIn("arg=tests/ascend/pytest.ini", calls.pop(0))
                (call,) = calls
                self.assertNotIn("arg=-c\n", call)
                self.assertIn("arg=--run-slow", call)
                self.assertIn("arg=--strict-test-levels", call)
                self.assertIn(f"arg=-m\narg=({level}) and ", call)
                self.assertIn("or npu_test)", call)
                self.assertIn("arg=tests/e2e/test_beam_search_recall_npu.py", call)
                self.assertIn("arg=-k\narg=chosen", call)

    def test_npu_pr_aliases_propagate_l2_recall_failure(self) -> None:
        for level in ("pr", "pr-device"):
            with self.subTest(level=level):
                (self.directory / "calls.log").unlink(missing_ok=True)
                result, calls = self.run_level(level, smoke=False, device="npu", recall=1)
                self.assertEqual(result.returncode, 1, result.stderr)
                source, recall = calls
                self.assertIn("arg=tests/ascend/pytest.ini", source)
                self.assertNotIn("test_beam_search_recall_npu.py", source)
                self.assertIn("arg=tests/e2e/test_beam_search_recall_npu.py", recall)
                self.assertIn("l2", recall)
                self.assertIn("arg=--run-slow", recall)

    def test_npu_l1_skips_recall_even_when_enabled(self) -> None:
        result, calls = self.run_level("l1", smoke=False, device="npu", recall=1)
        self.assertEqual(result.returncode, 0, result.stderr)
        (source,) = calls
        self.assertIn("arg=tests/ascend/pytest.ini", source)

    def test_npu_recall_opt_in_and_filtered_suites(self) -> None:
        for main, recall, expected, count in [
            (0, None, 0, 1),
            (1, 0, 1, 1),
            (0, 1, 1, 2),
            (5, 0, 0, 2),
            (0, 5, 0, 2),
            (5, 5, 5, 2),
        ]:
            with self.subTest(main=main, recall=recall):
                (self.directory / "calls.log").unlink(missing_ok=True)
                result, calls = self.run_level(
                    "l2", smoke=False, device="npu", main=main, recall=recall
                )
                self.assertEqual(result.returncode, expected, result.stderr)
                self.assertEqual(len(calls), count)

    def test_npu_l3_isolates_installed_tests_and_preserves_checkpoint(self) -> None:
        result, calls = self.run_level(
            "l3", smoke=False, device="npu", checkpoint="./tests/ascend", recall=0
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        source, recall, build, install, wheel = calls
        self.assertIn("arg=--ignore=tests/ascend/test_installed_gr_runtime.py", source)
        self.assertIn("arg=tests/e2e/test_beam_search_recall_npu.py", recall)
        self.assertNotIn("arg=tests/ascend/pytest.ini", recall)
        self.assertIn("arg=pip\narg=wheel", build)
        self.assertIn("arg=pip\narg=install", install)
        # Compare paths in the shell's namespace, including under Git Bash.
        root = PurePosixPath(source.splitlines()[0].removeprefix("cwd="))
        workdir = PurePosixPath(wheel.splitlines()[0].removeprefix("cwd="))
        self.assertNotEqual(workdir, root)
        self.assertIn(f"model={root / 'tests/ascend'}\n", wheel)
        self.assertIn(f"path={workdir / 'site'}\n", wheel)
        self.assertIn("arg=-o\narg=pythonpath=\n", wheel)
        self.assertIn(f"arg={root / 'tests/ascend/test_installed_gr_runtime.py'}", wheel)
        self.assertIn("arg=-k\narg=chosen", wheel)

    def test_platform_selection_combines_levels_and_device_markers(self) -> None:
        sample = self.directory / "test_matrix.py"
        sample.write_text(
            "import pytest\n"
            "@pytest.mark.l1\n@pytest.mark.cpu_test\ndef test_cpu(): pass\n"
            "@pytest.mark.l1\n@pytest.mark.gpu_test\ndef test_gpu(): pass\n"
            "@pytest.mark.l1\n@pytest.mark.npu_test\ndef test_npu(): pass\n"
            "@pytest.mark.l1\n@pytest.mark.mlu_test\ndef test_mlu(): pass\n"
            "@pytest.mark.l1\n@pytest.mark.gpu_test\n@pytest.mark.npu_test\ndef test_both(): pass\n"
            "@pytest.mark.l1\n@pytest.mark.cpu_test\n@pytest.mark.gpu_test\ndef test_cpu_gpu(): pass\n"
            "@pytest.mark.l1\n@pytest.mark.cpu_test\n@pytest.mark.mlu_test\ndef test_cpu_mlu(): pass\n"
            "@pytest.mark.l2\n@pytest.mark.cpu_test\ndef test_l2_cpu(): pass\n"
            "@pytest.mark.l2\n@pytest.mark.gpu_test\ndef test_l2_gpu(): pass\n"
            "@pytest.mark.l2\n@pytest.mark.npu_test\ndef test_l2_npu(): pass\n"
            "@pytest.mark.l2\n@pytest.mark.mlu_test\ndef test_l2_mlu(): pass\n"
            "@pytest.mark.l3\n@pytest.mark.cpu_test\ndef test_l3(): pass\n"
            "@pytest.mark.l3\n@pytest.mark.gpu_test\ndef test_l3_gpu(): pass\n"
            "@pytest.mark.l3\n@pytest.mark.gpu_test\n@pytest.mark.npu_test\ndef test_l3_both(): pass\n"
            "@pytest.mark.l4\n@pytest.mark.gpu_test\ndef test_l4_gpu(): pass\n",
            encoding="utf-8",
        )
        expected = {
            ("l1", "cpu", False): {"test_cpu"},
            ("l1", "cuda", False): {"test_cpu", "test_gpu", "test_both", "test_cpu_gpu"},
            ("l1", "npu", False): {"test_cpu", "test_npu", "test_both"},
            ("l1", "mlu", False): {"test_cpu", "test_mlu", "test_cpu_mlu"},
            ("pr-device", "cpu", False): {"test_l2_cpu"},
            ("pr-device", "mlu", False): {"test_mlu", "test_cpu_mlu", "test_l2_cpu", "test_l2_mlu"},
            ("pr-device", "cuda", False): {
                "test_gpu",
                "test_both",
                "test_cpu_gpu",
                "test_l2_cpu",
                "test_l2_gpu",
            },
            ("pr-device", "npu", False): {"test_npu", "test_both", "test_l2_cpu", "test_l2_npu"},
            ("pr-device", "cuda", True): {"test_gpu", "test_both", "test_cpu_gpu", "test_l2_cpu"},
            ("pr-device", "npu", True): {"test_npu", "test_both", "test_l2_cpu", "test_l2_npu"},
            ("l3", "cuda", True): {"test_l3"},
            ("l3", "npu", True): {"test_l3", "test_l3_both"},
            ("l4", "cuda", True): {"test_l4_gpu"},
        }
        for (level, device, exclude_gpu), names in expected.items():
            with self.subTest(level=level, device=device, exclude_gpu=exclude_gpu):
                (self.directory / "calls.log").unlink(missing_ok=True)
                result, calls = self.run_level(
                    level, smoke=False, device=device, exclude_migrated_gpu=exclude_gpu
                )
                self.assertEqual(result.returncode, 0, result.stderr)
                args = calls[0].splitlines()
                if device == "npu":
                    self.assertIn("arg=tests/ascend", args)
                    self.assertIn("arg=tests/ascend/pytest.ini", args)
                    self.assertNotIn("arg=tests", args)
                marker_index = max(i for i, arg in enumerate(args) if arg == "arg=-m")
                expression = args[marker_index + 1].removeprefix("arg=")
                env = {**os.environ, "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1"}
                env.pop("PYTEST_ADDOPTS", None)
                collected = subprocess.run(
                    [
                        sys.executable,
                        "-m",
                        "pytest",
                        "--collect-only",
                        "-q",
                        "-m",
                        expression,
                        str(sample),
                    ],
                    cwd=self.directory,
                    env=env,
                    capture_output=True,
                    text=True,
                    check=False,
                )
                self.assertEqual(collected.returncode, 0, collected.stdout + collected.stderr)
                selected = {
                    line.rsplit("::", 1)[-1]
                    for line in collected.stdout.splitlines()
                    if "::test_" in line
                }
                self.assertEqual(selected, names)

        (self.directory / "calls.log").unlink(missing_ok=True)
        result, calls = self.run_level("l1", smoke=False, device="unknown")
        self.assertEqual(result.returncode, 2)
        self.assertEqual(calls, [])

    def test_explicit_mlu_marker_does_not_pick_up_the_cuda_default(self) -> None:
        from tests.e2e import conftest as e2e
        from tests.kernels import conftest as kernels

        for conftest in (e2e, kernels):
            assert conftest.__file__ is not None
            path = Path(conftest.__file__).with_name("test_example.py")
            explicit = SimpleNamespace(path=path, keywords={"mlu_test": True}, add_marker=Mock())
            implicit = SimpleNamespace(path=path, keywords={}, add_marker=Mock())
            conftest.pytest_collection_modifyitems([explicit, implicit])
            explicit.add_marker.assert_not_called()
            implicit.add_marker.assert_called_once_with(pytest.mark.gpu_test)

    def test_failure_and_empty_selection_handling(self) -> None:
        for main, isolated, expected, call_count in [
            (1, 0, 1, 1),
            (0, 1, 1, 2),
            (5, 0, 0, 2),
            (0, 5, 0, 2),
            (5, 5, 5, 2),
        ]:
            with self.subTest(main=main, isolated=isolated):
                log = self.directory / "calls.log"
                log.unlink(missing_ok=True)
                result, calls = self.run_level("l4", smoke=True, main=main, inproc=isolated)
                self.assertEqual(result.returncode, expected, result.stderr)
                self.assertEqual(len(calls), call_count)

    def test_empty_l5_remains_a_warning(self) -> None:
        result, calls = self.run_level("l5", smoke=True, main=5, inproc=5)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("No L5 tests are currently collected", result.stdout)
        self.assertEqual(len(calls), 2)

    def test_collection_partitions_all_parameters_without_duplicates(self) -> None:
        source = [
            SimpleNamespace(nodeid=f"{INPROC}::test_example[one]"),
            SimpleNamespace(nodeid=f"{INPROC}::test_example[two]"),
            SimpleNamespace(nodeid="tests/test_other.py::test_example"),
        ]
        outputs = []
        for selection in ("exclude", "include"):
            items = source.copy()
            removed = []
            config = SimpleNamespace(
                hook=SimpleNamespace(pytest_deselected=lambda *, items: removed.extend(items))
            )
            with patch.dict(os.environ, VLLM_GR_INPROC_TEST_SELECTION=selection):
                pytest_collection_modifyitems(config, items)
            self.assertEqual(len(items) + len(removed), len(source))
            outputs.append(items)
        self.assertEqual(outputs[0], source[2:])
        self.assertEqual(outputs[1], source[:2])


if __name__ == "__main__":
    unittest.main()
