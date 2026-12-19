# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
# mypy: disable-error-code="attr-defined,no-untyped-def,no-any-return,misc,arg-type,var-annotated,union-attr,return-value,func-returns-value,no-untyped-call,operator,index,valid-type,no-redef,has-type,type-arg"
from pathlib import Path

import pytest

pytest_plugins = ("tests.level_plugin",)

# The independent NPU suite has its own runtime, fixtures and pytest entry.
collect_ignore = ["ascend"]


# The former vendor-dependent implementation and its tests intentionally
# remain in this PR's tree for the later removal. They are not a second NPU
# test lane. Keep this transition exclusion separate from the native suite.
_DORMANT_NPU_FILES = {
    "constraints/test_backend_parity.py",
    "kernels/attention/test_merge_tnd_interleaved_pool.py",
    "v1/beam/test_beam_decision.py",
}


_NATIVE_NPU_FILES = {
    "benchmarks/beam_search/test_performance_npu.py",
    "platforms/test_ascend_startup_plan.py",
    "benchmarks/beam_search/test_recall_npu.py",
    "ci/test_npu_test_gate.py",
    "e2e/test_beam_diagnostics_npu.py",
    "e2e/test_beam_search_performance_npu.py",
    "e2e/test_beam_search_recall_npu.py",
    "e2e/test_dynamic_beam_npu.py",
    "e2e/test_engine_entrypoint_startup_npu.py",
    "e2e/test_onerec_public_api_npu.py",
    "e2e/test_onerec_sessions_npu.py",
    "e2e/test_run_offline_benchmark_npu.py",
}


def pytest_ignore_collect(collection_path: Path, config: pytest.Config) -> bool | None:
    base = Path(__file__).parent
    if collection_path.suffix != ".py" or not collection_path.is_relative_to(base):
        return None
    rel = collection_path.relative_to(base).as_posix()
    if rel in _NATIVE_NPU_FILES:
        return None
    name = collection_path.stem
    if rel in _DORMANT_NPU_FILES or (
        name.startswith("test_") and {"npu", "ascend"}.intersection(name.split("_"))
    ):
        return True
    return None


def _uses_dormant_npu_route(item: pytest.Item) -> bool:
    name = item.name.split("[", 1)[0]
    params = getattr(getattr(item, "callspec", None), "params", {})
    file = item.path.name
    if "npu_test" in item.keywords and "gpu_test" not in item.keywords:
        return item.path.relative_to(Path(__file__).parent).as_posix() not in _NATIVE_NPU_FILES
    if file == "test_runtime_versions.py":
        return name in {
            "test_environment_checks_ascend_runtime_on_npu",
            "test_rejects_wrong_ascend_version",
            "test_requires_ascend_distribution_on_npu",
            "test_ascend_environment_checks_active_triton_backend",
            "test_ascend_environment_rejects_overwritten_triton_namespace",
            "test_ascend_environment_rejects_wrong_triton_ascend_version",
            "test_npu_cli_rejects_unusable_fla",
        } or (
            name == "test_check_env_cli_uses_shared_runtime_checks"
            and params.get("device") == "npu"
        )
    if file == "test_beam_attention_platform_execution.py":
        return (
            name == "test_platform_dispatch_selects_exactly_one_execution_module"
            and params.get("expected") == "npu"
        )
    if file == "test_npu_test_gate.py":
        return name == "test_install_checks_callable_ops_before_and_after_build"
    return False


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption("--loops", action="store", default=1, type=int, help="number to test loops")
    parser.addoption("--run-slow", action="store_true", default=False, help="run slow tests")


# Marker registration lives in pyproject.toml so IDE test runners and
# `pytest --markers` see the same list. Only `slow`/`slow_test` skip themselves,
# matching the upstream convention that hardware markers are descriptive and
# selected with `-m` by the runner.
_SLOW_MARKERS = ("slow", "slow_test")
# Every test declares where it runs; see docs/contributing/ci/test_levels.md#platform-markers.
_TIER_MARKERS = ("cpu_test", "gpu_test", "npu_test", "mlu_test")


def _require_tier_markers(items: list[pytest.Item]) -> None:
    # Directory conftests under tests/kernels and tests/e2e add their defaults
    # before this hook runs, and pytest's own -m deselection runs after it, so
    # this sees every collected item.
    missing = sorted(
        {
            item.nodeid.split("::")[0]
            for item in items
            if not any(marker in item.keywords for marker in _TIER_MARKERS)
        }
    )
    if missing:
        raise pytest.UsageError(
            f"Test modules without a tier marker ({', '.join(_TIER_MARKERS)}); "
            "see docs/contributing/ci/test_levels.md#platform-markers:\n  " + "\n  ".join(missing)
        )


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    dormant = [item for item in items if _uses_dormant_npu_route(item)]
    if dormant:
        items[:] = [item for item in items if item not in dormant]
        config.hook.pytest_deselected(items=dormant)
    _require_tier_markers(items)
    if config.getoption("--run-slow"):
        return
    skip_slow = pytest.mark.skip(reason="need --run-slow option to run")
    for item in items:
        if any(marker in item.keywords for marker in _SLOW_MARKERS):
            item.add_marker(skip_slow)


@pytest.fixture  # type: ignore
def loops(request: pytest.FixtureRequest) -> int:
    return int(request.config.getoption("--loops"))
