# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Host contract tests that drive the real ops-rec adapter with recording packets."""

from __future__ import annotations

import builtins
import logging
import os
import subprocess
import sys
import threading
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any
from unittest.mock import Mock

import pytest
import torch

from vllm_ascend_native.ops.xllm import loader as xllm
from vllm_ascend_native.ops.xllm import ops_rec_loader as loader

pytestmark = [pytest.mark.l1, pytest.mark.cpu_test]

# Every schema spelling that the pinned ops-rec Torch plugins register.
REGISTERED_NAMES = (
    "cache_unshared_kv",
    "x_attention",
    "select_unshared_kv",
    "beam_search_group",
    "onerec_final_beam_select",
    "beam_search_rec_final_select",
    "rec_constrained_top_k",
    "rec_constrained_topk",
)

# Operators whose ops-rec schema keeps the historical argument order:
# public name, registered spelling the resolver prefers, argument count.
FORWARDED_OPERATORS = (
    ("cache_unshared_kv", "cache_unshared_kv", 6),
    ("beam_search_group", "beam_search_group", 6),
    ("beam_search_rec_final_select", "onerec_final_beam_select", 6),
    ("rec_constrained_topk", "rec_constrained_top_k", 13),
)

# Renamed operators: public name, canonical spelling, legacy spelling.
RENAMED_OPERATORS = (
    ("beam_search_rec_final_select", "onerec_final_beam_select", "beam_search_rec_final_select"),
    ("rec_constrained_topk", "rec_constrained_top_k", "rec_constrained_topk"),
)

# Historical (call site) argument names of the two operators with a different schema.
X_ATTENTION_ARGUMENTS = (
    "query",
    "shared_key_block",
    "shared_value_block",
    "unshared_key_block",
    "unshared_value_block",
    "shared_block_tables",
    "unshared_block_tables",
    "shared_kv_lens",
    "decode_step",
    "scale_value",
)
SELECT_UNSHARED_KV_ARGUMENTS = (
    "beam_index",
    "block_table",
    "group_token_num",
    "decode_step",
    "beam_size",
    "layer_num",
)


class Packet:
    """Stand-in for one ``torch.ops.ops_rec`` packet that records every call."""

    def __init__(self, effect: Callable[..., Any] | None = None) -> None:
        self.calls: list[tuple[tuple[Any, ...], dict[str, Any]]] = []
        self.effect = effect
        self.result: Any = object()

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        self.calls.append((args, kwargs))
        return self.effect(*args, **kwargs) if self.effect else self.result


@pytest.fixture(autouse=True)  # type: ignore[misc]
def _isolated_loader() -> Iterator[None]:
    """Keep the one-shot probe state local to each case."""
    loader.reset()
    yield
    loader.reset()


@pytest.fixture  # type: ignore[misc]
def ops_rec(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Iterator[SimpleNamespace]:
    """Install a fake ``ops_rec`` wheel and stub its ``torch.ops.ops_rec`` packets."""
    wheel = ModuleType("ops_rec")
    wheel.__file__ = str(tmp_path / "ops_rec" / "__init__.py")
    # The OPP path was exported before the import, so no lazy-import warning fires.
    monkeypatch.setenv("ASCEND_CUSTOM_OPP_PATH", "/opt/ascend/opp/vendors/ops_rec")
    monkeypatch.setitem(sys.modules, "ops_rec", wheel)
    namespace = SimpleNamespace()
    for name in REGISTERED_NAMES:
        setattr(namespace, name, Packet())
    monkeypatch.setattr(torch.ops, "ops_rec", namespace, raising=False)
    yield SimpleNamespace(namespace=namespace, wheel=wheel)


def test_cache_unshared_kv_updates_the_callers_pool_in_place(ops_rec: SimpleNamespace) -> None:
    def cache(
        x_key_block: list[Any],
        x_value_block: list[Any],
        curr_key: Any,
        curr_value: Any,
        block_table: Any,
        decode_step: Any,
    ) -> tuple[list[Any], list[Any]]:
        x_key_block.append(curr_key)
        x_value_block.append(curr_value)
        return x_key_block, x_value_block

    packet = Packet(cache)
    ops_rec.namespace.cache_unshared_kv = packet
    key_pool: list[Any] = []
    value_pool: list[Any] = []
    curr_key, curr_value, block_table, decode_step = (object() for _ in range(4))

    returned = xllm.require_ops("cache_unshared_kv").cache_unshared_kv(
        key_pool, value_pool, curr_key, curr_value, block_table, decode_step
    )

    assert returned == ([curr_key], [curr_value])
    assert returned[0] is key_pool
    assert returned[1] is value_pool
    assert packet.calls == [
        ((key_pool, value_pool, curr_key, curr_value, block_table, decode_step), {})
    ]


def test_x_attention_passes_block_tables_in_ops_rec_order(ops_rec: SimpleNamespace) -> None:
    sentinels = SimpleNamespace(**{name: object() for name in X_ATTENTION_ARGUMENTS})
    packet = ops_rec.namespace.x_attention

    result = xllm.require_ops("x_attention").x_attention(
        query=sentinels.query,
        shared_key_block=sentinels.shared_key_block,
        shared_value_block=sentinels.shared_value_block,
        unshared_key_block=sentinels.unshared_key_block,
        unshared_value_block=sentinels.unshared_value_block,
        shared_block_tables=sentinels.shared_block_tables,
        unshared_block_tables=sentinels.unshared_block_tables,
        shared_kv_lens=sentinels.shared_kv_lens,
        decode_step=sentinels.decode_step,
        scale_value=sentinels.scale_value,
    )

    assert result is packet.result
    # ops-rec takes the unshared block table before the shared one.
    assert packet.calls == [
        (
            (
                sentinels.query,
                sentinels.shared_key_block,
                sentinels.shared_value_block,
                sentinels.unshared_key_block,
                sentinels.unshared_value_block,
                sentinels.unshared_block_tables,
                sentinels.shared_kv_lens,
                sentinels.decode_step,
                sentinels.shared_block_tables,
                sentinels.scale_value,
            ),
            {},
        )
    ]


def test_select_unshared_kv_passes_layer_pools_after_the_block_table(
    ops_rec: SimpleNamespace,
) -> None:
    sentinels = SimpleNamespace(**{name: object() for name in SELECT_UNSHARED_KV_ARGUMENTS})
    key_blocks = (object(), object())
    value_blocks = (object(), object())
    packet = ops_rec.namespace.select_unshared_kv

    result = xllm.require_ops("select_unshared_kv").select_unshared_kv(
        beam_index=sentinels.beam_index,
        key_blocks=key_blocks,
        value_blocks=value_blocks,
        block_table=sentinels.block_table,
        group_token_num=sentinels.group_token_num,
        decode_step=sentinels.decode_step,
        beam_size=sentinels.beam_size,
        layer_num=sentinels.layer_num,
    )

    assert result is None
    assert packet.calls == [
        (
            (
                sentinels.beam_index,
                sentinels.block_table,
                list(key_blocks),
                list(value_blocks),
                sentinels.group_token_num,
                sentinels.decode_step,
                sentinels.beam_size,
                sentinels.layer_num,
            ),
            {},
        )
    ]


@pytest.mark.parametrize(("name", "registered", "argc"), FORWARDED_OPERATORS)  # type: ignore[misc]
def test_matching_schema_forwards_arguments_and_result_unchanged(
    ops_rec: SimpleNamespace, name: str, registered: str, argc: int
) -> None:
    args = tuple(object() for _ in range(argc))
    packet = getattr(ops_rec.namespace, registered)
    ops = xllm.require_ops(name)

    assert getattr(ops, name)(*args) is packet.result
    assert packet.calls == [(args, {})]


@pytest.mark.parametrize(("public", "canonical", "legacy"), RENAMED_OPERATORS)  # type: ignore[misc]
@pytest.mark.parametrize("registered", ["canonical", "legacy", "both"])  # type: ignore[misc]
def test_resolves_canonical_and_legacy_spellings(
    ops_rec: SimpleNamespace, public: str, canonical: str, legacy: str, registered: str
) -> None:
    keep = {"canonical": (canonical,), "legacy": (legacy,), "both": (canonical, legacy)}[registered]
    for candidate in (canonical, legacy):
        if candidate not in keep:
            delattr(ops_rec.namespace, candidate)
    args = tuple(object() for _ in range(6))

    getattr(xllm.require_ops(public), public)(*args)

    # The canonical spelling wins whenever the wheel registers it.
    expected = canonical if canonical in keep else legacy
    for candidate in (canonical, legacy):
        if candidate in keep:
            assert getattr(ops_rec.namespace, candidate).calls == (
                [(args, {})] if candidate == expected else []
            )


def test_missing_registration_is_reported_per_operator(ops_rec: SimpleNamespace) -> None:
    delattr(ops_rec.namespace, "rec_constrained_top_k")
    delattr(ops_rec.namespace, "rec_constrained_topk")
    ops = xllm.require_ops("x_attention")

    assert xllm.has_op("x_attention")
    assert not xllm.has_op("rec_constrained_topk")
    assert getattr(ops, "rec_constrained_topk", None) is None
    with pytest.raises(AttributeError, match="rec_constrained_topk"):
        getattr(ops, "rec_constrained_topk")
    with pytest.raises(RuntimeError, match="does not register rec_constrained_topk"):
        xllm.require_ops("rec_constrained_topk")


def test_unknown_operator_is_not_an_attribute(ops_rec: SimpleNamespace) -> None:
    ops = xllm.require_ops("x_attention")

    assert not xllm.has_op("missing_op")
    assert getattr(ops, "missing_op", None) is None
    with pytest.raises(AttributeError, match="missing_op"):
        getattr(ops, "missing_op")


def test_incomplete_namespace_reports_the_imported_package(ops_rec: SimpleNamespace) -> None:
    delattr(ops_rec.namespace, "cache_unshared_kv")

    assert xllm.custom_ops() is None
    assert "torch.ops.ops_rec is incomplete" in xllm.reason()
    assert ops_rec.wheel.__file__ in xllm.reason()
    with pytest.raises(RuntimeError, match="torch.ops.ops_rec is incomplete"):
        xllm.require_ops("x_attention")


@pytest.mark.parametrize("disabled", ["", "0", "false", " NO ", "Off"])  # type: ignore[misc]
def test_trace_logs_the_first_call_not_the_lookup(
    ops_rec: SimpleNamespace, monkeypatch: pytest.MonkeyPatch, disabled: str
) -> None:
    logger = Mock()
    # The inherited level decides whether the lookup raises it; WARNING drops
    # the trace lines by default.
    logger.getEffectiveLevel.return_value = logging.WARNING
    monkeypatch.setattr(loader, "_LOGGER", logger)
    packet = ops_rec.namespace.rec_constrained_top_k
    ops = xllm.require_ops("rec_constrained_topk")

    # Without the switch, and with a value that only states it is off, a lookup
    # hands out the packet itself.
    monkeypatch.delenv("VLLM_GR_OPS_REC_TRACE", raising=False)
    assert ops.rec_constrained_topk is packet
    monkeypatch.setenv("VLLM_GR_OPS_REC_TRACE", disabled)
    assert ops.rec_constrained_topk is packet

    # A constrained-decoding backend resolves the operator once and keeps the
    # callable, so the trace has to wait for a call instead of the lookup. The
    # switch can be set after the import; the logger level follows the lookup.
    monkeypatch.setenv("VLLM_GR_OPS_REC_TRACE", "1")
    traced = ops.rec_constrained_topk
    logger.setLevel.assert_called_once_with(logging.INFO)
    logger.info.assert_not_called()

    args = (object(),) * 13
    assert traced(*args) is packet.result
    assert traced(*args) is packet.result

    assert packet.calls == [(args, {}), (args, {})]
    logger.info.assert_called_once_with(
        "ops-rec dispatch -> torch.ops.ops_rec.%s", "rec_constrained_top_k"
    )


@pytest.mark.parametrize("single_module", [False, True])  # type: ignore[misc]
@pytest.mark.parametrize("with_path", [True, False])  # type: ignore[misc]
def test_lazy_import_warning_recommends_the_gr_environment_helper(
    ops_rec: SimpleNamespace,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    single_module: bool,
    with_path: bool,
) -> None:
    logger = Mock()
    monkeypatch.setattr(loader, "_LOGGER", logger)
    # The OPP path was not exported before the import, so the warning fires.
    monkeypatch.delenv("ASCEND_CUSTOM_OPP_PATH", raising=False)
    site_packages = tmp_path / "site-packages"
    package = (
        site_packages / "ops_rec.py" if single_module else site_packages / "ops_rec" / "__init__.py"
    )
    ops_rec.wheel.__file__ = str(package) if with_path else None

    # The first call must publish the facade even when the package has no path.
    assert xllm.custom_ops() is xllm.custom_ops()
    assert xllm.reason() == ""

    logger.warning.assert_called_once()
    # The logger formats the message with its arguments, as vLLM's logger does.
    template, *arguments = logger.warning.call_args.args
    message = template % tuple(arguments)
    assert "ops-rec was imported lazily" in message
    assert "source tools/npu/ops_rec_env.sh && load_ops_rec_env" in message
    assert "env_setup.sh" not in message
    if with_path:
        assert str(package) in message


def test_import_failure_keeps_the_library_name_in_the_diagnostic(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    (tmp_path / "ops_rec.py").write_text(
        "import ctypes\nctypes.CDLL('libops_rec_contract_missing.so')\n", encoding="utf-8"
    )
    monkeypatch.delitem(sys.modules, "ops_rec", raising=False)
    monkeypatch.syspath_prepend(str(tmp_path))

    assert xllm.custom_ops() is None
    assert not xllm.has_op("x_attention")
    with pytest.raises(RuntimeError, match="libops_rec_contract_missing.so") as caught:
        xllm.require_ops("x_attention")
    assert "requires the ops-rec operator wheel" in str(caught.value)


def test_concurrent_callers_share_the_first_import_result(
    monkeypatch: pytest.MonkeyPatch, ops_rec: SimpleNamespace
) -> None:
    started, resume = threading.Event(), threading.Event()
    real_import = builtins.__import__

    def slow_import(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == "ops_rec":
            started.set()
            assert resume.wait(10)
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", slow_import)
    with ThreadPoolExecutor(2) as pool:
        first = pool.submit(xllm.require_ops, *xllm.REQUIRED_OPS)
        assert started.wait(5)
        # This caller arrives while the first import is still paused; it must
        # wait for that import instead of reporting a missing dependency.
        second = pool.submit(xllm.require_ops, *xllm.REQUIRED_OPS)
        resume.set()
        assert first.result() is second.result()
    assert xllm.reason() == ""


def test_a_failed_registration_probe_publishes_no_facade(
    monkeypatch: pytest.MonkeyPatch, ops_rec: SimpleNamespace
) -> None:
    # An unexpected error in the probe leaves no facade to hand out, and every
    # later caller sees the same diagnostic instead of "not probed yet".
    probe = Mock(side_effect=RuntimeError("registration probe failed"))
    monkeypatch.setattr(loader, "_resolve", probe)
    reason = "probing ops_rec failed: RuntimeError('registration probe failed')"
    assert xllm.custom_ops() is None
    assert xllm.reason().startswith(reason)
    assert xllm.custom_ops() is None
    assert xllm.reason().startswith(reason)
    with pytest.raises(RuntimeError, match="requires the ops-rec operator wheel"):
        xllm.require_ops("x_attention")


def test_concurrent_callers_share_a_failed_probe(
    monkeypatch: pytest.MonkeyPatch, ops_rec: SimpleNamespace
) -> None:
    started, resume = threading.Event(), threading.Event()

    def failing_probe(name: str) -> Any:
        started.set()
        assert resume.wait(10)
        raise RuntimeError("registration probe failed")

    # The lock reports a second caller that waits for the probe the first one
    # runs, so the waiter is known to have arrived before the probe fails.
    lock = threading.RLock()

    class ObservedLock:
        contended = threading.Event()

        def __enter__(self) -> "ObservedLock":
            if started.is_set():
                self.contended.set()
            lock.acquire()
            return self

        def __exit__(self, *exc: object) -> None:
            lock.release()

    observed = ObservedLock()
    probe = Mock(side_effect=failing_probe)
    monkeypatch.setattr(loader, "_resolve", probe)
    monkeypatch.setattr(loader, "_PROBE_LOCK", observed)
    with ThreadPoolExecutor(2) as pool:
        first = pool.submit(xllm.custom_ops)
        assert started.wait(5)
        second = pool.submit(xllm.custom_ops)
        assert observed.contended.wait(5)
        resume.set()
        # The waiter sees the recorded failure, never an intermediate result.
        assert first.result() is None
        assert second.result() is None
    assert probe.call_count == 1
    assert xllm.reason().startswith(
        "probing ops_rec failed: RuntimeError('registration probe failed')"
    )


# A child process applies vLLM's default logging configuration and imports a
# stand-in ops_rec package that registers its operators with Torch, as the
# wheel does; the trace of the real adapter must then reach the configured
# handler.
TRACED_OPS_REC = """\
import torch

# The wheel registers its operators with Torch at import.
library = torch.library.Library("ops_rec", "DEF")
for name in ("cache_unshared_kv", "rec_constrained_top_k"):
    library.define(f"{name}(Tensor x) -> Tensor")
    library.impl(name, lambda x: x, "CPU")
"""
TRACED_CHILD = """\
import torch
from vllm import logger as vllm_logger

# The configuration that vLLM's configure_logging() applies from its defaults.
# A plain dictConfig() of the dictionary is not complete: its format reads a
# field that vLLM's log record factory adds.
vllm_logger._configure_vllm_root_logger()

from vllm_ascend_native.ops.xllm import loader as xllm

operator = xllm.custom_ops().rec_constrained_topk
operator(torch.zeros(1))
operator(torch.zeros(1))
"""


def test_dispatch_trace_reaches_the_configured_vllm_logger(tmp_path: Path) -> None:
    pytest.importorskip("vllm.logger")
    # A source checkout need not be under site-packages. Preserve the package
    # selected by the parent while letting the stand-in ops_rec take priority.
    vllm_file = sys.modules["vllm"].__file__
    assert vllm_file is not None
    vllm_root = Path(vllm_file).absolute().parents[1]
    torch_root = Path(torch.__file__).absolute().parents[1]
    script = tmp_path / "traced.py"
    script.write_text(TRACED_CHILD, encoding="utf-8")
    (tmp_path / "ops_rec").mkdir()
    (tmp_path / "ops_rec" / "__init__.py").write_text(TRACED_OPS_REC, encoding="utf-8")
    # Exercise vLLM's defaults even when the parent disables or redirects logging.
    env = {
        name: value
        for name, value in os.environ.items()
        if name != "VLLM_CONFIGURE_LOGGING" and not name.startswith("VLLM_LOGGING_")
    }
    env["VLLM_GR_OPS_REC_TRACE"] = "1"
    env.pop("ASCEND_CUSTOM_OPP_PATH", None)
    # The checkout and the dependencies of this interpreter; no wheel of the
    # host may be imported instead of the stand-in.
    dependency_paths = [
        path for path in sys.path if path.endswith(("site-packages", "dist-packages"))
    ]
    env["PYTHONPATH"] = os.pathsep.join(
        [
            tmp_path.as_posix(),
            str(Path(__file__).resolve().parents[2]),
            str(vllm_root),
            str(torch_root),
            *dependency_paths,
        ]
    )
    result = subprocess.run(
        [sys.executable, script.as_posix()],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    output = result.stdout + result.stderr
    lines = [
        line
        for line in output.splitlines()
        if "ops-rec dispatch -> torch.ops.ops_rec.rec_constrained_top_k" in line
    ]
    # vLLM's default configuration handles the ``vllm`` logger tree alone, and
    # its format names the emitting file.
    assert len(lines) == 1, output
    assert "INFO" in lines[0] and "ops_rec_loader.py" in lines[0]
