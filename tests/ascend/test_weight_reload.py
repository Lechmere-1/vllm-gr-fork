# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project


from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest
import torch

pytestmark = [pytest.mark.l1, pytest.mark.cpu_test]


def _runner(events: list[str], beam: bool = True) -> SimpleNamespace:
    beam_execution = (
        SimpleNamespace(
            prepare_weight_reload=lambda: events.append("drain"),
            refresh_projection_weights=lambda: events.append("refresh"),
        )
        if beam
        else None
    )
    return SimpleNamespace(
        _weights_valid=True,
        _startup_repeat_routes=None,
        vllm_config=object(),
        model=object(),
        requests={},
        beam_execution=beam_execution,
        graph_manager=None,
        capture_startup_graphs=lambda: False,
        synchronize=lambda: events.append("sync"),
    )


@pytest.mark.parametrize("beam", [True, False])  # type: ignore[misc]
def test_native_weight_reload_refreshes_after_success(
    monkeypatch: pytest.MonkeyPatch, beam: bool
) -> None:
    from vllm.model_executor.model_loader.reload import inplace

    from vllm_ascend_native.worker.model_runner import AscendModelRunner

    events: list[str] = []
    runner = _runner(events, beam)
    weights = iter([("weight", torch.ones(1))])

    def native_reload(
        config: Any, model: object, iterator: Any, path: str | None, checkpoint_format: bool
    ) -> None:
        assert not runner._weights_valid
        assert (config, model, iterator, path, checkpoint_format) == (
            runner.vllm_config,
            runner.model,
            weights,
            None,
            False,
        )
        events.append("reload")

    monkeypatch.setattr(inplace, "reload_weights", native_reload)
    AscendModelRunner.reload_weights(runner, weights_iterator=weights, is_checkpoint_format=False)
    expected = ["drain", "reload", "refresh", "sync"] if beam else ["reload", "sync"]
    assert events == expected
    assert runner._weights_valid


@pytest.mark.parametrize("qualified", [True, False])  # type: ignore[misc]
def test_reload_requalifies_duplicate_prefill_before_serving(
    monkeypatch: pytest.MonkeyPatch, qualified: bool
) -> None:
    from vllm.model_executor.model_loader.reload import inplace

    from vllm_ascend_native.worker.model_runner import AscendModelRunner

    events: list[str] = []
    runner = _runner(events)
    shapes = {(1152, 128): 1152}
    runner.graph_manager = SimpleNamespace(
        repeat_groups=shapes,
        repeat_deltas=SimpleNamespace(pages=0),
        close=shapes.clear,
    )

    def recapture() -> None:
        events.append("capture")
        assert not shapes
        if qualified:
            shapes[1152, 128] = 1152

    runner.capture_startup_graphs = recapture
    monkeypatch.setattr(inplace, "reload_weights", lambda *args: events.append("reload"))
    if qualified:
        AscendModelRunner.reload_weights(runner, weights_path="other")
    else:
        with pytest.raises(RuntimeError, match="repeat Prefill qualification"):
            AscendModelRunner.reload_weights(runner, weights_path="other")
    assert runner._weights_valid is qualified
    assert events == ["drain", "reload", "refresh", "sync", "capture"]


@pytest.mark.parametrize(  # type: ignore[misc]
    "before,captures,compatible,delta_pages",
    [
        ((1088,), ((1088, 1088),), True, 0),
        ((1088, 1088), ((1152, 1152),), True, 0),
        ((1088, 1152), ((1088, 1088),), True, 0),
        ((1088, 1088), ((1088, 1152),), False, 0),
        ((1088,), ((1088, 1088), (1088,)), True, 0),
        ((1088, 1152), ((1088, 1088), (1088, 1152)), True, 0),
        ((1088, 1088), ((1152, 1152), (1088, 1152)), False, 0),
        ((1088, 1088), ((1088, 1152),), True, 8),
        ((1088, 1088), ((1152, 1152), (1088, 1152)), True, 8),
        ((1088, 1088), ((1088,),), False, 0),
        ((1088, 1088), ((1088,),), False, 8),
    ],
    ids=[
        "add-shape",
        "change-anchor",
        "merge-groups",
        "split-group",
        "remove-added-shape",
        "restore-original-groups",
        "lose-startup-route-after-reanchor",
        "split-group-with-corrections",
        "split-after-reanchor-with-corrections",
        "lose-startup-shape",
        "lose-startup-shape-with-corrections",
    ],
)
def test_reload_preserves_repeat_prefill_routes(
    monkeypatch: pytest.MonkeyPatch,
    before: tuple[int, ...],
    captures: tuple[tuple[int, ...], ...],
    compatible: bool,
    delta_pages: int,
) -> None:
    from vllm.model_executor.model_loader.reload import inplace

    from vllm_ascend_native.worker.model_runner import AscendModelRunner

    events: list[str] = []
    runner = _runner(events)
    shapes = ((1088, 64), (1152, 128))
    groups = dict(zip(shapes[: len(before)], before, strict=True))
    remaining = iter(captures)

    def close() -> None:
        groups.clear()

    def recapture() -> None:
        events.append("capture")
        assert not groups
        after = next(remaining)
        groups.update(zip(shapes[: len(after)], after, strict=True))

    runner.graph_manager = SimpleNamespace(
        repeat_groups=groups,
        repeat_deltas=SimpleNamespace(pages=delta_pages),
        close=close,
    )
    runner.capture_startup_graphs = recapture
    monkeypatch.setattr(inplace, "reload_weights", lambda *args: events.append("reload"))
    for _ in captures[:-1]:
        AscendModelRunner.reload_weights(runner, weights_path="intermediate")
        assert runner._weights_valid
    if compatible:
        AscendModelRunner.reload_weights(runner, weights_path="other")
    else:
        with pytest.raises(RuntimeError, match="repeat Prefill qualification"):
            AscendModelRunner.reload_weights(runner, weights_path="other")
    assert runner._weights_valid is compatible
    assert events == ["drain", "reload", "refresh", "sync", "capture"] * len(captures)


def test_native_reload_failure_leaves_runner_invalid_and_skips_projection(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from vllm.model_executor.model_loader.reload import inplace

    from vllm_ascend_native.worker.model_runner import AscendModelRunner

    events: list[str] = []
    runner = _runner(events)

    def fail(*args: Any) -> None:
        events.append("reload")
        raise RuntimeError("partial native reload")

    monkeypatch.setattr(inplace, "reload_weights", fail)
    with pytest.raises(RuntimeError, match="partial native reload"):
        AscendModelRunner.reload_weights(runner, weights_path="checkpoint-b")
    assert events == ["drain", "reload"]
    assert not runner._weights_valid
    with pytest.raises(RuntimeError, match="Model weights are invalid"):
        AscendModelRunner.reload_weights(runner, weights_path="checkpoint-c")
    assert events == ["drain", "reload"]
    with pytest.raises(RuntimeError, match="Model weights are invalid"):
        AscendModelRunner.execute_model(runner, None)


def test_projection_refresh_failure_leaves_runner_invalid(monkeypatch: pytest.MonkeyPatch) -> None:
    from vllm.model_executor.model_loader.reload import inplace

    from vllm_ascend_native.worker.model_runner import AscendModelRunner

    events: list[str] = []
    runner = _runner(events)

    def fail() -> None:
        events.append("refresh")
        raise RuntimeError("refresh failed")

    runner.beam_execution.refresh_projection_weights = fail
    monkeypatch.setattr(inplace, "reload_weights", lambda *args: events.append("reload"))
    with pytest.raises(RuntimeError, match="refresh failed"):
        AscendModelRunner.reload_weights(runner, weights_path="checkpoint-b")
    assert events == ["drain", "reload", "refresh"]
    assert not runner._weights_valid


def test_active_beam_rejected_before_weight_invalidation(monkeypatch: pytest.MonkeyPatch) -> None:
    from vllm.model_executor.model_loader.reload import inplace

    from vllm_ascend_native.worker.model_runner import AscendModelRunner

    events: list[str] = []
    runner = _runner(events)

    def fail() -> None:
        events.append("drain")
        raise RuntimeError("active Beam session")

    runner.beam_execution.prepare_weight_reload = fail
    monkeypatch.setattr(inplace, "reload_weights", lambda *args: events.append("reload"))
    with pytest.raises(RuntimeError, match="active Beam session"):
        AscendModelRunner.reload_weights(runner, weights_path="checkpoint-b")
    assert events == ["drain"]
    assert runner._weights_valid


def test_graph_reload_retires_old_graph_before_mutation_and_recaptures(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from vllm.model_executor.model_loader.reload import inplace

    from vllm_ascend_native.worker.model_runner import AscendModelRunner

    events: list[str] = []
    runner = _runner(events)
    runner.graph_manager = SimpleNamespace(close=lambda: events.append("close_graphs"))
    runner.capture_startup_graphs = lambda: events.append("recapture")
    monkeypatch.setattr(inplace, "reload_weights", lambda *args: events.append("reload"))
    AscendModelRunner.reload_weights(runner, weights_path="checkpoint-b")
    assert events == ["drain", "close_graphs", "reload", "refresh", "sync", "recapture"]
    assert runner._weights_valid


@pytest.mark.parametrize("replace_storage", [False, True])  # type: ignore[misc]
def test_graph_reload_reuses_only_stable_parameter_storage(
    monkeypatch: pytest.MonkeyPatch, replace_storage: bool
) -> None:
    from vllm.model_executor.model_loader.reload import inplace

    from vllm_ascend_native.worker.model_runner import AscendModelRunner

    events: list[str] = []
    runner = _runner(events)
    runner.model = torch.nn.Linear(2, 2, bias=False)
    runner.graph_manager = SimpleNamespace(close=lambda: events.append("close_graphs"))
    runner.capture_startup_graphs = lambda: events.append("recapture")

    def reload(*args: Any) -> None:
        events.append("reload")
        if replace_storage:
            runner.model.weight = torch.nn.Parameter(torch.ones_like(runner.model.weight))
        else:
            runner.model.weight.fill_(1)

    monkeypatch.setattr(inplace, "reload_weights", reload)
    AscendModelRunner.reload_weights(runner, weights_path="checkpoint-b")
    expected = ["drain", "sync", "reload", "refresh", "sync"]
    if replace_storage:
        expected += ["close_graphs", "recapture"]
    assert events == expected
    assert runner._weights_valid
