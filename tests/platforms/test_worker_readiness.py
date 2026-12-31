# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Check actual loaded workers before EngineCore accepts GR requests."""

from collections import deque
from copy import deepcopy
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import pytest
import torch
from vllm.v1.core.single_type_kv_cache_manager import (
    FullAttentionManager,
    SlidingWindowManager,
)
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    KVCacheConfig,
    KVCacheGroup,
    MLAAttentionSpec,
)
from vllm.v1.worker.utils import AttentionGroup

from tests.helpers.worker_readiness import config, worker_with_attention
from vllm_gr.config import GRConfig
from vllm_gr.v1.attention.backends.beam_attn import BeamAttentionBackend
from vllm_gr.v1.engine import worker_readiness as readiness

pytestmark = [pytest.mark.cpu_test, pytest.mark.l1]


def test_engine_uses_worker_readiness_rpc() -> None:
    from vllm_gr.v1.worker.readiness import worker_backend_readiness

    assert readiness.worker_backend_readiness is worker_backend_readiness


def worker(value: Any) -> Any:
    instance = worker_with_attention(value, BeamAttentionBackend)
    instance.model_runner._gr_attention_layers[0].impl.decode_mode = "cascade"
    return instance


def _worker_with_groups(value: Any) -> Any:
    instance = worker(value)
    runner = instance.model_runner
    dense = AttentionSpec(block_size=16, num_kv_heads=1, head_size=64, dtype=torch.float16)
    mla = MLAAttentionSpec(block_size=16, num_kv_heads=1, head_size=64, dtype=torch.float16)
    full = KVCacheGroup.from_layers(
        {
            "dense": FullAttentionManager.layer_config(dense),
            "mla": FullAttentionManager.layer_config(mla),
        }
    )
    local = KVCacheGroup.from_layers(
        {
            "window": SlidingWindowManager.layer_config(dense, sliding_window=32),
        }
    )
    runner.kv_cache_config = KVCacheConfig(
        num_blocks=8, kv_cache_tensors=[], kv_cache_groups=[local, full]
    )
    runner.attn_groups = [
        [AttentionGroup(BeamAttentionBackend, ["window"], dense, 0)],
        [
            AttentionGroup(BeamAttentionBackend, ["dense"], dense, 1),
            AttentionGroup(BeamAttentionBackend, ["mla"], mla, 1),
        ],
    ]
    return instance


def test_readiness_selects_layers_within_manager_group() -> None:
    value = config()
    assert readiness.worker_backend_readiness(worker(value))["attention_by_kind"] == {}
    instance = _worker_with_groups(value)
    first = readiness.worker_backend_readiness(instance)
    assert first["attention_by_kind"] == {
        "sliding_window": ["CUSTOM"],
        "full_attention": ["CUSTOM"],
        "mla_attention": ["CUSTOM"],
    }
    instance.model_runner.attn_groups.reverse()
    assert (
        readiness.worker_backend_readiness(instance)["attention_by_kind"]
        == first["attention_by_kind"]
    )
    instance.model_runner.attn_groups[0][1].backend = SimpleNamespace(get_name=lambda: "FLASH_ATTN")
    other = readiness.worker_backend_readiness(instance)
    assert other["attention_by_kind"]["mla_attention"] == ["FLASH_ATTN"]
    with pytest.raises(RuntimeError, match="workers disagree"):
        readiness.validate_worker_readiness(value, [first, other], expected_workers=2)
    value.attention_config.backend_per_kind = {"mla_attention": "CUSTOM"}
    with pytest.raises(RuntimeError, match="explicit mla_attention"):
        readiness.validate_worker_readiness(value, [other], expected_workers=1)


@pytest.mark.parametrize(  # type: ignore[misc]
    "index, names", [(-1, ["mla"]), (2, ["mla"]), (1, ["window"]), (1, [])]
)
def test_readiness_rejects_invalid_attention_mapping(index: int, names: list[str]) -> None:
    instance = _worker_with_groups(config())
    attention = instance.model_runner.attn_groups[1][1]
    attention.kv_cache_group_id = index
    attention.layer_names = names
    with pytest.raises(RuntimeError, match="KV cache group"):
        readiness.worker_backend_readiness(instance)


def test_reports_native_autofit_and_loaded_configuration() -> None:
    host = config()
    local = deepcopy(host)
    local.model_config.max_model_len = 2048
    report = readiness.worker_backend_readiness(worker(local))
    readiness.validate_worker_readiness(host, [report], expected_workers=1)
    assert report["max_model_len"] == 2048
    assert report["runner"] == "types.SimpleNamespace"
    assert report["attention_implementations"][0]["impl"].endswith(".BeamAttentionImpl")
    assert report["versions"] == readiness._runtime_versions()


def test_cuda_attention_report_preserves_class_paths() -> None:
    from vllm_gr.v1.attention.backends.cuda.beam_attn import CudaBeamAttentionBackend

    value = config()
    instance = worker_with_attention(value, CudaBeamAttentionBackend)
    report = readiness.worker_backend_readiness(instance)
    assert report["attention_implementations"] == [
        {
            "backend": "vllm_gr.v1.attention.backends.cuda.beam_attn.CudaBeamAttentionBackend",
            "impl": "vllm_gr.v1.attention.backends.cuda.beam_attn.CudaBeamAttentionImpl",
            "decode_mode": "cuda.cascade",
        }
    ]
    readiness.validate_worker_readiness(value, [report], expected_workers=1)


def test_external_attention_report_uses_native_class_name_contract() -> None:
    class VendorBackend(BeamAttentionBackend):  # type: ignore[misc]
        @classmethod
        def full_cls_name(cls) -> tuple[str, str]:
            return "vendor.attention", "BeamBackend"

    value = config()
    instance = worker(value)
    instance.model_runner._gr_attention_layers[0].attn_backend = VendorBackend
    report = readiness.worker_backend_readiness(instance)
    assert report["attention_implementations"][0]["backend"] == "vendor.attention.BeamBackend"
    readiness.validate_worker_readiness(value, [report], expected_workers=1)

    other = deepcopy(report)
    other["attention_implementations"][0]["backend"] = "vendor.alternate.BeamBackend"
    with pytest.raises(RuntimeError, match="workers disagree"):
        readiness.validate_worker_readiness(value, [report, other], expected_workers=2)


@pytest.mark.parametrize(  # type: ignore[misc]
    "name",
    [
        "vendor.attention.BeamBackend",
        ["vendor.attention", "BeamBackend"],
        (),
        ("vendor.attention",),
        ("vendor", "attention", "BeamBackend"),
        ("", "BeamBackend"),
        ("vendor.attention", ""),
        ("vendor.attention", None),
        None,
    ],
)
def test_worker_rejects_malformed_backend_class_name(name: Any) -> None:
    class VendorBackend(BeamAttentionBackend):  # type: ignore[misc]
        @classmethod
        def full_cls_name(cls) -> Any:
            return name

    instance = worker(config())
    instance.model_runner._gr_attention_layers[0].attn_backend = VendorBackend
    with pytest.raises(RuntimeError, match=r"full_cls_name\(\).*tuple.*non-empty"):
        readiness.worker_backend_readiness(instance)


@pytest.mark.parametrize(  # type: ignore[misc]
    "change,message",
    [
        ({"ready": False}, "not ready"),
        ({"trie_count": True}, "Trie count"),
        ({"trie_count": 0}, "Trie count"),
        ({"trie_count": None}, "Trie count"),
        ({"platform": "different.Platform"}, "different platform"),
        ({"versions": {}}, "different runtime or plugin versions"),
        ({"worker_classes": ["different.Worker"]}, "configured Worker"),
        ({"gr_config": {}}, "different GR configuration"),
        ({"hybrid_user_kv_enabled": True}, "hybrid user-KV readiness mismatch"),
        ({"max_model_len": 4097}, "max_model_len"),
        ({"max_model_len": True}, "max_model_len"),
        ({"attention_implementations": None}, "attention implementation"),
        ({"attention_implementations": [{}]}, "attention implementation"),
        (
            {"attention_implementations": [{"backend": "B", "impl": "I", "decode_mode": 1}]},
            "decode_mode",
        ),
        ({"graph": None}, "graph execution status"),
        ({"graph": {"captured": [[1, 16, 1024]], "fallback": {}}}, "eager configuration"),
    ],
)
def test_incompatible_worker_is_rejected(change: Any, message: Any) -> None:
    value = config()
    report = readiness.worker_backend_readiness(worker(value))
    with pytest.raises(RuntimeError, match=message):
        readiness.validate_worker_readiness(value, [report | change], expected_workers=1)


def test_every_rank_must_report_same_initialized_implementation() -> None:
    value = config()
    report = readiness.worker_backend_readiness(worker(value))
    with pytest.raises(RuntimeError, match="requires 2 worker reports"):
        readiness.validate_worker_readiness(value, [report], expected_workers=2)
    with pytest.raises(RuntimeError, match="workers disagree"):
        readiness.validate_worker_readiness(
            value, [report, report | {"runner": "other.Runner"}], expected_workers=2
        )


def test_readiness_rejects_different_resolved_modes_across_ranks() -> None:
    value = config()
    first, second = worker(value), worker(value)
    second.model_runner._gr_attention_layers[0].impl.decode_mode = "xllm"
    reports = [readiness.worker_backend_readiness(rank) for rank in (first, second)]
    for report in reports:
        readiness.validate_worker_readiness(value, [report], expected_workers=1)
    with pytest.raises(RuntimeError, match="workers disagree"):
        readiness.validate_worker_readiness(value, reports, expected_workers=2)


def test_enforce_eager_rejects_capture_even_with_beam_graphs_enabled() -> None:
    value = config()
    GRConfig(beam_max_width=16).write_to_vllm_config(value)
    report = readiness.worker_backend_readiness(worker(value))
    report["graph"]["captured"] = [[1, 16, 1024]]
    value.model_config.enforce_eager = False
    readiness.validate_worker_readiness(value, [report], expected_workers=1)
    value.model_config.enforce_eager = True
    with pytest.raises(RuntimeError, match="eager configuration"):
        readiness.validate_worker_readiness(value, [report], expected_workers=1)


def test_worker_rejects_malformed_decode_mode_before_sorting_layers() -> None:
    instance = worker(config())
    instance.model_runner._gr_attention_layers[0].impl.decode_mode = []
    with pytest.raises(RuntimeError, match="decode_mode"):
        readiness.worker_backend_readiness(instance)


def test_readiness_orders_missing_and_empty_decode_modes() -> None:
    value = config()
    instance = worker(value)
    missing, empty = (worker(value).model_runner._gr_attention_layers[0] for _ in range(2))
    del missing.impl.decode_mode
    empty.impl.decode_mode = ""
    for layers in ((missing, empty), (empty, missing)):
        instance.model_runner._gr_attention_layers = layers
        implementations = readiness.worker_backend_readiness(instance)["attention_implementations"]
        assert [item["decode_mode"] for item in implementations] == [None, ""]


def test_explicit_decode_and_per_kind_attention_are_honored(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from vllm.v1.attention.backends.registry import AttentionBackendEnum

    from vllm_gr.platforms import current_gr_platform

    value = config()
    monkeypatch.setattr(current_gr_platform, "requested_decode_mode", lambda gr: "xllm")
    value.attention_config.backend_per_kind = {"full_attention": AttentionBackendEnum.CUSTOM}
    report = readiness.worker_backend_readiness(worker(value))
    with pytest.raises(RuntimeError, match="requested decode mode"):
        readiness.validate_worker_readiness(value, [report], expected_workers=1)
    report["attention_implementations"][0]["decode_mode"] = "xllm"
    report["attention_by_kind"] = {"full_attention": ["FLASH_ATTN"]}
    with pytest.raises(RuntimeError, match="explicit full_attention"):
        readiness.validate_worker_readiness(value, [report], expected_workers=1)
    report["attention_by_kind"] = {"full_attention": ["CUSTOM"]}
    readiness.validate_worker_readiness(value, [report], expected_workers=1)


def test_uninitialized_or_modified_worker_cannot_report_ready() -> None:
    value = config()
    instance = worker(value)
    instance.model_runner._gr_ready = False
    with pytest.raises(RuntimeError, match="initialize its GR ModelRunner"):
        readiness.worker_backend_readiness(instance)
    instance.model_runner._gr_ready = True
    GRConfig(beam_max_width=32).write_to_vllm_config(value)
    with pytest.raises(RuntimeError, match="changed after model initialization"):
        readiness.worker_backend_readiness(instance)


@pytest.mark.parametrize("graph_enabled", [False, True], ids=["eager", "graph"])  # type: ignore[misc]
def test_hybrid_user_kv_readiness_is_independent_of_graph_status(
    monkeypatch: pytest.MonkeyPatch, graph_enabled: bool
) -> None:
    from vllm_gr.v1.beam import admission
    from vllm_gr.v1.beam.capabilities import BeamCapabilities

    value = config()
    value.model_config.enforce_eager = not graph_enabled
    GRConfig(beam_max_width=16, beam_graph_enabled=graph_enabled).write_to_vllm_config(value)
    monkeypatch.setattr(
        readiness, "beam_capabilities", lambda _: BeamCapabilities(supports_hybrid_user_kv=True)
    )
    monkeypatch.setattr(admission, "engine_request_validator", Mock())
    instance = worker(value)
    if graph_enabled:
        instance.model_runner.gr_graph_status = lambda: {
            "captured": [[1, 16, 1024]],
            "fallback": {},
        }
    report = readiness.worker_backend_readiness(instance)
    rpc = Mock(return_value=[report])
    engine = SimpleNamespace(
        vllm_config=value,
        model_executor=SimpleNamespace(collective_rpc=rpc),
        scheduler=SimpleNamespace(),
        batch_queue=deque(maxlen=2),
        batch_queue_size=2,
    )
    assert report["hybrid_user_kv_enabled"] is False
    with pytest.raises(RuntimeError, match="hybrid user-KV readiness mismatch"):
        readiness.verify_engine_backend_readiness(engine)
    del report["hybrid_user_kv_enabled"]
    with pytest.raises(RuntimeError, match="hybrid user-KV readiness mismatch"):
        readiness.verify_engine_backend_readiness(engine)
    assert not hasattr(engine.scheduler, "_gr_hybrid_kv_rpc")

    instance.model_runner.hybrid_user_cache = object()
    rpc.return_value = [readiness.worker_backend_readiness(instance)]
    readiness.verify_engine_backend_readiness(engine)
    assert engine.scheduler._gr_hybrid_kv_rpc is rpc


def test_failed_readiness_leaves_cleanup_to_core() -> None:
    value = config()
    executor = SimpleNamespace(collective_rpc=Mock(return_value=[]), shutdown=Mock())
    engine = SimpleNamespace(
        vllm_config=value, model_executor=executor, batch_queue=deque(maxlen=2), batch_queue_size=2
    )
    with pytest.raises(RuntimeError, match="worker reports"):
        readiness.verify_engine_backend_readiness(engine)
    executor.shutdown.assert_not_called()
    assert not hasattr(engine, "_gr_validate_platform_request")


@pytest.mark.parametrize(  # type: ignore[misc]
    ("batch_queue", "size", "error"),
    [
        pytest.param(deque(), 2, None, id="unbounded"),
        pytest.param(None, 2, "at least two slots", id="missing"),
        pytest.param(deque(maxlen=0), 2, "capacity 0", id="zero-capacity"),
        pytest.param(deque(maxlen=1), 2, "capacity 1", id="single-slot"),
        pytest.param(deque(maxlen=2), 1, "at least two slots", id="configured-single-slot"),
        pytest.param(deque(maxlen=2), 2, None, id="two-slots"),
        pytest.param(deque(maxlen=3), 2, None, id="spare-capacity"),
        pytest.param(deque(maxlen=2), 3, "capacity 2", id="would-drop-results"),
    ],
)
def test_live_batch_queue_gate_precedes_worker_rpc(
    monkeypatch: pytest.MonkeyPatch, batch_queue: deque[Any] | None, size: int, error: str | None
) -> None:
    from vllm_gr.v1.beam import admission

    validate_workers = Mock()
    monkeypatch.setattr(readiness, "validate_worker_readiness", validate_workers)
    monkeypatch.setattr(admission, "engine_request_validator", Mock())
    executor = SimpleNamespace(
        collective_rpc=Mock(return_value=[{"hybrid_user_kv_enabled": False}]), shutdown=Mock()
    )
    engine = SimpleNamespace(
        vllm_config=config(),
        model_executor=executor,
        batch_queue=batch_queue,
        batch_queue_size=size,
    )
    if error is None:
        readiness.verify_engine_backend_readiness(engine)
        executor.collective_rpc.assert_called_once_with(readiness.worker_backend_readiness)
        validate_workers.assert_called_once()
        executor.shutdown.assert_not_called()
    else:
        with pytest.raises(RuntimeError, match=error):
            readiness.verify_engine_backend_readiness(engine)
        executor.collective_rpc.assert_not_called()
        validate_workers.assert_not_called()
        executor.shutdown.assert_not_called()


def test_plain_engine_does_not_validate_batch_queue_or_workers() -> None:
    executor = SimpleNamespace(collective_rpc=Mock(), shutdown=Mock())
    engine = SimpleNamespace(
        vllm_config=SimpleNamespace(additional_config={}),
        model_executor=executor,
    )
    readiness.verify_engine_backend_readiness(engine)
    executor.collective_rpc.assert_not_called()
    executor.shutdown.assert_not_called()


@pytest.mark.parametrize("fails", [False, True])  # type: ignore[misc]
def test_external_launcher_collects_all_ranks_even_after_local_failure(
    monkeypatch: pytest.MonkeyPatch, fails: Any
) -> None:
    import torch.distributed as dist
    from vllm.distributed import parallel_state

    group = object()
    monkeypatch.setattr(parallel_state, "get_world_group", lambda: SimpleNamespace(cpu_group=group))
    monkeypatch.setattr(dist, "get_world_size", lambda actual: 2)
    remote = {"ready": True, "rank": 1}

    def gather(output: Any, local: Any, group: Any) -> Any:
        output[:] = [local, remote]

    monkeypatch.setattr(dist, "all_gather_object", gather)
    rpc = (
        Mock(side_effect=RuntimeError("failed load"))
        if fails
        else Mock(return_value=[{"ready": True}])
    )
    reports = readiness._external_launcher_reports(SimpleNamespace(collective_rpc=rpc), 2)
    assert reports[0]["ready"] is (not fails)
    assert reports[1] is remote
    if fails:
        assert "failed load" in reports[0]["error"]


def test_constraint_artifact_identity_must_match() -> None:
    from tests.helpers.gr_config import table_constraint

    value = config()
    GRConfig(beam_max_width=16, constraint=table_constraint()).write_to_vllm_config(value)
    instance = worker(value)
    report = readiness.worker_backend_readiness(instance)
    with pytest.raises(RuntimeError, match="different constraint artifact"):
        readiness.validate_worker_readiness(value, [report], expected_workers=1)
    report["constraint_digest"] = table_constraint().table.artifact_digest
    readiness.validate_worker_readiness(value, [report], expected_workers=1)


@pytest.mark.parametrize("platform_class", [None, "vendor.platform.AnotherNPUPlatform"])  # type: ignore[misc]
def test_remote_limits_do_not_invoke_another_platform_on_same_device(
    monkeypatch: pytest.MonkeyPatch,
    platform_class: str | None,
) -> None:
    import vllm_gr.platforms
    from tests.helpers.gr_config import publish_test_limits
    from vllm_gr.platforms.npu.gr.platform import AscendGRPlatform
    from vllm_gr.v1.beam import admission as beam_requests

    native = config()
    native.scheduler_config = SimpleNamespace(max_num_batched_tokens=128)
    publish_test_limits(native, "npu")
    native.additional_config["vllm_gr_limits"]["platform_class"] = platform_class
    builtin = AscendGRPlatform()
    builtin.validate_gr_request = Mock(side_effect=AssertionError("foreign policy was applied"))
    monkeypatch.setattr(vllm_gr.platforms, "get_current_gr_platform", lambda **kw: builtin)
    beam_requests.validate_gr_device_config(native)
    builtin.validate_gr_request.assert_not_called()


def test_native_executor_rpc_reports_the_loaded_worker_class() -> None:
    from vllm.v1.executor.uniproc_executor import UniProcExecutor
    from vllm.v1.worker.worker_base import WorkerWrapperBase

    value = config()
    wrapper = WorkerWrapperBase()
    wrapper.worker = worker(value)
    executor = object.__new__(UniProcExecutor)
    executor.driver_worker = wrapper
    reports = executor.collective_rpc(readiness.worker_backend_readiness)
    assert reports[0]["worker_classes"] == ["types.SimpleNamespace", "builtins.object"]
    readiness.validate_worker_readiness(value, reports, expected_workers=1)


def test_readiness_sorts_and_deduplicates_backends_per_kind() -> None:
    value = config()
    instance = _worker_with_groups(value)
    runner = instance.model_runner
    group = runner.kv_cache_config.kv_cache_groups[1]
    dense = group.kv_cache_specs["dense"]
    flash = SimpleNamespace(get_name=lambda: "FLASH_ATTN")
    for name in ("dense_b", "dense_c"):
        group.kv_cache_specs[name] = dense
        runner.attn_groups[1].insert(0, AttentionGroup(flash, [name], dense, 1))

    report = readiness.worker_backend_readiness(instance)
    assert report["attention_by_kind"]["full_attention"] == ["CUSTOM", "FLASH_ATTN"]
    assert report["attention_by_kind"]["mla_attention"] == ["CUSTOM"]
    readiness.validate_worker_readiness(value, [report], expected_workers=1)
    value.attention_config.backend_per_kind = {"full_attention": "CUSTOM"}
    with pytest.raises(RuntimeError, match="explicit full_attention"):
        readiness.validate_worker_readiness(value, [report], expected_workers=1)


def test_legacy_worker_reports_single_spec_without_rc0(monkeypatch: pytest.MonkeyPatch) -> None:
    import sys

    import vllm.v1.kv_cache_interface as kv

    from vllm_gr.platforms import current_gr_platform
    from vllm_gr.platforms.attention import collect_legacy_attention_by_kind

    instance = worker(config())
    spec = object()
    attention = SimpleNamespace(kv_cache_spec=spec, backend=BeamAttentionBackend)
    instance.model_runner.attn_groups = [[attention, attention]]
    kind = Mock(return_value=SimpleNamespace(value="full_attention"))
    monkeypatch.setattr(kv, "get_kv_cache_spec_kind", kind, raising=False)
    monkeypatch.setitem(sys.modules, "vllm.v1.core.single_type_kv_cache_manager", None)
    monkeypatch.setattr(
        current_gr_platform, "collect_attention_by_kind", collect_legacy_attention_by_kind
    )
    report = readiness.worker_backend_readiness(instance)
    assert report["attention_by_kind"] == {"full_attention": ["CUSTOM"]}
    kind.assert_called_with(spec)


def test_live_trie_count_is_part_of_the_worker_agreement() -> None:
    value = config()
    instance = worker(value)
    report = readiness.worker_backend_readiness(instance)
    assert readiness.validate_worker_readiness(value, [report], expected_workers=1) == 1
    instance.model_runner.constraint_backend = SimpleNamespace(
        info=SimpleNamespace(table_metadata=SimpleNamespace(trie_count=3))
    )
    other = readiness.worker_backend_readiness(instance)
    assert readiness.validate_worker_readiness(value, [other, other], expected_workers=2) == 3
    with pytest.raises(RuntimeError, match="Workers disagree"):
        readiness.validate_worker_readiness(value, [report, other], expected_workers=2)
    del report["trie_count"]
    with pytest.raises(RuntimeError, match="Trie count"):
        readiness.validate_worker_readiness(value, [report], expected_workers=1)
