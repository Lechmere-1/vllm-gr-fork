# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Qualification of the installed plugin through the public offline GR API.

Run from outside the checkout with pytest -o pythonpath=, so the package's
development test configuration cannot shadow the installed wheel with src/.
"""

from __future__ import annotations

import json
import math
import os
from collections.abc import Callable
from pathlib import Path
from typing import Any, cast

import pytest


def runtime_identity(worker: Any = None) -> dict[str, Any]:
    import importlib
    import multiprocessing
    import os
    import sys
    from importlib import metadata
    from pathlib import Path

    from vllm.platforms import current_platform

    dist = metadata.distribution("vllm-gr")
    files = {str(f) for f in dist.files or []}

    def package_origin(name: str) -> dict[str, Any]:
        module = importlib.import_module(name)
        package_file = name.replace(".", "/") + "/__init__.py"
        return {
            "version": dist.version,
            "import_file": str(Path(cast(str, module.__file__)).resolve()),
            "distribution_file": str(cast(Path, dist.locate_file(package_file)).resolve()),
            "has_package_file": package_file in files,
        }

    try:
        metadata.distribution("vllm-ascend")
    except metadata.PackageNotFoundError:
        legacy_distribution = False
    else:
        legacy_distribution = True

    def qualified_name(obj: object) -> str:
        cls = type(obj)
        return f"{cls.__module__}.{cls.__qualname__}"

    identity = {
        "pid": os.getpid(),
        "process": multiprocessing.current_process().name,
        "interpreter": sys.executable,
        "plugin": package_origin("vllm_gr.platforms.npu"),
        "native": package_origin("vllm_ascend_native"),
        "platform": qualified_name(current_platform),
        "legacy_distribution": legacy_distribution,
        "legacy_modules": sorted(
            name for name in sys.modules if name == "vllm_ascend" or name.startswith("vllm_ascend.")
        ),
        "legacy_libraries": [
            line.split()[-1]
            for line in Path("/proc/self/maps").read_text().splitlines()
            if "vllm_ascend" in line or "vllm-ascend" in line
        ],
    }
    if worker is not None:
        runner = worker.model_runner
        identity.update(
            worker=qualified_name(worker),
            runner=qualified_name(runner),
            device=str(worker.device),
            gr_bound=runner._gr_ready,
            v2_model_runner_env=os.environ.get("VLLM_USE_V2_MODEL_RUNNER"),
        )
    return identity


class RuntimeIdentityExtension:
    """Named, test-only native RPC; no callable or pickle serialization."""

    def get_installed_runtime_identity(self) -> dict[str, Any]:
        return runtime_identity(self)


class UserKVTraceExtension:
    """Observe the native runner's admitted prefix length without changing execution."""

    def start_user_kv_trace(self) -> None:
        worker = cast(Any, self)
        runner = worker.model_runner
        worker._user_kv_trace = []
        worker._user_kv_original = runner.execute_step

        def traced(*args: Any, **kwargs: Any) -> Any:
            admitted = kwargs.get("user_kv_prefill")
            if admitted is not None:
                worker._user_kv_trace.append((admitted.cached_tokens, admitted.prompt_tokens))
            return worker._user_kv_original(*args, **kwargs)

        runner.execute_step = traced

    def stop_user_kv_trace(self) -> list[tuple[int, int]]:
        worker = cast(Any, self)
        worker.model_runner.execute_step = worker._user_kv_original
        return cast(list[tuple[int, int]], worker._user_kv_trace)


@pytest.mark.npu_test  # type: ignore[misc]
@pytest.mark.model_test  # type: ignore[misc]
@pytest.mark.l3  # type: ignore[misc]
def test_installed_onerec_gr_runtime(
    monkeypatch: pytest.MonkeyPatch, record_property: Callable[[str, object], None]
) -> None:
    model = os.environ.get("ONEREC_MODEL")
    if model is None:
        pytest.skip("ONEREC_MODEL must name the local OneRec checkpoint")
    assert Path(cast(str, model)).is_dir()

    # Run this qualification in an isolated, wheel-installed runtime. Native
    # UniProcExecutor runs its worker in the actual EngineCore subprocess.
    monkeypatch.setenv("VLLM_ENABLE_V1_MULTIPROCESSING", "1")
    monkeypatch.setenv("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
    monkeypatch.setenv("VLLM_PLUGINS", "vllm_gr,vllm_gr_ascend")
    from vllm_gr.entrypoints.llm import GRLLM
    from vllm_gr.sampling_params import BeamSearchParams

    prompts = [
        {"prompt_token_ids": [1, 2, 3]},
        {"prompt_token_ids": [3, 4]},
    ]
    with GRLLM(
        model=model,
        dtype="bfloat16",
        tensor_parallel_size=1,
        pipeline_parallel_size=1,
        data_parallel_size=1,
        distributed_executor_backend="uni",
        worker_extension_cls=f"{__name__}.RuntimeIdentityExtension",
        enforce_eager=True,
        max_model_len=256,
        max_num_batched_tokens=256,
        max_num_seqs=16,
        enable_chunked_prefill=False,
        enable_prefix_caching=True,
        gr={
            "beam_width": [4, 4, 4],
            "candidate_width": [4, 4, 4],
            "max_decode_steps": 3,
            "worker_decision": True,
            "beam_graph_enabled": False,
            "prefill_graph_enabled": False,
            "constraint_mode": "none",
        },
    ) as llm:
        # Exercise both fixed and dynamic requests via the actual Driver,
        # EngineCore scheduler and worker-owned Beam session.
        for widths, parent_widths, retained in (
            (None, None, 4),
            ([2, 4, 3], [2, 3, 2], 3),
        ):
            params = BeamSearchParams(
                beam_width=4,
                max_tokens=3,
                temperature=0.0,
                ignore_eos=True,
                dynamic_beam_widths=widths,
                per_parent_beam_widths=parent_widths,
            )
            outputs = llm.beam_search(prompts, params, output_mode="compact")
            assert len(outputs) == len(prompts)
            for prompt, output in zip(prompts, outputs):
                assert output.prompt_token_ids == tuple(prompt["prompt_token_ids"])
                assert len(output.sequences) == retained
                assert all(len(seq.token_ids) == 3 for seq in output.sequences)
                assert all(math.isfinite(seq.cumulative_logprob) for seq in output.sequences)

        driver = runtime_identity()
        workers = llm.collective_rpc("get_installed_runtime_identity")

    assert len(workers) == 1
    worker = workers[0]
    record_property("driver_runtime", json.dumps(driver, sort_keys=True))
    record_property("engine_core_worker_runtime", json.dumps(worker, sort_keys=True))
    assert worker["pid"] != driver["pid"]
    assert worker["process"] == "EngineCore"
    assert worker["worker"] == "vllm_gr.platforms.npu.gr.worker.AscendGRWorker"
    assert worker["runner"] == "vllm_ascend_native.worker.model_runner.AscendModelRunner"
    assert worker["device"].startswith("npu")
    assert worker["gr_bound"]
    assert worker["v2_model_runner_env"] == "1"
    for identity in (driver, worker):
        assert identity["platform"] in (
            "vllm_ascend_native.platform.AscendPlatform",
            "vllm_gr.platforms.npu.gr.platform.AscendGRPlatform",
        )
        assert not identity["legacy_distribution"]
        assert not identity["legacy_modules"]
        assert not identity["legacy_libraries"]
    for key in ("plugin", "native"):
        for identity in (driver, worker):
            package = identity[key]
            assert package["has_package_file"]
            assert package["import_file"] == package["distribution_file"]
        assert worker[key] == driver[key]


@pytest.mark.npu_test  # type: ignore[misc]
@pytest.mark.model_test  # type: ignore[misc]
@pytest.mark.l3  # type: ignore[misc]
def test_installed_onerec_user_kv_graph(monkeypatch: pytest.MonkeyPatch) -> None:
    model = os.environ.get("ONEREC_MODEL")
    if model is None:
        pytest.skip("ONEREC_MODEL must name the local OneRec checkpoint")
    monkeypatch.setenv("VLLM_ENABLE_V1_MULTIPROCESSING", "1")
    monkeypatch.setenv("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
    monkeypatch.setenv("VLLM_PLUGINS", "vllm_gr,vllm_gr_ascend")
    from vllm_gr.entrypoints.llm import GRLLM
    from vllm_gr.sampling_params import BeamSearchParams
    from vllm_gr.user_kv import UserKVRef, history_token_digest

    seed = list(range(1, 257))
    warm = [*seed[:128], *range(1000, 1128)]
    digest = history_token_digest(seed[:128])
    params = BeamSearchParams(beam_width=4, max_tokens=3, temperature=0.0, ignore_eos=True)
    with GRLLM(
        model=model,
        dtype="bfloat16",
        distributed_executor_backend="uni",
        worker_extension_cls=f"{__name__}.UserKVTraceExtension",
        enforce_eager=False,
        max_model_len=512,
        max_num_batched_tokens=512,
        max_num_seqs=4,
        enable_chunked_prefill=False,
        enable_prefix_caching=True,
        block_size=128,
        gpu_memory_utilization=0.5,
        gr={
            "beam_only": True,
            "beam_width": [4, 4, 4],
            "candidate_width": [4, 4, 4],
            "max_decode_steps": 3,
            "worker_decision": True,
            "beam_graph_enabled": True,
            "decode_graph_batch_size": 1,
            "npu_bsnd_capture_specs": "",
            "prefill_token_buckets": [128, 256],
            "constraint_mode": "none",
            "user_kv": {"enabled": True, "namespace": "native", "max_users": 1, "max_blocks": 8},
        },
    ) as llm:

        def stats() -> Any:
            return llm.collective_rpc("get_gr_beam_graph_runtime_stats")[0]

        def run(tokens: list[int], ref: UserKVRef, expected_cached: int) -> None:
            before = stats()
            llm.collective_rpc("start_user_kv_trace")
            try:
                outputs = llm.beam_search(
                    [{"prompt_token_ids": tokens, "cache_salt": "user-kv-native"}],
                    params,
                    user_kv_refs=[ref],
                    output_mode="compact",
                )
            finally:
                trace = llm.collective_rpc("stop_user_kv_trace")[0]
            assert [tuple(item) for item in trace] == [(expected_cached, len(tokens))]
            assert len(outputs) == 1 and len(outputs[0].sequences) == 4
            assert all(len(seq.token_ids) == 3 for seq in outputs[0].sequences)
            after = stats()
            assert after["replays"]["TND"] - before["replays"]["TND"] == 1
            assert after["replays"]["decode"] - before["replays"]["decode"] == 2
            assert after["misses"] == before["misses"] == 0

        assert (1, 4) in [tuple(shape) for shape in stats()["decode_shapes"]]
        run(seed, UserKVRef("a", "v1", 128, digest, "populate"), 0)
        run(warm, UserKVRef("a", "v1", 128, digest, "reuse"), 128)
        run(warm, UserKVRef("b", "v1", 128, digest, "reuse"), 0)
        assert llm.reset_prefix_cache()
        run(warm, UserKVRef("a", "v1", 128, digest, "reuse"), 0)


def _repeat_reload_queries(groups: list[tuple[int, int, int]], history_len: int) -> tuple[int, int]:
    """Prefer a cross-length hit, but only within a qualified startup group."""
    anchors = {
        query: anchor
        for full, query, anchor in groups
        if full - query == history_len and query in (64, 128)
    }
    assert anchors, f"No qualified repeat route for {history_len=}, queries=(64, 128), {groups=}"
    if 64 in anchors and anchors[64] == anchors.get(128):
        return 64, 128
    target = max(anchors)
    return target, target


@pytest.mark.cpu_test  # type: ignore[misc]
@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.parametrize(  # type: ignore[misc]
    ("groups", "expected"),
    [
        ([(1152, 128, 1088), (1088, 64, 1088)], (64, 128)),
        ([(1088, 64, 1088), (1152, 128, 1152)], (128, 128)),
        ([(1088, 64, 1088)], (64, 64)),
        ([(1152, 128, 1152)], (128, 128)),
    ],
)
def test_repeat_reload_uses_qualified_pair(
    groups: list[tuple[int, int, int]], expected: tuple[int, int]
) -> None:
    assert _repeat_reload_queries(groups, 1024) == expected


@pytest.mark.cpu_test  # type: ignore[misc]
@pytest.mark.l1  # type: ignore[misc]
def test_repeat_reload_requires_a_qualified_hit() -> None:
    for groups in ([], [(2176, 128, 2176), (1120, 96, 1120)]):
        with pytest.raises(AssertionError, match="No qualified repeat route.*1024.*groups="):
            _repeat_reload_queries(groups, 1024)


def _cross_group_queries(queries: list[int], groups: dict[int, int]) -> tuple[int, int]:
    qualified = [q for q in queries if q in groups]
    for source in qualified:
        for target in qualified:
            if groups[source] != groups[target]:
                return source, target
    raise AssertionError(f"Need two qualified repeat groups for {queries}, got {groups}")


@pytest.mark.cpu_test  # type: ignore[misc]
@pytest.mark.l1  # type: ignore[misc]
def test_cross_group_queries_use_qualified_shapes() -> None:
    queries = [64, 96, 128, 256]
    assert _cross_group_queries(queries, {96: 1120, 128: 1152}) == (96, 128)
    assert _cross_group_queries(queries, {64: 1088, 96: 1088, 128: 1152}) == (64, 128)
    for groups in ({}, {96: 1120}, {96: 1120, 128: 1120}):
        with pytest.raises(AssertionError, match="two qualified repeat groups"):
            _cross_group_queries(queries, groups)


@pytest.mark.npu_test  # type: ignore[misc]
@pytest.mark.model_test  # type: ignore[misc]
@pytest.mark.l3  # type: ignore[misc]
@pytest.mark.parametrize("cross_group", [False, True], ids=["repeat", "correction"])  # type: ignore[misc]
def test_onerec_repeat_prefill_across_reload(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, cross_group: bool
) -> None:
    """Changing real history embeddings must invalidate all borrowed pages."""
    model = os.environ.get("ONEREC_MODEL")
    if not model:
        pytest.skip("ONEREC_MODEL must name the local OneRec checkpoint")
    monkeypatch.setenv("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    monkeypatch.setenv("VLLM_PLUGINS", "vllm_gr,vllm_gr_ascend")
    pytest.importorskip("torch_npu")
    import torch

    if not torch.npu.is_available():
        pytest.skip("No usable Ascend NPU")
    from safetensors.torch import load_file, save_file

    from vllm_gr.entrypoints.llm import GRLLM
    from vllm_gr.sampling_params import BeamSearchParams
    from vllm_gr.user_kv import UserKVRef, history_token_digest

    # Change only the tokens used in the history, keeping model geometry
    # identical. Write a separate checkpoint, never modify the source files.
    assert model is not None
    checkpoint = tmp_path / "changed"
    checkpoint.mkdir()
    changed = False
    for shard in Path(model).glob("*.safetensors"):
        weights = load_file(str(shard))
        if "model.embed_tokens.weight" in weights:
            embeddings = weights["model.embed_tokens.weight"].clone()
            embeddings[1:1025] = embeddings[1:1025].flip(0)
            weights["model.embed_tokens.weight"] = embeddings
            save_file(weights, str(checkpoint / shard.name), metadata={"format": "pt"})
            changed = True
        else:
            (checkpoint / shard.name).symlink_to(shard.resolve())
    assert changed
    for config in Path(model).glob("*.json"):
        (checkpoint / config.name).symlink_to(config.resolve())

    history = list(range(1, 1025))
    digest = history_token_digest(history)
    queries = [64, 96, 128, 256] if cross_group else [64, 128]
    params = BeamSearchParams(beam_width=4, max_tokens=3, temperature=0.0, ignore_eos=True)
    with GRLLM(
        model=model,
        dtype="bfloat16",
        distributed_executor_backend="uni",
        worker_extension_cls=f"{__name__}.UserKVTraceExtension",
        enforce_eager=False,
        max_model_len=2048,
        max_num_batched_tokens=2048,
        max_num_seqs=4,
        enable_chunked_prefill=False,
        enable_prefix_caching=True,
        block_size=128,
        gpu_memory_utilization=0.5,
        kv_cache_memory_bytes=4 * 1024**3,
        gr={
            "beam_only": True,
            "beam_batch_sizes": [1],
            "beam_width": [4, 4, 4],
            "candidate_width": [4, 4, 4],
            "max_decode_steps": 3,
            "worker_decision": True,
            "beam_graph_enabled": True,
            "decode_graph_batch_size": 1,
            "prefill_graph_enabled": True,
            "npu_bsnd_capture_specs": "",
            "prefill_token_buckets": [*queries, 1088, 1120, 1152] + ([1280] if cross_group else []),
            "constraint_mode": "none",
            "sid_stage_vocab": True,
            "user_kv": {
                "enabled": True,
                "namespace": "reload",
                "max_users": 1,
                "max_blocks": 16,
                "repeat_prefill_shapes": [[len(history) + q, q] for q in queries],
                "repeat_delta_budget_mib": 192 if cross_group else 0,
            },
        },
    ) as llm:
        begin = llm.get_tokenizer().convert_tokens_to_ids("<|sid_begin|>")

        def stats() -> Any:
            return llm.collective_rpc("get_gr_beam_graph_runtime_stats")[0]

        groups = stats()["user_kv_repeat_groups"]
        if cross_group:
            anchors = {q: anchor for full, q, anchor in groups if full - q == len(history)}
            source, target = _cross_group_queries(queries, anchors)
        else:
            source, target = _repeat_reload_queries(groups, len(history))
        print(f"Repeat Prefill startup {groups=}, {source=}, {target=}")

        def populate(
            uid: str, query: int, repeat: bool, *, calibration: bool = False
        ) -> list[tuple[tuple[int, ...], float]]:
            before = stats()
            tokens = [*history, *range(2000, 2000 + query - 1), begin]
            ref = UserKVRef(uid, "v1", len(history), digest, "populate")
            llm.collective_rpc("start_user_kv_trace")
            try:
                outputs = llm.beam_search(
                    [{"prompt_token_ids": tokens, "cache_salt": uid}],
                    params,
                    user_kv_refs=[ref],
                    output_mode="compact",
                )
            finally:
                trace = llm.collective_rpc("stop_user_kv_trace")[0]
            after = stats()
            a, b = before["replays"], after["replays"]
            deltas = {k: b.get(k, 0) - a.get(k, 0) for k in ("repeat", "TND", "decode")}
            details = (
                f"{uid=} {source=} {target=} {query=} {repeat=} {groups=} "
                f"live_groups={after['user_kv_repeat_groups']} {trace=} {deltas=} "
                f"misses={before['misses']}->{after['misses']}"
            )
            expected = (len(history) if repeat else 0, len(tokens))
            assert [tuple(item) for item in trace] == [expected], details
            assert deltas == {"repeat": int(repeat and not calibration), "TND": 1, "decode": 2}, (
                details
            )
            assert before["misses"] == after["misses"], details
            assert len(outputs) == 1 and len(outputs[0].sequences) == 4
            return [(tuple(s.token_ids), s.cumulative_logprob) for s in outputs[0].sequences]

        if cross_group:

            def exercise() -> list[tuple[tuple[int, ...], float]]:
                populate("same", source, False)
                before = stats()["user_kv_delta"]
                first = populate("same", target, True, calibration=True)
                filled = stats()["user_kv_delta"]
                assert filled["fills"] == before["fills"] + 1
                assert filled["hits"] == before["hits"]
                assert populate("same", target, True) == first
                restored = stats()["user_kv_delta"]
                assert restored["hits"] == filled["hits"] + 1
                assert restored["fills"] == filled["fills"]
                return first

            reference = populate("cold-A", target, False)
            assert llm.reset_prefix_cache()
            assert exercise() == reference
            # Reload must invalidate the correction even for the same UID and version.
            llm.collective_rpc("reload_weights", kwargs={"weights_path": str(checkpoint)})
            rebuilt = exercise()
            assert rebuilt != reference
            assert llm.reset_prefix_cache()
            assert populate("cold-B", target, False) == rebuilt
            return

        reference = populate("cold-A", target, False)
        assert llm.reset_prefix_cache()
        populate("same", source, False)
        assert populate("same", target, True) == reference
        # No explicit reset between A and B. The RPC owns invalidation.
        llm.collective_rpc("reload_weights", kwargs={"weights_path": str(checkpoint)})
        first = populate("same", target, False)
        assert first != reference
        assert populate("same", target, True) == first
        assert llm.reset_prefix_cache()
        assert populate("same", target, False) == first

        # The first cold source remains pinned. Neither an unconfigured query
        # (96) nor a fallback to a different group may silently replace it.
        other = 128 if source == 64 else 64
        shared = source != target
        for sequence, hits in (
            ((96, source, source, other, other), (False,) * 5),
            (
                (source, 96, source, other, other, source),
                (False, False, True, shared, shared, True),
            ),
        ):
            assert llm.reset_prefix_cache()
            for query, hit in zip(sequence, hits, strict=True):
                result = populate("mixed", query, hit)
                if query == target:
                    assert result == first
