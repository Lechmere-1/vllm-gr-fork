# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Host contract tests using real vLLM schedule and output records."""

from __future__ import annotations

from functools import partial
from types import ModuleType, SimpleNamespace
from typing import TYPE_CHECKING, Any, cast
from unittest.mock import Mock

import numpy as np
import pytest
import torch

if TYPE_CHECKING:
    from vllm_gr.constraints.backend import ConstraintMetadata, ConstraintOutput

pytestmark = [pytest.mark.l1, pytest.mark.cpu_test]


@pytest.fixture  # type: ignore[misc]
def native() -> SimpleNamespace:
    pytest.importorskip("vllm")

    from vllm.sampling_params import SamplingParams
    from vllm.v1.core.sched.output import (
        CachedRequestData,
        NewRequestData,
        SchedulerOutput,
    )
    from vllm.v1.request import Request

    from vllm_ascend_native.attention.backend import AscendAttentionImpl
    from vllm_ascend_native.attention.metadata import BeamDecodeMetadata
    from vllm_ascend_native.worker.model_runner import AscendModelRunner
    from vllm_gr.platforms.npu.gr import output
    from vllm_gr.platforms.npu.gr.beam import provider
    from vllm_gr.platforms.npu.gr.beam.runner import AscendBeamExecution
    from vllm_gr.platforms.npu.gr.config import resolve_options
    from vllm_gr.platforms.npu.gr.platform import AscendGRPlatform
    from vllm_gr.v1.beam.batch_contracts import (
        BEAM_BATCH_PROTOCOL_VERSION,
        BeamBatchItem,
        BeamBatchParams,
        BeamBatchRequest,
        BeamEngineCoreRequest,
        BeamOutputOptions,
    )
    from vllm_gr.v1.beam.dispatch import (
        GRDeviceStateRef,
        GRExecutionCapacity,
        GRRetireMetadata,
        GRStageKind,
        GRStageMetadata,
    )

    return SimpleNamespace(
        SamplingParams=SamplingParams,
        CachedRequestData=CachedRequestData,
        NewRequestData=NewRequestData,
        SchedulerOutput=SchedulerOutput,
        Request=Request,
        BEAM_BATCH_PROTOCOL_VERSION=BEAM_BATCH_PROTOCOL_VERSION,
        BeamBatchRequest=BeamBatchRequest,
        BeamBatchItem=BeamBatchItem,
        BeamBatchParams=BeamBatchParams,
        BeamEngineCoreRequest=BeamEngineCoreRequest,
        BeamOutputOptions=BeamOutputOptions,
        GRDeviceStateRef=GRDeviceStateRef,
        GRStageMetadata=GRStageMetadata,
        GRStageKind=GRStageKind,
        GRExecutionCapacity=GRExecutionCapacity,
        GRRetireMetadata=GRRetireMetadata,
        AscendGRPlatform=AscendGRPlatform,
        resolve_options=resolve_options,
        AscendBeamExecution=partial(AscendBeamExecution, output_handler=output),
        AscendModelRunner=partial(
            AscendModelRunner,
            beam_provider=provider,
            stage_adapter=AscendGRPlatform().get_stage_adapter(),
        ),
        AscendAttentionImpl=AscendAttentionImpl,
        BeamDecodeMetadata=BeamDecodeMetadata,
    )


@pytest.mark.parametrize(  # type: ignore[misc]
    ("lengths", "steps", "widths", "expected"),
    [
        ((17,), 1, None, []),
        ((17,), 2, None, [[17, 17, 17]]),
        ((9, 4), 3, None, [[9, 9, 9, 4, 4, 4], [10, 10, 10, 5, 5, 5]]),
        ((7, 19, 2), 3, (1, 2, 3), [[7, 19, 2], [8, 8, 20, 20, 3, 3]]),
    ],
)
def test_session_inputs_share_one_buffer(
    native: SimpleNamespace,
    lengths: tuple[int, ...],
    steps: int,
    widths: tuple[int, ...] | None,
    expected: list[list[int]],
) -> None:
    execution = native.AscendBeamExecution(
        SimpleNamespace(device=torch.device("cpu")), SimpleNamespace(beam_sid_stage_vocab=False), {}
    )
    params = SimpleNamespace(
        beam_width=3, max_tokens=steps, temperature=0.7, dynamic_beam_widths=widths
    )
    execution._prepare_session_inputs(
        SimpleNamespace(beam_params=params), SimpleNamespace(num_prompt_tokens_by_request=lengths)
    )

    temperature = execution._temperatures
    torch.testing.assert_close(temperature, torch.tensor([0.7], dtype=torch.float32))
    if steps == 1:
        assert execution._prefix_lens is None
        assert not execution._decode_positions
        return

    prefix_lens = execution._prefix_lens
    torch.testing.assert_close(prefix_lens, torch.tensor(lengths, dtype=torch.int32))
    for positions, values in zip(execution._decode_positions, expected, strict=True):
        torch.testing.assert_close(positions, torch.tensor(values, dtype=torch.int64))
    for tensor in (prefix_lens, *execution._decode_positions):
        assert tensor.is_contiguous()
        assert tensor.untyped_storage().data_ptr() == temperature.untyped_storage().data_ptr()


def test_minionerec_uses_resolved_head_size(native: SimpleNamespace) -> None:
    from vllm_gr.config import GRConfig
    from vllm_gr.config.models import DeploymentOptions

    # Qwen2 does not serialize head_dim. vLLM resolves 1536 / 12 to 128.
    hf = SimpleNamespace(model_type="qwen2", num_hidden_layers=28, num_key_value_heads=2)
    model = SimpleNamespace(
        architecture="Qwen2ForCausalLM",
        runner_type="generate",
        convert_type="none",
        hf_config=hf,
        get_head_size=lambda: 128,
        dtype=torch.bfloat16,
        quantization=None,
    )
    config = SimpleNamespace(
        model_config=model,
        scheduler_config=SimpleNamespace(max_num_seqs=4, max_num_batched_tokens=1024),
    )
    runner = native.AscendModelRunner(config, torch.device("cpu"))
    runner._validate_model()
    assert native.AscendGRPlatform().beam_kv_geometry(config) == (2, 128)
    gr = GRConfig(
        beam_max_width=50,
        beam_max_decode_steps=3,
        deployment=DeploymentOptions(beam_batch_sizes=(1, 4)),
    )
    execution = native.AscendBeamExecution(runner, gr, {})
    # K and V, two banks, 28 layers, 4 x 50 rows, 2 KV heads, 2 suffix steps, BF16.
    kv_bytes = 2 * 2 * 28 * 4 * 50 * 2 * 2 * 128 * 2
    offsets = 4 * 8  # One int64 offset per request. Scratch holds only KV data.
    assert execution.suffix_memory_bytes() == kv_bytes + offsets


@pytest.mark.parametrize(  # type: ignore[misc]
    ("architecture", "runner_type", "convert_type", "quantization"),
    [
        ("Qwen2ForRewardModel", "generate", "none", None),
        ("Qwen2ForSequenceClassification", "generate", "none", None),
        ("Qwen2ForCausalLM", "generate", "none", "awq"),
        ("Qwen2ForCausalLM", "pooling", "embed", None),
        ("Qwen2ForCausalLM", "pooling", "classify", None),
        ("Qwen2ForCausalLM", "pooling", "none", None),
        ("Qwen2ForCausalLM", "generate", "embed", None),
    ],
)
def test_unsupported_qwen2_variants(
    native: SimpleNamespace,
    architecture: str,
    runner_type: str,
    convert_type: str,
    quantization: str | None,
) -> None:
    model = SimpleNamespace(
        architecture=architecture,
        runner_type=runner_type,
        convert_type=convert_type,
        hf_config=SimpleNamespace(model_type="qwen2"),
        dtype=torch.bfloat16,
        quantization=quantization,
    )
    runner = native.AscendModelRunner(SimpleNamespace(model_config=model), torch.device("cpu"))
    with pytest.raises(NotImplementedError, match="unquantized Qwen2ForCausalLM"):
        runner._validate_model()


def test_native_gr_worker_platform_uses_upstream_attention_seam(
    native: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    import vllm.platforms as vllm_platforms
    from vllm.config import set_current_vllm_config
    from vllm.platforms.interface import Platform, PlatformEnum
    from vllm.v1.attention.backends.registry import AttentionBackendEnum
    from vllm.v1.attention.selector import AttentionSelectorConfig
    from vllm.v1.worker.worker_base import WorkerBase

    from vllm_ascend_native.platform import AscendPlatform
    from vllm_gr import platforms
    from vllm_gr.config import GRAttentionBackend, GRConfig
    from vllm_gr.platforms.errors import UnsupportedBackendError
    from vllm_gr.platforms.interface import GRPlatform
    from vllm_gr.platforms.npu.gr.worker import AscendGRWorker

    original = native.AscendGRPlatform.native_platform_type()
    for name in ("_current_gr_platform", "_native_platform", "_vendor_platform"):
        monkeypatch.setattr(platforms, name, None)
    unregistered = type(
        "OtherPlatform",
        (Platform,),
        {
            "_enum": PlatformEnum.OOT,
            "device_type": "npu",
            "__module__": "other_accelerator.platform",
        },
    )()
    monkeypatch.setattr(vllm_platforms, "current_platform", unregistered)
    with pytest.raises(UnsupportedBackendError, match="No GR integration"):
        platforms.get_current_gr_platform()
    monkeypatch.setattr(vllm_platforms, "current_platform", original)
    assert platforms.npu_platform_plugin() == ("vllm_gr.platforms.npu.gr.platform.AscendGRPlatform")
    config = SimpleNamespace(
        additional_config={},
        attention_config=SimpleNamespace(backend=None, backend_per_kind={}),
    )
    GRConfig(beam_max_width=4, attention_backend=GRAttentionBackend.CUSTOM).write_to_vllm_config(
        config
    )

    external = type(
        "ExternalPlatform", (GRPlatform, AscendPlatform), {"native_platform_type": AscendPlatform}
    )()
    monkeypatch.setattr(WorkerBase, "__init__", lambda *args: None)
    with monkeypatch.context() as patch:
        patch.setattr(platforms, "get_current_gr_platform", lambda: external)

        def assert_rejected(
            error: type[Exception] = RuntimeError, match: str = "stage adapter"
        ) -> None:
            with pytest.raises(error, match=match):
                AscendGRWorker(cast(Any, config), 0, 0, "local")
            assert vllm_platforms.current_platform is original
            assert config.attention_config.backend is None
            assert config.attention_config.backend_per_kind == {}

        assert_rejected()
        adapter = SimpleNamespace(initialize=Mock(), execute_model=Mock(), sample_tokens=Mock())
        patch.setattr(external, "get_stage_adapter", lambda: adapter, raising=False)
        assert_rejected()
        adapter.graph_status = False
        assert_rejected()

        from vllm_ascend_native.worker.model_runner import StageAdapter
        from vllm_gr.platforms.npu.gr import runner as gr_runner

        partial = type(
            "Partial",
            (StageAdapter,),
            {
                name: staticmethod(getattr(gr_runner, name))
                for name in ("initialize", "execute_model", "graph_status")
            },
        )
        patch.setattr(external, "get_stage_adapter", partial)
        assert_rejected(TypeError, "sample_tokens")
        patch.setattr(external, "get_stage_adapter", lambda: partial)
        assert_rejected(match="abstract")
        concrete = type(
            "Concrete", (partial,), {"sample_tokens": lambda self, runner, grammar_output: None}
        )
        patch.setattr(external, "get_stage_adapter", lambda: concrete)
        assert_rejected(match="sample_tokens")

    worker = AscendGRWorker(cast(Any, config), 0, 0, "local")
    selected = vllm_platforms.current_platform
    assert isinstance(selected, native.AscendGRPlatform)
    assert worker._stage_adapter is selected.get_stage_adapter()
    assert platforms.get_vendor_platform() is original
    assert platforms.get_current_gr_platform() is selected
    assert config.attention_config.backend is AttentionBackendEnum.CUSTOM
    selector = AttentionSelectorConfig(
        head_size=128, dtype=torch.bfloat16, kv_cache_dtype="auto", block_size=128
    )
    with set_current_vllm_config(config):
        assert selected.get_attn_backend_cls(AttentionBackendEnum.CUSTOM, selector) == (
            "vllm_ascend_native.attention.backend.AscendAttentionBackend"
        )
        with pytest.raises(ValueError, match="non-causal attention not supported"):
            selected.get_attn_backend_cls(
                AttentionBackendEnum.CUSTOM, selector._replace(use_non_causal=True)
            )
    assert not platforms.install_gr_platform_on_worker(config)


@pytest.mark.parametrize("reverse_prefill", [False, True])  # type: ignore[misc]
def test_platform_limits_and_eager_stage_receipts(
    native: SimpleNamespace, monkeypatch: pytest.MonkeyPatch, reverse_prefill: bool
) -> None:
    v = native
    from vllm_gr.config import GRConfig
    from vllm_gr.config.models import DeploymentOptions

    config = SimpleNamespace(
        additional_config={},
        model_config=SimpleNamespace(
            hf_config=SimpleNamespace(num_key_value_heads=1),
            get_head_size=lambda: 128,
            enforce_eager=True,
            max_model_len=512,
            get_vocab_size=lambda: 8,
        ),
        scheduler_config=SimpleNamespace(max_num_seqs=4, max_num_batched_tokens=32),
    )
    GRConfig(
        beam_max_width=4,
        beam_max_decode_steps=3,
        beam_graph_enabled=False,
        deployment=DeploymentOptions(prefill_graph_enabled=False),
    ).write_to_vllm_config(config)
    platform = v.AscendGRPlatform()
    config.parallel_config = SimpleNamespace(
        worker_cls="vllm_ascend_native.worker.worker.AscendWorker"
    )
    platform.check_and_update_gr_config(config)
    assert config.parallel_config.worker_cls == platform.get_gr_worker_cls()
    limits = platform.get_beam_limits(config)
    assert limits.runner_generation == "v2" and limits.max_decode_rows == 32
    assert platform.get_gr_worker_cls() == "vllm_gr.platforms.npu.gr.worker.AscendGRWorker"
    assert platform.default_use_v2_model_runner is True
    assert platform.beam_attention_backend_cls == (
        "vllm_ascend_native.attention.backend.AscendAttentionBackend"
    )
    assert platform.requires_beam_only

    calls = []
    ops: Any = ModuleType("custom_ops_lib")

    def write(
        pool_k: torch.Tensor,
        pool_v: torch.Tensor,
        curr_k: torch.Tensor,
        curr_v: torch.Tensor,
        block_table: torch.Tensor,
        step: torch.Tensor,
    ) -> None:
        b, w, h, _, d = pool_k.shape
        pos = step.item() - 1
        assert block_table.tolist() == list(range(b))
        pool_k[:, :, :, pos] = curr_k.reshape(b, w, h, d)
        pool_v[:, :, :, pos] = curr_v.reshape(b, w, h, d)

    def xattention(
        query: torch.Tensor,
        shared_k: torch.Tensor,
        shared_v: torch.Tensor,
        suffix_k: torch.Tensor,
        suffix_v: torch.Tensor,
        table: torch.Tensor,
        suffix_table: torch.Tensor | None,
        lengths: torch.Tensor,
        step: torch.Tensor,
        scale: float,
    ) -> torch.Tensor:
        calls.append((query.shape[0], step.item(), table.tolist(), lengths.tolist()))
        assert suffix_table is None
        return query

    ops.cache_unshared_kv = write
    ops.x_attention = xattention
    monkeypatch.setitem(__import__("sys").modules, "custom_ops_lib", ops)
    monkeypatch.setitem(__import__("sys").modules, "torch_npu", None)

    runner = v.AscendModelRunner(config, torch.device("cpu"))
    runner.model = torch.nn.Identity()
    monkeypatch.setattr("vllm_gr.v1.worker.runner.initialize_gr_attention", lambda _: None)
    runner.stage_adapter.initialize(runner)
    assert runner.beam_execution.runner is runner
    assert runner.graph_manager is None
    assert runner.graph_reserved_bytes() == 0
    assert not runner.capture_startup_graphs()
    status = runner.gr_graph_status()
    assert status["mode"] == "eager"
    assert status["full_dispatches"] == status["fallbacks"] == 0
    _prepare_cpu_runner(runner)
    assert runner.execute_model(v.SchedulerOutput.make_empty()).req_ids == []
    cache = runner.kv_cache.caches["layer"]
    impl = v.AscendAttentionImpl(2, 128, 128**-0.5, 1)
    decode_metadata = []
    decode_positions = []
    prefill_table = []

    def forward(
        tokens: torch.Tensor,
        positions: torch.Tensor,
        logits_indices: tuple[int, ...],
        metadata: Any,
        **kwargs: Any,
    ) -> torch.Tensor:
        if isinstance(metadata, v.BeamDecodeMetadata):
            decode_metadata.append(metadata)
            decode_positions.append(positions)
            rows = len(tokens)
            q = torch.ones((rows, 2, 128), dtype=torch.float16)
            k = tokens.reshape(rows, 1, 1).expand(rows, 1, 128).to(torch.float16).contiguous()
            impl.forward(
                SimpleNamespace(layer_name="layer"), q, k, k, cache, metadata, torch.empty_like(q)
            )
        else:
            prefill_table.append(metadata.block_table)
            assert runner.beam_execution._decode_block_table is not None
        # Independent, deterministic full-vocabulary score rows.
        return torch.arange(8, dtype=torch.float32).repeat(len(logits_indices), 1)

    runner._forward = forward
    event_waits = []
    monkeypatch.setattr(
        runner.beam_execution,
        "_copy_terminal",
        lambda packed: (
            packed.clone(),
            SimpleNamespace(synchronize=lambda: event_waits.append(True)),
        ),
    )

    ids = ("batch", "member")
    frames = _stage_frames(v, ids, 1, trie_ids=(0, 0), reverse_prefill=reverse_prefill)
    temperatures = []
    for index, frame in enumerate(frames):
        assert runner.execute_model(frame) is None
        temperatures.append(runner.beam_execution._temperatures)
        from vllm.v1.outputs import AsyncModelRunnerOutput

        output = runner.sample_tokens(None)
        if index == 2:
            assert isinstance(output, AsyncModelRunnerOutput)
            assert runner.beam_execution.session is not None and not event_waits
            output = output.get_output()
            assert event_waits == [True]
        else:
            assert not isinstance(output, AsyncModelRunnerOutput)
        assert output.req_ids == list(ids) and output.sampled_token_ids == [[0], [0]]
        receipt = output.gr_worker_results[ids[0]]
        assert receipt.dispatch_id == index
        assert receipt.finished == (index == 2)
        if index < 2:
            assert receipt.terminal_result is None and not receipt.resources_released
        else:
            assert receipt.resources_released
            terminal = receipt.terminal_result
            assert terminal.failure is None and len(terminal.output.items) == 2
            assert all(len(item.sequences) == 3 for item in terminal.output.items)
            assert all(
                len(row.token_ids) == 3 for item in terminal.output.items for row in item.sequences
            )
    assert calls == [(4, 1, [[1], [2]], [3, 2]), (8, 2, [[1], [2]], [3, 2])]
    assert temperatures[0] is temperatures[1] is temperatures[2]
    assert decode_metadata[0].prefix_lens is decode_metadata[1].prefix_lens
    assert decode_metadata[0].block_table is decode_metadata[1].block_table
    assert (decode_metadata[0].block_table is prefill_table[0]) is not reverse_prefill
    assert decode_metadata[0].block_table.tolist() == [[1], [2]]
    assert decode_positions[0].tolist() == [3, 3, 2, 2]
    assert decode_positions[1].tolist() == [4, 4, 4, 4, 3, 3, 3, 3]
    assert (
        decode_positions[0].untyped_storage().data_ptr()
        == decode_positions[1].untyped_storage().data_ptr()
    )
    assert runner.beam_execution._temperatures is None
    assert runner.beam_execution._prefix_lens is None
    assert runner.beam_execution._decode_block_table is None
    assert not runner.beam_execution._decode_positions
    assert not runner.requests and not runner.beam_execution.suffix
    assert not cache.any()

    retire = _retirement(v, ids[0], 1, 5)
    assert runner.execute_model(retire).gr_retire_result.released
    assert runner.execute_model(retire).gr_retire_result.released


class _LeaseTestBackend:
    """A version-specific table and projection for lifecycle-only testing."""

    def __init__(self, digest: str) -> None:
        self.info = SimpleNamespace(
            table_metadata=SimpleNamespace(trie_count=2, artifact_digest=digest, vocab_size=8),
            max_top_k=4,
            max_rows=16,
            backend="platform",
        )
        self.vocab_slice = None
        self.stage_projection = SimpleNamespace(compute_logits=self.project)
        self.projected: list[int] = []
        self.selected: list[tuple[int, tuple[int, ...]]] = []
        self.closed = False
        self.fail_sample = False

    def project(self, hidden_states: torch.Tensor, stage_index: int) -> torch.Tensor:
        assert not self.closed
        self.projected.append(stage_index)
        return torch.arange(8, dtype=torch.float32).repeat(hidden_states.shape[0], 1)

    def select_for_rows(
        self, logits: torch.Tensor, metadata: ConstraintMetadata, trie_ids: tuple[int, ...]
    ) -> ConstraintOutput:
        from vllm_gr.platforms.npu.gr.beam.candidates import (
            select_unconstrained_candidates,
        )

        assert not self.closed
        self.selected.append((metadata.current_step, trie_ids))
        if self.fail_sample:
            raise RuntimeError("injected table selection failure")
        # Candidate legality is covered by test_candidates.py; here we exercise
        # the real native stage lifecycle with a version-observable selector.
        return select_unconstrained_candidates(logits, metadata.temperatures, metadata.top_k)

    def close(self) -> None:
        assert not self.closed
        self.closed = True


def _stage_frames(
    v: Any,
    ids: tuple[str, str],
    generation: int,
    *,
    trie_ids: tuple[int, int] = (0, 1),
    reverse_prefill: bool = False,
) -> list[Any]:
    params = v.BeamBatchParams(
        beam_width=4,
        max_tokens=3,
        temperature=0.0,
        stop_token_ids=(),
        ignore_stop_tokens=True,
        dynamic_beam_widths=(2, 4, 3),
        per_parent_beam_widths=(2, 3, 2),
    )
    options = v.BeamOutputOptions(3, False, True, True)
    prompts = ([1, 2, 3], [3, 4])
    items = []
    native_requests = []
    for i, (rid, prompt) in enumerate(zip(ids, prompts)):
        request = v.BeamEngineCoreRequest(
            request_id=rid,
            prompt_token_ids=np.array(prompt, dtype=np.int64),
            mm_features=None,
            sampling_params=v.SamplingParams(max_tokens=3, ignore_eos=True),
            pooling_params=None,
            arrival_time=0.0,
            lora_request=None,
            cache_salt=None,
            data_parallel_rank=None,
        )
        items.append(v.BeamBatchItem(i, request, trie_ids[i]))
        native_requests.append(
            v.Request(rid, prompt, v.SamplingParams(max_tokens=3, ignore_eos=True), None)
        )
    batch = v.BeamBatchRequest(v.BEAM_BATCH_PROTOCOL_VERSION, ids[0], tuple(items), params, options)
    capacity = v.GRExecutionCapacity(4)
    frames = []
    for index in range(3):
        frame = v.SchedulerOutput.make_empty()
        if index == 0:
            frame.scheduled_new_reqs = [
                v.NewRequestData.from_request(req, ([i + 1],), req.prefill_token_ids)
                for i, req in enumerate(native_requests)
            ]
            pairs = list(zip(ids, map(len, prompts)))
            frame.num_scheduled_tokens = dict(reversed(pairs) if reverse_prefill else pairs)
        else:
            frame.scheduled_cached_reqs = v.CachedRequestData(
                req_ids=list(ids),
                new_token_ids=[],
                new_block_ids=[None, None],
                num_computed_tokens=[len(p) + index - 1 for p in prompts],
                num_output_tokens=[index, index],
            )
            frame.num_scheduled_tokens = dict.fromkeys(ids, 1)
        frame.total_num_scheduled_tokens = sum(frame.num_scheduled_tokens.values())
        metadata = v.GRStageMetadata(
            session_id=ids[0],
            dispatch_id=index,
            stage_index=index,
            kind=v.GRStageKind.PREFILL if index == 0 else v.GRStageKind.DECODE,
            decode_step=None if index == 0 else index - 1,
            is_last_stage=index == 2,
            input_device_state=None if index == 0 else v.GRDeviceStateRef(ids[0], index - 1),
            output_device_state=v.GRDeviceStateRef(ids[0], index),
            beam_params=params,
            output_options=options,
            num_prompt_tokens=5,
            session_init=batch if index == 0 else None,
            owner_generation=generation,
            execution_capacity=capacity,
            request_ids=ids,
            num_prompt_tokens_by_request=(3, 2),
        )
        frame.gr_stage_metadata = {ids[0]: metadata}
        frames.append(frame)
    return frames


def _retirement(v: Any, session_id: str, generation: int, retire_id: int) -> Any:
    frame = v.SchedulerOutput.make_empty()
    frame.gr_retire_metadata = v.GRRetireMetadata(session_id, generation, retire_id)
    return frame


def test_replay_rejection_reports_failure_only_on_original_dispatch(
    native: SimpleNamespace,
) -> None:
    from vllm_gr.v1.beam.dispatch import GRRetireResult
    from vllm_gr.v1.worker.model_runner_contracts import UserKVGraphReplayRejected

    runner = native.AscendModelRunner(SimpleNamespace(), torch.device("cpu"))
    _prepare_cpu_runner(runner)
    runner.beam_execution = native.AscendBeamExecution(
        runner, SimpleNamespace(beam_sid_stage_vocab=False), {}
    )
    runner.execute_step = Mock(side_effect=UserKVGraphReplayRejected("shape mismatch"))
    for index, frame in enumerate(_stage_frames(native, ("batch", "member"), 7)):
        runner.execute_model(frame)
        result = runner.sample_tokens(None)
        assert result.sampled_token_ids == [[], []]
        receipt = result.gr_worker_results["batch"]
        assert receipt.dispatch_id == index and receipt.finished and not receipt.resources_released
        if index == 0:
            failure = receipt.terminal_result.failure
            assert failure.code == "user_kv_replay_rejected" and failure.message == "shape mismatch"
        else:
            assert receipt.terminal_result is None
    runner.execute_step.assert_called_once()
    retired = runner.execute_model(_retirement(native, "batch", 7, 13))
    assert retired.gr_retire_result == GRRetireResult("batch", 7, 13, True)


def _prepare_cpu_runner(runner: Any) -> None:
    runner._gr_ready = True
    runner._weights_valid = True  # The fixture substitutes the loaded model.
    runner.synchronize = lambda: None
    cache = torch.zeros((2, 10, 128, 1, 128), dtype=torch.float16)
    runner.kv_cache = SimpleNamespace(
        caches={"layer": cache},
        block_size=128,
        num_blocks=10,
        apply_scheduler_updates=lambda frame: None,
    )
    runner._mask = lambda: None


@pytest.mark.parametrize("pages", [234, 235])  # type: ignore[misc]
@pytest.mark.parametrize("device", ["npu", "cpu"])  # type: ignore[misc]
def test_runner_prefill_at_correction_index_limit(
    native: SimpleNamespace, monkeypatch: pytest.MonkeyPatch, pages: int, device: str
) -> None:
    from unittest.mock import Mock

    from vllm_ascend_native.graph.manager import RepeatRoute
    from vllm_ascend_native.graph.user_kv import AscendUserKVPrefill
    from vllm_gr.platforms.npu.repeat_delta import RepeatDeltas
    from vllm_gr.user_kv import UserKVPrefillPlan

    cached = pages * 128
    full = cached + 1
    request = native.Request("r", [7] * full, native.SamplingParams(max_tokens=3), None)
    request.num_computed_tokens = cached
    frame = native.SchedulerOutput.make_empty()
    frame.scheduled_new_reqs = [
        native.NewRequestData.from_request(
            request, (list(range(pages + 1)),), request.prefill_token_ids
        )
    ]
    frame.num_scheduled_tokens = {"r": 1}
    frame.total_num_scheduled_tokens = 1

    runner = native.AscendModelRunner(SimpleNamespace(), torch.device("cpu"))
    _prepare_cpu_runner(runner)
    layer = torch.empty((2, 2 * pages + 2, 128, 8, 128), dtype=torch.bfloat16, device="meta")
    runner.kv_cache.caches = dict.fromkeys(range(28), layer)
    runner.kv_cache.num_blocks = pages + 1
    runner.kv_cache.device = SimpleNamespace(type=device)
    store = RepeatDeltas(budget=64 << 20, page_offset=1, pages=pages)
    stage, remember = Mock(), Mock()
    monkeypatch.setattr(store, "stage", stage)
    monkeypatch.setattr(store, "remember", remember)
    runner.graph_manager = SimpleNamespace(
        repeat_routes={(full, 1): RepeatRoute(full, 1), (full + 1, 2): RepeatRoute(full + 1, 2)},
        repeat_deltas=store,
    )
    runner.beam_execution = SimpleNamespace(pending_fill=None)
    runner._forward = Mock(return_value=torch.zeros(1, 8))
    plan = UserKVPrefillPlan("populate", cached, (1, full + 1, 0))
    runner.execute_step(
        frame,
        decode_token_ids={},
        user_kv_prefill=AscendUserKVPrefill(
            plan.cached_tokens, full, plan.repeat, plan.repeat_source
        ),
    )

    runner._forward.assert_called_once()
    tokens, _, indices, metadata = runner._forward.call_args.args
    assert len(tokens) == full and indices == (cached,)
    assert runner._forward.call_args.kwargs["device_logits_indices"].tolist() == [cached]
    assert metadata.query_start_loc == (0, full)
    assert runner._forward.call_args.kwargs["user_kv_prefill"] == AscendUserKVPrefill(
        0, full, repeat=False
    )
    assert plan.repeat_source == (1, full + 1, 0)
    assert metadata.block_table.tolist() == [list(range(pages + 2, 2 * pages + 2)) + [pages]]
    assert stage.call_count == int(pages == 234 and device == "npu")
    assert stage.return_value.start.call_count == stage.call_count
    assert remember.call_count == int(pages == 234 and device == "cpu")
    assert store.bypasses == int(pages == 235)


def _lease_test_runner(v: Any, wrapper: Any) -> Any:
    runner = v.AscendModelRunner(SimpleNamespace(), torch.device("cpu"))
    _prepare_cpu_runner(runner)
    runner.beam_execution = v.AscendBeamExecution(
        runner,
        SimpleNamespace(beam_sid_stage_vocab=False),
        {"stage_lm_head": True},
        wrapper,
    )

    def forward(
        tokens: torch.Tensor,
        positions: torch.Tensor,
        logits_indices: tuple[int, ...],
        metadata: Any,
        **kwargs: Any,
    ) -> torch.Tensor:
        projection = kwargs["logits_projection"]
        assert projection is not None, "the leased table must own its stage projection"
        return projection(torch.ones(len(logits_indices), 1))

    runner._forward = forward
    return runner


def test_online_constraint_reload_keeps_active_table_and_projection_until_retirement(
    native: SimpleNamespace,
) -> None:
    from vllm_gr.constraints.versioned_table import VersionedConstraintTable

    old, new = _LeaseTestBackend("old"), _LeaseTestBackend("new")
    wrapper = VersionedConstraintTable(old, loader=lambda _: new, retention_seconds=0)
    runner = _lease_test_runner(native, wrapper)
    execution = runner.beam_execution
    frames = _stage_frames(native, ("old-batch", "old-member"), 1)
    try:
        runner.execute_model(frames[0])
        runner.sample_tokens(None)
        old_version = execution._active_version
        assert execution._active_backend is old
        assert old.projected == [0] and old.selected == [(0, (0, 1))]

        wrapper.reload("new", "v2")
        assert wrapper.get() is new and wrapper.get(old_version) is old
        runner.execute_model(frames[1])
        runner.sample_tokens(None)
        assert execution._active_backend is old
        assert old.projected == [0, 1]
        assert old.selected == [(0, (0, 1)), (1, (0, 0, 1, 1))]
        assert cast(object, new.projected) == new.selected == []
        assert not old.closed

        # Cancellation retires the active resource owner, rather than changing
        # its table at the next stage boundary.
        retire = _retirement(native, "old-batch", 1, 5)
        assert runner.execute_model(retire).gr_retire_result.released
        assert old.closed and execution._active_backend is None
        execution.assert_drained()

        next_frames = _stage_frames(native, ("new-batch", "new-member"), 2)
        runner.execute_model(next_frames[0])
        runner.sample_tokens(None)
        assert execution._active_backend is new
        assert new.projected == [0] and new.selected == [(0, (0, 1))]

        # A repeated retirement receipt can never release a newer owner.
        runner.execute_model(retire)
        assert execution._active_backend is new
        assert execution._active_version == "v2" and not new.closed
        assert runner.execute_model(
            _retirement(native, "new-batch", 2, 6)
        ).gr_retire_result.released
        execution.assert_drained()
    finally:
        execution.close()
        wrapper.close()


@pytest.mark.parametrize("failure_stage", ["execute", "execute_then_sample", "sample"])  # type: ignore[misc]
def test_failed_first_stage_retires_held_constraint_version(
    native: SimpleNamespace, failure_stage: str
) -> None:
    from vllm_gr.constraints.versioned_table import VersionedConstraintTable

    old, new = _LeaseTestBackend("old"), _LeaseTestBackend("new")
    wrapper = VersionedConstraintTable(old, loader=lambda _: new, retention_seconds=0)
    runner = _lease_test_runner(native, wrapper)
    execution = runner.beam_execution
    frames = _stage_frames(native, ("failed-batch", "failed-member"), 1)
    original_forward = runner._forward
    try:
        if failure_stage != "sample":

            def failed_forward(*args: Any, **kwargs: Any) -> None:
                raise RuntimeError("injected forward failure")

            runner._forward = failed_forward
            with pytest.raises(RuntimeError, match="injected forward failure") as failed:
                runner.execute_model(frames[0])
            runner._forward = original_forward
        else:
            old.fail_sample = True
            runner.execute_model(frames[0])
            with pytest.raises(RuntimeError, match="injected table selection failure"):
                runner.sample_tokens(None)

        assert execution._active_backend is old
        assert execution._failed
        held = execution._active_version
        wrapper.reload("new", "v2")
        assert wrapper.get(held) is old and not old.closed

        # A wrong generation cannot retire the failed owner.
        stale = _retirement(native, "failed-batch", 2, 5)
        with pytest.raises((ValueError, RuntimeError)):
            runner.execute_model(stale)
        assert execution._active_backend is old and not old.closed
        if failure_stage == "execute_then_sample":
            with pytest.raises(RuntimeError, match="injected forward failure") as sampled:
                runner.sample_tokens(None)
            assert sampled.value is failed.value
            with pytest.raises(RuntimeError, match="No pending"):
                runner.sample_tokens(None)

        retire = _retirement(native, "failed-batch", 1, 5)
        assert runner.execute_model(retire).gr_retire_result.released
        assert old.closed and execution._active_version is None
        execution.assert_drained()

        # A genuine retirement clears any pending fault before the next session.
        next_frames = _stage_frames(native, ("recovered-batch", "recovered-member"), 2)
        runner.execute_model(next_frames[0])
        runner.sample_tokens(None)
        assert new.projected == [0] and new.selected == [(0, (0, 1))]
        assert runner.execute_model(
            _retirement(native, "recovered-batch", 2, 6)
        ).gr_retire_result.released
        execution.assert_drained()
    finally:
        execution.close()
        wrapper.close()


@pytest.mark.parametrize("include_scores", [False, True])  # type: ignore[misc]
@pytest.mark.parametrize("include_parents", [False, True])  # type: ignore[misc]
def test_terminal_packed_payload_keeps_exact_optional_fields(
    native: SimpleNamespace, include_scores: bool, include_parents: bool
) -> None:
    from vllm_ascend_native.beam.state import BeamState

    execution = native.AscendBeamExecution(
        SimpleNamespace(), SimpleNamespace(beam_sid_stage_vocab=False), {}
    )
    # IDs greater than 2**24 must not lose bits by packing through float32.
    tokens = torch.tensor([[[16777217, 2], [3, 4], [0, 0]]], dtype=torch.int32)
    scores = torch.tensor([[-0.1234567, -1.234567, -float("inf")]], dtype=torch.float32)
    parents = torch.tensor([[[0, 1], [0, 2], [0, 0]]])
    valid = torch.tensor([[True, True, False]])
    execution.beams = BeamState(tokens, scores, parents, valid)
    metadata = SimpleNamespace(
        output_options=native.BeamOutputOptions(3, False, include_scores, include_parents),
        beam_params=SimpleNamespace(ignore_stop_tokens=True, stop_token_ids=()),
        session_id="packed",
    )
    from vllm_gr.platforms.npu.gr.output import format_terminal

    packed, steps = execution._pack_terminal(metadata)
    terminal = format_terminal(packed, metadata, ("packed",), steps)
    assert terminal.failure is None
    rows = terminal.output.items[0].sequences
    assert [row.token_ids for row in rows] == [(16777217, 2), (3, 4)]
    assert [row.cumulative_logprob for row in rows] == (
        scores[0, :2].tolist() if include_scores else [None, None]
    )
    expected_parents: list[tuple[int, ...]] = [(0, 1), (0, 2)] if include_parents else [(), ()]
    assert [row.parent_beam_indices for row in rows] == expected_parents


def test_terminal_stop_tokens_preserve_truncation_and_length_ranking(
    native: SimpleNamespace,
) -> None:
    from vllm_ascend_native.beam.state import BeamState
    from vllm_gr.platforms.npu.gr.output import format_terminal

    execution = native.AscendBeamExecution(
        SimpleNamespace(), SimpleNamespace(beam_sid_stage_vocab=False), {}
    )
    execution.beams = BeamState(
        torch.tensor([[[10, 99, 11], [20, 21, 22]]], dtype=torch.int32),
        torch.tensor([[-1.0, -1.1]], dtype=torch.float32),
        torch.tensor([[[0, 1, 1], [0, 2, 2]]], dtype=torch.int32),
        torch.ones((1, 2), dtype=torch.bool),
    )
    metadata = SimpleNamespace(
        output_options=native.BeamOutputOptions(2, False, False, True),
        beam_params=SimpleNamespace(
            ignore_stop_tokens=False, stop_token_ids=(99,), length_penalty=1.0
        ),
        num_prompt_tokens_by_request=(2,),
        session_id="stop-aware",
    )
    packed, steps = execution._pack_terminal(metadata)
    terminal = format_terminal(packed, metadata, ("stop-aware",), steps)
    assert terminal.failure is None
    rows = terminal.output.items[0].sequences
    assert [(row.token_ids, row.finish_reason, row.stop_token_id) for row in rows] == [
        ((20, 21, 22), "length", None),
        ((10,), "stop", 99),
    ]
    assert [row.parent_beam_indices for row in rows] == [(0, 2, 2), (0,)]
    assert all(row.cumulative_logprob is None for row in rows)


def test_prompt_table_refresh_only_when_physical_mapping_changes(native: SimpleNamespace) -> None:
    runner = SimpleNamespace(device=torch.device("cpu"))
    execution = native.AscendBeamExecution(runner, SimpleNamespace(beam_sid_stage_vocab=False), {})
    execution.request_ids = ("a", "b")
    rows = ((1, 2), (3,))
    table = torch.tensor([[1, 2], [3, 0]], dtype=torch.int32)
    execution._prepare_prefix_table(execution.request_ids, rows, table)
    assert execution._refresh_prompt_table(rows) is table

    changed = ((1, 4), (3,))
    refreshed = execution._refresh_prompt_table(changed)
    assert refreshed is not table
    assert refreshed.tolist() == [[1, 4], [3, 0]]
    assert execution._refresh_prompt_table(changed) is refreshed
    assert table.tolist() == [[1, 2], [3, 0]]


def test_ascend_options_are_native_namespaced(native: SimpleNamespace) -> None:
    from vllm_gr.config import GRConfig

    config = SimpleNamespace(additional_config={})
    GRConfig(beam_max_width=4, beam_max_decode_steps=3).write_to_vllm_config(config)
    assert native.resolve_options(config) == {}
    valid = {"enable_static_kernel": True, "enable_super_kernel": False}
    config.additional_config["ascend_gr"] = valid
    assert native.resolve_options(config) == valid
    for options, message in (
        ({"sid_stage_vocab": True}, "Unknown Ascend"),
        ({"enable_static_kernel": 1}, "must be a boolean"),
        ({"stage_lm_head": False}, r"ascend_gr\.stage_lm_head has moved to gr\.npu_stage_lm_head"),
        ({"decode_graph_widths": [2, 4]}, "Unknown Ascend"),
        ({"bsnd_capture_specs": "128,1"}, "Unknown Ascend"),
        ({"unknown": True}, "Unknown Ascend"),
    ):
        config.additional_config["ascend_gr"] = options
        with pytest.raises(ValueError, match=message):
            native.resolve_options(config)


@pytest.mark.parametrize("enabled", [True, False])  # type: ignore[misc]
def test_beam_rejects_sid_mode_mismatch_before_workspace(
    native: SimpleNamespace, enabled: bool
) -> None:
    from vllm_gr.config.models import ConstraintConfig, GRConfig

    gr = GRConfig(
        beam_max_width=4,
        beam_worker_decision=True,
        beam_sid_stage_vocab=enabled,
        constraint=ConstraintConfig(),
    )
    config = SimpleNamespace(
        model_config=SimpleNamespace(
            hf_config=SimpleNamespace(vocab_size=5), get_vocab_size=lambda: 5, enforce_eager=True
        ),
        scheduler_config=SimpleNamespace(max_num_seqs=4, max_num_batched_tokens=16),
    )
    runner = native.AscendModelRunner(config, torch.device("cpu"))
    runner.initialize_postprocessing_workspace = Mock()
    with pytest.raises(ValueError, match="sid_token_ids"):
        runner.initialize_beam(
            gr,
            {"stage_lm_head": False},
            output_handler=Mock(),
            sid_token_ids=None if enabled else ([1], [2], [3]),
        )
    runner.initialize_postprocessing_workspace.assert_not_called()


@pytest.mark.parametrize(  # type: ignore[misc]
    "groups",
    [
        ([0], [1]),
        ([0], [], [1]),
        ([True], [2], [3]),
        ([1.5], [2], [3]),
        ([-1], [1], [2]),
        ([1, 0], [2], [3]),
        ([1, 1], [2], [3]),
        ([0], [1], [0]),
    ],
)
def test_invalid_sid_groups_fail_before_device_allocation(
    native: SimpleNamespace, groups: Any
) -> None:
    from vllm_gr.platforms.npu.gr.beam.projection import StageVocabulary

    with pytest.raises(ValueError, match="SID"):
        StageVocabulary.from_token_ids(groups, 4, "cpu")


@pytest.mark.parametrize(  # type: ignore[misc]
    "hf_vocab_size,unpadded_size,output_size",
    [(64, None, 128), (160, None, 128), (128, 96, 128), (128, 96, 96)],
)
@pytest.mark.parametrize("path", ["stage", "full", "fallback"])  # type: ignore[misc]
def test_public_sid_stage_vocab_enables_native_selection(
    native: SimpleNamespace,
    monkeypatch: pytest.MonkeyPatch,
    path: str,
    hf_vocab_size: int,
    unpadded_size: int | None,
    output_size: int,
) -> None:
    from vllm.config import set_current_vllm_config
    from vllm.model_executor.layers.logits_processor import LogitsProcessor
    from vllm.model_executor.layers.vocab_parallel_embedding import (
        UnquantizedEmbeddingMethod,
    )
    from vllm.model_executor.models.qwen3 import Qwen3ForCausalLM

    from vllm_gr.config.parser import gr_config_from_mapping
    from vllm_gr.platforms.npu.gr.beam.candidates import (
        select_sid_stage_candidates,
    )

    gr = gr_config_from_mapping(
        {
            "gr": {
                "beam_width": [4, 4, 4],
                "candidate_width": [4, 4, 4],
                "max_decode_steps": 3,
                "worker_decision": True,
                "constraint_mode": "none",
                "sid_stage_vocab": True,
                "npu_stage_lm_head": path != "full",
            }
        }
    )
    config = SimpleNamespace(additional_config={}, model_config=None)
    gr.write_to_vllm_config(config)
    text_config = SimpleNamespace(vocab_size=128, unpadded_vocab_size=unpadded_size)
    logical_size = unpadded_size or text_config.vocab_size
    head: Any = torch.nn.Linear(128, 128, bias=False)
    with torch.no_grad():
        head.weight.copy_(torch.arange(128).view(-1, 1) / 4096)
    head.quant_method = UnquantizedEmbeddingMethod()
    head.tp_size = 1
    with set_current_vllm_config(config):
        processor = LogitsProcessor(text_config.vocab_size, org_vocab_size=output_size)
    model = SimpleNamespace(lm_head=head, logits_processor=processor)
    if path == "fallback":
        model.compute_logits = lambda hidden: processor(head, hidden)
    else:
        model.compute_logits = Qwen3ForCausalLM.compute_logits.__get__(model)
    compact = path == "stage"
    last_id = logical_size - 1
    tokens = {"<s_a_0>": 2, "<s_b_0>": 4, "<s_b_1>": last_id, "<s_c_0>": 8}
    config.model_config = SimpleNamespace(
        hf_config=SimpleNamespace(vocab_size=hf_vocab_size),
        hf_text_config=text_config,
        get_vocab_size=lambda: logical_size,
        enforce_eager=True,
        tokenizer="sid",
        tokenizer_mode="auto",
        tokenizer_revision="v1",
        trust_remote_code=False,
    )
    config.scheduler_config = SimpleNamespace(max_num_seqs=4, max_num_batched_tokens=16)
    tokenizer = Mock(return_value=SimpleNamespace(get_vocab=lambda: tokens))
    monkeypatch.setattr("vllm.tokenizers.get_tokenizer", tokenizer)
    monkeypatch.setattr("vllm_gr.v1.worker.runner.initialize_gr_attention", lambda _: None)

    def initialize() -> Any:
        runner = native.AscendModelRunner(config, torch.device("cpu"))
        runner.model = model
        runner.stage_adapter.initialize(runner)
        return runner.beam_execution

    execution = initialize()
    tokenizer.assert_called_once_with(
        "sid", tokenizer_mode="auto", trust_remote_code=False, revision="v1"
    )
    assert execution.stage_lm_head is compact
    vocab = execution.sid_vocab
    assert vocab.stage_token_ids[1].tolist() == [4, last_id]
    hidden = torch.stack((torch.ones(128), -torch.ones(128)))
    full = model.compute_logits(hidden)
    assert full.shape == (2, output_size)
    project = execution._projection(1)
    assert (project is not None) is compact
    logits = project(hidden) if compact else full
    family = full[:, [4, last_id]]
    if compact:
        torch.testing.assert_close(logits, family)
    result = select_sid_stage_candidates(logits, torch.ones(2), 3, 1, vocab, compact_logits=compact)
    assert vocab.full_vocab_size == output_size
    assert result.token_ids.tolist() == [[last_id, 4, 0], [4, last_id, 0]]
    assert result.valid_mask.tolist() == [[True, True, False]] * 2
    expected = family.sort(descending=True).values.log_softmax(-1)
    torch.testing.assert_close(result.logprobs[:, :2], expected)
    assert torch.isneginf(result.logprobs[:, 2]).all()

    for width in (logits.shape[1] - 1, logits.shape[1] + 1):
        with pytest.raises(ValueError, match="SID logits"):
            select_sid_stage_candidates(
                torch.zeros(2, width), torch.ones(2), 3, 1, vocab, compact_logits=compact
            )
    if logical_size < output_size and path != "fallback":
        runner = native.AscendModelRunner(config, torch.device("cpu"))
        runner.model = model
        with pytest.raises(ValueError, match="invalid SID token ID"):
            runner.initialize_beam(
                gr,
                {"stage_lm_head": compact},
                output_handler=Mock(),
                sid_token_ids=([2], [4, logical_size], [8]),
            )
    tokens["<s_b_1>"] = logical_size
    with pytest.raises(ValueError, match="invalid token ID"):
        initialize()


@pytest.mark.parametrize(  # type: ignore[misc]
    "extra, error",
    [
        ({}, "all three families"),
        ({"<s_c_1>": 0}, "duplicate"),
        ({"<s_c_1>": 2, "<s_c_01>": 3}, "duplicate"),
        ({"<s_c_1>": 4}, "invalid token ID"),
    ],
)
def test_invalid_sid_vocab(extra: dict[str, int], error: str) -> None:
    from vllm_gr.platforms.npu.gr.sid_vocab import parse_sid_vocab

    with pytest.raises(ValueError, match=error):
        parse_sid_vocab({"<s_a_0>": 0, "<s_b_0>": 1, **extra}, 4)


@pytest.mark.parametrize("backend", ["auto", "platform", "cpu", "cuda"])  # type: ignore[misc]
def test_native_constraint_backend_admission(native: SimpleNamespace, backend: str) -> None:
    from vllm_gr.config import GRConfig
    from vllm_gr.config.models import (
        ConstraintBackendKind,
        ConstraintConfig,
        ConstraintMode,
        ConstraintTableSpec,
    )

    config = SimpleNamespace(additional_config={})
    table = ConstraintTableSpec(
        path="/tmp/table.safetensors",
        enabled=True,
        backend=ConstraintBackendKind(backend),
        max_top_k=4,
        artifact_digest="sha256:" + "a" * 64,
        tokenizer_digest="sha256:" + "b" * 64,
    )
    GRConfig(
        beam_max_width=4, constraint=ConstraintConfig(ConstraintMode.TABLE, table)
    ).write_to_vllm_config(config)
    if backend in ("auto", "platform"):
        assert native.resolve_options(config) == {"stage_lm_head": True}
    else:
        with pytest.raises(ValueError, match="require backend: auto or platform"):
            native.resolve_options(config)


def test_beam_capacity_uses_admitted_batches_and_decode_budget(native: SimpleNamespace) -> None:
    from vllm_gr.config import GRConfig
    from vllm_gr.config.models import DeploymentOptions
    from vllm_gr.platforms.npu.gr.options import beam_capacity

    scheduler = SimpleNamespace(max_num_seqs=8, max_num_active_seqs=8, max_num_batched_tokens=1024)
    assert beam_capacity(GRConfig(beam_max_width=32), scheduler) == (4, 128)
    gr = GRConfig(beam_max_width=32, deployment=DeploymentOptions(beam_batch_sizes=(2, 4, 8)))
    assert beam_capacity(gr, scheduler) == (8, 256)
    scheduler.max_num_active_seqs = 6
    scheduler.max_num_batched_tokens = 96
    assert beam_capacity(gr, scheduler) == (4, 96)
    scheduler.max_num_active_seqs = 1
    with pytest.raises(ValueError, match="beam_batch_sizes"):
        beam_capacity(gr, scheduler)


@pytest.mark.parametrize("capture", [False, True])  # type: ignore[misc]
def test_startup_suffix_budget_covers_eager_decode_fallback(
    native: SimpleNamespace, capture: bool
) -> None:
    from vllm_ascend_native.beam.state import PackedSuffixKV
    from vllm_gr.config import GRConfig
    from vllm_gr.config.models import DeploymentOptions
    from vllm_gr.platforms.npu.gr.graph import build_graph_manager

    widths = (127, 127, 128)
    gr = GRConfig(
        beam_max_decode_steps=6,
        beam_graph_enabled=capture,
        deployment=DeploymentOptions(
            beam_batch_sizes=(4,),
            beam_width=widths,
            candidate_width=widths,
            prefill_graph_enabled=False,
        ),
    )
    model = SimpleNamespace(
        max_model_len=512,
        dtype=torch.bfloat16,
        hf_config=SimpleNamespace(num_hidden_layers=16, num_key_value_heads=8, head_dim=128),
        get_head_size=lambda: 128,
    )
    scheduler = SimpleNamespace(max_num_seqs=4, max_num_batched_tokens=512)
    ids = ("a", "b", "c", "d")
    states = {rid: SimpleNamespace(block_ids=(i,)) for i, rid in enumerate(ids)}
    caches = {
        str(i): torch.empty((2, 1, 128, 8, 128), dtype=model.dtype, device="meta")
        for i in range(16)
    }
    runner = SimpleNamespace(
        device=torch.device("meta"),
        vllm_config=SimpleNamespace(model_config=model, scheduler_config=scheduler),
        kv_cache=SimpleNamespace(
            caches=caches, block_size=128, apply_scheduler_updates=lambda _: None
        ),
        prepare_inputs=lambda *a, **kw: (states, None),
        _forward=lambda *a, **kw: None,
    )
    table = SimpleNamespace(info=SimpleNamespace(max_top_k=128))
    execution = native.AscendBeamExecution(runner, gr, {}, table)
    graph = runner.graph_manager = build_graph_manager(runner, gr, {})
    assert not graph.decode
    assert graph.decode_shapes == (((4, 128),) if capture else ())
    # Startup reserves runtime buffers before the graph manager allocates any bank.
    budget = execution.suffix_memory_bytes()
    mib = 1 << 20
    assert budget == (320 if capture else 128) * mib + 4 * 8
    if capture:
        bank = PackedSuffixKV.from_cache(caches, 4, 128, graph.steps, runner.device)
        graph.decode[4, 128] = SimpleNamespace(ready=False, suffix_bank=bank)
        assert execution.suffix_memory_budget().missing_bytes == budget
        graph.decode[4, 128].ready = True

    # Width 127 misses the captured width but inherits the session's full history.
    reload_budget = execution.suffix_memory_budget().missing_bytes
    params = SimpleNamespace(max_tokens=3, dynamic_beam_widths=widths, temperature=1.0)
    metadata = SimpleNamespace(
        beam_params=params, decode_step=0, stage_index=1, is_last_stage=False, user_kv_plan=None
    )
    view = SimpleNamespace(
        batch_size=4,
        input_width=127,
        output_width=127,
        request_ids=ids,
        num_prompt_tokens_by_request=(1,) * 4,
    )
    execution.beams = SimpleNamespace(
        width=127, latest_token_ids=torch.zeros(4, 127, device="meta")
    )
    execution._prepare_session_inputs(metadata, view)
    execution._decode(None, metadata, view)
    assert execution.suffix.steps == (5 if capture else 2)
    used = execution.suffix.storage.nbytes + execution._suffix_scratch.nbytes + 4 * 8
    assert used <= budget
    assert reload_budget == (used if capture else budget)


def test_native_constraint_candidate_capacity(native: SimpleNamespace) -> None:
    from vllm_gr.config import GRConfig
    from vllm_gr.config.models import (
        ConstraintConfig,
        ConstraintMode,
        ConstraintTableSpec,
        DeploymentOptions,
    )
    from vllm_gr.platforms.errors import GRDeviceRequestError

    config = SimpleNamespace(additional_config={})
    constraint = ConstraintConfig(
        ConstraintMode.TABLE,
        ConstraintTableSpec(
            path="/tmp/table.safetensors",
            enabled=True,
            max_top_k=64,
            artifact_digest="sha256:" + "a" * 64,
            tokenizer_digest="sha256:" + "b" * 64,
        ),
    )
    GRConfig(beam_max_width=128, constraint=constraint).write_to_vllm_config(config)
    with pytest.raises(
        ValueError, match="candidate_width=128 exceeds constraint_table.max_top_k=64"
    ):
        native.resolve_options(config)
    GRConfig(
        beam_max_width=128, beam_candidate_width=64, constraint=constraint
    ).write_to_vllm_config(config)
    with pytest.raises(ValueError, match="beam_candidate_width must equal beam_max_width"):
        native.resolve_options(config)
    GRConfig(
        deployment=DeploymentOptions(beam_width=(32, 128, 64), candidate_width=(32, 64, 64)),
        constraint=constraint,
    ).write_to_vllm_config(config)
    assert native.resolve_options(config) == {"stage_lm_head": True}

    platform = native.AscendGRPlatform()
    params = SimpleNamespace(
        beam_width=128,
        temperature=1.0,
        dynamic_beam_widths=(32, 128, 64),
        candidate_width=64,
        per_parent_beam_widths=None,
    )
    request = SimpleNamespace(beam_params=params)
    platform.validate_gr_request(config, request)
    params.dynamic_beam_widths = None
    with pytest.raises(GRDeviceRequestError, match="candidate_width must equal beam_width"):
        platform.validate_gr_request(config, request)
    params.dynamic_beam_widths = (32, 128, 64)
    for scalar, schedule in ((65, None), (None, None), (None, (32, 65, 64))):
        params.candidate_width = scalar
        params.per_parent_beam_widths = schedule
        with pytest.raises(GRDeviceRequestError, match="exceeds constraint_table.max_top_k=64"):
            platform.validate_gr_request(config, request)
    params.per_parent_beam_widths = (32, 64, 64)
    platform.validate_gr_request(config, request)


def test_native_unconstrained_horizon(native: SimpleNamespace) -> None:
    from vllm_gr.config import GRConfig

    config = SimpleNamespace(additional_config={})
    gr = GRConfig(beam_max_width=32, beam_max_decode_steps=6)
    gr.write_to_vllm_config(config)
    platform = native.AscendGRPlatform()
    params = SimpleNamespace(
        beam_width=32,
        max_tokens=6,
        temperature=1.0,
        candidate_width=32,
        dynamic_beam_widths=None,
        per_parent_beam_widths=None,
    )
    request = SimpleNamespace(beam_params=params)
    native.resolve_options(config)
    platform.validate_gr_request(config, request)
    params.max_tokens = 7
    with pytest.raises(ValueError, match="1..6 generated tokens"):
        platform.validate_gr_request(config, request)
    GRConfig(beam_max_width=32, beam_max_decode_steps=7).write_to_vllm_config(config)
    with pytest.raises(ValueError, match="1..6 generated tokens"):
        native.resolve_options(config)


def test_warmup_uses_configured_candidate_schedule_and_generation_capacity() -> None:
    from vllm_gr.config import GRConfig
    from vllm_gr.config.models import DeploymentOptions
    from vllm_gr.platforms.npu.gr.beam.warmup import _warmup_shapes

    scheduler = SimpleNamespace(max_num_batched_tokens=512, max_num_seqs=1)
    workspace = SimpleNamespace(max_batch_size=1)
    widths = (128, 64, 32)
    uniform = (128, 128, 128)
    gr = GRConfig(deployment=DeploymentOptions(beam_width=widths, candidate_width=uniform))
    assert list(_warmup_shapes(gr, scheduler, workspace)) == [(1, widths, uniform)]
    fixed = (32,) * 3
    gr = GRConfig(
        beam_max_decode_steps=6,
        deployment=DeploymentOptions(beam_width=fixed, candidate_width=fixed),
    )
    assert (1, (32,) * 6, (32,) * 6) in _warmup_shapes(gr, scheduler, workspace)


def test_warmup_preserves_growing_beam_schedule_under_row_budget() -> None:
    from vllm_gr.config import GRConfig
    from vllm_gr.config.models import DeploymentOptions
    from vllm_gr.platforms.npu.gr.beam.warmup import _warmup_shape, _warmup_shapes

    widths, candidates = (32, 128, 64), (32, 64, 64)
    gr = GRConfig(deployment=DeploymentOptions(beam_width=widths, candidate_width=candidates))
    scheduler = SimpleNamespace(max_num_batched_tokens=256, max_num_seqs=4)
    runner = SimpleNamespace(
        beam_execution=SimpleNamespace(gr_config=gr, sid_vocab=None, projection=None),
        beam_workspace=SimpleNamespace(max_batch_size=4),
        candidate_workspace=None,
        vllm_config=SimpleNamespace(model_config=SimpleNamespace(dtype=torch.bfloat16)),
        device=torch.device("cpu"),
    )
    shapes = list(_warmup_shapes(gr, scheduler, runner.beam_workspace))
    for batch, retained, expanded in shapes:
        _warmup_shape(runner, batch, retained, expanded)
    assert (1, widths, candidates) in shapes and (2, widths, candidates) in shapes
    assert (4, widths, candidates) not in shapes
    assert (4, (32, 64, 64), candidates) in shapes


def test_xllm_loader_preloads_only_if_binding_import_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    from vllm_ascend_native.ops.xllm import loader as xllm

    binding = ModuleType("custom_ops_lib")
    binding.x_attention = lambda: None  # type: ignore[attr-defined]
    preloads: list[bool] = []

    def import_binding(name: str) -> ModuleType:
        assert name == "custom_ops_lib"
        if not preloads:
            raise ImportError("missing shared library")
        return binding

    monkeypatch.setattr(xllm, "import_module", import_binding)
    monkeypatch.setattr(xllm, "load_xllm_ops", lambda: preloads.append(True))
    assert xllm.require_ops("x_attention") is binding
    assert xllm.has_op("x_attention")
    assert not xllm.has_op("missing_op")
    assert preloads == [True]


@pytest.mark.parametrize(
    "width, expected",
    [
        (32, [(1, 32), (2, 32), (4, 32)]),
        (1024, [(1, 32), (1, 64), (1, 128), (2, 32), (2, 64), (4, 32)]),
    ],
)  # type: ignore[misc]
def test_postprocessing_warmup_uses_admitted_shapes(
    monkeypatch: pytest.MonkeyPatch, width: int, expected: list[tuple[int, int]]
) -> None:
    from vllm_gr.config import GRConfig
    from vllm_gr.config.models import DeploymentOptions
    from vllm_gr.platforms.npu.gr.beam import warmup

    gr = GRConfig(
        beam_max_width=width,
        beam_max_decode_steps=3,
        deployment=DeploymentOptions(beam_batch_sizes=(1, 2, 4)),
    )
    shapes: list[tuple[int, int]] = []
    sync: list[bool] = []
    select = warmup.select_unconstrained_candidates

    def record_candidates(
        logits: torch.Tensor, temperatures: torch.Tensor, top_k: int, **kwargs: Any
    ) -> Any:
        shapes.append((logits.shape[0], top_k))
        return select(logits, temperatures, top_k, **kwargs)

    monkeypatch.setattr(warmup, "select_unconstrained_candidates", record_candidates)
    runner = SimpleNamespace(
        beam_execution=SimpleNamespace(gr_config=gr, sid_vocab=None, projection=None),
        beam_workspace=SimpleNamespace(max_batch_size=4),
        candidate_workspace=object(),
        vllm_config=SimpleNamespace(
            model_config=SimpleNamespace(dtype=torch.float32, get_vocab_size=lambda: 16),
            scheduler_config=SimpleNamespace(max_num_batched_tokens=128, max_num_seqs=4),
        ),
        device=torch.device("cpu"),
        synchronize=lambda: sync.append(True),
    )
    warmup.warmup_beam_ops(runner)
    assert shapes == [shape for b, w in expected for shape in ((b, w), (b * w, w), (b * w, w))]
    assert sync == [True]


def test_check_env_accepts_native_npu(
    native: SimpleNamespace, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from argparse import Namespace

    import vllm.platforms
    import vllm.triton_utils.importing

    from vllm_ascend_native.platform import AscendPlatform
    from vllm_gr import platforms
    from vllm_gr.entrypoints.cli.check_env import CheckEnvSubcommand
    from vllm_gr.platforms.compat import SUPPORTED_TRITON_ASCEND_VERSION

    monkeypatch.setattr(vllm.platforms, "current_platform", AscendPlatform())
    integration = native.AscendGRPlatform()
    monkeypatch.setattr(platforms, "get_current_gr_platform", lambda: integration)
    monkeypatch.setattr(integration, "check_environment", lambda: {"platform": "ascend"})
    driver = SimpleNamespace(is_active=lambda: True)
    backends = {"ascend": SimpleNamespace(driver=driver)}
    monkeypatch.setattr(vllm.triton_utils.importing, "backends", backends, raising=False)
    monkeypatch.setattr(vllm.triton_utils.importing, "HAS_TRITON", True)
    monkeypatch.setattr("importlib.metadata.version", lambda name: SUPPORTED_TRITON_ASCEND_VERSION)
    CheckEnvSubcommand.cmd(Namespace(npu=True))
    report = capsys.readouterr().out
    assert "platform: ascend" in report
    assert "triton-torch-cxx20.patch" in report
    with monkeypatch.context() as patch:
        patch.setattr("importlib.metadata.version", lambda name: "3.2.1")
        with pytest.raises(RuntimeError, match="Unsupported triton-ascend version"):
            CheckEnvSubcommand.cmd(Namespace(npu=True))
    with monkeypatch.context() as patch:
        patch.setattr(vllm.triton_utils.importing, "HAS_TRITON", False)
        with pytest.raises(RuntimeError, match="active Ascend driver"):
            CheckEnvSubcommand.cmd(Namespace(npu=True))
    driver.is_active = lambda: False
    with pytest.raises(RuntimeError, match="active Ascend driver"):
        CheckEnvSubcommand.cmd(Namespace(npu=True))
    backends.clear()
    with pytest.raises(RuntimeError, match="lacks the Ascend backend"):
        CheckEnvSubcommand.cmd(Namespace(npu=True))
    monkeypatch.delattr(vllm.triton_utils.importing, "backends")
    with pytest.raises(RuntimeError, match="Install the native Triton-Ascend overlay"):
        CheckEnvSubcommand.cmd(Namespace(npu=True))
    unregistered = type(
        "OtherPlatform", (), {"__module__": "other_accelerator.platform", "device_type": "npu"}
    )
    monkeypatch.setattr(vllm.platforms, "current_platform", unregistered())
    with pytest.raises(RuntimeError, match="native Ascend"):
        CheckEnvSubcommand.cmd(Namespace(npu=True))


@pytest.mark.l1  # type: ignore[misc]
def test_mixed_legacy_beam_data_rejected_before_dispatch(native: SimpleNamespace) -> None:
    from vllm_gr.constraints.versioned_table import VersionedConstraintTable

    backend = _LeaseTestBackend("old")
    wrapper = VersionedConstraintTable(backend, loader=lambda _: backend, retention_seconds=0)
    runner = _lease_test_runner(native, wrapper)
    execution = runner.beam_execution
    frames = _stage_frames(native, ("old-batch", "old-member"), 1)
    try:
        for index, frame in enumerate(frames[:2]):
            frame.beam_data = {"legacy": {}}
            previous = execution.previous
            with pytest.raises(ValueError, match="cannot mix ordinary or legacy Beam"):
                execution.execute(frame)
            assert execution.pending is None and execution.previous is previous
            assert backend.projected == list(range(index))
            if index == 0:
                assert execution.session is None
                frame.beam_data = {}
                runner.execute_model(frame)
                runner.sample_tokens(None)
    finally:
        execution.close()
        wrapper.close()


def test_xllm_custom_ops_isolated_missing_binding(monkeypatch: pytest.MonkeyPatch) -> None:
    """A missing-binding probe must not see an installed or cached binding."""
    import sys

    from vllm_ascend_native.ops.xllm import loader as xllm

    monkeypatch.setitem(sys.modules, "custom_ops_lib", None)
    monkeypatch.setattr(xllm, "load_xllm_ops", lambda: None)
    assert xllm.custom_ops() is None
    assert xllm.has_op("rec_constrained_topk") is False
