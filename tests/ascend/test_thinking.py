# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Ordinary generation must stay separate from Beam on the native runner."""

from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import pytest
import torch

pytestmark = [pytest.mark.l1, pytest.mark.cpu_test]


def _thinking_config() -> SimpleNamespace:
    from vllm_gr.config import GRConfig

    cfg = SimpleNamespace(
        additional_config={"ascend_gr": {"offline_thinking": True}},
        max_concurrent_batches=2,
    )
    GRConfig().write_to_vllm_config(cfg)
    return cfg


def _thinking_runner(cfg: Any) -> Any:
    from vllm_gr.platforms.npu.gr.platform import AscendGRPlatform
    from vllm_gr.platforms.npu.gr.worker import AscendGRWorker

    cfg.model_config = SimpleNamespace(hf_config=SimpleNamespace(model_type="qwen3"))
    worker: Any = object.__new__(AscendGRWorker)
    worker.vllm_config = cfg
    worker._stage_adapter = AscendGRPlatform().get_stage_adapter()
    worker.device = torch.device("cpu")
    return worker._make_model_runner()


def test_raw_thinking_flag_requires_gr_admission() -> None:
    from vllm_gr.platforms.npu.gr.config import needs_stage_adapter

    cfg = SimpleNamespace(
        additional_config={"ascend_gr": {"offline_thinking": True}},
        model_config=SimpleNamespace(logits_processors=["only_token_one"]),
    )
    with pytest.raises(ValueError, match="requires a resolved vllm_gr"):
        needs_stage_adapter(cfg)
    cfg.additional_config["ascend_gr"]["offline_thinking"] = False
    assert not needs_stage_adapter(cfg)


def test_standalone_thinking_selects_gr_worker(monkeypatch: pytest.MonkeyPatch) -> None:
    from vllm_ascend_native.platform import WORKER_CLS
    from vllm_gr.config.parser import gr_config_from_mapping
    from vllm_gr.platforms.npu.gr.platform import AscendGRPlatform

    monkeypatch.delenv("VLLM_USE_V2_MODEL_RUNNER", raising=False)
    cfg = _thinking_config()
    cfg.model_config = SimpleNamespace()
    cfg.parallel_config = SimpleNamespace(worker_cls=WORKER_CLS)
    gr_config_from_mapping(
        {"gr": {"beam_width": None, "candidate_width": None, "constraint_mode": "none"}}
    ).write_to_vllm_config(cfg)
    platform = AscendGRPlatform()
    # Startup has published the effective mode. Later consumers use that
    # snapshot even without the original engine argument.
    cfg.additional_config.pop("ascend_gr")
    platform.check_and_update_gr_config(cfg)
    assert cfg.parallel_config.worker_cls == platform.get_gr_worker_cls()
    assert platform.get_ordinary_request_validator(cfg) is not None
    assert hasattr(_thinking_runner(cfg).stage_adapter, "thinking")


def test_thinking_delegates_beam_stages_and_retirement() -> None:
    from vllm_gr.platforms.npu.gr.thinking import ThinkingStageAdapter
    from vllm_gr.v1.beam.dispatch import GR_RETIRE_OUTPUT_ATTR, GR_STAGE_OUTPUT_ATTR

    adapter = Mock()
    adapter.execute_model.return_value = None
    runner = SimpleNamespace()
    stage = ThinkingStageAdapter(adapter, 2)
    frame = SimpleNamespace(finished_req_ids=set(), preempted_req_ids=set())
    setattr(frame, GR_STAGE_OUTPUT_ATTR, object())
    assert stage.execute_model(runner, frame) is None
    assert stage.sample_tokens(runner, None) is adapter.sample_tokens.return_value
    adapter.execute_model.return_value = object()
    delattr(frame, GR_STAGE_OUTPUT_ATTR)
    setattr(frame, GR_RETIRE_OUTPUT_ATTR, object())
    assert stage.execute_model(runner, frame) is adapter.execute_model.return_value
    assert adapter.execute_model.call_count == 2


@pytest.mark.parametrize("temperature", [0.0, 0.6])  # type: ignore[misc]
def test_thinking_decodes_by_request_then_releases(temperature: float) -> None:
    from vllm import SamplingParams

    cfg = _thinking_config()
    runner = _thinking_runner(cfg)
    runner._weights_valid = True
    params = SamplingParams(temperature=temperature, top_p=0.95, top_k=1, seed=22)
    frame = SimpleNamespace(
        scheduled_new_reqs=[
            SimpleNamespace(req_id=i, sampling_params=params, prompt_embeds=None)
            for i in ("a", "b")
        ],
        scheduled_spec_decode_tokens={},
        finished_req_ids=set(),
        preempted_req_ids=set(),
        total_num_scheduled_tokens=2,
    )
    seen: list[dict[str, int]] = []

    def step(
        frame: SimpleNamespace, *, decode_token_ids: dict[str, int], resumed_req_ids: set[str]
    ) -> SimpleNamespace:
        seen.append(dict(decode_token_ids))
        return SimpleNamespace(
            req_ids=("a", "b") if len(seen) == 1 else ("b", "a"),
            logits=torch.tensor([[0.0, 1.0, 4.0], [5.0, 0.0, 1.0]]),
        )

    runner.execute_step = step
    assert runner.execute_model(frame) is None
    with pytest.raises(RuntimeError, match="requires sampling"):
        runner.execute_model(frame)
    assert runner.sample_tokens().sampled_token_ids == [[2], [0]]
    frame.scheduled_new_reqs = []
    runner.execute_model(frame)
    assert runner.sample_tokens().req_ids == ["b", "a"]
    assert seen == [{}, {"a": 2, "b": 0}]
    assert runner.stage_adapter.thinking.tokens == {"a": 0, "b": 2}
    frame.finished_req_ids = {"a", "b"}
    frame.total_num_scheduled_tokens = 0
    runner.execute_model(frame)
    assert not runner.stage_adapter.thinking.rows and not runner.stage_adapter.thinking.tokens


def test_thinking_top_k_only_keeps_cutoff_ties(monkeypatch: pytest.MonkeyPatch) -> None:
    from vllm import SamplingParams
    from vllm.v1.sample.ops import topk_topp_sampler

    from vllm_gr.platforms.npu.gr.thinking import _sample

    top_k_only = Mock(wraps=topk_topp_sampler.apply_top_k_only)
    monkeypatch.setattr(topk_topp_sampler, "apply_top_k_only", top_k_only)
    draw = Mock(return_value=torch.tensor([[1]]))
    monkeypatch.setattr(torch, "multinomial", draw)

    params = SamplingParams(temperature=1.0, top_k=2, top_p=1.0)
    _sample(torch.tensor([0.0, 4.0, 3.0, 3.0, 1.0]), params, None)

    top_k_only.assert_called_once()
    # Both tokens tied for second place must reach the draw.
    expected = torch.tensor([[-torch.inf, 4.0, 3.0, 3.0, -torch.inf]])
    torch.testing.assert_close(draw.call_args.args[0], expected.softmax(-1), rtol=0, atol=0)


@pytest.mark.parametrize("cached_prefix", [0, 128])  # type: ignore[misc]
def test_thinking_preemption_preserves_seeded_output(cached_prefix: int) -> None:
    from vllm import SamplingParams

    prompt = list(range(128))

    def new(rid: str, blocks: list[int], history: list[int], start: int = 0) -> SimpleNamespace:
        return SimpleNamespace(
            req_id=rid,
            sampling_params=SamplingParams(temperature=1.0, seed=22),
            prompt_token_ids=prompt,
            prompt_embeds=None,
            prefill_token_ids=prompt + history,
            block_ids=(blocks,),
            num_computed_tokens=start,
            replay_start=0,
        )

    def run(preempt: bool) -> list[int]:
        cfg = _thinking_config()
        runner = _thinking_runner(cfg)
        runner._weights_valid = True
        runner.kv_cache = SimpleNamespace(block_size=128, num_blocks=6)
        output: list[int] = []

        def step(
            frame: SimpleNamespace, *, decode_token_ids: dict[str, int], resumed_req_ids: set[str]
        ) -> SimpleNamespace:
            runner.requests, batch = runner.prepare_inputs(
                frame, decode_token_ids=decode_token_ids, resumed_req_ids=resumed_req_ids
            )
            if frame.scheduled_new_reqs and output:
                assert batch.token_ids == tuple(prompt[cached_prefix:] + output)
                assert batch.positions == tuple(range(cached_prefix, 129))
                assert batch.block_tables == ((3, 4),)
            return SimpleNamespace(
                req_ids=batch.req_ids, logits=torch.zeros(len(batch.req_ids), 64)
            )

        runner.execute_step = step

        def advance(
            new_reqs: tuple[SimpleNamespace, ...] = (),
            cached: tuple[str, ...] = (),
            finished: tuple[str, ...] = (),
            evicted: tuple[str, ...] = (),
        ) -> None:
            counts = {r.req_id: len(r.prefill_token_ids) - r.num_computed_tokens for r in new_reqs}
            counts.update(dict.fromkeys(cached, 1))
            frame = SimpleNamespace(
                scheduled_new_reqs=new_reqs,
                scheduled_cached_reqs=SimpleNamespace(
                    req_ids=cached,
                    new_block_ids=[None] * len(cached),
                    num_computed_tokens=[runner.requests[r].computed_tokens for r in cached],
                ),
                scheduled_spec_decode_tokens={},
                num_scheduled_tokens=counts,
                total_num_scheduled_tokens=sum(counts.values()),
                finished_req_ids=set(finished),
                preempted_req_ids=set(evicted),
            )
            runner.execute_model(frame)
            if "b" in counts:
                result = runner.sample_tokens()
                output.append(result.sampled_token_ids[result.req_ids.index("b")][0])
            elif counts:
                runner.sample_tokens()

        advance((new("a", [0, 1], []), new("b", [2, 5], [])))
        if preempt:
            advance(cached=("a",), evicted=("b",))
            assert "b" not in runner.requests and "b" not in runner.stage_adapter.thinking.tokens
            advance((new("b", [3, 4], output, cached_prefix),), finished=("a",))
        else:
            advance(cached=("a", "b"))
        advance(cached=("b",), finished=() if preempt else ("a",))
        advance(finished=("b",))
        assert (
            not runner.requests
            and not runner.stage_adapter.thinking.rows
            and not runner.stage_adapter.thinking.preempted
        )
        return output

    assert run(preempt=True) == run(preempt=False)


@pytest.mark.parametrize("committed,discarded", [(0, 1), (1, 1), (4, 2)])  # type: ignore[misc]
def test_thinking_reset_discards_only_uncommitted_draws(committed: int, discarded: int) -> None:
    from vllm import SamplingParams
    from vllm.v1.core.sched.output import NewRequestData, SchedulerOutput
    from vllm.v1.request import Request

    def run(reset: bool) -> list[int]:
        runner = _thinking_runner(_thinking_config())
        runner._weights_valid = True
        runner.execute_step = Mock(
            return_value=SimpleNamespace(req_ids=("r",), logits=torch.zeros(1, 16))
        )
        params = SamplingParams(temperature=1.0, seed=8, max_tokens=10)
        req = Request("r", [1, 2], params, None)

        def draw(*, start: bool = False, resume: bool = False) -> int:
            frame = SchedulerOutput.make_empty()
            if start or resume:
                frame.scheduled_new_reqs = [
                    NewRequestData.from_request(req, ([0],), req.prefill_token_ids)
                ]
            if resume:
                frame.preempted_req_ids = {"r"}
            frame.total_num_scheduled_tokens = len(req.prefill_token_ids) if start or resume else 1
            runner.execute_model(frame)
            return int(runner.sample_tokens().sampled_token_ids[0][0])

        for i in range(committed):
            req.append_output_token_ids(draw(start=i == 0))
        if reset:
            # AsyncScheduler can drop sampled outputs before committing them.
            for i in range(discarded):
                draw(start=committed == i == 0)
        first = draw(start=not reset and committed == 0, resume=reset)
        return [first, draw(), draw()]

    assert run(True) == run(False)


def test_beam_cleanup_is_not_a_thinking_step() -> None:
    from vllm_gr.platforms.npu.gr.thinking import ThinkingStageAdapter

    calls: list[set[str]] = []
    runner = SimpleNamespace(beam_execution=SimpleNamespace(cancel_finished=calls.append))
    frame = SimpleNamespace(
        total_num_scheduled_tokens=0, finished_req_ids={"finished"}, preempted_req_ids=set()
    )
    beam = Mock()
    adapter = ThinkingStageAdapter(beam, 1)
    assert adapter.execute_model(runner, frame).req_ids == []
    beam.execute_model.assert_not_called()
    assert adapter.thinking.pending is None
    assert calls == [{"finished"}]


@pytest.mark.parametrize(  # type: ignore[misc]
    "options",
    [
        {"logprobs": 1},
        {"prompt_logprobs": 1},
        {"logprob_token_ids": [1]},
        {"prompt_logprob_token_ids": [[1]]},
        {"thinking_token_budget": 0},
        {"trace_decode_token_ids": [1]},
    ],
)
def test_unsupported_sampling_fails_before_forward(options: dict[str, Any]) -> None:
    from vllm import SamplingParams

    from vllm_gr.platforms.npu.gr.thinking import ThinkingSession

    runner = SimpleNamespace(beam_execution=None, execute_step=Mock())
    req = SimpleNamespace(req_id="a", sampling_params=SamplingParams(**options), prompt_embeds=None)
    frame = SimpleNamespace(
        total_num_scheduled_tokens=1, scheduled_spec_decode_tokens={}, scheduled_new_reqs=[req]
    )
    with pytest.raises(NotImplementedError, match="Offline thinking"):
        ThinkingSession().execute(runner, frame)
    runner.execute_step.assert_not_called()


def test_mixed_thinking_prompt_fails_before_forward() -> None:
    from vllm import SamplingParams

    from vllm_gr.platforms.npu.gr.thinking import ThinkingSession

    runner = SimpleNamespace(beam_execution=None, execute_step=Mock())
    req = SimpleNamespace(
        req_id="mixed",
        sampling_params=SamplingParams(),
        prompt_token_ids=[1, 2, 3],
        prompt_is_token_ids=[True, False, True],
        prompt_embeds=torch.ones(1, 4),
        prefill_token_ids=[1, 0, 3],
    )
    frame = SimpleNamespace(
        total_num_scheduled_tokens=3, scheduled_spec_decode_tokens={}, scheduled_new_reqs=[req]
    )
    with pytest.raises(NotImplementedError, match="token-only prompts"):
        ThinkingSession().execute(runner, frame)
    runner.execute_step.assert_not_called()


@pytest.mark.parametrize(  # type: ignore[misc]
    "option",
    [
        "logits_processors",
        "watermark_config",
        "return_sampling_mask",
        "lora_config",
        "speculative_config",
    ],
)
def test_standalone_thinking_rejects_unsupported_engine_options(
    option: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from vllm_gr.config.parser import gr_config_from_mapping
    from vllm_gr.platforms.npu.gr.platform import AscendGRPlatform

    monkeypatch.delenv("VLLM_USE_V2_MODEL_RUNNER", raising=False)
    config = SimpleNamespace(
        additional_config={"ascend_gr": {"offline_thinking": True}},
        model_config=SimpleNamespace(logits_processors=[], return_sampling_mask=False),
    )
    gr = gr_config_from_mapping(
        {"gr": {"beam_width": None, "candidate_width": None, "constraint_mode": "none"}}
    )
    gr.write_to_vllm_config(config)
    assert gr.beam_max_width is None
    platform = AscendGRPlatform()
    platform.check_and_update_gr_config(config)
    if option == "logits_processors":
        config.model_config.logits_processors = [Mock]
    elif option == "return_sampling_mask":
        config.model_config.return_sampling_mask = True
        config.model_config.logprobs_mode = "processed_logprobs"
    else:
        setattr(config, option, object())
    with pytest.raises(ValueError, match=option):
        platform.check_and_update_gr_config(config)


def test_thinking_rejects_discovered_processor_with_empty_custom_list(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from vllm_gr.config import GRConfig
    from vllm_gr.config.models import DeploymentOptions
    from vllm_gr.platforms.npu.gr.platform import AscendGRPlatform

    monkeypatch.delenv("VLLM_USE_V2_MODEL_RUNNER", raising=False)
    plugin = tmp_path / "thinking_plugin-1.0.dist-info"
    plugin.mkdir()
    (plugin / "METADATA").write_text("Name: thinking-plugin\nVersion: 1.0\n")
    (plugin / "entry_points.txt").write_text(
        "[vllm.logits_processors]\nmask = thinking_plugin:Mask\n"
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    config = SimpleNamespace(
        additional_config={"ascend_gr": {"offline_thinking": True}},
        model_config=SimpleNamespace(logits_processors=[]),
    )
    GRConfig().write_to_vllm_config(config)
    platform = AscendGRPlatform()
    with pytest.raises(ValueError, match="installed logits_processors"):
        platform.check_and_update_gr_config(config)
    # An explicit Beam-only decision overrides the still-present opt-in.
    GRConfig(beam_max_width=4, deployment=DeploymentOptions(beam_only=True)).write_to_vllm_config(
        config
    )
    platform.check_and_update_gr_config(config)
    assert platform.get_ordinary_request_validator(config) is None
    assert _thinking_runner(config).stage_adapter is platform.get_stage_adapter()


def test_thinking_rejects_routed_expert_outputs(monkeypatch: pytest.MonkeyPatch) -> None:
    from vllm.config import VllmConfig
    from vllm.config.aux_output import AuxOutputConfig

    from vllm_gr.config import GRConfig
    from vllm_gr.platforms.npu.gr.platform import AscendGRPlatform

    monkeypatch.delenv("VLLM_USE_V2_MODEL_RUNNER", raising=False)
    config = SimpleNamespace(
        additional_config={"ascend_gr": {"offline_thinking": True}},
        model_config=SimpleNamespace(
            runner_type="generate", is_moe=True, hf_config=SimpleNamespace(model_type="qwen3_moe")
        ),
        aux_output_config=AuxOutputConfig(enable_return_routed_experts=True),
        cache_config=SimpleNamespace(enable_prefix_caching=True),
        parallel_config=SimpleNamespace(pipeline_parallel_size=1, prefill_context_parallel_size=1),
        speculative_config=None,
    )
    GRConfig().write_to_vllm_config(config)
    VllmConfig._verify_aux_output_compatibility(config)
    with pytest.raises(ValueError, match="routed-expert"):
        AscendGRPlatform().check_and_update_gr_config(config)


@pytest.mark.parametrize("mode", ["beam", "standalone", "custom"])  # type: ignore[misc]
def test_rejected_thinking_request_keeps_inproc_engine_alive(
    monkeypatch: pytest.MonkeyPatch, mode: str
) -> None:
    from collections import deque

    from vllm import SamplingParams
    from vllm.v1.core.sched.output import NewRequestData, SchedulerOutput
    from vllm.v1.engine.core import EngineCore
    from vllm.v1.request import Request

    from vllm_gr.config import GRConfig
    from vllm_gr.platforms.npu.gr.platform import AscendGRPlatform
    from vllm_gr.v1.beam.batch_contracts import GRAdmissionError
    from vllm_gr.v1.engine import core_client, worker_readiness
    from vllm_gr.v1.engine.core import GREngineCore

    config = SimpleNamespace(
        additional_config={"ascend_gr": {"offline_thinking": True}},
        parallel_config=SimpleNamespace(world_size=1),
        max_concurrent_batches=2,
    )
    if mode == "beam":
        GRConfig(beam_max_width=4, beam_max_decode_steps=3).write_to_vllm_config(config)
    else:
        from vllm_gr.config.parser import gr_config_from_mapping

        options: dict[str, Any] = {
            "beam_width": None,
            "candidate_width": None,
            "constraint_mode": "none",
        }
        document: dict[str, Any] = {"gr": options}
        if mode == "custom":
            document["attention-config"] = {"backend": "CUSTOM"}
        gr_config_from_mapping(document).write_to_vllm_config(config)
    runner = _thinking_runner(config)
    runner._weights_valid = True
    pending: list[Any] = []
    forwarded: list[str] = []

    def forward(frame: Any, **kwargs: Any) -> SimpleNamespace:
        rid = frame.scheduled_new_reqs[0].req_id
        forwarded.append(rid)
        return SimpleNamespace(req_ids=(rid,), logits=torch.tensor([[0.0, 1.0, 4.0]]))

    def step() -> tuple[dict[int, Any], bool]:
        req = pending.pop()
        frame = SchedulerOutput.make_empty()
        frame.scheduled_new_reqs = [NewRequestData.from_request(req, ([1],), req.prefill_token_ids)]
        frame.num_scheduled_tokens = {req.request_id: 1}
        frame.total_num_scheduled_tokens = 1
        runner.execute_model(frame)
        return {0: runner.sample_tokens()}, True

    # Keep the actual Core admission, client fatal-error handling and worker sampling.
    runner.execute_step = forward
    core: Any = object.__new__(GREngineCore)
    core.vllm_config = config
    core.model_executor = Mock()
    core.scheduler = Mock()
    core.batch_queue = deque(maxlen=2)
    core.batch_queue_size = 2
    core.shutdown = Mock()
    core.step_fn = step
    core.post_step = Mock()
    core.preprocess_add_request = lambda request: (request, 0)
    monkeypatch.setattr(
        "vllm_gr.platforms.get_current_gr_platform", lambda **kw: AscendGRPlatform()
    )
    monkeypatch.setattr(worker_readiness, "validate_worker_readiness", Mock(return_value=1))
    core._bind_gr_runtime()
    if mode == "standalone":
        core.model_executor.collective_rpc.assert_not_called()
    else:
        core.model_executor.collective_rpc.assert_called_once()
    monkeypatch.setattr(EngineCore, "add_request", lambda self, req, wave: pending.append(req))
    monkeypatch.setattr(core_client, "GREngineCore", Mock(return_value=core))
    client: Any = core_client.GRInprocClient(config, Mock(), False)
    greedy = SamplingParams(temperature=0, max_tokens=1)
    unsupported = SamplingParams(temperature=0.7, top_k=2, max_tokens=1, logprobs=1)
    client.add_request(Request("first", [1], greedy, None))
    assert client.get_output().sampled_token_ids == [[2]]
    with pytest.raises(GRAdmissionError, match="Offline thinking"):
        client.add_request(Request("rejected", [1], unsupported, None))
    assert not pending
    for field, value in (
        ("seed", 2**64),
        ("seed", -(2**63) - 1),
        ("seed", True),
        ("seed", 1.2),
        ("top_k", True),
    ):
        invalid = SamplingParams(temperature=0.6, max_tokens=1)
        setattr(invalid, field, value)
        with pytest.raises(GRAdmissionError, match=field):
            client.add_request(Request("bad-params", [1], invalid, None))
        assert not pending
    # Greedy requests ignore the seed, even if manual_seed would overflow.
    last = SamplingParams(temperature=0, max_tokens=1, seed=2**64)
    client.add_request(Request("last", [1], last, None))
    assert client.get_output().sampled_token_ids == [[2]]
    assert runner.stage_adapter.thinking.rows["last"][1] is None
    assert forwarded == ["first", "last"]
    assert core_client.inproc_engine_failure(client) is None

    # Beam logprobs use their own batch-level admission and sampler.
    beam = Request("beam", [1], unsupported, None)
    beam.gr_batch_request = object()
    client.add_request(beam)
    assert pending == [beam]


def test_thinking_rejects_adapter_before_forward() -> None:
    from vllm import SamplingParams
    from vllm.lora.request import LoRARequest

    from vllm_gr.platforms.npu.gr.thinking import ThinkingSession

    runner = SimpleNamespace(beam_execution=None, execute_step=Mock())
    request = SimpleNamespace(
        req_id="adapter",
        prompt_embeds=None,
        sampling_params=SamplingParams(temperature=0, max_tokens=1),
        lora_request=LoRARequest("testadapter", 1, "/example/adapter"),
    )
    frame = SimpleNamespace(
        total_num_scheduled_tokens=1, scheduled_spec_decode_tokens={}, scheduled_new_reqs=[request]
    )
    with pytest.raises(NotImplementedError, match="LoRA"):
        ThinkingSession().execute(runner, frame)
    runner.execute_step.assert_not_called()
