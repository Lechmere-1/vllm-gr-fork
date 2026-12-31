# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""In-process EngineCore failures must end the engine, as they do across processes."""

from __future__ import annotations

import asyncio
import gc
import weakref
from types import SimpleNamespace
from typing import Any, NoReturn
from unittest.mock import Mock, patch

import pytest

pytest.importorskip("vllm")

from vllm.v1.engine.core_client import EngineCoreClient, InprocClient  # noqa: E402
from vllm.v1.engine.exceptions import EngineDeadError  # noqa: E402

from tests.helpers.beam_requests import make_mp_client
from tests.helpers.gr_config import worker_config
from vllm_gr.config import GRConfig
from vllm_gr.v1.engine.core_client import GRInprocClient, inproc_engine_failure
from vllm_gr.v1.engine.core_client_patch import apply_engine_client_patches


class _FakeCore:
    """EngineCore stand-in whose every step raises ``error`` when one is given."""

    def __init__(self, error: BaseException | None) -> None:
        self.error = error
        self.steps = 0
        self.added: list[Any] = []
        self.aborted: list[Any] = []
        self.submitted: list[Any] = []

    def step_fn(self) -> tuple[Any, bool]:
        self.steps += 1
        if self.error is not None:
            raise self.error
        return {}, True

    def post_step(self, model_executed: bool) -> None:
        del model_executed

    def preprocess_add_request(self, request: Any) -> tuple[Any, int]:
        return request, 0

    def add_request(self, request: Any, request_wave: int = 0) -> None:
        del request_wave
        self.added.append(request)

    def abort_requests(self, request_ids: Any) -> None:
        self.aborted.append(request_ids)

    def submit_gr_session(self, batch_request: Any) -> None:
        self.submitted.append(batch_request)

    def shutdown(self) -> None:
        self.shut_down = True


def _client(
    error: BaseException | None, core_type: type[_FakeCore] = _FakeCore
) -> tuple[Any, _FakeCore]:
    core = core_type(error)
    with patch("vllm_gr.v1.engine.core_client.GREngineCore", return_value=core):
        client = GRInprocClient(Mock(), Mock(), False)
    return client, core


def test_a_failed_step_marks_the_inproc_engine_dead() -> None:
    oom = RuntimeError("CUDA out of memory (test)")
    client, core = _client(oom)

    with pytest.raises(EngineDeadError) as raised:
        client.get_output()
    assert raised.value.__cause__ is oom
    assert inproc_engine_failure(client) is oom
    assert core.steps == 1

    # Every later entry point fails fast, keeps the root cause, and never
    # reaches EngineCore again.
    for call in (
        client.get_output,
        lambda: client.add_request(SimpleNamespace(request_id="next")),
        lambda: client.submit_gr_session(object()),
    ):
        with pytest.raises(EngineDeadError) as raised:
            call()
        assert raised.value.__cause__ is oom
    # Like SyncMPClient, abort on a dead engine sends nothing and does not raise.
    assert client.abort_requests(["session-0"]) is None
    assert core.steps == 1
    assert core.added == core.aborted == core.submitted == []


def test_a_healthy_inproc_engine_is_unchanged() -> None:
    client, core = _client(None)

    client.get_output()
    client.get_output()
    client.add_request(SimpleNamespace(request_id="next"))
    client.abort_requests(["session-0"])
    client.abort_requests([])
    batch = object()
    client.submit_gr_session(batch)

    assert core.steps == 2
    assert [request.request_id for request in core.added] == ["next"]
    # An empty abort stays a no-op, as in the native clients.
    assert core.aborted == [["session-0"]]
    assert core.submitted == [batch]
    assert inproc_engine_failure(client) is None


def test_a_dead_engine_does_not_affect_another_client() -> None:
    dead, _ = _client(RuntimeError("boom"))
    healthy, healthy_core = _client(None)

    with pytest.raises(EngineDeadError):
        dead.get_output()
    healthy.get_output()

    assert inproc_engine_failure(dead) is not None
    assert inproc_engine_failure(healthy) is None
    assert healthy_core.steps == 1


def test_installing_the_patches_twice_wraps_each_method_once() -> None:
    native = dict(vars(InprocClient))
    apply_engine_client_patches()
    factory = vars(EngineCoreClient)["make_client"]
    apply_engine_client_patches()
    assert vars(EngineCoreClient)["make_client"] is factory
    assert vars(InprocClient) == native
    assert not hasattr(InprocClient, "submit_gr_session")

    client, core = _client(RuntimeError("boom"))
    with pytest.raises(EngineDeadError):
        client.get_output()
    assert core.steps == 1


class _Probe:
    """Stands in for a tensor that a failing step holds as a local variable."""


def test_shutdown_releases_the_failure_frames_but_keeps_the_cause() -> None:
    probe_ref: list[weakref.ref[_Probe]] = []

    class _LeakyCore(_FakeCore):
        def step_fn(self) -> tuple[Any, bool]:
            logits = _Probe()  # noqa: F841 - kept alive only by this frame
            probe_ref.append(weakref.ref(logits))
            raise RuntimeError("CUDA out of memory (test)")

    client, _ = _client(None, _LeakyCore)
    try:
        client.get_output()
    except EngineDeadError:
        pass
    gc.collect()
    # The recorded failure keeps the failing frame, and its locals, alive.
    assert probe_ref[0]() is not None

    client.shutdown()
    gc.collect()
    assert probe_ref[0]() is None
    assert client.engine_core.shut_down
    # The cause survives with its message; only the frame locals are gone.
    with pytest.raises(EngineDeadError) as raised:
        client.get_output()
    assert str(raised.value.__cause__) == "CUDA out of memory (test)"


def _frontend_engine(core: Any) -> tuple[Any, dict[str, Any]]:
    states: dict[str, Any] = {}

    def add_request(request: Any, prompt: Any, queue: Any = None) -> None:
        del prompt, queue
        states[request.request_id] = request

    def abort_requests(ids: Any, internal: bool) -> list[str]:
        assert internal
        return [request_id for request_id in ids if states.pop(request_id, None) is not None]

    engine = SimpleNamespace(
        engine_core=core,
        vllm_config=worker_config(GRConfig(beam_max_width=4)),
        output_processor=SimpleNamespace(
            request_states=states, add_request=add_request, abort_requests=abort_requests
        ),
        _run_output_handler=lambda: None,
        scheduler_config=SimpleNamespace(max_num_queued_reqs=None, max_num_queued_tokens=None),
        check_admission=lambda *_: None,
    )
    return engine, states


def _dead_inproc_client() -> Any:
    client, _ = _client(RuntimeError("boom"))
    with pytest.raises(EngineDeadError):
        client.get_output()
    return client


def _dead_mp_client() -> Any:
    client = make_mp_client(online=False)
    client._send_input.side_effect = EngineDeadError()
    return client


@pytest.mark.parametrize("make_core", [_dead_inproc_client, _dead_mp_client])  # type: ignore[misc]
def test_a_rejected_submission_leaves_no_frontend_state(make_core: Any) -> None:
    from tests.helpers.beam_requests import make_batch_request
    from vllm_gr.v1.engine.beam_session_client import submit_gr_session_sync

    engine, states = _frontend_engine(make_core())
    for _ in range(3):
        with pytest.raises(EngineDeadError):
            submit_gr_session_sync(engine, make_batch_request())
    assert states == {}


def test_a_rejected_async_submission_leaves_no_frontend_state() -> None:
    from tests.helpers.beam_requests import make_batch_request
    from vllm_gr.v1.engine.beam_session_client import submit_gr_session_async

    client = make_mp_client(online=True)
    client._send_input.side_effect = EngineDeadError()
    engine, states = _frontend_engine(client)

    async def run() -> None:
        for _ in range(3):
            with pytest.raises(EngineDeadError):
                await submit_gr_session_async(engine, make_batch_request())

    asyncio.run(run())
    assert states == {}


def test_async_beam_queue_admission_counts_all_members(monkeypatch: pytest.MonkeyPatch) -> None:
    from unittest.mock import Mock

    from vllm.exceptions import MaxQueuedTokensError, QueueOverflowError
    from vllm.v1.engine.async_llm import AsyncLLM
    from vllm.v1.engine.output_processor import OutputProcessor

    from tests.helpers.beam_requests import make_multi_batch_request
    from vllm_gr.v1.engine.beam_session_client import submit_gr_session_async
    from vllm_gr.v1.engine.output_processor import install_beam_queue_accounting

    for method in (
        "get_num_unfinished_requests",
        "get_num_queued_tokens",
        "_finish_request",
        "abort_requests",
    ):
        monkeypatch.setattr(OutputProcessor, method, getattr(OutputProcessor, method))
    install_beam_queue_accounting()
    stats = Mock()
    processor = OutputProcessor(None, collect_stats=False, admission_stats=stats)
    scheduler = SimpleNamespace(max_num_queued_reqs=3, max_num_queued_tokens=4)
    client = make_mp_client(online=True)
    send = client._send_input
    engine = SimpleNamespace(
        output_processor=processor,
        scheduler_config=scheduler,
        vllm_config=SimpleNamespace(parallel_config=SimpleNamespace(enable_fault_tolerance=False)),
        admission_stats=None,
        get_num_unfinished_requests=processor.get_num_unfinished_requests,
        get_num_queued_tokens=processor.get_num_queued_tokens,
        _record_admission_rejection=lambda _: None,
        _run_output_handler=lambda: None,
        engine_core=client,
    )
    engine.check_admission = lambda count, request_id: AsyncLLM.check_admission(
        engine, count, request_id
    )
    worker_config(GRConfig(beam_max_width=4), engine.vllm_config)
    batch = make_multi_batch_request()
    leader = batch.items[0].request
    leader.external_req_id = batch.batch_id

    async def run() -> None:
        from vllm_gr.v1.engine.beam_admission import validate_gr_request

        parallel = engine.vllm_config.parallel_config
        parallel.data_parallel_size = 1
        parallel.data_parallel_size_local = 1
        for first, second in ((None, 0), (0, False), (0, 0.0), (-1, -1), (1, 1), (2, 2)):
            parallel.local_engines_only = first == 2
            parallel.data_parallel_size = 4 if parallel.local_engines_only else 1
            leader.data_parallel_rank = first
            batch.items[1].request.data_parallel_rank = second
            with pytest.raises(ValueError, match="data_parallel_rank"):
                await submit_gr_session_async(engine, batch)
            with pytest.raises(ValueError, match="data_parallel_rank"):
                validate_gr_request(batch, config=engine.vllm_config)
            send.assert_not_awaited()
            assert not processor.request_states
            assert processor.get_num_unfinished_requests() == processor.get_num_queued_tokens() == 0

        leader.data_parallel_rank = batch.items[1].request.data_parallel_rank = 0
        with pytest.raises(ValueError, match="data_parallel_size=1"):
            await submit_gr_session_async(engine, batch)
        send.assert_not_awaited()
        assert not processor.request_states
        parallel.local_engines_only = False
        parallel.data_parallel_size = 1
        # Native admission permits a whole batch when the queue is empty.
        await submit_gr_session_async(engine, batch)
        assert processor.get_num_unfinished_requests() == 2
        assert processor.get_num_queued_tokens() == 5

        class NoScan(dict[str, object]):
            def values(self) -> NoReturn:
                raise AssertionError("unfinished request count scanned native states")

        with monkeypatch.context() as patch:
            patch.setattr(processor, "request_states", NoScan(processor.request_states))
            assert processor.get_num_unfinished_requests() == 2
        import msgspec

        from vllm_gr.v1.beam.batch_contracts import GRDuplicateRequestError

        owner = processor.request_states[batch.batch_id]
        with pytest.raises(GRDuplicateRequestError):
            await submit_gr_session_async(engine, batch)
        assert processor.request_states[batch.batch_id] is owner
        assert processor.get_num_unfinished_requests() == 2
        assert processor.get_num_queued_tokens() == 5

        other = msgspec.structs.replace(make_multi_batch_request(), batch_id="other")
        other.items[0].request.request_id = "other"
        with pytest.raises(GRDuplicateRequestError):
            await submit_gr_session_async(engine, other)
        other.items[1].request.request_id = "other:1"
        with pytest.raises(QueueOverflowError):
            await submit_gr_session_async(engine, other)
        scheduler.max_num_queued_reqs = 4
        with pytest.raises(MaxQueuedTokensError):
            await submit_gr_session_async(engine, other)
        send.assert_awaited_once()
        assert send.await_args.args[1] is batch
        stats.set_num_requests.reset_mock()
        processor.abort_requests([leader.external_req_id], internal=False)
        assert not processor._gr_beam_members
        stats.set_num_requests.assert_called_once_with(0)
        assert processor.get_num_unfinished_requests() == processor.get_num_queued_tokens() == 0
        with monkeypatch.context() as patch:
            patch.setattr(processor, "request_states", NoScan(ordinary=object()))
            assert processor.get_num_unfinished_requests() == 1
        await submit_gr_session_async(engine, batch)
        assert send.await_count == 2
        state = processor.request_states[leader.request_id]
        state.is_prefilling = False
        assert processor.get_num_queued_tokens() == 0
        assert processor.get_num_unfinished_requests() == 2
        processor._finish_request(state)
        assert processor.get_num_unfinished_requests() == 0
        assert processor._gr_beam_queue_usage == {}
        assert not processor._gr_beam_members

        send.side_effect = EngineDeadError()
        with pytest.raises(EngineDeadError):
            await submit_gr_session_async(engine, batch)
        assert processor.get_num_unfinished_requests() == 0
        assert processor.get_num_queued_tokens() == 0
        assert processor._gr_beam_queue_usage == {}
        assert not processor._gr_beam_members

    asyncio.run(run())


def _ordinary_request() -> Any:
    """A native request before vLLM assigns its external and internal IDs."""
    from vllm import SamplingParams
    from vllm.v1.engine import EngineCoreRequest

    return EngineCoreRequest(
        request_id="session-0",
        prompt_token_ids=[1, 2, 3],
        mm_features=None,
        sampling_params=SamplingParams(max_tokens=3, temperature=0.0, ignore_eos=True),
        pooling_params=None,
        arrival_time=1.0,
        lora_request=None,
        cache_salt=None,
        data_parallel_rank=None,
    )


def _input_processor() -> Any:
    from vllm.config import VllmConfig
    from vllm.v1.engine.input_processor import InputProcessor

    processor = object.__new__(InputProcessor)
    processor.vllm_config = object.__new__(VllmConfig)
    processor.vllm_config.watermark_config = None
    processor.vllm_config.lora_config = None
    return processor


def _output_processor() -> Any:
    from vllm.v1.engine.output_processor import OutputProcessor

    return OutputProcessor(None, collect_stats=False)


def _frontend_state(processor: Any) -> tuple[int, int, int]:
    return (
        len(processor.request_states),
        len(processor.external_req_ids),
        len(processor.parent_requests),
    )


def _dead_mp_core() -> Any:
    def add_request(request: Any) -> None:
        raise EngineDeadError()

    async def add_request_async(request: Any) -> None:
        raise EngineDeadError()

    return SimpleNamespace(
        add_request=add_request, add_request_async=add_request_async, shutdown=lambda **kwargs: None
    )


@pytest.mark.parametrize("n", [1, 2])  # type: ignore[misc]
@pytest.mark.parametrize("make_core", [_dead_inproc_client, _dead_mp_core])  # type: ignore[misc]
def test_ordinary_requests_to_a_dead_engine_leave_no_frontend_state(make_core: Any, n: int) -> None:
    from vllm.v1.engine.llm_engine import LLMEngine

    from vllm_gr.v1.engine.core_client_patch import apply_async_llm_patches

    apply_async_llm_patches()
    engine = object.__new__(LLMEngine)
    engine.output_processor = _output_processor()
    engine.input_processor = _input_processor()
    engine.vllm_config = engine.input_processor.vllm_config
    engine.engine_core = make_core()

    for _ in range(3):
        request = _ordinary_request()
        request.sampling_params.n = n
        with pytest.raises(EngineDeadError):
            engine.add_request(request.request_id, request, request.sampling_params)
        assert _frontend_state(engine.output_processor) == (0, 0, 0)


def test_ordinary_async_requests_to_a_dead_engine_leave_no_frontend_state() -> None:
    from vllm.v1.engine.async_llm import AsyncLLM

    from vllm_gr.v1.engine.core_client_patch import apply_async_llm_patches

    apply_async_llm_patches()
    engine = object.__new__(AsyncLLM)
    engine.output_processor = _output_processor()
    engine.engine_core = _dead_mp_core()
    engine.scheduler_config = SimpleNamespace(max_num_queued_reqs=None, max_num_queued_tokens=None)
    engine.vllm_config = SimpleNamespace(
        parallel_config=SimpleNamespace(enable_fault_tolerance=False)
    )
    engine.log_requests = False

    async def run() -> None:
        for _ in range(3):
            request = _ordinary_request()
            _input_processor().assign_request_id(request)
            with pytest.raises(EngineDeadError):
                await engine._add_request(request, None, None, 0, None)
            assert _frontend_state(engine.output_processor) == (0, 0, 0)

    asyncio.run(run())


@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.parametrize("admission", [True, False])  # type: ignore[misc]
def test_frontend_rollback_on_admission_error(admission: bool) -> None:
    from vllm.v1.engine.llm_engine import LLMEngine

    from vllm_gr.v1.beam.batch_contracts import GRAdmissionError
    from vllm_gr.v1.engine.core_client_patch import apply_async_llm_patches

    def reject(request: Any) -> None:
        if admission:
            raise GRAdmissionError("beam only")
        raise ValueError("other error")

    apply_async_llm_patches()
    engine = object.__new__(LLMEngine)
    engine.output_processor = _output_processor()
    engine.input_processor = _input_processor()
    engine.vllm_config = engine.input_processor.vllm_config
    engine.engine_core = SimpleNamespace(add_request=reject)
    request = _ordinary_request()
    with pytest.raises(ValueError, match="beam only" if admission else "other error"):
        engine.add_request(request.request_id, request, request.sampling_params)
    assert _frontend_state(engine.output_processor) == ((0, 0, 0) if admission else (1, 1, 0))


pytestmark = pytest.mark.cpu_test
