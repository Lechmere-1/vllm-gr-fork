# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
# mypy: disable-error-code="misc,no-untyped-call,no-any-return"
"""NPU OneRec sessions with several prompts, unconstrained Beam and in-process engine.

The CUDA scheduler ST covers a prompt list running as one multi-item session,
the catalog-free full-vocabulary path and both engine modes. This module reuses
shared OneRec helpers to cover the same shapes on Ascend. A test-only
observer records session composition at the runner boundary; it does not touch
model operators or change execution.
"""

from __future__ import annotations

import math
import os
import signal
import subprocess
import sys
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest

from tests.helpers.npu import require_npu
from tests.helpers.onerec_npu import BEAM_WIDTH as _BEAM_WIDTH
from tests.helpers.onerec_npu import BEGIN_TOKEN as _BEGIN_TOKEN
from tests.helpers.onerec_npu import END_TOKEN as _END_TOKEN
from tests.helpers.onerec_npu import assert_public_outputs as _assert_public_outputs
from tests.helpers.onerec_npu import (
    build_constraint_artifact as _build_constraint_artifact,
)
from tests.helpers.onerec_npu import prompt_tokens as _prompt_tokens
from tests.helpers.paths import REPO_ROOT

require_npu(allow_module_level=True)

from vllm_gr.ops.npu import beam_ops  # noqa: E402

if not beam_ops.is_available():
    pytest.skip(
        f"xllm Beam operators are unavailable: {beam_ops.unavailable_reason()}",
        allow_module_level=True,
    )


pytestmark = pytest.mark.npu_test

_STEPS = 3
# Each 127-token prompt plus the SID begin token occupies 128 Prefill tokens.
# Four prompts fill max_num_batched_tokens=512 with chunked Prefill disabled.
_SESSION_SIZES = (1, 3, 4)


class SessionTraceWorkerExtension:
    """Record how many items each NPU stage execution serves."""

    model_runner: Any

    def fail_next_native_finish(self) -> None:
        """Fail once on the terminal zero-token frame, then restore native updates."""
        runner = self.model_runner
        native_update = runner._update_states

        def update(frame: Any, *args: Any, **kwargs: Any) -> Any:
            if frame.finished_req_ids and frame.total_num_scheduled_tokens == 0:
                hook.stop()
                raise RuntimeError("injected terminal NPU cleanup failure")
            return native_update(frame, *args, **kwargs)

        hook = patch.object(runner, "_update_states", update)
        hook.start()

    def check_native_finish(self, expect_retirement: bool) -> None:
        runner = self.model_runner
        owner = runner._gr_npu_stage_runner
        assert owner.closed and owner.previous is not None
        proof = getattr(runner, "_gr_npu_retirement_metadata", None)
        assert (proof is not None and proof.session_id == owner.previous.session_id) == (
            expect_retirement
        )
        assert runner.execute_model_state is None and runner.kv_connector_output is None
        assert set(owner.previous.request_ids).isdisjoint(runner.requests)

    def session_trace_start(self) -> None:
        runner = self.model_runner
        original = runner._model_forward
        self._session_original = original
        self._session_had_override = "_model_forward" in vars(runner)
        self._session_events: list[dict[str, Any]] = []

        def observe(*args: Any, **kwargs: Any) -> Any:
            plan = getattr(runner, "_gr_npu_stage_plan", None)
            if plan is not None:
                execution = plan.execution
                request = getattr(self.model_runner, "_gr_npu_stage_runner", None)
                request = getattr(request, "session_request", None)
                self._session_events.append(
                    {
                        "stage": execution.stage_index,
                        "batch_size": execution.batch_size,
                        "request_ids": list(execution.request_ids),
                        "batch_id": getattr(request, "batch_id", None),
                        "items": None
                        if request is None
                        else [item.request.request_id for item in request.items],
                    }
                )
            return original(*args, **kwargs)

        runner._model_forward = observe

    def session_trace_stop(self) -> list[dict[str, Any]]:
        if self._session_had_override:
            self.model_runner._model_forward = self._session_original
        else:
            del self.model_runner._model_forward
        return self._session_events

    def session_backend(self) -> str | None:
        backend = getattr(self.model_runner, "constraint_backend", None)
        return None if backend is None else f"{type(backend).__module__}.{type(backend).__name__}"


def _session_prompts(tokenizer: Any) -> list[list[int]]:
    prompts = [_prompt_tokens(tokenizer, length)[:127] for length in (127, 159, 191, 223)]
    assert all(len(prompt) == 127 for prompt in prompts)
    assert len({tuple(prompt) for prompt in prompts}) == len(prompts), (
        "sessions need distinct prompts"
    )
    return prompts


def _assert_unconstrained_outputs(
    prompts: list[list[int]],
    outputs: list[Any],
    begin: int,
    end: int,
    vocab_size: int,
) -> None:
    assert len(outputs) == len(prompts)
    for prompt, output in zip(prompts, outputs, strict=True):
        assert len(output.sequences) == _BEAM_WIDTH
        scores = []
        for sequence in output.sequences:
            tokens = [int(token) for token in sequence.tokens]
            assert tokens[: len(prompt)] == prompt
            suffix = tokens[len(prompt) :]
            assert suffix[0] == begin and suffix[-1] == end and len(suffix) == _STEPS + 2
            assert all(0 <= token < vocab_size for token in suffix[1:-1])
            assert sequence.finish_reason == "length" and sequence.stop_reason is None
            assert math.isfinite(sequence.cum_logprob)
            scores.append(float(sequence.cum_logprob))
        assert scores == sorted(scores, reverse=True)


def _run_session_case(
    llm: Any,
    tokenizer: Any,
    prompts: list[list[int]],
    *,
    legal: set[tuple[int, int, int]] | None,
    vocab_size: int,
    label: str,
    reset_prefix_cache: bool = True,
) -> list[Any]:
    from vllm.inputs import tokens_input

    from vllm_gr.sampling_params import BeamSearchParams

    params = BeamSearchParams(
        beam_width=_BEAM_WIDTH,
        max_tokens=_STEPS + 2,
        temperature=0.0,
        ignore_eos=True,
        begin_token=_BEGIN_TOKEN,
        end_token=_END_TOKEN,
        length_penalty=1.0,
    )
    request_prompts = [
        tokens_input(prompt, cache_salt=f"{label}-{row}") for row, prompt in enumerate(prompts)
    ]
    print(f"NPU session inputs: label={label}; items={len(prompts)}; W={_BEAM_WIDTH}", flush=True)
    llm.collective_rpc("session_trace_start")
    try:
        outputs = llm.beam_search(request_prompts, params, output_mode="full")
    finally:
        events = llm.collective_rpc("session_trace_stop")[0]
    if legal is not None:
        _assert_public_outputs(tokenizer, prompts, outputs, legal, _STEPS)
    else:
        _assert_unconstrained_outputs(
            prompts,
            outputs,
            int(tokenizer.convert_tokens_to_ids(_BEGIN_TOKEN)),
            int(tokenizer.convert_tokens_to_ids(_END_TOKEN)),
            vocab_size,
        )

    # One session serves every item: exactly one execution per stage, and the
    # same multi-item request is retained from Prefill through terminal Decode.
    count = len(prompts)
    assert [event["stage"] for event in events] == list(range(_STEPS)), events
    assert all(event["batch_size"] == count for event in events), events
    assert all(event["items"] == events[0]["items"] for event in events), events
    assert events[0]["batch_id"] and len({event["batch_id"] for event in events}) == 1, events
    for event in events:
        assert sorted(event["items"]) == sorted(event["request_ids"]), events
        assert len(set(event["items"])) == count, events
    assert not llm.llm_engine.has_unfinished_requests()
    if reset_prefix_cache:
        assert llm.reset_prefix_cache(), "NPU session retained scheduler resources"
    print(f"NPU session: items={count}, stages={events}, passed", flush=True)
    return outputs


def _run_sessions(
    work_dir: Path, *, constrained: bool, in_process: bool, cleanup_retry: bool
) -> None:
    from transformers import AutoConfig, AutoTokenizer

    from vllm_gr.entrypoints.gr import GRLLM

    model = os.environ.get("VLLM_GR_TEST_MODEL", "OpenOneRec/OneRec-1.7B")
    vocab_size = AutoConfig.from_pretrained(model, trust_remote_code=True).vocab_size
    legal: set[tuple[int, int, int]] | None = None
    config: dict[str, Any] = {
        "beam_graph_enabled": False,
        "worker_decision": True,
        "beam_width": [_BEAM_WIDTH] * _STEPS,
        "max_decode_steps": _STEPS,
        "candidate_width": [_BEAM_WIDTH] * _STEPS,
    }
    if constrained:
        tokenizer, digest, tokenizer_digest, legal = _build_constraint_artifact(
            model, work_dir / "onerec_npu_sessions.safetensors"
        )
        config.update(
            constraint_mode="table",
            constraint_table={
                "backend": "npu",
                "max_top_k": _BEAM_WIDTH,
                "path": str(work_dir / "onerec_npu_sessions.safetensors"),
                "format": "constraint_table_v1",
                "digests": {"artifact": digest, "tokenizer": tokenizer_digest},
            },
        )
    else:
        tokenizer = AutoTokenizer.from_pretrained(model, trust_remote_code=True)
        config["constraint_mode"] = "none"
    mode = "table" if constrained else "unconstrained"
    engine = "inproc" if in_process else "mp"
    engine_kwargs: dict[str, Any] = dict(
        model=model,
        trust_remote_code=True,
        dtype="float16",
        seed=0,
        async_scheduling=True,
        enable_prefix_caching=True,
        enable_chunked_prefill=False,
        max_model_len=512,
        max_num_batched_tokens=512,
        max_num_seqs=_BEAM_WIDTH,
        max_logprobs=_BEAM_WIDTH,
        gpu_memory_utilization=float(os.environ.get("VLLM_GR_TEST_GPU_MEMORY_UTILIZATION", "0.5")),
        worker_extension_cls=("tests.e2e.test_onerec_sessions_npu.SessionTraceWorkerExtension"),
    )
    prompts = _session_prompts(tokenizer)
    with (
        GRLLM(
            attention_config={"backend": "CUSTOM"},
            gr=config,
            **engine_kwargs,
            enforce_eager=True,
        ) as llm,
    ):
        expected_client = "InprocClient" if in_process else "SyncMPClient"
        assert type(llm.llm_engine.engine_core).__name__ == expected_client
        backend = llm.collective_rpc("session_backend")[0]
        assert (backend is None) is (not constrained), backend
        cases = (
            [(1, True), (4, False), (4, True), (1, False)]
            if cleanup_retry
            else [(count, False) for count in _SESSION_SIZES]
        )
        for index, (count, inject_failure) in enumerate(cases):
            if inject_failure:
                llm.collective_rpc("fail_next_native_finish")
            _run_session_case(
                llm,
                tokenizer,
                prompts[:count],
                legal=legal,
                vocab_size=vocab_size,
                label=f"{mode}-{engine}-{count}-{index}",
                reset_prefix_cache=not cleanup_retry,
            )
            if cleanup_retry:
                llm.collective_rpc("check_native_finish", args=(inject_failure,))


def _run_subprocess(
    tmp_path: Path, *, constrained: bool, in_process: bool, cleanup_retry: bool = False
) -> None:
    env = dict(os.environ)
    env.update(
        USE_TF="0",
        VLLM_USE_V2_MODEL_RUNNER="0",
        VLLM_ENABLE_V1_MULTIPROCESSING="0" if in_process else "1",
        VLLM_WORKER_MULTIPROC_METHOD="spawn",
    )
    command = [
        sys.executable,
        "-m",
        "tests.e2e.test_onerec_sessions_npu",
        str(tmp_path),
        "table" if constrained else "none",
        "inproc" if in_process else "mp",
    ]
    if cleanup_retry:
        command.append("cleanup-retry")
    with subprocess.Popen(command, cwd=REPO_ROOT, env=env, start_new_session=True) as process:
        try:
            assert process.wait(timeout=600) == 0, "NPU OneRec session E2E subprocess failed"
        finally:
            if process.poll() is None:
                if os.name == "posix":
                    getattr(os, "killpg")(process.pid, getattr(signal, "SIGKILL"))
                else:
                    process.kill()
                process.wait()


@pytest.mark.l3
@pytest.mark.model_test
@pytest.mark.slow
@pytest.mark.timeout(660)
@pytest.mark.parametrize("in_process", [False, True], ids=["mp", "inproc"])
def test_onerec_npu_multi_item_session(tmp_path: Path, in_process: bool) -> None:
    _run_subprocess(tmp_path, constrained=True, in_process=in_process)


@pytest.mark.l3
@pytest.mark.model_test
@pytest.mark.slow
@pytest.mark.timeout(660)
def test_npu_terminal_cleanup_retires_before_next_batch(tmp_path: Path) -> None:
    _run_subprocess(tmp_path, constrained=True, in_process=False, cleanup_retry=True)


@pytest.mark.l3
@pytest.mark.model_test
@pytest.mark.slow
@pytest.mark.timeout(660)
@pytest.mark.parametrize("in_process", [False, True], ids=["mp", "inproc"])
def test_onerec_npu_unconstrained_full_vocab(tmp_path: Path, in_process: bool) -> None:
    _run_subprocess(tmp_path, constrained=False, in_process=in_process)


if __name__ == "__main__":
    _run_sessions(
        Path(sys.argv[1]),
        constrained=sys.argv[2] == "table",
        in_process=sys.argv[3] == "inproc",
        cleanup_retry=sys.argv[4:] == ["cleanup-retry"],
    )
