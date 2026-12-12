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
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from tests.e2e.npu_beam_diagnostics import NPUV2BeamTrace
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
from tests.helpers.processes import stop_process_group

require_npu(allow_module_level=True)

from vllm_gr.v1.worker.npu.v2.ops import xattention  # noqa: E402

if not xattention.is_available():
    pytest.skip("NPU XAttention operators are unavailable", allow_module_level=True)


pytestmark = pytest.mark.npu_test

_STEPS = 3
# Each 127-token prompt plus the SID begin token occupies 128 Prefill tokens.
# Four prompts fill max_num_batched_tokens=512 with chunked Prefill disabled.
_SESSION_SIZES = (1, 3, 4)


class SessionTraceWorkerExtension:
    """Record how many items each NPU stage execution serves."""

    model_runner: Any
    _session_trace: NPUV2BeamTrace

    def check_session_released(self, request_ids: tuple[str, ...]) -> None:
        runtime = self.model_runner._gr_ascend_beam
        beam = runtime.beam_execution
        assert beam is not None and beam.session is None and not beam.request_ids
        assert set(request_ids).isdisjoint(runtime.requests)

    def session_trace_start(self) -> None:
        self._session_trace = NPUV2BeamTrace(self.model_runner)

    def session_trace_stop(self) -> list[dict[str, Any]]:
        return self._session_trace.finish()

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

    # The original Prefill session items must be consumed in order by every stage.
    count = len(prompts)
    assert [event["stage"] for event in events] == list(range(_STEPS)), events
    first = events[0]
    assert first["session_id"] and len(set(first["session_items"])) == count, events
    for event in events:
        assert event["session_id"] == first["session_id"], events
        assert event["owner_generation"] == first["owner_generation"], events
        assert event["request_ids"] == first["session_items"], events
    assert all("session_items" not in event for event in events[1:]), events
    assert not llm.llm_engine.has_unfinished_requests()
    llm.collective_rpc("check_session_released", args=(tuple(first["session_items"]),))
    assert llm.reset_prefix_cache(), "NPU session retained scheduler resources"
    print(f"NPU session: items={count}, stages={events}, passed", flush=True)
    return outputs


def _run_sessions(work_dir: Path, *, constrained: bool, in_process: bool) -> None:
    from transformers import AutoConfig, AutoTokenizer

    from vllm_gr.entrypoints.gr import GRLLM

    model = os.environ.get("VLLM_GR_TEST_MODEL", "OpenOneRec/OneRec-1.7B")
    vocab_size = AutoConfig.from_pretrained(model, trust_remote_code=True).vocab_size
    legal: set[tuple[int, int, int]] | None = None
    config: dict[str, Any] = {
        "beam_only": True,
        "beam_graph_enabled": False,
        "worker_decision": True,
        "beam_width": [_BEAM_WIDTH] * _STEPS,
        "max_decode_steps": _STEPS,
        "candidate_width": [_BEAM_WIDTH] * _STEPS,
        "npu_decode_execution": "xllm",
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
        for count in _SESSION_SIZES:
            _run_session_case(
                llm,
                tokenizer,
                prompts[:count],
                legal=legal,
                vocab_size=vocab_size,
                label=f"{mode}-{engine}-{count}",
            )


def _run_subprocess(tmp_path: Path, *, constrained: bool, in_process: bool) -> None:
    env = dict(os.environ)
    env.update(
        USE_TF="0",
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
    with subprocess.Popen(command, cwd=REPO_ROOT, env=env, start_new_session=True) as process:
        try:
            assert process.wait(timeout=600) == 0, "NPU OneRec session E2E subprocess failed"
        finally:
            # Workers may outlive a leader that exited early, so always signal
            # the whole process group instead of checking poll() first.
            stop_process_group(process)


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
@pytest.mark.parametrize("in_process", [False, True], ids=["mp", "inproc"])
def test_onerec_npu_unconstrained_full_vocab(tmp_path: Path, in_process: bool) -> None:
    _run_subprocess(tmp_path, constrained=False, in_process=in_process)


if __name__ == "__main__":
    _run_sessions(
        Path(sys.argv[1]),
        constrained=sys.argv[2] == "table",
        in_process=sys.argv[3] == "inproc",
    )
