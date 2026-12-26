# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Shared public-entrypoint assertions for CUDA and Ascend smoke tests."""

import argparse
from pathlib import Path
from typing import Any

import pytest

CUDA_ROWS = [[7, 8, 9], [10, 11, 12], [13, 14, 15], [16, 17, 18]]
KV_CACHE_BYTES = 64 * 1024**2
PREFIX_CACHE_QUEUE_TOKENS = 96
NPU_ROWS = CUDA_ROWS[:2]
TRIE_ADMISSION_ERROR = "trie_id is outside the loaded constraint table"
RESULT_WIDTH_ERROR = "result_width must be an integer in [1, 1]"


def build_completion_app(engine: Any, model: str) -> tuple[Any, Any]:
    """Expose the real completion router and its serving object for E2E tests."""
    from fastapi import FastAPI
    from vllm.entrypoints.openai.completion.api_router import attach_router
    from vllm.entrypoints.openai.completion.serving import OpenAIServingCompletion
    from vllm.entrypoints.openai.models.serving import (
        BaseModelPath,
        OpenAIServingModels,
    )
    from vllm.renderers.online_renderer import OnlineRenderer

    serving = OpenAIServingCompletion(
        engine_client=engine,
        models=OpenAIServingModels(
            engine_client=engine,
            base_model_paths=[BaseModelPath(name=model, model_path=model)],
            lora_modules=None,
        ),
        online_renderer=OnlineRenderer(
            model_config=engine.model_config,
            renderer=engine.renderer,
            request_logger=None,
        ),
        request_logger=None,
    )
    app = FastAPI()
    app.state.openai_serving_completion = serving
    attach_router(app)
    return app, serving


def check_offline(
    model: str,
    config: str,
    *,
    block_size: int | None = None,
    memory_utilization: float = 0.1,
) -> None:
    from vllm import SamplingParams
    from vllm.exceptions import VLLMValidationError

    from vllm_gr.entrypoints.gr import GRLLM
    from vllm_gr.outputs import CompactBeamSearchOutput
    from vllm_gr.plugin import initialize_runtime
    from vllm_gr.sampling_params import BeamSearchParams

    # GRLLM calls initialize_runtime again before building EngineArgs.
    initialize_runtime()
    cuda = block_size is not None
    rows = CUDA_ROWS if cuda else NPU_ROWS
    cache_kwargs: dict[str, int | float | None] = (
        {"kv_cache_memory_bytes": KV_CACHE_BYTES, "block_size": block_size}
        if cuda
        else {"gpu_memory_utilization": memory_utilization}
    )
    with GRLLM(
        model=model,
        config=config,
        dtype="float16",
        enforce_eager=True,
        async_scheduling=True,
        max_model_len=64,
        max_num_batched_tokens=128,
        max_num_seqs=16,
        enable_prefix_caching=False,
        enable_chunked_prefill=False,
        **cache_kwargs,
    ) as llm:
        prompts = [{"prompt_token_ids": row} for row in rows]
        (ready,) = llm.collective_rpc("get_gr_worker_readiness")
        expected_runner = ".CudaGRModelRunnerV2" if cuda else ".AscendModelRunner"
        assert ready["ready"] and ready["runner"].endswith(expected_runner), ready
        assert ready["versions"]["vllm"].partition("+")[0] == "0.36.0", ready
        if cuda:
            assert llm.llm_engine.vllm_config.cache_config.block_size == block_size
            print(f"READY: {ready['runner']}, block_size={block_size}", flush=True)

            (sampled,) = llm.generate(
                prompts[:1],
                SamplingParams(max_tokens=3, temperature=0, ignore_eos=True),
                use_tqdm=False,
            )
            assert sampled.finished and len(sampled.outputs[0].token_ids) == 3
            print("ORDINARY ADD: generated 3 tokens", flush=True)
        else:
            assert ready["versions"]["vllm"] == "0.36.0+empty", ready
            assert "vllm-ascend" not in ready["versions"], ready
            assert ready["worker_classes"][0] == "vllm_gr.platforms.npu.worker.AscendWorker", ready
            assert {item["backend"] for item in ready["attention_implementations"]} == {
                "vllm_gr.platforms.npu.attention.AscendAttentionBackend"
            }, ready

        def submit(
            steps: int,
            trie_ids: list[int] | None = None,
            *,
            result_width: int | None = None,
            size: int = len(rows),
        ) -> list[CompactBeamSearchOutput]:
            params = BeamSearchParams(
                beam_width=4,
                max_tokens=steps,
                temperature=0.0,
                ignore_eos=True,
                dynamic_beam_widths=[4, 2, 1] if result_width is not None else None,
                result_width=result_width,
            )
            outputs: list[CompactBeamSearchOutput] = llm.beam_search(
                prompts[:size], params, trie_ids=trie_ids, output_mode="compact"
            )
            return outputs

        with pytest.raises(ValueError, match="step|token"):
            submit(4)
        with pytest.raises(VLLMValidationError) as invalid_width:
            submit(3, result_width=2)
        assert RESULT_WIDTH_ERROR in str(invalid_width.value)
        assert all(len(item.sequences) == 1 for item in submit(3, result_width=1))
        with pytest.raises(VLLMValidationError, match=TRIE_ADMISSION_ERROR):
            submit(3, [0, 1, *[0] * (len(rows) - 2)])
        assert not llm.llm_engine.has_unfinished_requests()
        result = submit(3)
        assert [item.prompt_token_ids for item in result] == list(map(tuple, rows))
        assert all(len(item.sequences) == 4 for item in result)
        assert all(len(beam.token_ids) == 3 for item in result for beam in item.sequences)
        if cuda:
            single = submit(3, size=1)[0]
            assert single.prompt_token_ids == tuple(rows[0])
            assert [beam.token_ids for beam in single.sequences] == [
                beam.token_ids for beam in result[0].sequences
            ]
            print("BEAM: verified B=1 and B=4", flush=True)
        assert submit(3) == result


def check_http(
    address: str, model: Path, prompts: list[list[int]], *, log: Path | None = None
) -> None:
    import requests

    base_url = f"http://{address}"
    ordinary = dict(
        model=str(model),
        prompt=prompts[0],
        max_tokens=3,
        temperature=0,
        ignore_eos=True,
        return_token_ids=True,
    )
    body = dict(
        model=str(model),
        prompt=prompts,
        use_beam_search=True,
        n=4,
        temperature=0.0,
        ignore_eos=True,
        return_token_ids=True,
    )

    def submit(
        steps: int,
        trie_ids: list[int] | None = None,
        *,
        result_width: int | None = None,
        rows: list[list[int]] = prompts,
        request_id: str = "trie-admission",
    ) -> requests.Response:
        payload = {**body, "max_tokens": steps, "prompt": rows, "request_id": request_id}
        xargs: dict[str, object] = {}
        if trie_ids is not None:
            xargs["trie_ids"] = trie_ids
        if result_width is not None:
            xargs["dynamic_beam_widths"] = [4, 2, 1]
            xargs["result_width"] = result_width
        if xargs:
            payload["vllm_xargs"] = xargs
        return requests.post(f"{base_url}/v1/completions", json=payload, timeout=90)

    def sample() -> requests.Response:
        return requests.post(f"{base_url}/v1/completions", json=ordinary, timeout=90)

    if log is not None:
        sampled = sample()
        assert sampled.status_code == 200, sampled.text
        assert len(sampled.json()["choices"][0]["token_ids"]) == 3

        for mode in ("wait", "abort"):
            paused = requests.post(f"{base_url}/pause", params={"mode": mode}, timeout=30)
            assert paused.status_code == 200, paused.text
            try:
                for denied in (sample(), submit(3, rows=prompts[:2])):
                    assert denied.status_code == 503, denied.text
                    assert denied.json()["error"]["type"] == "ServiceUnavailableError"
            finally:
                resumed = requests.post(f"{base_url}/resume", timeout=30)
                assert resumed.status_code == 200, resumed.text
            assert submit(3, rows=prompts[:2]).status_code == 200

        # An empty frontend queue admits a request above the backlog threshold.
        # Each prompt still fits the Prefill budget through the per-prompt fallback.
        long_batch = [[7] * 24, [8] * 24, [9] * 24, [10] * 25]
        assert sum(map(len, long_batch)) > PREFIX_CACHE_QUEUE_TOKENS
        admitted = submit(3, rows=long_batch)
        assert admitted.status_code == 200, admitted.text
        admitted_choices = admitted.json()["choices"]
        assert len(admitted_choices) == len(long_batch) * 4
        assert [choice["prompt_token_ids"] for choice in admitted_choices[::4]] == long_batch

    invalid = submit(4)
    assert invalid.status_code == 400, invalid.text
    invalid_width = submit(3, result_width=2)
    assert invalid_width.status_code == 400, invalid_width.text
    assert RESULT_WIDTH_ERROR in invalid_width.json()["error"]["message"]
    narrowed = submit(3, result_width=1)
    assert narrowed.status_code == 200, narrowed.text
    assert len(narrowed.json()["choices"]) == len(prompts)
    rejected = submit(3, [0, 1, *[0] * (len(prompts) - 2)])
    assert rejected.status_code == 400, rejected.text
    assert TRIE_ADMISSION_ERROR in rejected.json()["error"]["message"]

    def choices() -> list[dict[str, Any]]:
        response = submit(3)
        assert response.status_code == 200, response.text
        items: list[dict[str, Any]] = response.json()["choices"]
        return items

    result = choices()
    assert [item["index"] for item in result] == list(range(len(prompts) * 4))
    assert [item["prompt_token_ids"] for item in result[::4]] == prompts
    assert all(len(item["token_ids"]) == 3 for item in result)
    assert choices() == result

    if log is None:
        return

    # Each cold prompt fits individually. Together they exceed the 64-token
    # Prefill budget until the per-prompt fallback warms the prefix cache.
    long_rows = [[20] * 39 + [21], [22] * 39 + [23]]
    for request_id in ("cold-prefill-budget", "warm-prefill-budget"):
        response = submit(3, [0, 0], rows=long_rows, request_id=request_id)
        assert response.status_code == 200, response.text
        items = response.json()["choices"]
        assert len(items) == len(long_rows) * 4
        assert [item["prompt_token_ids"] for item in items[::4]] == long_rows
    server_log = log.read_text()
    assert "Beam batch declined request_id=cold-prefill-budget prompts=2" in server_log
    assert any(
        "Beam batch session" in line and "warm-prefill-budget" in line and "prompts=2" in line
        for line in server_log.splitlines()
    )
    assert "Beam batch declined request_id=warm-prefill-budget" not in server_log


def check_grpc(
    address: str,
    prompts: list[list[int]],
    *,
    prefill_budget_case: bool = False,
    check_queue_limit: bool = False,
) -> None:
    import grpc

    from examples.online_serving.grpc.client import generate
    from vllm_gr.entrypoints.grpc.generated import vllm_engine_pb2 as pb
    from vllm_gr.entrypoints.grpc.generated import vllm_engine_pb2_grpc as rpc

    with grpc.insecure_channel(address) as channel:
        grpc.channel_ready_future(channel).result(timeout=30)
        stub = rpc.VllmEngineStub(channel)
        batch_id = "prefill-budget" if prefill_budget_case else "trie-admission"
        rows = [[20] * 40, [22] * 40] if prefill_budget_case else prompts
        batch = pb.BatchGenerateRequest(
            batch_id=batch_id,
            requests=[
                pb.GenerateRequest(
                    request_id=f"{batch_id}-{index}",
                    trie_id=int(not prefill_budget_case and index == 1),
                    tokenized=pb.TokenizedInput(input_ids=row),
                    sampling_params=pb.SamplingParams(
                        max_tokens=3, temperature=0.0, ignore_eos=True, n=4
                    ),
                    beam_search=pb.BeamSearchOptions(beam_width=4),
                )
                for index, row in enumerate(rows)
            ],
        )
        if prefill_budget_case:
            # Prefix caching admits the batch to the native scheduler, while
            # the 96-token frontend quota lets all its 80 tokens reach Core.
            with pytest.raises(grpc.RpcError) as rejected:
                stub.GenerateBatch(batch, timeout=90)
            assert rejected.value.code() == grpc.StatusCode.INVALID_ARGUMENT
            assert "Beam batch Prefill needs 80 tokens with a scheduling budget of 64" in (
                rejected.value.details()
            )
            # Reuse external IDs to exercise failed-session registration cleanup.
            for member in batch.requests:
                del member.tokenized.input_ids[3:]
            recovered = stub.GenerateBatch(batch, timeout=90)
            assert recovered.batch_id == batch.batch_id
            assert [item.request_id for item in recovered.items] == [
                member.request_id for member in batch.requests
            ]
            assert all(
                list(item.beams.output_offsets) == [0, 3, 6, 9, 12] for item in recovered.items
            )
            return

        with pytest.raises(grpc.RpcError) as exc:
            generate(stub, prompts, max_new_tokens=4)
        assert exc.value.code() == grpc.StatusCode.INVALID_ARGUMENT
        with pytest.raises(grpc.RpcError) as rejected:
            stub.GenerateBatch(batch, timeout=90)
        assert rejected.value.code() == grpc.StatusCode.INVALID_ARGUMENT
        assert TRIE_ADMISSION_ERROR in rejected.value.details()
        # Retry the same request IDs so a stale frontend registration is observable.
        batch.requests[1].trie_id = 0
        if check_queue_limit:
            tokens = batch.requests[-1].tokenized.input_ids
            tokens.append(19)
            # An empty queue admits the whole batch despite the extra token.
            admitted = stub.GenerateBatch(batch, timeout=90)
            assert admitted.batch_id == batch.batch_id
            assert [item.request_id for item in admitted.items] == [
                member.request_id for member in batch.requests
            ]
            assert all(
                list(item.beams.output_offsets) == [0, 3, 6, 9, 12] for item in admitted.items
            )
            del tokens[-1]
        retried = stub.GenerateBatch(batch, timeout=90)
        assert retried.batch_id == batch.batch_id
        assert [item.request_id for item in retried.items] == [
            item.request_id for item in batch.requests
        ]
        result = generate(stub, prompts)["items"]
        assert len(result) == len(prompts)
        assert all(len(item["token_ids"]) == 4 for item in result)
        assert all(len(beam) == 3 for item in result for beam in item["token_ids"])
        for item, expected in zip(retried.items, result, strict=True):
            assert list(item.beams.output_ids) == [
                token for beam in expected["token_ids"] for token in beam
            ]

        for request in batch.requests:
            request.beam_search.dynamic_beam_widths.extend([4, 2, 1])
            request.beam_search.result_width = 2
        with pytest.raises(grpc.RpcError) as invalid_width:
            stub.GenerateBatch(batch, timeout=90)
        assert invalid_width.value.code() == grpc.StatusCode.INVALID_ARGUMENT
        assert RESULT_WIDTH_ERROR in invalid_width.value.details()

        for request in batch.requests:
            request.beam_search.result_width = 1
        narrowed = stub.GenerateBatch(batch, timeout=90)
        assert len(narrowed.items) == len(prompts)
        assert all(len(item.beams.output_ids) == 3 for item in narrowed.items)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model")
    parser.add_argument("config")
    parser.add_argument("--block-size", type=int)
    parser.add_argument("--memory-utilization", type=float, default=0.1)
    args = parser.parse_args()
    check_offline(
        args.model,
        args.config,
        block_size=args.block_size,
        memory_utilization=args.memory_utilization,
    )
