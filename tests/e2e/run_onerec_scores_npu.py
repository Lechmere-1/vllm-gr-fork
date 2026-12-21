# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Record OneRec score changes in a fresh Ascend process per execution mode."""

import argparse
import hashlib
import json
from importlib.metadata import version
from pathlib import Path
from typing import Any

from tests.helpers.result import write_json


def record(mode: str, output: Path) -> None:
    if not __debug__:
        raise RuntimeError(
            "OneRec score recording requires Python assertions. "
            "Remove -O or -OO and unset PYTHONOPTIMIZE."
        )

    import torch_npu
    from torch_npu.utils import get_cann_version

    from tests.e2e import test_onerec_public_api_npu as api
    from tests.helpers.onerec_npu import BEGIN_TOKEN, prompt_tokens
    from vllm_gr.entrypoints.gr import GRLLM
    from vllm_gr.user_kv import UserKVRef, history_token_digest

    root = output / mode
    root.mkdir(parents=True, exist_ok=False)
    tokenizer, legal, config, kwargs = api._onerec_setup(root, graph=True)
    eager = mode == "eager"
    user = mode == "user-kv"
    config.update(beam_graph_enabled=not eager, decode_graph_batch_size=1 if user else 2)
    if user:
        config.update(
            npu_bsnd_capture_specs="",
            prefill_token_buckets=[128, 256],
            user_kv={"enabled": True, "namespace": "onerec-test", "max_users": 1, "max_blocks": 8},
        )
    else:
        config["beam_batch_sizes"] = [1, 2, 4, 5, 8]
    begin = int(tokenizer.convert_tokens_to_ids(BEGIN_TOKEN))
    cases: dict[str, Any] = {}
    with GRLLM(
        attention_config={"backend": "CUSTOM"},
        gr=config,
        **kwargs,
        enforce_eager=eager,
        worker_extension_cls=api._GRAPH_TEST_WORKER,
    ) as llm:

        def run(
            name: str, prompts: list[list[int]], salt: str, cached: int = 0, ref: Any = None
        ) -> list[int]:
            (before,) = llm.collective_rpc("get_gr_beam_graph_runtime_stats")
            llm.collective_rpc(
                "onerec_npu_trace_start", kwargs={"trace_scores": True, "trace_user_kv": user}
            )
            try:
                outputs = api._run_case(
                    llm,
                    tokenizer,
                    prompts,
                    legal,
                    steps=3,
                    cache_salts=[f"{salt}-{i}" for i in range(len(prompts))],
                    user_kv_ref=ref,
                    reset_cache=False,
                )
            finally:
                (events,) = llm.collective_rpc("onerec_npu_trace_stop")
            (after,) = llm.collective_rpc("get_gr_beam_graph_runtime_stats")
            assert [e["stage"] for e in events] == [0, 1, 2], name
            first = events[0]
            size = len(prompts[0]) + 1
            query = size - cached
            count = len(prompts)
            assert first["actual_tokens"] == first["padded_tokens"] == count * query, name
            assert first["input_ids"] == [t for p in prompts for t in [*p, begin][cached:]], name
            assert first["positions"] == list(range(cached, size)) * count, name
            attn = first["attention"]
            assert list(attn["seq_lens"]) == [size] * count, name
            assert list(attn["query_start_loc"]) == [query * i for i in range(count + 1)], name
            if user:
                assert first["computed_tokens"] == cached, name
                assert first["user_kv_managed"] is (ref is not None), name
                assert first["user_kv_cached_tokens"] == (cached if ref is not None else None), name
            counters = {k: after[k] - before[k] for k in ("full_dispatches", "fallbacks")}
            assert counters == {"full_dispatches": 0 if eager else 2, "fallbacks": 0}, name
            assert all(e["enforce_eager"] is eager for e in events), name
            assert all(e["runtime_mode"] == ("NONE" if eager else "FULL") for e in events), name
            assert first["prefill_layout"] == (None if eager else "TND"), name
            assert first["gr_prefill_replay_delta"] == ({} if eager else {str(count * query): 1}), (
                name
            )
            final = [
                [list(s.tokens[size:-1]) + [float(s.cum_logprob)] for s in o.sequences]
                for o in outputs
            ]
            cases[name] = {
                "prompt_sha256": [
                    hashlib.sha256(json.dumps(p).encode()).hexdigest() for p in prompts
                ],
                "cached_tokens": cached,
                "query_tokens": query,
                "prefill_layout": first["prefill_layout"],
                **counters,
                "stages": [events[1]["previous_beams"], events[2]["previous_beams"], final],
            }
            if not user:
                assert llm.reset_prefix_cache()
                return []
            cases[name].update(
                computed_tokens=first["computed_tokens"],
                user_kv_managed=first["user_kv_managed"],
                user_kv_cached_tokens=first["user_kv_cached_tokens"],
            )
            block = attn["block_size"]
            assert 128 % block == 0
            return list(attn["block_table"][0][: 128 // block])

        if user:
            seed = prompt_tokens(tokenizer, 255)
            prompt = seed.copy()
            prompt[128] = next(t for t in seed[129:] if t != seed[128])
            digest = history_token_digest(seed[:128])
            run("cold", [prompt], "isolated")
            pages = run(
                "populate", [seed], "shared", ref=UserKVRef("a", "v1", 128, digest, "populate")
            )
            native = run("warm", [prompt], "shared", 128)
            pinned = run(
                "reuse", [prompt], "shared", 128, UserKVRef("a", "v1", 128, digest, "reuse")
            )
            assert pages == native == pinned and pages and all(p > 0 for p in pages)
            run("miss", [prompt], "shared", ref=UserKVRef("b", "v1", 128, digest, "reuse"))
            assert llm.reset_prefix_cache()
        else:
            prompts = api._comparison_prompts(tokenizer, exact_prefill=True)
            for name, batch in (("first", 2), ("single", 1), ("last", 2)):
                run(name, prompts[:batch], name)
    write_json(
        root / "scores.json",
        {
            "mode": mode,
            "device": torch_npu.npu.get_device_name(0),
            "cann": get_cann_version("CANN"),
            "versions": {k: version(k) for k in ("vllm", "vllm-gr", "torch", "torch-npu")},
            "model": kwargs["model"],
            "dtype": kwargs["dtype"],
            "digests": config["constraint_table"]["digests"],
            "cases": cases,
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("eager", "graph", "user-kv"))
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    record(args.mode, args.output)
