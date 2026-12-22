# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
import importlib.metadata as im
import json
import os
import random
import statistics
import sys
import time
from pathlib import Path

import vllm
from vllm.inputs import tokens_input

import vllm_gr
from vllm_gr.entrypoints.gr import GRLLM
from vllm_gr.platforms.ascend.beam.parallel import MoEParallelPolicy
from vllm_gr.sampling_params import BeamSearchParams


def main():
    print("RUNTIME", vllm.__version__, im.version("vllm-ascend"), vllm_gr.__file__, sys.executable)
    cards = int(os.environ.get("Q35_CARDS", "4"))
    mode = os.environ.get("Q35_PARALLEL", "tp" if cards == 1 else "tp_sp")
    if cards not in (1, 2, 4, 8) or mode not in ("tp", "tp_sp"):
        raise ValueError("Expected Q35_CARDS=1/2/4/8 and Q35_PARALLEL=tp/tp_sp")
    replicate = os.environ.get("Q35_REPLICATE_EXPERTS", "0")
    if replicate not in ("0", "1"):
        raise ValueError("Q35_REPLICATE_EXPERTS must be 0 or 1")
    parallel = MoEParallelPolicy(cards, mode == "tp_sp", replicated_experts=replicate == "1")
    length = int(os.environ.get("Q35_INPUT_LEN", "10240"))
    width = int(os.environ.get("Q35_BEAM_WIDTH", "128"))
    if not 2 <= length <= 10240 or not 1 <= width <= 128:
        raise ValueError("Expected 2..10240 input tokens and a fixed width of 1..128")
    if mode == "tp_sp" and (length % cards or width % cards):
        raise ValueError("SP needs equal nonempty prompt and Beam shards")
    if os.environ.get("GR_QWEN3_5_XATTENTION") == "1" and (length % 128 or width != 128):
        raise ValueError("XAttention 128 requires a page-aligned prompt and Beam128")
    print(
        f"TP={cards} SP={cards if parallel.sequence_parallel else 1} EP={parallel.ep_size} "
        f"replicate_experts={int(parallel.replicated_experts)} tokens={length} beam_width={width}"
    )
    art = Path(os.environ["Q35_ARTIFACT"]).resolve()
    m = json.loads((art / "qwen-sid-map.json").read_text())
    table = {
        "path": str(art / "qwen-sid-table.safetensors"),
        "format": "constraint_table_v1",
        "backend": "npu",
        "max_top_k": 128,
        "digests": {"artifact": m["artifact_digest"], "tokenizer": m["tokenizer_digest"]},
    }
    eager = os.environ.get("GR_QWEN3_5_EAGER") == "1"
    print("EXECUTION", "eager" if eager else "graph")
    gr = {
        "beam_graph_enabled": not eager,
        "prefill_graph_enabled": not eager,
        "worker_decision": True,
        "beam_width": [width] * 3,
        "candidate_width": [width] * 3,
        "max_decode_steps": 3,
        "constraint_mode": "table",
        "constraint_table": table,
        "beam_batch_sizes": [1],
    }
    params = BeamSearchParams(
        beam_width=width,
        max_tokens=5,
        temperature=0.0,
        ignore_eos=True,
        include_stop_str_in_output=True,
        begin_token=m["begin_token"],
        end_token=m["end_token"],
    )
    prompt = random.Random(42).choices(range(1000, 100000), k=length - 1)
    with GRLLM(
        additional_config={
            "multistream_overlap_shared_expert": True,
            "enable_flashcomm1": parallel.flashcomm,
        },
        enable_expert_parallel=parallel.ep_size > 1,
        model=os.environ["Q35_MODEL"],
        gr=gr,
        attention_config={"backend": "CUSTOM"},
        hf_overrides={
            "gr_qwen35_parallel": mode,
            "gr_replicate_experts": parallel.replicated_experts,
        },
        tensor_parallel_size=cards,
        dtype="bfloat16",
        language_model_only=True,
        enforce_eager=eager,
        async_scheduling=True,
        compilation_config={"mode": 0, "cudagraph_mode": "NONE"},
        enable_chunked_prefill=False,
        enable_prefix_caching=False,
        mamba_cache_mode="none",
        max_model_len=10248,
        max_num_batched_tokens=10248,
        max_num_seqs=128,
        max_logprobs=128,
        gpu_memory_utilization=0.76,
        kv_cache_memory_bytes=4294967296,
    ) as llm:
        times = []
        for i in range(-5, 30):
            t = time.perf_counter()
            out = llm.beam_search([tokens_input(prompt.copy())], params, output_mode="full")[
                0
            ].sequences
            ms = (time.perf_counter() - t) * 1000
            beams = [(list(s.tokens[-5:]), float(s.cum_logprob)) for s in out]
            assert len({tuple(x) for x, y in beams if y > -1e10}) == width
            if i >= 0:
                times.append(ms)
        print("BEAMS", json.dumps(beams))
        print(
            "PERF",
            statistics.median(times),
            statistics.quantiles(times, n=100, method="inclusive")[94],
        )


if __name__ == "__main__":
    main()
