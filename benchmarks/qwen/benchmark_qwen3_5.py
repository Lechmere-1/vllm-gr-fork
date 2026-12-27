# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
import json
import os
import random
import statistics
import sys
import time
from pathlib import Path

from vllm.inputs import tokens_input

import vllm_gr
from vllm_gr.entrypoints.llm import GRLLM
from vllm_gr.platforms.npu.gr.runtime import check_runtime
from vllm_gr.sampling_params import BeamSearchParams


def main():
    import torch
    from transformers import AutoConfig

    print("RUNTIME", check_runtime(), vllm_gr.__file__, sys.executable)
    cfg = AutoConfig.from_pretrained(os.environ["GR_QWEN3_5_MODEL"], local_files_only=True)
    t = cfg.text_config
    fields = {
        "hidden_size": 1024,
        "intermediate_size": 3584,
        "num_attention_heads": 8,
        "num_key_value_heads": 2,
        "head_dim": 256,
        "linear_num_key_heads": 16,
        "linear_num_value_heads": 16,
        "linear_key_head_dim": 128,
        "linear_value_head_dim": 128,
        "linear_conv_kernel_dim": 4,
        "attn_output_gate": True,
    }
    if (
        cfg.model_type != "qwen3_5"
        or any(getattr(t, k, None) != v for k, v in fields.items())
        or list(t.layer_types) != (["linear_attention"] * 3 + ["full_attention"]) * 6
    ):
        raise ValueError("Expected a Qwen3.5-0.8B text checkpoint")
    if not torch.npu.is_available():
        raise RuntimeError("NPU unavailable")
    art = Path(os.environ["GR_QWEN3_5_ARTIFACT"]).resolve()
    m = json.loads((art / "qwen-sid-map.json").read_text())
    table = {
        "path": str(art / "qwen-sid-table.safetensors"),
        "format": "constraint_table_v1",
        "backend": "platform",
        "max_top_k": 128,
        "digests": {"artifact": m["artifact_digest"], "tokenizer": m["tokenizer_digest"]},
    }
    eager = os.environ.get("GR_QWEN3_5_EAGER") == "1"
    print("EXECUTION", "eager" if eager else "graph")
    gr = {
        "beam_graph_enabled": not eager,
        "prefill_graph_enabled": not eager,
        "worker_decision": True,
        "npu_stage_lm_head": False,
        "npu_xllm_beam_decision": False,
        "beam_width": [128] * 3,
        "candidate_width": [128] * 3,
        "max_decode_steps": 3,
        "constraint_mode": "table",
        "constraint_table": table,
        "beam_batch_sizes": [1],
    }
    params = BeamSearchParams(
        beam_width=128,
        max_tokens=5,
        temperature=0.0,
        ignore_eos=True,
        include_stop_str_in_output=True,
        begin_token=m["begin_token"],
        end_token=m["end_token"],
    )
    prompt = random.Random(42).choices(range(1000, 100000), k=10239)
    with GRLLM(
        model=os.environ["GR_QWEN3_5_MODEL"],
        gr=gr,
        attention_config={"backend": "CUSTOM"},
        hf_overrides={"gr_qwen3_5_dense": True},
        tensor_parallel_size=1,
        dtype="bfloat16",
        language_model_only=True,
        enforce_eager=eager,
        async_scheduling=True,
        compilation_config={"mode": 0, "cudagraph_mode": "NONE"},
        enable_chunked_prefill=False,
        enable_prefix_caching=False,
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
            if len({tuple(x) for x, y in beams if y > -1e10}) != 128:
                raise RuntimeError("Expected 128 distinct valid SID sequences")
            if i >= 0:
                times.append(ms)
        print("GRAPH", llm.collective_rpc("get_gr_beam_graph_runtime_stats")[0])
        print("BEAMS", json.dumps(beams))
        print(
            "PERF",
            statistics.median(times),
            statistics.quantiles(times, n=100, method="inclusive")[94],
        )


if __name__ == "__main__":
    main()
