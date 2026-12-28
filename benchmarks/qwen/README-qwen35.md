# Qwen3.5-0.8B hybrid Beam on one native Ascend NPU

Use the [Ascend installation guide](../../docs/getting_started/installation/npu.md)
to prepare the runtime. Run from the repository root with a local
Qwen3.5-0.8B checkpoint and its matching SID directory. The directory must
contain `qwen-sid-table.safetensors` and a `qwen-sid-map.json` that records
`artifact_digest`, `tokenizer_digest`, `begin_token` and `end_token`.
Choose a table that can produce 128 distinct valid SID sequences.

## Run a synthetic request

Check the execution mode without loading the model.

```bash
bash benchmarks/qwen/run_qwen3_5.sh --graph --plan
bash benchmarks/qwen/run_qwen3_5.sh --eager --plan
```

Select one device allocated to your job. Start with eager execution.

```bash
export GR_QWEN3_5_MODEL=/path/to/Qwen3.5-0.8B
export GR_QWEN3_5_ARTIFACT=/path/to/matching-video-table
export GR_QWEN3_5_DEVICE=0
bash benchmarks/qwen/run_qwen3_5.sh --eager
bash benchmarks/qwen/run_qwen3_5.sh --graph
```

The [launcher](run_qwen3_5.sh) uses graph mode by default. The two flags
are mutually exclusive and override `GR_QWEN3_5_EAGER` (0 for graph, 1
for eager). The [driver](benchmark_qwen3_5.py) selects the hybrid decoder
with `hf_overrides={"gr_qwen3_5_dense": True}` and runs on one NPU with
BF16 weights. On native Ascend A2, GDN processes chunks with FP32 state
accumulation. Keep the checkpoint, prompt, table and precision fixed
when comparing execution modes.

The prompt has 10,240 tokens including the SID begin token. Prefill
produces the first SID token, followed by two Decode steps. The table
backend is `platform`. Beam width, per-parent candidate count and
`constraint_table.max_top_k` are all 128. The begin and end tokens
bring the output budget to five tokens.

Read `RUNTIME` for the actual software versions and import path,
`EXECUTION` for the requested mode and `GRAPH` for worker statistics.
Compare the ordered IDs and cumulative scores in `BEAMS` separately
from latency. The driver prints the last request's candidates and
reports P50 and P95 in milliseconds over 30 calls after five warmups.
This synthetic workload measures offline latency only.

## Experimental user history on one Ascend NPU

The synthetic benchmark above does not pass a user identity. To exercise
history reuse in your own offline driver, set `GR_QWEN3_5_USER_KV=1` before creating
`GRLLM`. Start with eager execution, async scheduling, one prompt, TP=1
and fixed Beam widths. Disable native prefix caching, the paged
`gr.user_kv` option and XAttention. Submit the complete prompt each time
so a miss can run full Prefill.

Use the engine and Beam parameters from the driver, with at least 64
history tokens. Choose a stable user ID and version in a trusted namespace.

```python
from dataclasses import replace

from vllm.inputs import tokens_input

from vllm_gr.user_kv import UserKVRef, history_token_digest

history = prompt[:1024]
ref = UserKVRef("user-a", "v1", len(history), history_token_digest(history), "populate")
llm.beam_search([tokens_input(history + [1001])], params, user_kv_refs=[ref])
reuse = replace(ref, operation="reuse")
result = llm.beam_search([tokens_input(history + [1002])], params, user_kv_refs=[reuse])
```

Change the version when the history changes. The suffix must be nonempty.
The worker saves the GDN convolution window, FP32 recurrent state and
GQA KV at a common 64-token boundary. Any trailing history is recomputed.
For the eager reference, keep the total prompt length fixed to preserve
BF16 projection behavior. Treat a cache miss as normal after eviction
or worker restart.

### Variable-length graph execution

Enable the Prefill and Beam graph flags together for graph execution.
A hit can skip projection and MLP work for the saved history when the
verified reduction order matches. Incompatible histories use full Prefill.
Suffix lengths include the SID begin token added by the frontend.

Set `GR_QWEN3_5_USER_KV_MAX_USERS` and `GR_QWEN3_5_USER_KV_MAX_BYTES`
before engine startup to limit published records (defaults of 4 users and
128 MiB). Allow additional space for pending writes, graphs and scratch
buffers. Publication follows scheduler acknowledgement. Use
`llm.reset_prefix_cache()` on an idle engine to drop resident histories.

```python
stats = llm.collective_rpc("get_gr_beam_graph_runtime_stats")[0]["hybrid_user_kv"]
print(stats["hits"], stats["resident_bytes"], stats["pending_bytes"])
```

### Optional reuse across projection shapes

Set `GR_QWEN3_5_USER_KV_ALL_SUFFIXES=1` before startup to request extra
projection variants for a 1,024-token history and suffixes of 1 to 192
tokens. Keep the default graph buckets and budget enough room for the
base state and two sets of corrections. Coverage depends on the runtime
shape checks. Verify actual hits on the target device.

A new history can require two additional Prefills. Reusing the same
history and version can avoid them. Cross-shape reads may add unpacking
latency. Compare population cost, read latency and resident bytes separately
when deciding whether to enable this option.

To build corrections on demand, also set
`GR_QWEN3_5_USER_KV_LAZY_CORRECTIONS=1` before engine startup. This
worker option takes effect only when extended reuse is enabled. The first
write stores just the base checkpoint. The first read in another projection
family counts as a miss and runs a normal full Prefill. Its history outputs
supply the correction for subsequent reads without an auxiliary replay.
A read cannot evict another user to make room for a correction. When space
is insufficient, later reads in that family may miss again. Leave the option
unset to prebuild corrections at population.

For an experimental joint history graph, enable both user KV and extended
reuse, set `GR_QWEN3_5_USER_KV_JOINT=1` at startup and leave
`GR_QWEN3_5_USER_KV_LAZY_CORRECTIONS` unset. Explicit lazy mode takes
precedence. This option targets BF16 Dense 0.8B on one Ascend device, graph
mode, one request, Beam 128 and a 1,024-token history. After calibration, one
graph computes a shared 128-token prefix across all families and shares another 128 tokens between two families, then a
suffix graph consumes the appropriate checkpoint. Two lossless corrections
cover the other projection families for suffix lengths 1 through 192. The
joint graph avoids auxiliary full Prefill replays but still processes up to
2,688 history rows per layer before projection padding. It costs more on the
first write than on-demand learning. Count `joint_replays` and `extra_prefills`
separately. If the layout cannot be verified, the worker learns corrections
from eligible misses. Insufficient cache space can limit coverage.

For this joint configuration with a fixed KV budget and the standard
buckets, the worker prepares independent Triton specializations in a bounded
thread pool. Catalog kernels finish before the normal readiness check. Other
kernels may compile during that check and are joined before graph capture.
The original warmup and precision probes still run, including both projection
probes at every supported row count. Compilation hints are optional. A failed
hint leaves the normal warmup responsible for compiling and validating the
kernel. Measure engine construction in separate processes with an empty
Triton cache and then with the same cache directory. Report first population,
first-pass hits and steady-state latency separately.
