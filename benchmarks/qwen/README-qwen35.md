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

## SID-only generation with a stage LM head

Use this mode when the tokenizer defines all three SID families
(`<s_a_0>`, `<s_b_0>`, `<s_c_0>`, etc.) and any combination of family
members is acceptable. For a catalog of legal triples, keep the table
configuration above. The two modes use different normalization windows.

In your own offline driver, start from the single-device BF16 settings
above. Replace the table settings in the `gr` dictionary before creating
`GRLLM` and keep the three-step decoding schedule.

```python
gr.pop("constraint_table")
gr.update(
    constraint_mode="none",
    sid_stage_vocab=True,
    worker_decision=True,
    beam_batch_sizes=[1],
    npu_stage_lm_head=True,
)
```

With a maximum Beam width of 128 or less, the worker can project only
the LM-head rows for the current family. The worker checks the native
unquantized head at startup and after a weight reload. A deterministic
probe compares BF16 logits at each supported row count. A failed check
uses the full head for all stages. The indexed rows consume additional
device memory, and the probes add startup and reload time.

For a baseline, set only `npu_stage_lm_head=False`. Both paths normalize
over the entire current family and return global token IDs. Compare the
ordered IDs and cumulative scores with identical inputs and Beam settings.
The table benchmark above keeps its original full-vocabulary scoring.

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

### OneLA for Beam Decode on Ascend

Set `GR_QWEN3_5_ONELA=1` before creating the engine to share the GDN
recurrent matrix across Beams. The default is off. Start with one
Qwen3.5-0.8B Dense BF16 request on one NPU, three SID tokens, fixed
Beam width 128 and 128 candidates per parent. Keep XAttention and
native prefix caching off.

After Prefill, the first Decode records each Beam's normalized key,
update vector and log decay. The second Decode follows the selected
parent and reconstructs its state inside the kernel. The last step
does not write back a recurrent matrix.

OneLA works with a full Prefill or with the user history option above.
A history hit restores the saved prefix first. Decode shares the state
after processing the current suffix. Beam updates live only for this
request and leave the saved user history unchanged.

### Dynamic Beam widths

For a maximum width of 128, try `dynamic_beam_widths=[128, 64, 128]`
and the same list for `per_parent_beam_widths`. Keep the candidate
count per parent equal to the retained width at each step.
The first two widths determine the input rows of the two Decode
stages. The last width sets the number of returned candidates.

For startup warmup, set `GR_QWEN3_5_USER_KV=1`, enable both graph flags
and set an explicit KV memory budget. With OneLA enabled, the two Decode stages cache
graphs independently. Widths in the same stage share a temporary
memory pool. Fixed buffers carry the first stage's outputs to the
second stage. The worker reads only active parent rows.

At maximum width 128, the default warmup uses 48, 64, 79, 80,
112, 127 and 128 rows per stage. A smaller width can use a larger
graph only if the BF16 projection probes match on the device.
For example, 47 active rows may use a 48-row graph. Only active
rows reach GQA, the LM head and candidate selection.

When a probe fails, the worker keeps the original width. Each
stage can cache two additional widths. An exact width may need a
new capture after eviction. Compare startup time, peak memory and
tail latency with your actual width distribution.
