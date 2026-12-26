# Qwen3.5 hybrid Beam on Ascend A5

These offline examples require an installed vLLM 0.34 and matching Ascend
runtime. Use local text weights and a tokenizer-matched SID directory with
`qwen-sid-map.json` and `qwen-sid-table.safetensors`. The scripts do not
download weights or install vendor operators.

Run from the repository root in an activated Ascend environment. Choose
the launcher for your model and a device list assigned to your job.

| Model | NPUs | Driver | Default GQA Decode |
| --- | --- | --- | --- |
| Qwen3.5-0.8B | 1 | [Dense](benchmark_qwen3_5.py) | Reference |
| Qwen3.5-35B-A3B | 1, 2, 4 or 8 | [MoE](benchmark_qwen3_5_moe.py) | XAttention 128 |

## Execution mode

Both launchers default to graphs for Prefill and both Decode steps. Use
`--graph` to request this explicitly or `--eager` to disable both GR graph
flags and set `enforce_eager=True`. The flags are mutually exclusive and
override the legacy `GR_QWEN3_5_EAGER` setting (0 for graph, 1 for eager).
Use `--plan` to check the resolved mode without initializing an NPU.
Execution mode does not select XAttention or change the parallel layout.

```bash
bash benchmarks/qwen/run_qwen3_5_a5.sh --graph --plan
bash benchmarks/qwen/run_qwen3_5_a5.sh --eager --plan
bash benchmarks/qwen/run_qwen3_5_moe_a5.sh --devices 4,5,6,7 --replicate-experts --graph --plan
bash benchmarks/qwen/run_qwen3_5_moe_a5.sh --devices 4,5,6,7 --replicate-experts --eager --plan
```

## Dense 0.8B

The dense [launcher](run_qwen3_5_a5.sh) runs the driver with
`gr_qwen3_5_dense=True` on one NPU.

```bash
export GR_QWEN3_5_MODEL=/path/to/Qwen3.5-0.8B
export GR_QWEN3_5_ARTIFACT=/path/to/matching-video-table
export GR_QWEN3_5_OPP=/path/to/opp-v034-a5/vendors/custom_transformer
export GR_QWEN3_5_DEVICE=4
GR_QWEN3_5_XATTENTION=0 bash benchmarks/qwen/run_qwen3_5_a5.sh --graph
```

The launcher sets up FLA and custom transformer operators. To enable
XAttention, load the matching xLLM extension and operator package in the
shell and set `GR_QWEN3_5_XATTENTION=1` on the command above.

## MoE 35B-A3B

Set `Q35_MODEL`, `Q35_ARTIFACT` and `Q35_OPS_ROOT`. The latter contains
`opp-v034-a5/vendors/custom_transformer`, `qwen/native` and, for XAttention,
`qwen/xa128/opp-xa256/vendors/custom_xllm_math`.
The matching xLLM `custom_ops_lib` Python extension must be importable by
the active interpreter and expose `x_attention`. If installed outside the
environment, add its directory to `PYTHONPATH`. Use `Q35_CANN_ENV`,
`Q35_ATB_ENV` or `Q35_HCCL_ROOT` to override the runtime script paths or
the local HCCL topology file.

```bash
export Q35_MODEL=/path/to/Qwen3.5-35B-A3B
export Q35_ARTIFACT=/path/to/matching-video-table
export Q35_OPS_ROOT=/path/to/q35-assets
export PYTHONPATH="$PWD:$Q35_OPS_ROOT${PYTHONPATH:+:$PYTHONPATH}"
bash benchmarks/qwen/run_qwen3_5_moe_a5.sh --devices 0
bash benchmarks/qwen/run_qwen3_5_moe_a5.sh --devices 0,1
bash benchmarks/qwen/run_qwen3_5_moe_a5.sh --devices 0,1,2,3
bash benchmarks/qwen/run_qwen3_5_moe_a5.sh --devices 0,1,2,3,4,5,6,7
```

Run one command at a time. Add `--plan` to inspect the policy without
initializing the NPU. The launcher infers TP from `--devices`. An explicit
`--tp N` must match the number of distinct IDs. With neither option it uses
four devices. Use explicit device IDs on shared hosts.

### Parallel execution

The [MoE launcher](run_qwen3_5_moe_a5.sh) uses native vLLM TP with one
rank per device. Both phases use the TP group. PCP, DCP, PP and DP remain
at one. Replication requires enough memory for all experts on each rank.

| Flags after `--devices 4,5,6,7` | TP / SP / EP | Row partitioning | Expert placement |
| --- | --- | --- | --- |
| None | 4 / 4 / 4 | FlashComm1 in the decoder | Native EP |
| `--replicate-experts` | 4 / 4 / 1 | GR before the decoder | Full set per rank |
| `--disable-sp` | 4 / 1 / 1 | Full rows | Native TP layers |
| Both flags | 4 / 1 / 1 | Full rows | Full set per rank |

```bash
unset Q35_CARDS Q35_DEVICES Q35_PARALLEL Q35_REPLICATE_EXPERTS
bash benchmarks/qwen/run_qwen3_5_moe_a5.sh --devices 4,5,6,7 --plan
bash benchmarks/qwen/run_qwen3_5_moe_a5.sh --devices 4,5,6,7 --replicate-experts --plan
```

Remove `--plan` to run a configuration. Check both `EP` and
`replicate_experts` to determine expert placement.

For Python callers, pass the device count as `tensor_parallel_size` and
set `hf_overrides["gr_qwen35_parallel"]` to `tp` or `tp_sp`. Set
`hf_overrides["gr_replicate_experts"]` to `True` for local experts.
Enable both `enable_expert_parallel` and `additional_config["enable_flashcomm1"]`
only for `tp_sp` with sharded experts. FlashComm1 splits rows inside the
decoder. When experts are replicated, GR partitions the input rows and
gathers the constrained candidates on the TP group before Beam selection.

| TP | GQA Q/KV heads per rank | GDN K/V heads | SP Prefill/Decode rows |
| --- | --- | --- | --- |
| 1 | 16/2 | 16/32 | 10240/128 |
| 2 | 8/1 | 8/16 | 5120/64 |
| 4 | 4/1 | 4/8 | 2560/32 |
| 8 | 2/1 | 2/4 | 1280/16 |

The SP counts describe rows at normalization and MoE. Attention operates on
all rows for each rank's heads. Neighboring ranks share a KV head when TP
exceeds two. SP does not create independent Beam searches.

Dense and MoE models use the same GDN and GQA kernels on one or more ranks.
The Qwen3.5 layout records the local head counts. The projection helpers
choose local linear operations, native TP layers or fused collectives.
The single-device path skips the GR multi-rank context.

GQA Decode on the MoE launcher uses XAttention by default. With replicated experts, GDN packs
the Decode projections. With SP enabled as well, Prefill fuses AllGather
with the input projection.

The local expert policy selects a worker-specific vLLM loader before weights
are read. The native model owns the checkpoint keys and parameter storage.
The Beam decoder references its norms, projections, caches and MLPs. It uses
the Ascend decoder forward with Beam-aware attention modules, leaving the
original model and its forward methods available for ordinary execution.

### Where the parallel operations run

Follow a four-device run with replicated experts and SP through these
entry points. The default EP path passes full rows to the decoder and lets
FlashComm1 split them internally. Applying both splits would drop rows.

| Step | Code | Behavior to preserve |
| --- | --- | --- |
| Resolve placement | [MoEParallelPolicy](../../vllm_gr/platforms/ascend/beam/parallel.py) and [Qwen35MoESpec](../../vllm_gr/platforms/ascend/beam/qwen3_5_moe.py) | Choose one owner for row partitioning. Bind the worker to the configured TP size. |
| Load weights | [Loader](../../vllm_gr/v1/worker/npu/v2/qwen3_5/loader.py), [experts](../../vllm_gr/v1/worker/npu/v2/qwen3_5/experts.py) and [weights](../../vllm_gr/v1/worker/npu/v2/qwen3_5/weights.py) | Replicate the embedding, LM head and experts. Avoid splitting native TP weights twice. |
| Select rows | [HybridState.prepare_stage](../../vllm_gr/v1/worker/npu/v2/qwen3_5/state.py) | Narrow token IDs to 2,560 Prefill rows or 32 Decode rows. Keep global positions. |
| Project inputs | [Projections](../../vllm_gr/v1/worker/npu/v2/qwen3_5/projections.py) and [TensorParallelContext](../../vllm_gr/v1/worker/npu/v2/parallel/collectives.py) | Gather rows in rank order. Reuse the gathered input for GDN's `in_proj_ba`. Each rank processes all rows for its local heads. |
| Project outputs | `TensorParallelContext.project_output` | Compute a local partial product and perform one ReduceScatter. Local MoE must not sum different rows across ranks. |
| Select candidates | [BeamPartition](../../vllm_gr/v1/worker/npu/v2/parallel/partition.py) and [Beam runner](../../vllm_gr/v1/worker/npu/v2/beam_runner.py) | Keep the global last prompt row. In Decode, gather candidate IDs, score bits and validity flags in rank order before global Beam selection. |

### Integrating a shared parallel backend

Start with the TP group and projection calls in `TensorParallelContext`.
Preserve rank order, local head ownership and the option to return gathered
inputs with the projection. A fallback can gather first and then multiply.
Only one component should reduce an output projection. Native row-parallel
layers already own that operation for full worker inputs.

Keep expert placement explicit at weight load and execution. Native EP owns
dispatch and combination. The replicated runner skips the final TP sum
because each SP rank owns different rows. Both paths use global Beam parent
indices. Replacing the collectives alone leaves Ascend dependencies in GDN,
expert routing, forward context and the worker lifecycle.

### Beam execution and shape constraints

Qwen3.5 and OneRec run Prefill and every Decode through the same NPU
`execute_step()` and `_forward()`. They share graph dispatch, logits
projection, constraint selection, Beam advance and terminal output.
The worker prepares paged KV metadata for OneRec. For Qwen3.5 it binds
parent-indexed GDN and GQA history and checks rank-local output rows.
Hybrid history does not use paged suffix reorder or the xLLM Beam
decision kernel.

The worker's AscendGraphManager owns warmup, ACL capture, static inputs,
replay and teardown for both paged Beam and hybrid models. Paged Beam uses
startup capture. Hybrid graphs are captured in order on the first real
request because Decode reads its predecessors' device addresses. The worker
copies new parent indices into stable buffers on every Decode. Changing the
prompt length, fixed width or attention mode invalidates the whole set.
Weight or cache replacement also releases all three graphs.

The examples use the GR Prefill and Beam graph flags. Enable both for
graph execution or disable both for eager forwards. Decode graph replay
requires a captured Prefill. LM head, constraints and Beam selection remain
outside the model graphs.

The MoE driver defaults to one cold request, 10,240 input tokens (including
the SID begin token), fixed Beam128 and three SID selections. Set
`Q35_INPUT_LEN` (2..10240) and `Q35_BEAM_WIDTH` (1..128) to select another
fixed shape. Both dimensions must divide evenly across SP ranks. XAttention
128 requires Beam128 and a prompt length divisible by 128. Use
`GR_QWEN3_5_XATTENTION=0` for reference Decode with other shapes.
These options do not enable dynamic Beam schedules.

The driver uses a synthetic prompt. Read `PERF` as P50 and P95 in milliseconds
after five warmup calls and 30 measured calls. These timings do not measure
recommendation quality.

Check `RUNTIME` for the imported code and `EXECUTION` for the requested
mode. In graph mode, verify `GR_STAGE_GRAPH` replay events for steps
0, 1 and 2 on each rank. In eager mode, expect no stage graph replay.
The default EP configuration can log
128 input rows during Decode even with SP enabled. The replicated SP
configuration logs 32 local rows on four ranks.

For a backend change, hold the layout, weights, token IDs, catalog and
operator mode fixed. Compare the ordered `BEAMS` IDs and cumulative scores
separately from latency. The launcher reports the last request's candidates.
To check repeatability, record the candidates for every request.

## Experimental user history on one Ascend NPU

For offline Qwen3.5-0.8B, set `GR_QWEN3_5_USER_KV=1` before creating
`GRLLM`. Start with eager execution, async scheduling, one prompt, TP=1
and fixed Beam widths. Disable native prefix caching, the paged
`gr.user_kv` option and XAttention. Submit the complete prompt each time
so a miss can run full Prefill.

Given an initialized engine, Beam parameters and a tokenized history of
at least 64 tokens, use a stable ID and version in a trusted namespace.

```python
from dataclasses import replace

from vllm.inputs import tokens_input

from vllm_gr.user_kv import UserKVRef, history_token_digest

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

Enable both graph flags and set an explicit KV memory budget for
startup warmup. With OneLA enabled, the two Decode stages cache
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
