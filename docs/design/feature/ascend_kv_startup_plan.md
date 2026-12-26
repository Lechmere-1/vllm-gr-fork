# Ascend Beam KV startup plans

With `VLLM_ENABLE_STARTUP_PLAN=1`, the native Ascend Worker can reuse a
previously measured KV budget. vLLM owns the on-disk format, device and
rank matching, and the free-memory check.

## Resolved plan

After model load, the [Worker](../../../vllm_gr/platforms/npu/worker.py)
adds the native backend identity, requested memory, runtime suffix
reservation, postprocessing workspace size and resolved graph plan to
vLLM's configuration fingerprint. This separates native plans from plans
produced by the previous provider.

For constrained decoding, the fingerprint also includes the scorer's memory
policy. The startup probe uses one row per admitted request for compact
Prefill. Each later compact stage uses the largest row count reachable by
expanding the preceding survivors by the per-parent candidate width and
capping it by the scheduler token budget. The full vocabulary uses the
largest reachable input row count. Each probe uses the largest per-parent K allowed
by both the workspace and the table. It runs the model's full head, including
any weight cast, and retains the output while sampling copies a strided
vocabulary slice. Each compact projection also accounts for the overlap
between the linear output and its padded copy.
A compact stage of up to 8,192 tokens can
allocate more memory than a wider tiled window. Both heads probe multi-Trie
concatenation when at least two requests fit. Compact heads also exercise
interleaved roots with the largest group first and last when three or more
requests fit. Startup and online activation also probe the stable Beam sort
for each admitted batch at its largest reachable input width. The original
projection and selected candidates remain live during the sort. When
xLLM supports the terminal shape, the probe also exercises its final
selection with isolated Beam state. Both paths pack the terminal payload
including scores and parent history. Its width can exceed the Decode row
budget because the result is never fed into another projection.
The suffix budget includes per-request offsets and planned FULL Decode
history before the first capture and covers eager fallback widths. Older
constrained plans are remeasured. Unconstrained plans omit the scorer policy.

The graph plan includes FULL and PIECEWISE Decode shapes, BSND shapes,
TND buckets, batch and KV limits, step capacity, table dimensions, private
page count and resolved options. TND capture starts with the largest bucket
to share compatible FIA workspaces. Replay searches in ascending bucket order.
BSND uses separate storage. Private Prefill pages cover the largest TND
bucket rounded up to 128-token pages plus the graph batch limit.
The scheduler sees only its own logical pages.

## Budget and capture

1. An explicit `kv_cache_memory_bytes` bypasses plan lookup and saving.
   A matching plan supplies the final KV budget if the current free memory
   meets the recorded baseline. Both paths still warm the model and operators.
2. On an automatic miss, the Worker profiles non-KV memory and reserves the
   runtime suffix buffers. It binds temporary KV and measures the change in
   free memory while capturing the same graphs used at startup. This covers
   the graph pool, Decode banks and Prefill workspaces. Private KV pages
   are counted separately because the probe allocates them before measurement.
3. The graph manager synchronizes before resetting the probe graphs and
   restoring the original layer bindings. If synchronization fails, it
   retains those resources until cleanup can be retried.
4. The Worker binds persistent KV and captures the serving graphs. Only a
   successful automatic startup can save a new plan. Weight reload refreshes
   derived projections and recaptures graphs when their bindings change.
