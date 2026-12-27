# Ascend BSND Prefill graphs

Ascend can replay Prefill for a batch of complete prompts using BSND
(batch, sequence, head, head dimension) layout. Each request gets a fixed
region along the sequence dimension, so replay only updates input buffers and
reuses the fused attention parameters captured for every layer.

![Two four-prompt batches each total 512 tokens. A 129-token row exceeds the 128 slots per row in the smaller BSND capture.](../../assets/npu_bsnd_layout.svg)

## Capture selection

A capture shape `(T, B)` reserves `T` token slots for exactly `B` requests, so
each request gets `T / B` slots. The
[Ascend V2 graph manager](../../../vllm_gr/platforms/npu/acl_graph.py)
selects the smallest captured BSND shape that satisfies both conditions:

- `B` equals the batch's request count. A `(512, 4)` capture cannot serve two
  requests.
- `T / B` is at least the longest scheduled prompt length in the batch.

`B` may be 1, 2 or 4; `T` must be positive and divisible by `B`. Ascend V2
accepts sizes from the TND Prefill buckets and from the previous bucket grid
clamped to the single-request context limit. Capture also requires `B` to fit
the effective batch limit and `T / B` to fit the per-request KV bound.

## Replay and fallback

1. **Place prompts.** Write complete prompts in native input-batch order and
   pad each region on the right. A padding slot maps to a graph-owned scratch
   page, so its KV write never reaches a scheduler-visible page.
2. **Replay.** Fused attention reads Q/K/V for this Prefill, materializing
   contiguous tensors when the inputs are not contiguous. The causal mask
   protects real-token results, and the model writes real K/V to the paged
   cache for Decode.
3. **Compact.** Gather the real hidden states in the order expected by the
   logits indices.

Per-call input tensors can change between requests. Before replay, the graph
manager copies the live values into the buffers bound at capture. All layouts copy
token IDs, positions and slot mappings. TND and cached BNSD also copy the
block table to read the paged cache. BSND reads the projected Q/K/V for
this Prefill.

| Dispatch condition | Action |
| --- | --- |
| Every prompt is fully scheduled with zero computed tokens, and a captured BSND shape matches the request count and the longest prompt | Replay BSND and compact the real outputs. |
| A prompt has computed tokens, or no BSND shape fits | Skip BSND and try the TND graph. |
| A TND bucket fits the scheduled tokens, the padded KV length stays within the capture's KV bound, and the block table fits the capture | Replay the TND graph. |
| The batch exceeds the captured request limit | Skip BSND and every TND bucket; both layouts share the graph manager's `max_batch` limit. |
| A User-history KV Prefill is admitted | Bypass BSND. Admission requires exact TND captures for the scheduled token counts. Cold fills and ordinary `reuse` replay the exact bucket. |
| A repeated User-history KV `populate` qualifies for suffix replay | The physical graph can be larger than the suffix. For example, an 8-token suffix can replay on a 64-row graph. Padding writes go to private scratch slots. |
| A User-history KV Prefill finds no matching TND capture | Raise `UserKVGraphReplayRejected` before the eager fallback. |
| An ordinary Prefill misses every bucket and its token count exceeds the largest effective TND bucket | Run the compiled model with ACL Graph replay disabled. |
| A BF16 prefix hit matches a configured cached shape and only the TND padding exceeds the KV bound | Replay the exact per-request BNSD graph. |
| Any other Prefill miss | Use eager Prefill. |
| A capture fails | Propagate the error and fail startup. |

If an attention task update fails after it starts, the error propagates and
later replays raise a `RuntimeError` until the worker restarts.

The Beam attention backend rejects KV sharing, sliding windows, softcap,
sinks, ALiBi and KV caches other than FP16 and BF16 when its layers are built.
BSND and TND graphs cache their fused-attention workspace and log-sum-exp
buffer, so their addresses are baked into the graph. TND captures reuse
fixed-address scratch: the graph manager captures the largest bucket first,
and a later bucket reuses an earlier workspace whenever the dtype and device
match and the earlier buffer is at least as large. Shape-based reuse applies
only to the per-layer workspaces inside one capture.

**Capture order with BSND enabled.** The graph manager captures BSND shapes
first, then TND buckets from largest to smallest, followed by any eligible
cached BNSD shapes.

## Configuration

```yaml
gr:
  prefill_graph_enabled: true
  npu_bsnd_capture_specs: "512,4;1024,4"
```

`gr.npu_bsnd_capture_specs` is a semicolon-separated string. An empty string
or an absent key disables BSND; YAML `null` is rejected. Shapes are parsed and
validated when the Ascend V2 graph manager initializes, so invalid shapes fail
initialization only when `gr.prefill_graph_enabled` is true.

## Exact graphs for cached suffixes

For frequent Prefix Cache hits that fall back to eager execution, native
Ascend can capture the same per-request paged BNSD attention calls as BF16
eager Prefill. Unlike BSND for complete prompts, this path reads the cached
prefix from the live page table. It uses the actual query lengths without
padding or merging attention calls across requests.

```yaml
enable-prefix-caching: true
max-model-len: 1024
gr:
  beam_batch_sizes: [1, 4, 8]
  prefill_graph_enabled: true
  npu_cached_prefill_specs:
    - "4x896+105"
    - "8x896+113"
    - "1x896+77,3x896+105"
```

Each string describes one ordered batch. Each group gives the request
count, cached prefix length and new query length. For example, the first
entry schedules 420 tokens across four 1001-token prompts. The 512-token
TND bucket would extend the last prompt to 1093 tokens. The exact graph
keeps its KV length at 1001. The third entry uses a shorter first query.
Changing the row order or a cached length requires a matching entry even
if the total query length stays the same.

The default empty list disables extra captures. Configure at most eight
entries of up to eight rows each. Every row must have a positive cached
length in whole 128-token pages and a positive query length. Only admitted
batches that fit the real KV and token limits and overflow the smallest
eligible TND bucket after padding get an extra graph. Duplicate shapes
share a capture. Cold rows, User-history KV requests and FP16 keep their
existing dispatch rules.

Each extra graph costs startup time and device memory. The graph manager
budgets private pages for the full dummy prefixes and suffixes during
capture. The planner reserves three model positions for generation with an
enabled constraint table and one otherwise. The Prefill KV bound applies
only to the prompt. The uncached total must fit both scheduler token limits.
In worker graph statistics, `cached_prefill_shapes` lists the ordered
`(query_start_loc, kv_lens)` pairs for ready BNSD captures. This distinguishes
batches with the same total and row count in `prefill_shapes`. Check the
`BNSD` replay counter before enabling more shapes.

## Performance

BSND trades per-layer parameter updates for padding. The longest prompt in the
batch determines how much sequence space every request needs: four prompts of
length 128 fit a 512-slot capture, but moving one token from the second prompt
to the first keeps the total at 512 while requiring a 1024-slot capture.

## Validation

The [native graph tests](../../../tests/ascend/test_acl_graph.py) check BSND
shape selection, fixed regions, compaction, TND fallback, cached BNSD
replay and exact managed Prefill. The [installed runtime tests](../../../tests/ascend/test_installed_gr_runtime.py)
exercise User-history KV on a real device with OneRec.

## Source map

| File | Responsibility |
| --- | --- |
| [Native graph manager](../../../vllm_gr/platforms/npu/acl_graph.py) | Selects shapes, captures buffers and compacts replay output. |
| [Ascend model runner](../../../vllm_gr/platforms/npu/model_runner.py) | Runs Prefill and enforces the replay policy for User-history KV. |
| [Packaged configuration](../../../vllm_gr/config/default_config.yaml) | Defines Prefill buckets and BSND settings. |
| [Ascend Decode execution](npu_decode_execution.md) | Describes how beams consume the prompt pages after Prefill. |
