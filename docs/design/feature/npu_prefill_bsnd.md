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
manager copies the live values into the buffers bound at capture. BSND replay
copies the token IDs, positions and slot mappings; a TND replay also copies
the block table, because TND fused attention reads the paged cache while BSND
FIA reads the projected Q/K/V for this Prefill.

| Dispatch condition | Action |
| --- | --- |
| Every prompt is fully scheduled with zero computed tokens, and a captured BSND shape matches the request count and the longest prompt | Replay BSND and compact the real outputs. |
| A prompt has computed tokens, or no BSND shape fits | Skip BSND and try the TND graph. |
| A TND bucket fits the scheduled tokens and block table, and all real KV lengths fit the capture bound | Append padding to the last request if it fits. Otherwise replay with one scratch row if the padding itself fits the bound. |
| The batch exceeds the captured request limit | Skip BSND and every TND bucket; both layouts share the graph manager's `max_batch` limit. |
| A User-history KV Prefill reaches replay | Bypass BSND even on a cold miss and replay only a TND capture whose token bucket exactly matches the scheduled token count. |
| A User-history KV Prefill finds no matching TND capture | Raise `UserKVGraphReplayRejected` before the eager fallback. |
| An ordinary Prefill misses every bucket and its token count exceeds the largest effective TND bucket | Run the compiled model with ACL Graph replay disabled. |
| Any other Prefill miss | Use eager Prefill. |
| A capture fails | Propagate the error and fail startup. |

For ordinary TND replay, padding that would exceed the final request's KV
bound can occupy one extra attention row backed by graph-owned pages. For
example, four 1001-token prompts need 92 padding tokens in a 4096-token
bucket. With a KV bound of 1024, the last real row stays at 1001 and a fifth
row holds the 92 tokens. This row has no request ID, does not count toward
the logical batch limit and contributes no output to Beam Search. If the
padding alone exceeds the bound, the bucket remains ineligible.

If an attention task update fails after it starts, the error propagates and
later replays raise a `RuntimeError` until the worker restarts.

The Beam attention backend rejects KV sharing, sliding windows, softcap,
sinks, ALiBi and KV caches other than FP16 and BF16 when its layers are built.
Each captured graph caches its fused-attention workspace and log-sum-exp
buffer, so their addresses are baked into the graph. TND captures reuse
fixed-address scratch: the graph manager captures the largest bucket first,
and a later bucket reuses an earlier workspace whenever the dtype and device
match and the earlier buffer is at least as large. Shape-based reuse applies
only to the per-layer workspaces inside one capture.

**Capture order with BSND enabled.** The graph manager captures BSND shapes
first, then TND buckets from largest to smallest.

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

## Performance

BSND trades per-layer parameter updates for padding. The longest prompt in the
batch determines how much sequence space every request needs: four prompts of
length 128 fit a 512-slot capture, but moving one token from the second prompt
to the first keeps the total at 512 while requiring a 1024-slot capture.

## Validation

The [native graph tests](../../../tests/ascend/test_acl_graph.py) check BSND
shape selection, fixed regions, compaction, TND fallback and exact managed
Prefill. The [installed runtime tests](../../../tests/ascend/test_installed_gr_runtime.py)
exercise User-history KV on a real device with OneRec.

## Source map

| File | Responsibility |
| --- | --- |
| [Native graph manager](../../../vllm_gr/platforms/npu/acl_graph.py) | Selects shapes, captures buffers and compacts replay output. |
| [Ascend model runner](../../../vllm_gr/platforms/npu/model_runner.py) | Runs Prefill and enforces the replay policy for User-history KV. |
| [Packaged configuration](../../../vllm_gr/config/default_config.yaml) | Defines Prefill buckets and BSND settings. |
| [Ascend Decode execution](npu_decode_execution.md) | Describes how beams consume the prompt pages after Prefill. |
