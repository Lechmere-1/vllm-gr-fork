# Ascend Beam Decode execution

The native Ascend Worker runs Beam sessions with one output-producing
Prefill followed by Decode stages. The scheduler rejects ordinary sampling
requests before they reach the Worker.

## How it works

### Per-step dispatch

The [Ascend stage runner](async_scheduling.md#ascend-stage-execution) expands
each logical request into one row per input beam. The forward reads paged
prompt KV and session-owned suffix KV and writes the new KV. Once the worker
selects the winners, their parent indices identify the histories needed by the
next Decode.

When prefix-cache hits differ across requests, Ascend can pack the Prefill
rows in a different order from the Beam session. The V2 runner looks up
last-token indices by request ID and selects Prefill logits in session order.
Decode uses that same order for prompt block tables, prefix lengths, positions
and the winning tokens.

### Attention backend selection

The native attention backend uses paged fused infer attention for Prefill.
For each Beam Decode step, `cache_unshared_kv` appends new keys and values to
the suffix bank. `x_attention` reads the shared paged prompt and each beam's
suffix together. Both operators come from the ops-rec wheel on
`torch.ops.ops_rec`; the binding checks the row count, KV geometry, block
table and Decode step before launching.

### KV reorder

After selection, the worker moves each surviving beam's suffix history from
its parent's rows into the new Beam order. The session's suffix KV is one
bank per batch size and input width. Its step capacity starts at the
request's Decode steps; when the graph manager has captured Decode graphs
and those steps fit the captured capacity, the bank is sized to the captured
step capacity instead. The standard path uses `PackedSuffixKV.reorder_to`,
which gathers the parent rows for all layers and both K and V in one
operation. If the width stays the same, it gathers into scratch space and
copies the result back to the original bank so its address stays stable.
If the width changes, it gathers directly into a bank sized for the new width.

On [eligible intermediate steps](../../configuration/README.md#xllm-fixed-width-beam-decision),
[`beam_search_group`](../../../vllm_ascend_native/ops/xllm/beam.py)
groups winners by parent. The runner subtracts each request's row offset
from both parent indices and cumulative child counts. Two winners with the
same parent inherit the same history and can append distinct tokens on the
next step.

After the first Decode, only slot zero contains history. On eligible
in-process A2 runs, the worker uses the cumulative child counts to recover
the physical parent for each beam. It gathers slot zero in place and leaves
the second slot untouched. Each kernel task reads all 128 source beams for
one request, layer, head and K or V plane before writing any of them.

The [engine checks](../../../vllm_gr/platforms/npu/gr/runtime.py) limit this
path to single-device, in-process A2 inference with table constraints, three
stages and fixed beam and candidate widths of 128. The worker must be
created by `GRInprocClient`. Multiprocess clients skip first-slot warmup
and use `select_unshared_kv` even when `VLLM_ENABLE_V1_MULTIPROCESSING=0`.

The [packed bank](../../../vllm_ascend_native/beam/state.py) must be
contiguous BF16 with 1 to 8 requests, 8 KV heads of size 128 and two slots.
The kernel addresses pairs of BF16 values with signed 32-bit offsets.
It derives the layer count from the bank and does not read hidden states
or FFN activations. Model admission stays with the Ascend runner. Changing
the model name, hidden size or FFN width alone does not affect eligibility.
Other layouts and banks without FULL graph warmup keep the native
`select_unshared_kv` path.

The final step skips KV reorder. It uses `beam_search_rec_final_select`
when eligible and the standard decision otherwise.

If the reorder raises, the worker marks the session as failed and propagates
the error. The session cannot resume and must be retired.

### Candidate selection

With a [constraint table](../module/constraint_tables.md#ascend), the fused
operator selects legal continuations in the requested Trie. The runner
rescores those IDs in FP32 over the shared logits window so children from
different parents are comparable. A compact stage uses the union of its
tokens across Tries and excludes alignment padding.
The session keeps the table version it acquired at Prefill across an
[online reload](weight_update.md#online-catalog-replacement).

In full-vocabulary mode, each parent row is normalized in FP32 over
its complete finite model vocabulary before Top-K truncation. A temperature
of zero uses unscaled logits. Positive temperatures scale the logits before
normalization. A token's log probability stays the same when only the
requested candidate count changes.

On Ascend, a stable `torch.sort` keeps the exact local Top-K of each
vocabulary tile and merges the tiles by score and token ID into a
runner-owned workspace, while Triton kernels mask NaN and infinite logits,
accumulate the normalization sums and finalize the outputs. The PyTorch host
reference sorts the complete vocabulary instead. Large vocabularies and wide
Beam batches can make this selection step substantial.

NaN and infinite logits are excluded. When fewer than K finite tokens are
available, remaining slots have `valid_mask=False` and a score of negative
infinity. A completely invalid row produces no valid candidates. Exact score ties
prefer the smaller token ID. These guards make the candidate contract explicit;
they do not imply bitwise parity across different model kernels or devices.

### SID stage selection

With [SID token families enabled](../../configuration/README.md#sid-token-families-without-a-catalog),
Prefill selects SA, the first Decode selects SB, and the second selects SC.
The engine validates the tokenizer's family IDs and retains all members;
family sizes and ID continuity are not hardcoded. This path constructs no
catalog artifact or fully connected triples and does not call constrained TopK.

With `gr.npu_stage_lm_head` enabled on a supported model, each stage projects
only its family. A family of 8192 tokens produces 8192 columns. The runner
refreshes the three weight caches on weight updates. When stage projection
is disabled or unsupported, the runner selects the family from full-head
logits. Startup dummy calls use the full LM head.

Each parent is normalized across the complete current SID family before Top-K.
This matches a full projection with other families masked before softmax;
it differs from normalization across the full vocabulary. Compare sliced and
full heads with the same stage domain when checking correctness.

### Caller-owned XAttention output

The attention layer supplies the destination tensor. The native backend
copies the result returned by `x_attention` into that tensor.

### Decode graph capture

The [native graph manager](../../../vllm_ascend_native/graph/manager.py)
captures a FULL graph for each eligible combination of request count and
input width. It uses the request counts in
[`gr.beam_batch_sizes`](../../configuration/README.md#batch-sizes-and-token-budgets)
that fit the scheduler. The widths include the maximum Beam width and
`gr.decode_graph_widths`. Each product must fit `max-num-batched-tokens`.
A graph owns a suffix KV bank for the configured Decode steps.

FULL replay requires the exact request count and width, the captured bank,
a prompt block table that fits, and a valid step. Equal row counts can still
need different banks. For example, B=1/W=32 and B=2/W=16 use separate graphs.
If a Beam step misses its graph, it can run eagerly.
[User-history KV](../../configuration/README.md#user-history-kv-residency)
requires B=1, exact TND Prefill and FULL Decode. A missed required replay
rejects the stage.

With `gr.beam_graph_enabled: false`, PIECEWISE Decode can use compiled
subgraphs at `gr.decode_graph_batch_size` and the maximum width. This requires
piecewise attention, an eligible direct logits projection, a matching
capture size, no LoRA adapters and no speculative decoding.

## Configuration

See [Ascend execution limits](../../configuration/README.md#ascend-npu-execution-limits)
for supported requests and [Beam decision settings](../../configuration/README.md#xllm-fixed-width-beam-decision)
for the steps that can use ops-rec selection after ops-rec XAttention.

## Performance

The graph manager measures the shared pool and private buffers during
[startup](ascend_kv_startup_plan.md#budget-and-capture). Check the captured
shapes, replay counts and Decode fallback count before comparing timings.

## Validation

Run the following checks in a [native Ascend environment](../../getting_started/installation/npu.md)
with an assigned device and a local OneRec checkpoint in `ONEREC_MODEL`.

```bash
export VLLM_GR_TARGET_DEVICE=npu
export VLLM_PLUGINS=vllm_gr,vllm_gr_ascend
python -m pytest -c tests/ascend/pytest.ini tests/ascend/test_npu_xattention.py \
  tests/ascend/test_xllm_beam.py tests/ascend/test_onerec_gr_beam.py
```

The [XAttention tests](../../../tests/ascend/test_npu_xattention.py)
compare Decode and suffix reorder against independent CPU results. The
[Beam decision tests](../../../tests/ascend/test_xllm_beam.py) cover width
limits, grouped reorder and final selection.
The [OneRec tests](../../../tests/ascend/test_onerec_gr_beam.py) check
Prefill, Decode, graph replay and table reload. Test the installed wheel
separately with `bash tools/ci/run_npu_wheel_tests.sh -v`.

## Source map

| Component | Responsibility |
| --- | --- |
| [xllm Decode](../../../vllm_ascend_native/ops/xllm/xattention.py) | Runs fused Decode through XAttention and checks the Beam geometry. |
| [Ascend Beam runner](../../../vllm_gr/platforms/npu/gr/beam/runner.py) | Executes and samples each stage, selects candidates and reorders suffix KV. |
| [Suffix KV bank](../../../vllm_ascend_native/beam/state.py) | Holds Beam state and gathers parent suffix KV. |
| [Ascend graph manager](../../../vllm_ascend_native/graph/manager.py) | Owns graph resources and dispatches [Prefill](../../../vllm_ascend_native/graph/prefill.py) and [Beam Decode](../../../vllm_ascend_native/graph/decode.py) replay. |
