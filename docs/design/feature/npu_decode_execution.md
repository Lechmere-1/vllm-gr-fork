# Ascend Beam Decode execution

Each Ascend Decode step reads the shared prompt KV and each beam's own suffix
KV. The engine selects one of two attention paths at startup. After each
step's candidate selection, the worker reorders each surviving beam's parent
suffix history into the new Beam order.

![Flow: the engine selects fused XAttention or cascade attention, candidate selection picks the winning parents, and the standard path reorders the suffix KV by those parents.](../../assets/npu_decode_dispatch.svg)

| Color or shape | Meaning |
| --- | --- |
| Green | Decode rows, session KV and the suffix KV gather. |
| Yellow diamond | Attention mode selected at startup. |
| Cyan | Fused xllm path. |
| Orange | Cascade path. |
| Pink | Candidate selection. |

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

The engine resolves the Decode mode once from `gr.npu_decode_execution` and
loads the matching implementation when it builds the Beam attention layers.

| Path | When it runs | What it does |
| --- | --- | --- |
| xllm XAttention | Decode mode `xllm`. | The `cache_unshared_kv` operator appends the new suffix KV, then `x_attention` computes prefix and suffix attention together. |
| Cascade | Decode mode `cascade`. | Runs separate prefix and suffix attention, then merges the results. |

The fused path raises when the Decode step exceeds the suffix KV capacity or
when the query, KV and block-table shapes do not match the active Beam
geometry. Cascade requires a valid Decode step and host prefix lengths.
Ascend CUSTOM attention rejects sliding windows, ALiBi, nonzero logits
softcap, attention sinks, KV sharing and KV caches other than FP16 and BF16.

### KV reorder

After selection, the worker moves each surviving beam's suffix history from
its parent's rows into the new Beam order. The session's suffix KV is one
bank per batch size and input width. Its step capacity starts at the
request's Decode steps; when the graph manager has captured Decode graphs
and those steps fit the captured capacity, the bank is sized to the captured
step capacity instead. The standard path uses `PackedSuffixKV.reorder_to`,
which gathers the parent rows for all layers and both K and V in one
operation, so it does not depend on the Decode mode or on the order of the
parent indices.

On Ascend V2, `gr.npu_xllm_beam_decision` defaults to `true` and prefers
xLLM operators where eligible. A fixed-width middle Decode step can use
`beam_search_group` at aligned widths up to 128. It passes request-local
parent indices and prefix sums to `select_unshared_kv` if the largest copy
fits its 95 KiB buffer per K/V plane. The capacity check uses the full
physical suffix axis in the active bank. In-place reorder keeps the graph's
suffix bank at the same address. The terminal step uses
`beam_search_rec_final_select` for aligned result and candidate widths and
skips KV reorder. Unsupported steps use the standard V2 decision and gather
path. Set `gr.npu_xllm_beam_decision: false` to use that path for all shapes.
xLLM's parent grouping and exact-tie selection may differ from the standard
V2 order.

Two winners with the same parent inherit the same suffix so far and can
append distinct tokens at the next step; both still read the request's paged
prompt KV. On the standard gather path, keeping the retained width writes to
a separate scratch bank before it replaces the active one, and changing the
width writes directly into a bank sized for the new width. The last stage
skips the reorder.

If the reorder raises, the worker marks the session as failed and propagates
the error. The session cannot resume and must be retired.

### Candidate selection

In the default full-vocabulary mode, each parent row is normalized in FP32 over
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
family sizes and ID continuity are not hardcoded. A checkpoint with 8192
tokens per family projects to 8192 columns per stage. This path constructs no
catalog artifact or fully connected triples and does not call constrained TopK.

The NPU stage projection owns three weight caches and refreshes them through
the weight-update lifecycle. Ordinary generation and startup dummy calls use
the full LM head.

Each parent is normalized across the complete current SID family before Top-K.
This matches a full projection with other families masked before softmax;
it differs from normalization across the full vocabulary. Compare sliced and
full heads with the same stage domain when checking correctness.

### Caller-owned XAttention output

Beam attention requires a caller-owned output buffer: the attention layer's
own output tensor. In xllm mode, the optional native binding can write the
XAttention result directly into it. The buffer must match the query's shape,
dtype and device, be contiguous in ND format, and have storage separate from
every input.

| Binding and destination | Action |
| --- | --- |
| Compatible | Invoke XAttention with the caller's buffer. |
| Binding absent, or the buffer is not an ND-format NPU tensor | Call the allocating operator and copy the result into the buffer. |
| The native call fails after it starts | Propagate the error; the destination may already hold partial output. |

The loader verifies the build receipt, Python ABI, runtime versions and the
identities of the binding, operator library and ACLNN provider.

### Decode graph capture

The [Ascend V2 graph manager](../../../vllm_gr/v1/worker/npu/v2/acl_graph.py)
captures one FULL Beam Decode graph per Decode input width at startup. A
width is captured only when all of the following hold:

- Beam Decode graphs are enabled, the model does not run with
  `enforce-eager`, and the Decode mode is `xllm`. Cascade mode never replays
  a Beam Decode graph.
- `gr.max_decode_steps` is greater than 1, so a Decode step exists to replay.
- `gr.decode_graph_batch_size` fits the Beam execution batch limit, and that
  request count times the width fits `max-num-batched-tokens`.

Startup captures use the exact request count `gr.decode_graph_batch_size`.
The widths are the engine Beam width plus any extra widths in
`gr.decode_graph_widths`, so a dynamic Beam schedule can capture additional
exact Decode input widths. Each captured graph owns a suffix KV bank sized
for the configured Decode steps.

FULL replay requires a capture for the batch's request count and input width,
the session's suffix KV bank bound to that capture, a prompt block table no
wider than the capture, and a Decode step inside the captured step capacity.
Ordinary Decode falls back to eager execution when neither PIECEWISE nor
FULL replay can serve the step. The runner's graph status counts the miss by
reason: `graph_disabled`, `cascade`, `shape_miss` or `binding_miss`. A
User-history KV request that needs a FULL Decode graph fails the stage
instead; see
[User-history KV residency](../../configuration/README.md#user-history-kv-residency).

With `gr.beam_graph_enabled: false`, the graph manager can instead capture
PIECEWISE Decode subgraphs for the engine width at the captured request
count. This requires the vendor compilation to capture PIECEWISE graphs for
that token count with its attention compiled piecewise, no LoRA adapters, no
speculative decoding, and a model whose logits vLLM-GR can project directly.

## Configuration

| `gr.npu_decode_execution` | Backend selection at startup |
| --- | --- |
| `null` (default) | Use xllm if xllm-ops is available, otherwise cascade. |
| `xllm` | Require xllm-ops and run Beam Decode with XAttention. |
| `cascade` | Run Beam Decode with separate prefix and suffix attention and a merge. |

With xLLM Decode, [`gr.npu_xllm_beam_decision`](../../configuration/README.md#xllm-fixed-width-beam-decision)
defaults to `true` and enables xLLM selection and grouped KV reorder on
eligible fixed-width steps. Set it to `false` to use the standard V2 Beam
decision path while keeping XAttention enabled.

`gr.beam_graph_enabled` allows Beam Decode graph use. Device requirements and
serving settings are in [Ascend execution limits](../../configuration/README.md#ascend-npu-execution-limits).

## Performance

XAttention combines prefix and suffix attention in one operator. On compatible
batches, the optional output binding also removes a temporary allocation and a
copy. The [binding verification steps](#optional-xattention-output-binding)
show how to compare outputs on an Ascend device and check graph replay.

## Validation

Ascend now runs the vendor ModelRunner V2. The recorded five- and six-token
model validation comes from the vLLM 0.30 ModelRunner V1 runtime:
Qwen3-0.6B-OneRecVocab BF16, B=1/W=128, eight KV heads, head dimension 128,
and eager and FULL Decode Graph execution. It is evidence for that recorded
runtime and does not by itself establish the same coverage on ModelRunner V2,
other model geometries or arbitrary generation horizons.
Six-token generation uses one output-producing Prefill and five Decode
forwards. [Startup admission](../../configuration/README.md#full-vocabulary-generation)
checks capacity independently of a request's length.

Run the focused regressions in the complete Ascend environment:

```bash
python -m pytest tests/v1/engine/test_unconstrained_beam_npu.py \
  tests/v1/engine/test_unconstrained_runner_config_npu.py \
  tests/ops/npu/test_npu_sid_stage_vocab.py \
  tests/engine/test_sid_stage_config_npu.py \
  tests/ops/test_stage_logits_npu.py \
  tests/entrypoints/beam_search/test_beam_search_input_processor.py \
  tests/kernels/test_unconstrained_topk_npu.py \
  tests/kernels/test_sid_stage_topk_npu.py
```

The [unconstrained Top-K](../../../tests/kernels/test_unconstrained_topk_npu.py),
[SID stage Top-K](../../../tests/kernels/test_sid_stage_topk_npu.py) and
[Ascend attention parity](../../../tests/kernels/test_beam_attn_xllm_parity_npu.py)
suites exercise the legacy `vllm_gr.ops.npu` selectors and the `beam_attn_npu`
and `beam_attn_npu_xllm` backends; treat them as reference coverage. The
standard V2 decision path selects candidates through
`vllm_gr.ops.npu.candidate_topk` and loads attention from
`vllm_gr.v1.attention.backends.ascend.xattention` or
`vllm_gr.v1.attention.backends.ascend.cascade`, so those checks can pass
while the V2 path regresses. The
[full-vocabulary test](../../../tests/e2e/test_onerec_sessions_npu.py) covers
eager V2 candidate selection and the
[dynamic Beam test](../../../tests/e2e/test_dynamic_beam_npu.py) checks
actual FULL Decode replay; both require an NPU, a OneRec checkpoint in
`VLLM_GR_TEST_MODEL` and `pytest --run-slow`. The
[binding tests](../../../tests/ops/npu/test_npu_xattention_out_binding.py)
cover discovery of the optional `vllm_gr_xattention_out_ext` extension.

## Optional XAttention output binding

The [caller-owned output path](#caller-owned-xattention-output)
uses a separate extension around the installed kernel. The build needs the
xllm-ops helper header `test/python_test/pytorch_npu_helper.hpp` and checks
the runtime versions before compiling.

Run these commands inside the prepared NPU environment, from the vLLM-GR
repository root after completing [Ascend installation](../../getting_started/installation/npu.md).
Set `XLLM_OPS_DIR` to the source checkout used to build the
installed xllm-ops library. Keep the CANN and custom operator environment
loaded in the current shell.

```bash
export XLLM_OPS_DIR=/path/to/the/installed/xllm-ops/source
export XATTENTION_OUT_BUILD="$PWD/build/xattention-out"

# Inspect the build plan. This command does not compile or install anything.
python tools/npu/xattention_out/build.py \
  --xllm-ops-dir "$XLLM_OPS_DIR" \
  --output-dir "$XATTENTION_OUT_BUILD"

# Build the optional binding in a fresh directory.
python tools/npu/xattention_out/build.py \
  --execute \
  --xllm-ops-dir "$XLLM_OPS_DIR" \
  --output-dir "$XATTENTION_OUT_BUILD"

export PYTHONPATH="$XATTENTION_OUT_BUILD/lib:$PWD${PYTHONPATH:+:$PYTHONPATH}"
python -c 'import torch_npu, custom_ops_lib, vllm_gr_xattention_out_ext as m; print(m.__file__)'
```

Keep the receipt next to the binary and the output directory on `PYTHONPATH`
for spawned workers. Restart the engine after changing the extension. To use
the allocating route, start the engine without that directory on `PYTHONPATH`.

Validate against the installed allocating kernel in the prepared environment:

```bash
VLLM_GR_TARGET_DEVICE=npu python -m pytest \
  tests/ops/npu/test_npu_xattention_out.py \
  tests/ops/npu/test_npu_xattention_out_binding.py -q
VLLM_GR_TARGET_DEVICE=npu VLLM_GR_TEST_XATTENTION_OUT_REQUIRED=1 \
  python -m pytest tests/kernels/test_x_attention_out_npu.py -q
```

The required-addon device test checks parity and graph replay and fails
when the extension is unavailable. Full-model validation depends on the
intended request geometry and catalog.

## Source map

| File | Responsibility |
| --- | --- |
| [xllm Decode](../../../vllm_gr/v1/attention/backends/ascend/xattention.py) | Runs fused Decode through XAttention and checks the Beam geometry. |
| [Cascade Decode](../../../vllm_gr/v1/attention/backends/ascend/cascade.py) | Runs separate prefix and suffix attention and merges the results. |
| [Ascend Beam runner](../../../vllm_gr/v1/worker/npu/v2/beam_runner.py) | Executes and samples each stage, selects candidates and reorders suffix KV. |
| [Suffix KV bank](../../../vllm_gr/v1/worker/npu/v2/beam_state.py) | Holds Beam state and gathers parent suffix KV. |
| [Ascend graph manager](../../../vllm_gr/v1/worker/npu/v2/acl_graph.py) | Captures and replays Prefill and Beam Decode graphs. |
