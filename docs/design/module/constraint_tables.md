# Constraint table layout and execution

The [configuration guide](../../configuration/constraint_tables.md) covers
building an artifact and choosing a Trie per prompt. The compiler, artifact
loader and device backends share a three-stage table representation. Each stage
restricts the next SID token to legal continuations of the prefix.

## Artifact layout

A single-Trie safetensors file (`constraint_table_v1`) contains six tensors. A
multi-Trie file (`constraint_table_v2`) adds `first_token_offsets` and records
`trie_count` in its metadata. All Tries share a model vocabulary and tokenizer.
Let `T` be the Trie count, `V` the model vocabulary size, and `a`, `b`, `c` the
three SID token IDs.

| Tensor in `constraint_table_v2` | Contents |
| --- | --- |
| `first_token_offsets` | `T + 1` offsets delimiting the first-token list for each Trie. |
| `first_token_ids` | Concatenated lists of legal first tokens (`a`). |
| `prefix1_offsets` | `T * V + 1` offsets. Row `trie_id * V + a` locates the legal second tokens. |
| `prefix1_values` | Concatenated lists of legal second tokens (`b`). |
| `prefix1_pair_keys` | Sorted keys of present pairs, encoded as `trie_id * V * V + a * V + b`. |
| `prefix2_value_offsets` | Boundaries of the third-token list for each stored pair. |
| `prefix2_values` | Concatenated lists of legal third tokens (`c`). |

Pair keys are `int64` and the other tensors are `int32`. Offsets address the
concatenated arrays. The Trie ID distinguishes identical token prefixes in
different catalogs. For a single-Trie file, the loader derives the root interval
`[0, len(first_token_ids)]`. The tensor payload is limited to 512 MiB, and the
device operators reject `max_top_k > 256`. See the
[table validation](../../../vllm_gr/constraints/table.py) and
[safetensors reader and writer](../../../vllm_gr/constraints/artifact.py).

## Request routing

At startup the engine obtains the loaded Trie count from the workers. The input
processor attaches one selector to each request item. EngineCore validates its
range before allocating a native request or worker session. The selection stays
with the request across all generation stages and parent-beam reordering. A
mixed-Trie batch can therefore share one model forward while applying different
catalog constraints to its rows. The selector identifies a Trie within the
table. The [reload contract](../feature/weight_update.md#online-catalog-replacement)
defines when a session can observe a new table version.

## Device execution

### CUDA

The constraint lookup addresses the selected root in the combined tables. With
one Trie it uses the single-root addressing path. When LM-head slicing is
active, the projection uses a continuous token-ID window spanning all stages of
all Tries. Slicing is not applied when tensor parallelism exceeds 1 and is
dropped when the computed window equals the full vocabulary. Legal candidate
selection uses the requested Trie, while log probabilities are normalized over
the computed window. Adding a catalog can widen that window and affect scores;
this is documented intent rather than a tested invariant. The
[CUDA backend](../../../vllm_gr/constraints/cuda_backend.py) implements
selection.

Fixed-width CUDA Decode can consume the existing vocabulary window in tiles
via the shared `gr.head_slice`, `gr.head_slice_min_rows`, and
`gr.head_slice_max_mb` settings. `0` disables tiling without disabling the
catalog vocabulary window. An explicit positive width skips the automatic row
threshold but not the eligibility, tile alignment or workspace checks. The
constrained reducer uses its own alignment, allowing an explicit width of 8192
for medium windows. It retains full-window FP32 logsumexp and canonical legal
candidate order. Its budget includes the logits tile, candidate storage and
normalization statistics. Unsupported projection dtypes, batch-invariant
execution, dynamic widths and windows without workspace savings use the native
projection and existing selector.

Sliced sampling runs outside native Forward CUDA Graphs. The CUDA runner
borrows a single ModelRunner workspace, not one workspace per cached batch adapter.
Smaller batches reuse the existing row capacity when the tile and candidate
geometry fit the configured budget. A table replacement or a slice-width
change may resize the workspace; model reload and shutdown release it.

Sampling reads the current concrete table and sizes candidate storage for it.
Catalog counts are not Triton specialization keys. A compatible replacement
prewarms the sliced kernels using temporary single-row scratch before
publication, with a device step and selectors for multi-Trie tables. If
prewarming fails, the Worker closes the candidate and keeps the previous table.

### Ascend

The loader creates a six-table view per Trie. A multi-Trie table is rebased;
a single-Trie table is returned unchanged. When stage vocabulary slicing is
enabled, the operator receives a second, compacted six-table set whose token
values are remapped through `searchsorted`, so it does not see model token IDs
on that path. The loader builds two shared prefix maps, for the first and
second SID positions, plus three stage token-ID tables, all from the union of
the Tries.

Stage vocabulary is optional. `_build_constraint_stage_vocab` returns `None` when it
cannot shrink the vocabulary, and the backend falls back to full-vocabulary
selection when the active logits width does not match the stage vocabulary.
The [NPU backend](../../../vllm_gr/platforms/npu/candidates.py) receives one
host Trie ID per physical row in `select_for_rows`, avoiding a device readback.
With compact logits, it groups separated runs of the same Trie into one
`rec_constrained_topk` batch and restores the original row order in the result.
Already grouped rows and full-vocabulary logits use contiguous slices.
Selection runs outside the captured model forward. The fused operator
substitutes the first ID of the entire level for any slot below -3e38.
That ID can be illegal for this prefix or duplicate a winner. Ascend ranks
with unit temperature and temporary FP32 keys. FP16 and BF16 values are
halved exactly after widening. FP32 uses two sequential Top-K calls.
Halved keys preserve the order at and below `-2**127`, including negative
infinity. Clamping the lower range to that cutoff preserves the order
above it, including subnormals. Both calls rank all upper tokens before
the lower range, so the backend combines their sorted slots directly.
It releases each set of keys after Top-K
and uses the original logits and request temperature for FP32 scores over
the shared window. This preserves the model's confidence even when a
prefix has only one legal continuation.
The scorer subtracts the finite row maximum before temperature division
so that rounding each logit separately cannot reverse close parent scores.
Above temperature one, it halves both operands and the temperature to
keep the difference of opposite FP32 extremes representable.
If a selected score rounds to negative infinity during division, the
scorer checks the original gap against the FP32 overflow midpoint. A
finite boundary score stays eligible, while a true overflow stays invalid.
For windows wider than 8,192 tokens, it sums exponentials in tiles of 4,096
and computes log probabilities only for the selected IDs. Each tile
contributes to the same per-row denominator.

For compact heads the window includes all tokens projected at this stage
across all roots. The backend excludes alignment padding and maps local IDs
to global IDs after scoring.

### MLU

The [MLU backend](../../../vllm_gr/constraints/mlu_backend.py) runs the
three-stage selection in eager PyTorch on a single `constraint_table_v1` Trie.
MLU Beam uses full-vocabulary logits without LM-head slicing. The Trie limits
which tokens can enter Top-K, but `score_selected_tokens()` computes their log
probabilities using the logsumexp over the entire vocabulary.

Each row is padded to the larger of `K` and the maximum branching factor of
any prefix at that stage of the Trie. The selector masks padding, stably sorts
the entire row by descending score, and then takes the first `K` entries.
Equal-scoring legal tokens retain their canonical ascending token-ID order.
Temporary candidate memory and sorting work therefore follow the padded width,
not just the number of children of the active prefixes.

### CPU

The [CPU backend](../../../vllm_gr/constraints/cpu_backend.py) is a host-table
backend that follows the shared full-window scoring contract. It provides
reference scores when the device backend uses the same logits window.
It sums the centered exponentials in FP64 so that many small contributions
in a wide vocabulary can still affect the winning parent.

## Reload and retention

The [online catalog replacement contract](../feature/weight_update.md#online-catalog-replacement)
defines compatibility, version immutability, publication, and reclamation.
The worker implementation is [VersionedConstraintTable](../../../vllm_gr/constraints/versioned_table.py).

Native Ascend leases a table and its projection for the lifetime of a Beam
batch. Before switching the default, the runner checks the target and each
other leased version at the largest per-parent K allowed by the workspace
and table. With all versions resident, it checks an eager Prefill up to the
admitted token limit, keeping the prompt hidden states live while projecting
one row per request. This check bypasses graph replay and supplies neither a
page table nor a slot mapping, so it leaves the active batch's KV intact.
Each later compact stage uses the largest row count reachable from
the preceding survivors through the per-parent candidate width and the
scheduler token budget. The full head uses the largest reachable input
row count. The final output width never feeds another projection.
With all projections resident, the full head keeps its output alive through
the contiguous copy and selection. Each compact stage runs projection and
padding before scoring, covering the overlap of linear and padded outputs.
The probe checks one root at capacity and concatenation with multiple
contiguous groups. Compact heads also exercise interleaved routing with
the largest group first and last for batches of three or more requests.
Each request's root repeats across its beams within the scheduler token budget.

For small compact heads, the stable Beam sort can use more memory than
candidate selection. For each admitted batch, the check sorts the candidate
scores at the largest reachable input width for the stage. It releases any
temporary contiguous copy first and keeps the original logits, IDs, scores
and masks alive. Only the sort scratch buffers are reused. The in-flight
session's sequences, scores, parent history and validity masks are untouched.
The terminal probe packs the largest reachable result with scores, parent
history and masks while the projection and selected candidates are live.

Startup includes the history slots of planned FULL Decode graphs before
capture. Widths that fall back to eager execution share that history.
It reserves the peak simultaneous source, target or same-width scratch bank
over reachable batch, width and reorder transitions. A captured bank stays
allocated and reduces the budget only for its exact batch, width and
history capacity when ready. During reload, each stage and input width is
paired with its own suffix allocations, including separate bank offsets.
A resize allocates its target after selection and releases the source before
terminal scoring. A same-width reorder keeps its scratch. Live eager suffix
buffers are credited against each requirement. The runner holds the exact
bank and reorder scratch
counted in that calculation through device synchronization, even if async
output retires the batch during validation.

The runner also executes each retained eager Decode shape with its bank
and any same-width scratch reserved. The attention and feed-forward layers
run before the head, so the two peaks are checked separately. Decode reads
page zero and writes to one isolated layer of temporary KV reused across
layers. An exact, ready FULL graph skips this check for its own shape only.
The widest eager fallback is still checked when live storage covers its
entire reservation. If no reserved block fits a layer, the probe allocates
one extra layer to avoid writing to live KV.

A stage with 8,192 active tokens uses dense
scoring and can need more memory than a tiled stage with 8,193 tokens, even
when both pad to the same width.

On rollback, the worker verifies the digest, closes the duplicate and tests
the retained table again. The runner synchronizes before publication. If
validation fails, the worker keeps the current default, preserves existing
leases and retained tables, and closes any unpublished new backend.

## Validation

| Test | Coverage |
| --- | --- |
| [Table tests](../../../tests/constraints/test_table.py) | Tensor layout, offsets, pair keys and payload limits. |
| [Artifact tests](../../../tests/constraints/test_artifact.py) | Safetensors round trips and multi-Trie metadata. |
| [Ascend candidate tests](../../../tests/ascend/test_candidates.py) | Per-row Trie selection, grouped dispatch and shared-window scores. |

## Source map

| File | Responsibility |
| --- | --- |
| [Table validation](../../../vllm_gr/constraints/table.py) | Tensor shapes, offsets, pair keys and limits. |
| [Artifact I/O](../../../vllm_gr/constraints/artifact.py) | Reads and writes single- and multi-Trie safetensors. |
| [CUDA backend](../../../vllm_gr/constraints/cuda_backend.py) | CUDA lookup, slicing and selection. |
| [Ascend candidates](../../../vllm_gr/platforms/npu/candidates.py) | Per-Trie views, rebasing, stage vocabulary and row routing. |
| [CPU backend](../../../vllm_gr/constraints/cpu_backend.py) | Host-table selection and the shared scoring contract. |
