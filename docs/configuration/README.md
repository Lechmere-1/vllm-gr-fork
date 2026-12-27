# Configuration

`GRLLM` and `vllm serve --gr` use the same startup YAML. Put native vLLM
options at the top level and vLLM-GR options under `gr`. The
[packaged defaults](../../vllm_gr/config/default_config.yaml) list the common,
CUDA and Ascend settings. Native engines started without GR configuration use
the upstream vLLM defaults.

For CUDA workloads, see the [GPU performance tuning guide](gpu_tuning.md)
to choose settings and device-specific starting points.

Native Ascend serves only GR Beam requests. It requires a configured Beam
width and enforces `gr.beam_only: true` even if the setting is omitted or
set to `false`. The scheduler rejects ordinary generation before dispatch
to the worker. Other platforms default to `false` and can opt in to Beam-only
admission by setting `gr.beam_only: true`.

For BF16 prefix hits on native Ascend, optional
[exact cached Prefill graphs](../design/feature/npu_prefill_bsnd.md#exact-graphs-for-cached-suffixes)
cover recurring batches where TND padding would exceed the KV bound.

## Load and override a configuration

### Example

Save this example as `scenario.yaml`. It retains eight beams at the first
step, four at the second and two at the third, and returns one result.

```yaml
max-model-len: 4096
gr:
  beam_width: [8, 4, 2]
  candidate_width: [8, 4, 2]
  max_decode_steps: 3
  worker_decision: true
  result_width: 1
  constraint_mode: none
```

#### CLI

Start the server and override the number of returned sequences.

```bash
vllm serve /models/example --gr --config scenario.yaml --gr.result_width 2
```

The equivalent JSON override is `--gr-config '{"result_width":2}'`. See
[serve](../cli/serve.md#configuration) for all CLI forms.

#### Python

Use the same file and public GR field names.

```python
from vllm_gr import GRLLM

llm = GRLLM(
    model="/models/example",
    config="scenario.yaml",
    max_model_len=2048,
    gr={"result_width": 2},
)
```

For Beam inference, call `llm.beam_search()` with `BeamSearchParams` as shown
in the [offline example](../../examples/offline_inference/beam_search/README.md).
The default `output_mode="full"` returns vLLM Beam sequence objects with the
prompt included. On supported slotted sequences, reading `tokens`, `logprobs`
or `text` materializes that beam lazily. Choose `output_mode="compact"` for
generated token IDs and scores without decoding text or copying the prompt
per beam. See [where Beam text is decoded](../serving/grpc.md#where-beam-text-is-decoded)
for the offline, HTTP and gRPC paths.

### Precedence

Settings take precedence in this order, from highest to lowest.

1. Explicit CLI or Python arguments
2. Startup YAML
3. YAML included with `import: ./base.yaml`
4. Packaged defaults

Mappings merge by key. Lists replace the entire inherited list. Explicit
`null`, `false` and empty lists replace inherited values, subject to validation.
Both entry points use native vLLM converters for values such as
`max-model-len: 4k` (4000 tokens).

### Path resolution

The driver resolves artifact and calibration paths relative to the YAML file
that declares them, including imported files. When parsing a public Python
mapping, the driver also resolves symlinks in absolute artifact and calibration
paths. Workers use the published paths even if the link changes after startup.
Check the startup log for the effective GR settings and restart
the engine to apply edits to its startup YAML.

### Native EngineArgs

GR serve and `GRLLM(model=..., gr=..., config=...)` prepare native vLLM
arguments and the JSON-compatible worker snapshot. The gRPC frontend consumes
`gr.admin_host` and `gr.admin_port` before publication. Setting the port to
`null` disables the management listener. Both the driver and workers reject
these keys in `additional_config["vllm_gr"]`.

When upgrading, GR serve and `GRLLM` rebuild the snapshot from your startup
settings. If you saved the output of `gr_config_to_mapping()`, regenerate it
from your source configuration. If only the saved JSON is available, remove
`admin_host` and `admin_port` from its `gr` object, even if the port is
`null`. To keep an enabled management listener, put its host and port in the
`gr` section of the gRPC server's startup YAML.

Direct callers of vLLM's `EngineArgs` or `AsyncEngineArgs` can publish a
validated GR configuration using the native field. `load_gr_config()` reads
the GR settings from `scenario.yaml`. Pass the native Beam settings to
`AsyncEngineArgs` directly. With chunked prefill disabled, the token budget
must cover the model length. Set `max_logprobs` to at least the effective
candidate width so the first Beam request can be admitted. The packaged
profile needs 128, above vLLM's default limit of 20. Set `model_path` to
your local model directory.

```python
from vllm.engine.arg_utils import AsyncEngineArgs
from vllm_gr.config import gr_config_to_mapping, load_gr_config, resolve_candidate_width

gr = load_gr_config("scenario.yaml")
args = AsyncEngineArgs(
    model=model_path,
    async_scheduling=True,
    enable_chunked_prefill=False,
    max_model_len=4096,
    max_num_batched_tokens=4096,
    max_logprobs=resolve_candidate_width(gr),
    additional_config={"vllm_gr": gr_config_to_mapping(gr)},
)
vllm_config = args.create_engine_config()
```

Remove the retired `additional_config["vllm_gr_backend_options"]` and
`additional_config["vllm_gr_backend_choices"]` keys when upgrading, including
empty mappings. Supply the canonical `additional_config["vllm_gr"]` snapshot
and native Beam arguments as shown above. GR serve and `GRLLM` prepare these
settings from a startup file. Vendors can supply their integration through the
[GR platform interface](../design/module/platform_backend.md#external-platforms).

`GRLLM` also forwards a native vLLM `additional_config` object that implements
`compute_hash()` when both `gr=` and `config=` are omitted. Explicit GR
configuration requires a mapping to carry the GR snapshot.

For NPU SID-stage vocabulary execution through this native API, set
`gr.worker_decision: true` explicitly in the YAML passed to `load_gr_config()`,
along with `gr.sid_stage_vocab: true`, `gr.constraint_mode: none` and
`gr.max_decode_steps` of at most 3. The loader validates the GR settings before
`AsyncEngineArgs` is constructed. GR serve and `GRLLM` supply the Ascend
integration's worker-decision default before that validation.

## Model compilation

To disable automatic model compilation without setting `enforce_eager`, use
vLLM's native `compilation_config.mode` option. For Python:

```python
llm = GRLLM(model="/models/example", gr={}, compilation_config={"mode": "NONE"})
```

For `vllm serve --gr`, pass `--compilation-config '{"mode":"NONE"}'`.
Both entry points also accept this top-level startup YAML:

```yaml
compilation-config:
  mode: NONE
gr: {}
```

An explicit Python `compilation_config` or CLI `--compilation-config` replaces
the entire YAML `compilation-config` block. Include any graph settings you
want to keep in the explicit argument.

Model compilation and graph replay are separate settings. Disabling compilation
does not guarantee that every graph mode is supported, that replay occurs, or
that results are numerically identical. Check the effective startup settings
and validate the desired replay and workload on the target device.

## OneRec on CUDA

For compiled BF16 OneRec on CUDA, use native RoPE with IR wrapping disabled
to stabilize Beam candidate ordering. Set this native option at the top
level of the OneRec deployment YAML, alongside `gr`:

```yaml
compilation-config:
  ir_enable_torch_wrap: false
```

For Python, pass `compilation_config={"ir_enable_torch_wrap": False}` to
`GRLLM`. For HTTP or gRPC, pass
`--compilation-config '{"ir_enable_torch_wrap":false}'` to `vllm serve`
or use the generated [OneRec YAML](../../examples/online_serving/catalog/README.md).
Merge this field with any existing graph settings and rebuild cached AOT
artifacts after changing it.

This changes how the compiler traces all vLLM IR operations in this engine,
including RMSNorm and RoPE. CUDA graphs remain available. Other deployments
inherit vLLM defaults unless they explicitly set this option.

## ModelRunner selection

The Python and CLI entry points use [CUDA ModelRunner V2](../design/module/model_runner_v2.md)
on CUDA and ROCm. On Ascend, set `VLLM_PLUGINS=vllm_gr,vllm_gr_ascend` to
select the native GR Worker and ModelRunner V2. vLLM 0.36.0 does not support Model
Runner V1 and retired `VLLM_USE_V2_MODEL_RUNNER`: remove the variable from
launch scripts. vLLM rejects any value other than `1` when it validates the
environment, and logs a warning for `1`, which is redundant.

CUDA Beam defaults `compilation_config.inductor_compile_config.dynamic_scale_rblock`
to `false` when the compilation backend is Inductor. This keeps the reduction
order stable across independently compiled Beam engines. An explicit native
setting takes precedence. Compile a fresh AOT artifact after changing the
setting.

## Beam settings

| Setting | How to choose it |
| --- | --- |
| `gr.beam_width` | Beams retained per prompt at each step (W). Set the request's `beam_width` (HTTP `n`) to the maximum of this list, including for a decreasing schedule such as `[8, 4, 2]`. |
| `gr.candidate_width` | Maximum candidates per parent at each step (K). Supply one entry per retained width. |
| `max-logprobs` | Native vLLM setting. Its effective limit must cover the largest configured candidate width. The packaged default is 128. |
| `gr.constraint_table.max_top_k` | In table mode, this capacity must cover the largest candidate width. CUDA and Ascend table operators support up to 256 candidates per parent. |
| `gr.result_width` | Number of sequences to return, up to the final retained width. The default (`null`) uses the final retained width. |
| `gr.worker_decision` | `true` enables worker-side Beam selection. `null` uses the platform default. |
| `gr.enable_radix_topk` | `true` opts into Radix Top-K for fixed-width CUDA Beam Decode. Defaults to `false`. |
| `gr.max_decode_steps` | Generation capacity, excluding begin and end markers. It must cover the width lists and defaults to 3. |

With both width lists set to `null`, native Ascend uses `gr.beam_max_width`
as the fixed width. Omit `gr.beam_candidate_width` or set it to the same
value. Unconstrained generation accepts widths from 1 to 1024.

CUDA and native Ascend V2 support independent K and W schedules with or
without a constraint table. The first step has one parent, so `K[0] = W[0]`.
Later steps can grow or shrink the beam as long as
`W[i] <= W[i - 1] * K[i]`. For example, with `beam_width: [64, 128, 128]`
and `candidate_width: [64, 64, 64]`, the second step takes up to 64 candidates
from each of 64 parents, then keeps the 128 highest cumulative scores across
those 4,096 candidates. Changing K can change which paths survive.

In Python, `dynamic_beam_widths` overrides W. If the configured K varies
by step, the request inherits the corresponding prefix of that schedule
unless it also sets `per_parent_beam_widths`. For example, with both lists
set to `[4, 4, 2]`, passing only `dynamic_beam_widths=[4, 4, 4]` keeps up to
four paths in the last step with at most two candidates from each parent.
Pass `per_parent_beam_widths=[4, 4, 4]` to consider four per parent.

Dynamic schedules support one to three effective steps. Fixed-width
unconstrained generation on Ascend supports up to six steps, subject to
the model's KV reorder capacity.
CUDA has no corresponding six-step limit. A constraint table requires exactly
three effective steps on either device. Ascend SID-stage vocabulary execution
also supports at most three steps. See the [device compatibility guide](../user_guide/feature_compatibility.md)
for related features.

## Asynchronous scheduling

Beam execution requires `async-scheduling: true` and
`enable-chunked-prefill: false`. Both are packaged defaults. In Python the
corresponding arguments are `async_scheduling=True` and
`enable_chunked_prefill=False`. See the [catalog-constrained example](constraint_tables.md#validate-and-troubleshoot)
or the [Ascend quickstart](../getting_started/quickstart.md#ascend).

Keep the default data parallel backend (`data_parallel_backend="mp"`
in Python or `--data-parallel-backend mp` on the CLI). GR Beam and
`CUSTOM` attention reject the Ray data parallel backend even at DP=1.
The native Ray actor bypasses GR worker readiness checks, engine controls
and session dispatch. This also affects `CUSTOM` engines with Beam disabled.

### Beam graph execution

Set `enforce-eager: true` (`enforce_eager=True` in Python) for a graph-free
reference on any backend. This takes precedence over both GR graph switches,
even when they retain their default value of `true`.

With `enforce-eager: false`, the switches independently allow GR Prefill
and FULL Beam Decode graphs. Replay requires a supported shape and a
matching capture. For example, to allow FULL Decode without GR Prefill graphs:

```yaml
enforce-eager: false
gr:
  beam_graph_enabled: true
  prefill_graph_enabled: false
```

Disabling both GR switches can still allow native piecewise execution when
`enforce-eager` is false. Features that require graphs, such as native Ascend
User KV, reject eager execution at startup.

### Batch sizes and token budgets

`gr.beam_batch_sizes` is the engine-wide allowlist of **exact prompt counts**
per Beam request. It applies to every backend, including CUDA and Ascend,
with or without graphs. Count the prompts in one offline call, HTTP prompt
list or gRPC batch. Beam width, result count and concurrent calls do not
change this count. Frontends and EngineCore enforce the same list.

The default `[1, 2, 4]` rejects five prompts even with `max-num-seqs: 8`.
When migrating a deployment that previously relied on scheduler capacity,
list every required count explicitly, including partial final batches.
Each override replaces the entire list. Use a nonempty, strictly increasing
list of integers from 1 through 8. This configuration adds five prompts to
the default set.

```yaml
gr:
  beam_batch_sizes: [1, 2, 4, 5]
```

This still excludes 3 and 8. Use `[1, 2, 3, 4, 5, 6, 7, 8]` to allow every
protocol size. Include `1` for single requests and HTTP per-prompt fallback.
HTTP checks the original count before considering fallback. Separate HTTP
requests are never combined to fill a batch.

Workers can use the list to plan storage, warmup and graph capture. CUDA
ModelRunner V2 uses it for Prefill and Decode capture. Native Ascend plans
FULL Decode for the admitted batch sizes. `gr.decode_graph_batch_size`
selects the PIECEWISE Decode shape. Graph settings cannot
admit another size. Listed sizes remain subject to these capacity limits.

- `max-num-seqs` must cover the number of prompts in the Beam batch. For
  example, two prompts at width 128 count as two requests for this check.
- `max-num-batched-tokens` must cover the total prompt tokens at Prefill.
  With chunked prefill disabled, an omitted budget grows to cover
  `max-model-len`. An explicit budget goes through native validation.
  On Ascend, a request with a Decode stage must also fit the batch size times
  the peak input beam width for those stages. Two prompts at fixed width 128
  therefore require capacity for at least 256 Decode rows.

## Ascend NPU execution limits

For a first request, use the [Ascend quickstart](../getting_started/quickstart.md#ascend).
For Python integration, use the [configuration example](#python) and
`GRLLM.beam_search()` with `BeamSearchParams`. The shared
[Beam settings](#beam-settings), [runner selection](#modelrunner-selection),
and [token budgets](#batch-sizes-and-token-budgets) apply.

Use a unimodal recommendation decoder with a uniform layer layout. Run in
FP16 or BF16 with asynchronous scheduling and TP/PP/DP/DCP/PCP all equal to
one. The logical Beam batch size must be in `gr.beam_batch_sizes`, subject to
`max-num-active-seqs` when set. With `VLLM_ENABLE_STARTUP_PLAN=1`, Ascend GR
adds the resolved device memory target, Beam workspace capacity, reserved
memory, and graph capture plan to the native startup-plan fingerprint.
See [Resolved plan](../design/feature/ascend_kv_startup_plan.md#resolved-plan).

### xLLM fixed-width Beam decision

Ascend Beam Decode always uses xLLM XAttention. After the forward pass,
`gr.npu_xllm_beam_decision` (default `true`) lets the runner use xLLM to
select surviving beams and reorder their suffix KV. Set it to `false` to
use the standard ModelRunner V2 decision for every step.

The xLLM decision operators require 1 to 48 requests and a fixed Beam width
W. Every step must use the same W and take W candidates per parent. The
request must also return W sequences. The runner checks each Decode step
separately against these additional limits.

| Decode step | Width and storage requirements |
| --- | --- |
| Intermediate | W is a multiple of 8 up to 128. Each copy of the full physical suffix history must fit in 95 KiB per K/V plane. |
| Final | W is a multiple of 32 up to 1024. There is no KV copy. |

Prefill and ineligible steps use the standard decision. For example, with
W = 16 and enough buffer space, xLLM can select intermediate beams while
the standard decision selects the final results. Exact score ties can
change which beams survive. See [KV reorder](../design/feature/npu_decode_execution.md#kv-reorder)
for the operator sequence.

### Full-vocabulary generation

Set `gr.constraint_mode: none` and leave `gr.sid_stage_vocab: false` to
select candidates from the full vocabulary. Omit `gr.constraint_table`; the
engine rejects a constraint table in this mode. Use `ignore_eos=True` for this
experimental Ascend path. For requests longer than three tokens, use a fixed
Beam width and increase `gr.max_decode_steps` up to 6. A request's `max_tokens`
selects its length within that capacity; raising the capacity does not lengthen
shorter requests.

See [candidate scores](../design/feature/npu_decode_execution.md#candidate-selection)
for normalization and tie handling, and
[Ascend validation](../design/feature/npu_decode_execution.md#validation)
for the OneRec checks.

### SID token families without a catalog

To restrict successive output tokens to SA, SB, and SC families while allowing
every combination of them, add this fragment to your startup YAML:

```yaml
gr:
  constraint_mode: none
  sid_stage_vocab: true
```

Use the checkpoint's SID prompt, including its SID-begin marker when required.
This option is disabled by default and requires the Ascend GR runner,
worker decisions, `gr.constraint_mode: none`, and `gr.max_decode_steps <= 3`.
The tokenizer must define
the `<s_a_N>`, `<s_b_N>`, and `<s_c_N>` token families.

This limits token families; it does not guarantee catalog membership. Use a
[constraint table](constraint_tables.md) when outputs must match catalog items.
Stage-family normalization can change cross-parent rankings relative to
full-vocabulary generation; see [SID stage selection](../design/feature/npu_decode_execution.md#sid-stage-selection).

On eligible models, `gr.npu_stage_lm_head` defaults to `true` and projects only
the selected family. Set it to `false` to use the full LM head as a reference
while preserving the same family mask and scoring semantics. Setting it to
`true` alone does not enable `gr.sid_stage_vocab` or override model eligibility.

### User-history KV residency

Set `gr.user_kv.enabled` to `true` and provide `namespace`, `max_users`, and `max_blocks`.
The offline Beam API retains complete pages with native prefix caching, one Ascend rank and
dense KV group, and exact TND Prefill and fixed-width xllm Beam Decode FULL captures for one prompt.

Pass a `vllm_gr.user_kv.UserKVRef` via `GRLLM.beam_search(user_kv_refs=[ref])`.
Use `history_token_digest` on all `history_length` leading tokens of the full
prompt, even when history ends partway through a page. `populate` requires at
least one complete history page. Reuse skips only complete cached pages and
always leaves at least one query token. Any uncovered tail is computed as part
of the request.
Use `populate` to publish a version after success and `reuse` to resolve it by
namespace, native cache salt, and user. A miss can recompute from the prompt.
A `reuse` hit without an exact warm TND capture can use an exact cold capture when
the scheduling budget and KV capacity allow it to retain the resident pages.
Idle histories may be evicted under cache limits or allocator pressure. A successful
prefix-cache reset clears the directory. Busy or failed resets retain published pages.

To opt in to additional Prefill captures for repeated `populate` calls, set
`gr.user_kv.repeat_prefill_shapes` to a list of distinct
`[full_prompt_tokens, uncached_query_tokens]` pairs. The default `[]` leaves
repeated writes on the full Prefill path. For example, `[[1152, 128]]`
targets a 1,152-token prompt with 1,024 reusable history tokens and 128
remaining query tokens. Count any SID begin token in the prompt length.
Both counts must be positive integers with the query shorter than the
prompt. The difference must cover complete KV pages. Enable user KV and
configure exact TND captures for both lengths with sufficient KV capacity.
The native Ascend BF16 path compares the suffix hidden states and every
layer's KV against full Prefill on two synthetic inputs at startup. Only
qualified shapes are used. Repeating a write requires the same namespace,
cache salt, UID, history version, history digest and history length.
Incomplete history pages are recomputed with the suffix.

To reuse a single history across suffix lengths, configure multiple pairs
with the same number of reusable tokens, e.g. `[[1088, 64], [1152, 128]]`.
The worker groups shapes only when the complete prefix KV matches at every
layer for both startup inputs. A repeated write keeps the original pages
and their source length. Suffix content and length may change within the
group. Short suffixes may use a qualified 64-row graph with padding writes
directed to private scratch slots. The worker reports the source groups in
`user_kv_repeat_groups` and actual row counts in `user_kv_repeat_buckets`.
A new version or an unqualified suffix uses the normal full Prefill path,
which still requires a valid full-length capture.
Changing the history without changing the version remains an error.
Each additional capture can increase startup time and device memory use.
Qualification compares each shape to one anchor per history length. Two
later shapes that match each other but differ from that anchor stay separate.
The first published history remains the source even after a full fallback.
If only 64- and 128-token suffixes qualify together, filling with 96 tokens
first prevents later repeats for that history until reset or eviction.
Providers without a repeat capability always run full populate. An offline
`reload_weights` RPC clears both the history directory and native prefix
cache before writing weights. If either cannot be reset, the RPC fails.

Check `user_kv_repeat_shapes` and the `repeat` counter within `replays`.
The latter counts a subset of TND replays. Qualify the target checkpoint,
hardware and input distribution against full Prefill before enabling it.

On native Ascend NPUs, `gr.user_kv.repeat_delta_budget_mib` optionally
enables reuse across groups whose history KV differs. Set a nonnegative
integer in MiB. The default `0` disables corrections and leaves cross-group
writes on full Prefill. A positive budget requires `gr.user_kv.enabled: true`
and a nonempty `gr.user_kv.repeat_prefill_shapes` list.

The first write for an incompatible length runs full Prefill and builds a
lossless correction relative to the original history. Later eligible writes
apply the correction in a temporary prefix buffer, leaving the original KV
pages unchanged. If the correction does not fit, the request uses full
Prefill. The budget covers all resident corrections across users in one
engine. Allow additional device memory for one engine-wide prefix buffer
and temporary encoding and decoding workspaces. The Ascend worker compiles
the correction kernels during model warmup and joins the compiler before
graph capture. On a first cross-group write it queues a tile size transfer
after Prefill and allocates the payload after the final Beam selection.
Only changed tiles are packed. The correction becomes visible after successful
terminal processing. The worker compares 2,048 raw words at a time,
skips unchanged tiles and uses four bits for each small difference. Larger
differences retain the original target word. The budget includes tile
offsets, padding and replacement words. Matching leading pages can be read
directly. A successful prefix reset invalidates old corrections and the
worker releases them on the next cross-group access. Check
`user_kv_delta` for hits, fills, evictions, bypasses and resident bytes.
The first cross-group write can be slower than a full Prefill. Measure
the hit rate and warm-up costs before allocating a correction budget.

## Constraint table

Use `gr.constraint_mode: none` for unconstrained generation. For catalog
serving, a table configuration records the artifact path, backend, format,
candidate capacity and digests. Once you have built and configured a table,
a scenario can inherit it and override just the serving settings.

```yaml
import: ./table.yaml
gr:
  result_width: 4
```

See [Constraint tables](constraint_tables.md) to build a single- or multi-Trie
artifact, write `table.yaml` and select a catalog per prompt.

For driver/worker serialization and resolved capacities, see the
[configuration lifecycle](../design/architecture_overview.md#configuration-lifecycle).

## Upgrade saved configurations and Python calls

Ascend Beam Decode needs no backend selector. When upgrading an existing
deployment, check saved settings on every device, including CUDA snapshots.

- Delete `gr.npu_decode_execution` from YAML and serialized mappings. The
  parser rejects the key even if the value is `null`. No replacement is needed.
- Move `additional_config.ascend_gr.stage_lm_head` to `gr.npu_stage_lm_head`
  in the startup configuration.
- If an older `GRConfig(...)` call passed the Decode selector as its fifth
  positional argument, remove it and name the remaining options to prevent
  a silent shift. For example, replace
  `GRConfig(None, False, 16, 2, None, False)` with
  `GRConfig(None, False, 16, 2, npu_xllm_beam_decision=False)`.
- Remove the `enable_npu_stage_vocab` and `stage_lm_head` arguments from
  `load_constraint_backend()`, even when their value is `False`.

## Migrate from `configs/`

For GR's packaged defaults, omit `--config configs/default_config.yaml`
or the equivalent Python `config=` argument. To keep the YAML values
explicit in a source checkout, pass `vllm_gr/config/default_config.yaml`.

The old default YAML supplied `max-num-batched-tokens: 8192` explicitly.
With chunked Prefill disabled and `max-model-len: 16384`, omitting the file
and the budget lets GR derive a budget of 16384. To preserve an explicit
budget, pass `--max-num-batched-tokens` on the CLI or set
`max_num_batched_tokens` in Python. When chunked Prefill is disabled,
vLLM requires an explicit budget at least as large as the model length.

Old flat settings such as `additional_config["vllm_gr_beam_max_width"]`
raise an error on read and write. Move their intended values to the current
GR settings and remove the flat keys before starting the engine.
