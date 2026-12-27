# Offline Beam Search Demo

Run `quickstart.py` with a local OneRec model. The script calls
`GRLLM.beam_search` over the full vocabulary by default. Pass `--catalog`
to compile a temporary Constraint Table that restricts generation to your
catalog. The commands below run from the repository root in Bash.

## Run the V1 example

Install the [CUDA](../../../docs/getting_started/installation/gpu.md) or
[Ascend](../../../docs/getting_started/installation/npu.md) runtime and set `ONEREC_MODEL`
to a local OneRec-1.7B snapshot with its tokenizer. See the
[model preparation steps](../../README.md#run-onerec-offline) to set the path
or download the snapshot. On CUDA, use the default backend.

```bash
python examples/offline_inference/beam_search/quickstart.py --model "$ONEREC_MODEL"
```

CUDA uses ModelRunner V2. On Ascend A2,
[enable the native plugins](../../../docs/getting_started/installation/npu.md#verify-the-runtime)
and add `--constraint-backend npu --execution eager` to the command.

The default prompt is `Recommend the next video.` The script prints
`request=0 returned_beams=128` for the first request, followed by the five
highest-ranked candidates with `beam_tokens` and `cumulative_logprob`. The
token list includes the OneRec boundary markers. `--beam-width` sets the
maximum number of beams retained at each step, and `--print-beams` limits the
number of rows shown per request.

Pass `--prompt` with a UTF-8 file to use a custom prompt at its natural token
length. The command's help lists the available options.

```bash
python examples/offline_inference/beam_search/quickstart.py --help
```

For paired cold/warm latency measurements with the OneRec dataset, use the
[offline A/B benchmark](../../../tools/AB_Tests/README.md).

## Run with a Constraint Table

`--catalog` expects a **generated constraint triples JSON**, not a file supplied
by a fresh checkout. In particular, `video_constraint_triples.json` and the old
local path `tools/AB_Tests/constraints/video_constraint_triples.json` are not
bundled assets. Use the preparation steps below and pass the actual output path.
`--constraint-backend npu` selects the device backend; it does not enable catalog
constraints by itself. Omitting `--catalog` selects full-vocabulary Beam Search.

For the video task dataset, see [Prepare the OneRec video task catalog](#prepare-the-onerec-video-task-catalog).
If you already have a triples JSON, pass it directly; no regeneration is needed.
For a custom raw SID catalog, use the converter shown below.

### Small catalog example

Use the [two-SID sample catalog](../../online_serving/catalog/sample_catalog.json)
to check catalog membership without downloading the OneRec dataset. The
following commands write a prompt and convert the raw catalog into triples.

```bash
export ONEREC_WORKDIR="$PWD/results/onerec-example"
mkdir -p "$ONEREC_WORKDIR"
printf '%s' 'Recommend the next video.' > "$ONEREC_WORKDIR/prompt.txt"
cp examples/online_serving/catalog/sample_catalog.json "$ONEREC_WORKDIR/catalog.json"
python tools/constraints/build_constraint_triples.py \
  --catalog "$ONEREC_WORKDIR/catalog.json" \
  --output "$ONEREC_WORKDIR/constraint_triples.json" \
  --begin '<|sid_begin|>' --end '<|sid_end|>'
```

With `ONEREC_MODEL` set as above, run both commands with the same prompt.
On Ascend, append `--constraint-backend npu --execution eager` to both commands.

```bash
python examples/offline_inference/beam_search/quickstart.py \
  --model "$ONEREC_MODEL" --prompt "$ONEREC_WORKDIR/prompt.txt"

python examples/offline_inference/beam_search/quickstart.py \
  --model "$ONEREC_MODEL" --prompt "$ONEREC_WORKDIR/prompt.txt" \
  --catalog "$ONEREC_WORKDIR/constraint_triples.json"
```

The converter's `--catalog` reads the raw `catalog.json`. The quickstart's
`--catalog` reads `constraint_triples.json` and compiles a temporary table with
the model's tokenizer. Both runs encode the prompt at its natural length.

The full-vocabulary run prints `beam_tokens` and can return candidates outside
the catalog. In the constrained run, check that each `sid_tokens` list matches
one of the two catalog entries, including the boundary markers. The small
catalog can return fewer than 128 candidates, and the model and prompt determine
their ranking.

The [HTTP quickstart](../../online_serving/beam_search/README.md#use-your-own-inputs)
accepts the same model, natural-length prompt and triples. It uses the two-SID
sample by default and checks the response against the original catalog.

To use your own catalog or the full OneRec mapping, start by
[setting the model and dataset paths](../../online_serving/catalog/README.md#set-the-model-and-dataset-paths).
When switching from the sample to the full dataset, set `ONEREC_DATA` and
choose a new `ONEREC_WORKDIR`. Generate `catalog.json` from the full mapping,
then regenerate `constraint_triples.json` from that catalog. Pass the new
triples file to the constrained command.
The same guide shows how to compile a persistent table for online serving.

### Prepare the OneRec video task catalog

To reproduce the video task catalog used by the A/B utilities, run the existing
preparation tools below from the repository root. Accept the
[OpenOneRec-RecIF dataset terms](https://huggingface.co/datasets/OpenOneRec/OpenOneRec-RecIF)
and run `hf auth login` before downloading. The downloader pins the dataset
revision and records file hashes. If you already have the dataset locally,
skip the download command and run the `--verify-only` check before conversion.

The tools require the repository's Python dependencies, including `pandas`,
`pyarrow` for parquet input, `regex`, and `huggingface_hub`. If your runtime only
exposes the source through `PYTHONPATH`, install the missing preparation
dependencies from `requirements/common.txt` and the pandas constraint for your
runtime: `pandas>=3.0.0` by default or `pandas==2.3.3` on MLU.

```bash
export ONEREC_DATA="$PWD/data/onerec"
export ONEREC_WORKDIR="$PWD/results/onerec-video"
(
  set -e
  mkdir -p "$ONEREC_WORKDIR"

  python tools/AB_Tests/download_onerec_dataset.py \
    --tasks video --data-dir "$ONEREC_DATA"
  python tools/AB_Tests/download_onerec_dataset.py \
    --tasks video --data-dir "$ONEREC_DATA" --verify-only

  python benchmarks/open_one_rec/tools/create_task_catalog.py \
    -t video -d "$ONEREC_DATA" \
    -o "$ONEREC_WORKDIR/video-sid-sequences.json"
  PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}" \
  python tools/constraints/build_constraint_triples.py \
    --catalog "$ONEREC_WORKDIR/video-sid-sequences.json" \
    --begin '<|sid_begin|>' --end '<|sid_end|>' \
    --output "$ONEREC_WORKDIR/video_constraint_triples.json"

  sha256sum "$ONEREC_WORKDIR/video_constraint_triples.json" \
    > "$ONEREC_WORKDIR/video_constraint_triples.json.sha256"
  sha256sum --check "$ONEREC_WORKDIR/video_constraint_triples.json.sha256"
)
```

The final file contains 234,749 triples for the pinned video task dataset.
This is the task-answer subset, not the full `sid2pid.json` item mapping or
the two-SID example. Use the same catalog for both sides of a comparison;
changing its membership changes the candidate space and scores. See the
[A/B data preparation guide](../../../tools/AB_Tests/README.md) for the source
revision and parquet checksum. Custom deployments should use their own catalog.

Keep the dataset's `.onerec-manifest.json` and the generated table checksum with
your run results. The checksum command records your generated file's identity;
it does not replace verification of the pinned source dataset. The full table
is prepared locally rather than downloaded from a contributor's server or
stored in the source checkout.

After initializing your Ascend environment, set `ONEREC_MODEL` to the local
checkpoint and pass the generated file explicitly:

```bash
python examples/offline_inference/beam_search/offline_beam_search.py \
  --model "$ONEREC_MODEL" \
  --catalog "$ONEREC_WORKDIR/video_constraint_triples.json" \
  --prompt tests/resources/single_one_rec_prompt.txt \
  --constraint-backend npu --execution graph \
  --input-len 1024 --beam-width 128 --generated-steps 3 --batch-size 1 \
  --max-model-len 20480 --gpu-memory-utilization 0.5 \
  --warmup-runs 5 --repeat 30 \
  --output-json "$ONEREC_WORKDIR/latency.json"
```

Supplying `--catalog` makes the script compile a temporary table with this
checkpoint's tokenizer and select `gr.constraint_mode: table`. Do not pass the
raw SID-sequence JSON or a compiled `.safetensors` file to this argument.
The small catalog above is suitable for a functional smoke test, not a
replacement for this catalog in accuracy or latency comparisons.

## Beam Search V1

EngineCore schedules Beam Search V1 asynchronously. The profiling and A/B
scripts use the configurations below.

### Public entrypoint

Set the `gr` Beam configuration and call `GRLLM.beam_search()`.
EngineCore schedules the GR Beam session on the platform's ModelRunner V2.

The V1 flow is:

```text
beam_search()
  -> prepare and validate one request
  -> submit one EngineCore session
  -> keep Prefill, Decode, Beam state, and decisions on the Worker/GPU
  -> rank and pack the final result on the GPU
  -> copy one compact payload to the host
  -> create lazy public Beam outputs
  -> release the session
```

Execution mode is selected when the engine is initialized. Keep other
inference requests separate from an active V1 Beam session.

### Current restrictions

Both modes require:

- CUDA or NPU.
- `async_scheduling=True`.
- Shared generation parameters and an exact prompt count in
  [`gr.beam_batch_sizes`](../../../docs/configuration/README.md#batch-sizes-and-token-budgets)
  on every backend. This example sets the list to include 1 and the requested
  `--batch-size`. For direct API calls the default is `[1, 2, 4]`.
- TP, PP, DP, DCP, and PCP sizes equal to 1.
- Set the request `beam_width` to the maximum value in `gr.beam_width`.
- Token/text prompts rather than embedding prompts.
- No speculative decoding, LoRA, quantization, hybrid model, encoder-decoder
  model, or multimodal model.

For catalog-constrained generation, pass `--catalog`, set
`catalog_strategy=None`, and generate exactly three tokens. Without a catalog,
the engine supports 1 through `gr.max_decode_steps` effective tokens. The
example CLI accepts 1 to 3.

### Constraint Table artifact

Start by [setting the model and dataset paths](../../online_serving/catalog/README.md#set-the-model-and-dataset-paths).
The guide shows how to generate constraint triples and save a reusable artifact.
The offline examples compile a temporary table when passed the triples.

The table compiler prints `artifact_digest` and `tokenizer_digest`. Both values
belong in the canonical configuration and prevent loading a table built from
different constraint data or a different tokenizer.

### Engine configuration

With `--catalog`, the script builds the CUDA configuration below in memory.
Save the same mapping as YAML for other applications. On native Ascend,
`--constraint-backend npu` sets `gr.constraint_table.backend` to `platform`.

```yaml
attention-config:
  backend: CUSTOM
# CUDA OneRec only. Omit this block on Ascend.
compilation-config:
  ir_enable_torch_wrap: false
gr:
  beam_graph_enabled: true
  worker_decision: true
  beam_width: [128, 128, 128]
  candidate_width: [128, 128, 128]
  max_decode_steps: 3
  constraint_mode: table
  constraint_table:
    backend: cuda
    max_top_k: 128
    path: /absolute/path/to/video_constraint_table.safetensors
    format: constraint_table_v1
    digests:
      artifact: sha256:REPLACE_WITH_ARTIFACT_DIGEST
      tokenizer: sha256:REPLACE_WITH_TOKENIZER_DIGEST
```

#### Beam configuration parameters

These values describe the example's CUDA configuration. The CLI flags below
belong to `offline_beam_search.py`. Library defaults can differ.

| Parameter | Example value | How the example sets it |
| --- | --- | --- |
| `beam_graph_enabled` | `true` on CUDA | On Ascend, `--execution graph` enables Beam graphs and `--execution eager` disables them. CUDA ignores this flag. |
| `enable_radix_topk` | `false` | Library default; configure `gr.enable_radix_topk` to enable Radix selection on CUDA. |
| `worker_decision` | `true` | The script enables Beam selection on the Worker. |
| `beam_width` | `[128, 128, 128]` | `--beam-width` sets both the engine capacity and the request width. |
| `max_decode_steps` | `3` | `--generated-steps` sets the effective token count. The three-layer Constraint Table requires `3`. |

Set `gr.enable_radix_topk: true` to use Radix for fixed-width CUDA Decode
with the engine's configured beam and candidate widths. Selection replays a
CUDA graph on compatible workspace rows captured at startup and runs eagerly
when a compatible graph is unavailable.
If selection capture reports a recoverable CUDA refusal after eager warmup,
startup verifies that capture has ended and the device synchronizes, then uses
eager Radix for that row. V2 teardown clears selection graphs after its drain
checks while retaining workspace tensors for subsequent serving capture.

With `gr.constraint_mode: none` and `gr.constraint_table: null`, one engine can
accept per-request effective lengths from `1` through its configured
`gr.max_decode_steps`, up to the supported platform limit. Full-vocabulary NPU generation supports
one to six steps when KV geometry and scratch capacity fit; dynamic widths
and SID-stage vocabulary remain limited to three steps.
Increasing capacity does not change the depth of an enabled
`constraint_table_v1`: constrained requests still require exactly three
effective tokens.

#### Constraint Table parameters

These values match the CUDA YAML above. With `--catalog`, the offline script
compiles a temporary artifact and fills in its path and digests.

| Parameter | Example value | How to set it |
| --- | --- | --- |
| `gr.constraint_mode` | `table` | The script enables the table when you pass `--catalog`. It selects `none` for full-vocabulary Beam Search. |
| `backend` | `cuda` | Use `--constraint-backend npu` on Ascend. |
| `max_top_k` | `128` | The script sets this capacity to the candidate width. In YAML, set it to at least that width. |
| `candidate_width` | Omitted, resolves to `128` | Use `--candidate-width` to set the candidates per Beam row independently of `--beam-width`. The accepted range is 1 through 256. Set it explicitly when the Beam width exceeds 256. |
| `path` | `/absolute/path/to/video_constraint_table.safetensors` | In YAML, use the absolute path to the compiled artifact. |
| `format` | `constraint_table_v1` | Use this format for the three-layer table. |
| `artifact_digest` | `sha256:REPLACE_WITH_ARTIFACT_DIGEST` | In YAML, substitute the artifact digest printed by `build_constraint_table.py`. |
| `tokenizer_digest` | `sha256:REPLACE_WITH_TOKENIZER_DIGEST` | In YAML, substitute the tokenizer digest printed by the same command. |

Use an absolute artifact path. Do not combine this canonical configuration with
legacy `vllm_gr_*` keys in `additional_config`.

The Python `vllm_gr_config` input and
`additional_config["vllm_gr"]` use the same canonical serialization. Engine
creation normalizes default fields in both forms and preserves unrelated
`additional_config` entries. Equivalent GR settings therefore contribute the
same configuration hash to vLLM's compilation cache, including when a disabled
Constraint Table omits optional fields.
Normalization can change the cache key of a previously sparse configuration,
so the first run after upgrading may compile again. Subsequent runs with the
same normalized settings reuse the new cache key.

#### Important `GRLLM` parameters

These values apply to the single-request CUDA command in
[Run the V1 example](#run-the-v1-example).

| Parameter | Example value | How the example sets it |
| --- | --- | --- |
| `vllm_gr_config` | In-memory mapping | The script builds the mapping from its arguments. The Python API also accepts a YAML path. |
| `async_scheduling` | `True` | EngineCore requires it for Beam Search V1 sessions. |
| `enable_prefix_caching` | `True` | Enables Prefill prefix reuse. Correctness is independent of prefix caching. |
| `enable_chunked_prefill` | `False` | The script processes the complete prompt in Prefill. |
| `max_model_len` | `8192` | Set with `--max-model-len`. It must cover the prompt and generation budget. |
| `max_num_batched_tokens` | `8192` | The script uses the larger of `max_model_len` and the batch's Prefill token budget. The full batch must fit when chunked Prefill is disabled. |
| `max_num_seqs` | `128` | The script uses the larger of `--beam-width` and `--batch-size`. |
| `max_logprobs` | `128` | The script uses `--candidate-width` when set and `--beam-width` otherwise. |
| `enforce_eager` | `False` | The script sets it to `True` on Ascend with `--execution eager`. |

### Request parameters

The offline script builds `vllm_gr.sampling_params.BeamSearchParams` with
these values for the fixed-width example.

| Parameter | Example value | How the example sets it |
| --- | --- | --- |
| `beam_width` | `128` | Taken from `--beam-width`. Match the maximum value in `gr.beam_width`. |
| `max_tokens` | `5` | The script adds two boundary positions to `--generated-steps`. |
| `temperature` | `0.0` | Fixed by the script for Beam Search. |
| `ignore_eos` | `True` | Ignores stop and EOS tokens during the fixed-length search. |
| `include_stop_str_in_output` | `True` | Keeps the configured boundary token in the returned sequence. |
| `begin_token` | `<\|sid_begin\|>` | The script configures it as the marker appended to the prompt before Prefill. |
| `end_token` | `<\|sid_end\|>` | Marks a stop boundary or is appended when the result reaches its length limit. |
| `length_penalty` | `1.0` | Set with `--length-penalty`. It affects ranking for candidates of different lengths. |
| `catalog_strategy` | `None` | Keep this value when using the Constraint Table. |

The effective generation budget is:

```text
N = max_tokens - begin_token_position - end_token_position
```

With both OneRec boundary tokens, `max_tokens=5` represents three generated SID
tokens and an effective V1 budget of 3.

### Optional thinking before SID generation

The same `--prompt` file can be used in three modes.

| Options | Execution |
| --- | --- |
| Neither thinking flag | Direct Beam Search, with a Constraint Table if `--catalog` is provided |
| `--enable-thinking` | Ordinary full-vocabulary LLM generation only; no catalog or SID Beam phase |
| `--cot` | Ordinary thinking generation, followed by constrained SID Beam Search |

Choose either `--cot` or `--enable-thinking` with a checkpoint that
supports thinking. The combined mode also requires dedicated `<think>` and `</think>`
tokenizer tokens and a compatible SID catalog.

#### Native Ascend

Use a single NPU with a supported Qwen3 checkpoint and its own SID catalog.
For example, after following the Ascend installation guide:

```bash
python examples/offline_inference/beam_search/offline_beam_search.py \
  --model "$MODEL" --constraint-backend npu --execution eager \
  --prompt "$PROMPT" --catalog "$CATALOG" --batch-size 1 --beam-width 8 \
  --cot --cot-max-tokens 1024 --max-model-len 4096 --temperature 0
```

For thinking alone, replace `--cot --cot-max-tokens 1024` with
`--enable-thinking --max-tokens 1024` and omit the catalog. Thinking runs
eagerly using the full vocabulary. Greedy selection runs on the NPU.
Nonzero temperature uses host sampling with top-k, top-p and a per-request
seed. This offline path requires complete prompts and single-token Decode.
It requires token-only inputs and does not implement speculative decoding,
structured output, logprobs, sampler-level thinking budgets or trace replay.
Unsupported sampling requests fail before scheduling. Both NPU thinking modes
reject LoRA, watermarking, custom logits processors and sampling masks at
startup. They also reject `--profile-dir`. Use `--repeat` for timings.
The combined mode reserves enough batch tokens for the widest SID Decode
input and at least one token per configured sequence, even for short prompts.
With `--execution graph`, the SID phase uses the usual Beam graph policy.
The two phases share model weights and exchange token IDs. The SID phase
starts a fresh Prefill. Direct Beam remains the default.

#### CUDA setup and commands

```bash
MODEL=/absolute/path/to/OneRec_Qwen3_1.7B
PROMPT=/absolute/path/to/recommendation_prompt.txt
BATCH_SIZE=1
mkdir -p results/cot
```

Set `BATCH_SIZE=4` to run four requests instead. This CLI repeats the supplied
input for each row, with independent row cache salts in the combined workflow.
It does not accept a separate thinking prompt.

Direct full-vocabulary Beam Search uses fixed-length input preparation.

```bash
python -u examples/offline_inference/beam_search/offline_beam_search.py \
  --model "$MODEL" --prompt "$PROMPT" \
  --constraint-backend cuda --execution eager \
  --batch-size "$BATCH_SIZE" --beam-width 128 \
  --input-len 128 --generated-steps 3 --print-beams 5
```

Ordinary thinking-only generation with constraints disabled. Plain text uses the
model's chat template; serialized Qwen chat retains its existing messages and
opens the terminal thinking prefix as described below. `--max-tokens` limits the
complete generated continuation, including any thinking and final answer:

```bash
python -u examples/offline_inference/beam_search/offline_beam_search.py \
  --model "$MODEL" --prompt "$PROMPT" \
  --constraint-backend cuda --execution eager \
  --batch-size "$BATCH_SIZE" --enable-thinking \
  --max-tokens 1024 --max-model-len 8192 \
  --temperature 0 --top-p 1 --top-k -1 \
  --output-json "results/cot/thinking_b${BATCH_SIZE}.json"
```

Thinking followed by constrained SID Beam Search requires triples built from
your own catalog using the [Constraint Table instructions](#constraint-table-artifact).

```bash
ONEREC_TRIPLES=/absolute/path/to/constraint_triples.json
python -u examples/offline_inference/beam_search/offline_beam_search.py \
  --model "$MODEL" --catalog "$ONEREC_TRIPLES" --prompt "$PROMPT" \
  --constraint-backend cuda --execution eager \
  --batch-size "$BATCH_SIZE" --beam-width 128 --generated-steps 3 \
  --cot --cot-max-tokens 1024 --max-model-len 8192 \
  --temperature 0 --top-p 1 --top-k -1 --print-beams 5 \
  --output-json "results/cot/beam_b${BATCH_SIZE}.json"
```

#### Input, budget and handoff contract

Both thinking modes retain the complete input and ignore `--input-len`.
Thinking-only mode also ignores `--catalog` and prints a notice when it is
supplied. The CoT mode uses the catalog for its SID generation stage. Plain
input uses the model's chat template. If that template emits a terminal empty
`<think>...</think>` span, both modes reopen it without changing earlier token
IDs. Thinking-only otherwise retains the template's output; the combined CoT
mode additionally opens a missing thinking tag and rejects nonempty, already
closed template reasoning rather than deleting it.

Qwen-style serialized ChatML is accepted either as text with real line breaks,
or as one complete JSON string whose decoded value is ChatML. JSON is decoded
exactly once, only for a string beginning with `<|im_start|>` (apart from leading
whitespace); other plain text, including quoted text, is kept as plain text.
Both modes preserve the existing messages, open the terminal empty assistant/
thinking prefix, and change only a terminal `/no_think` directive to `/think`.
This serialized path requires dedicated `<think>` and `</think>` tokenizer
tokens. Nonempty final assistant content is rejected rather than silently
removed. Input files are never modified.

Legacy bare single-line ChatML containing literal `\n` is rejected: there is no
safe way to distinguish escaped separators from body text such as `C:\new` or
an intentional literal `\n`. This includes the existing
`tests/resources/single_one_rec_prompt.txt` fixture when used directly in a
thinking mode. Supply the intended conversation with real line breaks, or
serialize that intended text with `json.dumps` instead of globally replacing
backslashes. For example:

```bash
python - <<'PY'
import json
from pathlib import Path

chatml = (
    "<|im_start|>user\n"
    r"Keep the path C:\new and the literal \n unchanged."
    "\n/no_think<|im_end|>\n<|im_start|>assistant\n"
)
Path("thinking_chatml.json").write_text(
    json.dumps(chatml, ensure_ascii=False), encoding="utf-8"
)
PY
```

Pass `--prompt thinking_chatml.json` in either thinking mode. JSON encodes a
structural newline as `\n` and a body backslash as `\\`, so the path and literal
escape above survive decoding unchanged. The direct SID Beam mode keeps its
existing fixed-length preparation and literal file-text encoding; it does not
apply this thinking-input JSON decoding or normalization.

`--cot-max-tokens` defaults to 1024 and applies only to the thinking phase.
`--generated-steps` remains the SID generation budget. The full input, thinking
budget, separator and SID boundary positions must fit `--max-model-len`; the
actual handed-off length is checked again before Beam dispatch.

The default `--cot-on-limit error` requires the model to emit `</think>` before
starting Beam. An unclosed span, including EOS without `</think>`, fails the
whole batch before the SID phase. To explicitly continue after the thinking
budget is exhausted, add `--cot-on-limit truncate` to the combined command.
Only an actual length-budget stop permits this policy: every generated token
is retained, a closing token is appended, and the report records
`thinking_truncated=true` and `forced_close=true`. This is forced closure,
not a naturally completed thought. Other incomplete stop conditions still fail.

The SID phase receives the original input token IDs, the thinking continuation
IDs and a separator. It does not decode and re-encode the continuation. Both
phases use one loaded engine, but have separate cache salts: this version
hands off token IDs and performs a fresh Beam Prefill, without cross-phase KV
reuse. The JSON output includes raw generated thinking IDs, effective handed-off
IDs, truncation status, per-row context lengths and final Beam results.

These examples demonstrate the workflow. Use timing and profiling for
diagnostics only. CUDA hardware validation of the combined workflow is
not included.

### NPU graph correctness regression

With three generated steps, the NPU run performs Prefill followed by two
Decode stages. Graph mode checks that the requested Beam graph shape was
captured and replayed. A successful V2 PIECEWISE Decode replay increments
`replays.piecewise_decode`. Check `fallbacks` separately for Decode graph
fallbacks. For a Prefill-only run, `measured.fallbacks` is `null` if either
snapshot lacks that counter.

The focused CPU tests cover flat EngineArgs B=1/2/4 preservation, Prefill-only
example output, native NONE/PIECEWISE/FULL shape misses, and captured-context
reuse across B=2 -> B=1 -> B=2. They do not load a model or execute NPU kernels.

With the [Ascend runtime and plugins enabled](../../../docs/getting_started/installation/npu.md#verify-the-runtime),
run the opt-in
[public API regression](../../../tests/e2e/test_onerec_public_api_npu.py).

```bash
VLLM_GR_TEST_MODEL=/path/to/OneRec_Qwen3_1.7B \
  python -m pytest --run-slow -s -v --tb=short \
  tests/e2e/test_onerec_public_api_npu.py::test_onerec_npu_graph_shape_switch
```

The test runs OneRec in FP16 with beam width 8 and a three-level catalog.
It starts eager, PIECEWISE Decode and FULL Decode engines in sequence. The
default Prefill token buckets are `[128, 165, 256]`.

- For B=2 -> B=1 -> B=2, the API adds one SID begin token to each distinct
  127-token prompt. The test checks input IDs, positions and lengths. It
  expects TND Prefill replay at 256, 128 and 256 tokens, with stable captured
  buffer addresses across the switches.
- For B=5 and B=8, each prompt has 33 tokens including the SID begin token.
  B=5 replays the 165-token Prefill graph. B=8 exceeds the largest bucket
  and runs Prefill without TND replay.
- For each batch size, both Decode steps on the FULL engine must replay
  without fallback. Ordered tokens must match eager execution at the same
  batch size, with score tolerances of `abs=1e-4` and `rel=1e-5`.
- The table requires three generated tokens. The engine rejects requests
  for one or two tokens before dispatch.

#### Open precision limitation: NPU-PREFILL-PADDING-001

Padded BF16 Prefill can change scores and candidate ordering relative to eager
execution. An exact-bucket graph regression does not establish padded Prefill
parity or cross-batch determinism. Shape-dependent execution can reproduce the
difference without graph replay; the responsible operator remains unresolved.

Leave `VLLM_GR_TEST_PADDED_PREFILL` unset for the default exact-bucket case.
Run the strict padded comparison explicitly:

```bash
VLLM_GR_TEST_MODEL=/path/to/OneRec_Qwen3_1.7B \
VLLM_GR_TEST_PADDED_PREFILL=1 \
  python -m pytest --run-slow -s -v --tb=short \
  tests/e2e/test_onerec_public_api_npu.py::test_onerec_npu_graph_shape_switch
```

The padded test uses a 384-token bucket for the 290-token B=2 batch.
It runs in FP16, so it cannot establish BF16 parity.

### Measure latency without profiling

Use `--input-len` with `offline_beam_search.py` to set a fixed prompt length
that includes the SID begin token. Its default is 1024 tokens.

Use `--repeat 20 --warmup-runs 3` to time 20 complete API calls after three
untimed warmup batches, without configuring a profiler. Each call submits
`batch-size` copies of the prompt. Prefix caching stays enabled, but each row
and run uses an independent cache salt, so Prefill is included in every sample.

The `beam_benchmark` JSON log reports batch latency in milliseconds (mean, P50,
P95, min/max), requests per second, actual returned Beams per second, and every
sample. Percentiles use linear interpolation. `--output-json` optionally saves
the same data and test conditions to a file. Only the last batch's Beams are
printed. The timer covers `beam_search` until output objects return; engine
startup, graph capture, warmup, pre-call prompt preparation, post-call result
inspection, statistics collection and printing are excluded. Work performed
inside the API is included. `--repeat` cannot be combined with `--profile-dir`.
Without either option, the script still runs one batch.

From the repository root, run the NPU graph benchmark for B=1/2/4. Each
invocation starts a full-vocabulary engine and captures a fixed `(B, W)` shape.

```bash
set -o pipefail
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
BENCH_RUN="$PWD/test-results/graph_latency_$(date +%Y%m%d_%H%M%S)"
mkdir -p "$BENCH_RUN"
for B in 1 2 4; do
  python -u examples/offline_inference/beam_search/offline_beam_search.py \
    --model /path/to/OneRec_Qwen3_1.7B \
    --prompt tests/resources/single_one_rec_prompt.txt \
    --constraint-backend npu --execution graph \
    --batch-size "$B" --beam-width 128 --input-len 128 \
    --generated-steps 3 --print-beams 5 \
    --warmup-runs 3 --repeat 20 \
    --output-json "$BENCH_RUN/graph_b${B}_w128.json" \
    2>&1 | tee "$BENCH_RUN/graph_b${B}_w128.log" || exit 1
done
```

Keep the model, prompt, generation budget, memory setting and device identical
across B values. Request throughput is `B * repeat / total_timed_seconds`; batch
latency divided by B is only amortized cost, not individual request latency.
The `npu_beam_graph.measured` counters cover only measured runs. For multi-step
generation, the example requires one FULL Decode replay per measured Decode
stage and zero Decode fallbacks during measurement. Check `TND` and `BSND` for
actual Prefill graph replays. The surrounding worker counters include warmup
and are retained for diagnostics.

### Per-stage Beam widths through the Python API

CUDA and native Ascend V2 support a retained width per prompt (W), a candidate
limit per parent (K) at each step, and a separate final result limit.
These settings work with or without a constraint table.

For an existing NPU engine `llm` and a B=1, 2, or 4 batch `prompts`, use:

```python
from vllm_gr.sampling_params import BeamSearchParams

params = BeamSearchParams(
    beam_width=128,
    dynamic_beam_widths=[128, 64, 32],
    result_width=16,
    max_tokens=5,
    begin_token="<|sid_begin|>",
    end_token="<|sid_end|>",
    temperature=0.0,
    ignore_eos=True,
    include_stop_str_in_output=True,
    length_penalty=1.0,
)
outputs = llm.beam_search(prompts, params)
```

To grow from 64 to 128 beams while taking at most 64 candidates per parent,
use the following schedule on an engine with capacity 128.

```python
params = BeamSearchParams(
    beam_width=128,
    dynamic_beam_widths=[64, 128, 128],
    per_parent_beam_widths=[64, 64, 64],
    max_tokens=3,
    ignore_eos=True,
)
```

The first step has one parent, so `K[0] = W[0]`. At each later step,
`W[i] <= W[i - 1] * K[i]`. Here the second step keeps the best 128 paths
by cumulative score across up to `64 * 64 = 4096` candidates.

`per_parent_beam_widths` overrides the configured candidate schedule within
the engine's capacity. Changing only `dynamic_beam_widths` preserves a varying
K schedule from [the deployment settings](../../../docs/configuration/README.md#beam-settings).
Each parent contributes at most `min(K, W)` candidates. Unconstrained K can
reach 1024. Constraint tables cap K at 256 and at the configured `max_top_k`.
On native Ascend V2, candidate selection runs outside the model graph.
Decode input rows depend on batch size and the preceding retained width.
Different selection paths can break ties differently at the cutoff.
HTTP clients can pass the schedule in `vllm_xargs` through Completion or Chat;
native non-GR Beam rejects an explicit schedule.

`beam_width` remains the engine capacity in `[1, 1024]` and must equal
the maximum value in `gr.beam_width`.
`dynamic_beam_widths` has one integer in `[1, beam_width]` per effective
generated step. Dynamic schedules support one to three steps within `gr.max_decode_steps`.
A constraint table requires three steps. Begin/end boundary positions are excluded
from the schedule. In the first example, `max_tokens=5` means N=3:
retain 128 SA candidates, then 64 SB candidates, then 32 SC candidates.
The API appends BEGIN before Prefill; do not append it again to the input prompt.
END is handled by the existing boundary/output rules, not an extra scheduled
model step.

Prefill processes the prompt tokens and selects the first-stage winners from
one final prompt position per request. It does not forward 128 Beam model rows
for that first selection. Subsequent Decode stages use the previous retained
width: for B=4, this example forwards 512 and 256 Decode rows. Increasing
schedules such as `[32, 64, 128]` are supported within the same capacity.
All prompts within one call share the same schedule and result limit.

`result_width` is a positive integer no larger than the final retained width.
It limits the number returned per request to at most R; a catalog with fewer
valid paths may produce fewer. If omitted, R is the final schedule width, or
`beam_width` when no schedule is supplied. Setting only `result_width` limits
returned results while retaining the fixed search widths.

For native Ascend V2, use `async_scheduling=True`,
`enable_chunked_prefill=False`, token/text prompts,
`ignore_eos=True`, and `catalog_strategy=None`. Existing TP/PP/DP/DCP/PCP=1,
FP16/BF16 and unsupported-model restrictions still apply. These options do not
add concurrent sessions or per-prompt schedules. Engine processes must use the
same code and schema revision across the frontend, EngineCore, and Workers.
Stop and restart them together when deploying this change. Mixed-revision
operation and rolling upgrades are unsupported for **all** Beam requests,
including fixed-width requests: the appended array-encoded schedule fields are
sent even when their values are `None`, and an older strict decoder rejects them.
Matching request-contract version numbers alone do not establish compatibility.

This path uses a fixed generated-token horizon: `ignore_eos=True` becomes
`ignore_stop_tokens=True` at engine admission. Surviving paths within a request
have the same final length, so truncating to `result_width` before length
normalization preserves score order. Variable-length early stopping is not
supported by this dynamic-width implementation.

For graph execution with a constraint table, construct `GRLLM` with the
catalog configuration above and set these Beam fields before engine
initialization:

```yaml
gr:
  beam_batch_sizes: [1, 2, 4]
  beam_graph_enabled: true
  decode_graph_batch_size: 4
  decode_graph_widths: [64, 128]
  worker_decision: true
  beam_width: [128, 64, 32]
  candidate_width: [128, 64, 32]
  max_decode_steps: 3
```

Retain the attention backend, Constraint Table artifact path/digests and
`gr.constraint_table.max_top_k: 128`. `gr.decode_graph_widths` lists Decode
**input** widths, so this schedule needs 128 and 64, not its final output width
32. Use `GRLLM(..., async_scheduling=True, enable_chunked_prefill=False,
enforce_eager=False, config="/path/to/config.yaml")` with enough sequence and
token capacity for the batch. The engine always captures the maximum configured
beam width. Omit `gr.decode_graph_widths` to capture only that width.

When Beam graphs are enabled, at most **8 distinct widths** may be captured,
including the implicitly added maximum beam width. Eight explicit widths
that omit the maximum would require nine captures and are rejected before engine
startup. Listing the maximum explicitly counts it once. This conservative
resource policy bounds the number of retained banks and graphs; it does not
guarantee a configuration fits device memory. Disabling Beam graphs does not
apply this capture-count limit.

Beam FULL replay requires an exact captured `(B, input_width)` shape. A shape
miss rejects Beam FULL while retaining native PIECEWISE/NONE execution; fallback
does not necessarily mean eager-only execution. Additional captured widths keep
separate contiguous KV banks and increase startup time and memory use. The
suffix K/V bank storage alone scales with the sum of the captured widths;
capturing widths 1 through 128 would require 64.5 times the suffix storage of
one width-128 bank and is rejected by the count limit. Graphs, scratch buffers,
and activations require additional memory. Capture only the Decode input
widths needed by the schedules you intend to serve; uncaptured widths retain
the native fallback path described above. The
existing padded-Prefill precision limitation remains independent of Decode
widths. Set `gr.prefill_graph_enabled: false` when isolating Decode parity for
padded or mixed prompt lengths.

Narrower intermediate widths intentionally prune the search; later expansion
cannot recover an earlier discarded prefix. Results and low-precision model
scores can change as execution shapes change. Validate application Recall/NDCG
and latency for the selected schedule; catalog validity and implementation
parity alone do not establish unchanged recommendation quality.

### Profile inference

Add `--profile-dir /path/to/traces` to enable the vLLM Worker profiler. Collection
starts after engine initialization and unprofiled warmup, and stops before graph
statistics and Beam output printing. Without this option, no profiler is
configured or started; use `--repeat` for separate latency measurements.

- `--profile-warmup-runs` defaults to 1; use 0 to include the first inference.
- `--profile-runs` defaults to 1 and collects complete batches, each with one
  Prefill and `generated-steps - 1` Decode stages. Only the last result is printed.
- Prefix caching stays enabled, but separate cache salts for every row and run
  prevent warmup or previous runs from skipping Prefill.
- Stack, shape and memory recording are disabled to reduce profiling overhead.
  Traces cover the Worker rather than the frontend, and are not gzip compressed.

For NPU B=2/W=128, run full-vocabulary Beam Search from the repository root.

```bash
set -o pipefail
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
PROFILE_RUN="$PWD/test-results/bs2_bw128_profile_$(date +%Y%m%d_%H%M%S)"
mkdir -p "$PROFILE_RUN/logs"
python -u examples/offline_inference/beam_search/offline_beam_search.py \
  --model /path/to/OneRec_Qwen3_1.7B \
  --prompt tests/resources/single_one_rec_prompt.txt \
  --constraint-backend npu --execution graph \
  --batch-size 2 --beam-width 128 --input-len 128 \
  --generated-steps 3 --print-beams 128 \
  --profile-dir "$PROFILE_RUN/profile/graph" \
  --profile-warmup-runs 1 --profile-runs 5 \
  2>&1 | tee "$PROFILE_RUN/logs/graph.log"
```

Do not combine this with `msprof` collection. Graph statistics include warmup and
profile runs; their cumulative dispatch count need not be 2. Confirm the trace
contains Worker model operations and actual graph replay, not just frontend
events. Use separate unprofiled repeated runs for latency/throughput measurements.

### NPU per-stage Beam widths from the CLI

The CLI exposes the Python request options above as `--dynamic-beam-widths`
and `--result-width`. They require `--constraint-backend npu`; CUDA examples
keep their fixed-width behavior. There must be exactly `--generated-steps`
comma-separated widths, each between 1 and `--beam-width`. `--beam-width` remains
the engine capacity, not the first-stage width.

`--result-width R` returns at most R valid Beams per request, independently of
`--print-beams`, which only limits how many returned Beams are printed. For
example, R=32 with `--print-beams 5` still returns up to 32 Beams per request and
prints at most five. If R is omitted it defaults to the last stage width, or to
the capacity when no schedule is supplied. Giving R alone retains fixed search
widths. An empty legal continuation can leave fewer valid results than R.

For a schedule with Decode stages, the example configures
`gr.decode_graph_widths = sorted(set(schedule[:-1]))` before starting the engine.
These are previous-stage winner counts, hence Decode input widths; the engine
also captures the capacity width. For `128,64,32`, the required Decode inputs
are 128 and 64. The final 32 is a selection width, not another model-forward
stage. With `--execution graph`, the example checks that all required `(B, W)`
shapes were captured and that Decode replay occurred. For a single generated
step, selection completes in Prefill and no Decode replay is required.

#### Prepare paths and the NPU device

Run the following blocks from the repository root in the same Bash shell.
Replace `MODEL` with the installed model directory and choose the visible NPU
card for the run. The commands use full-vocabulary Beam Search with the tracked
prompt.

```bash
set -o pipefail
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
MODEL=/absolute/path/to/Qwen3-0.6B-OneRecVocab
PROMPT=tests/resources/single_one_rec_prompt.txt
DYNAMIC_RUN="$PWD/test-results/npu_dynamic_beam_$(date +%Y%m%d_%H%M%S)"
mkdir -p "$DYNAMIC_RUN/logs" "$DYNAMIC_RUN/json" "$DYNAMIC_RUN/profile"
```

The directory creation must precede `tee`: the shell opens its log before Python
runs. These commands disable independent Prefill graphs to isolate Decode;
Beam Decode graphs remain enabled by `--execution graph`. Keep the Prefill
setting and all other conditions unchanged when comparing schedules. Enabling
Prefill graphs retains the precision boundary described earlier.

#### Benchmark B=1 and B=4

These commands time 20 complete batches after three untimed warmups. They use
N=3 with the script's existing begin/end boundaries (`max_tokens=5`), capacity
128, the `128,64,32` schedule and R=32. `--input-len 128` includes the BEGIN token
appended by the API. All batch rows use the same prepared prompt with independent
cache salts. Each timed call includes Prefill. Leave `--candidate-width` unset
so the NPU full-vocabulary selector uses each stage's beam width.

B=1:

```bash
python -u examples/offline_inference/beam_search/offline_beam_search.py \
  --model "$MODEL" --prompt "$PROMPT" \
  --constraint-backend npu --execution graph \
  --batch-size 1 --beam-width 128 --input-len 128 --generated-steps 3 \
  --dynamic-beam-widths 128,64,32 --result-width 32 --print-beams 5 --no-prefill-graph \
  --warmup-runs 3 --repeat 20 \
  --output-json "$DYNAMIC_RUN/json/b1_narrow.json" \
  2>&1 | tee "$DYNAMIC_RUN/logs/b1_narrow.log"
```

B=4:

```bash
python -u examples/offline_inference/beam_search/offline_beam_search.py \
  --model "$MODEL" --prompt "$PROMPT" \
  --constraint-backend npu --execution graph \
  --batch-size 4 --beam-width 128 --input-len 128 --generated-steps 3 \
  --dynamic-beam-widths 128,64,32 --result-width 32 --print-beams 5 --no-prefill-graph \
  --warmup-runs 3 --repeat 20 \
  --output-json "$DYNAMIC_RUN/json/b4_narrow.json" \
  2>&1 | tee "$DYNAMIC_RUN/logs/b4_narrow.log"
```

Each invocation starts a separate engine. The B=1 Decode inputs contain 128 then
64 rows; B=4 contains 512 then 256. For a comparison at the same return limit,
change only the schedule to `128,128,128`, keep R=32, and use different output
filenames. This compares two search schedules, not equal search coverage. Narrow
widths can alter the returned set and low-precision scores; evaluate the quality
tradeoff separately. Re-run with `--execution eager` when comparing Decode graph
and eager execution under otherwise identical conditions.

#### Profile B=1 and B=4 separately

Use separate invocations for profiling and latency measurement. `--repeat`
cannot be combined with `--profile-dir`; `--output-json` is a benchmark option
and requires `--repeat`. The following collect five complete batches after one
unprofiled warmup, and print only the last batch's results.

B=1:

```bash
python -u examples/offline_inference/beam_search/offline_beam_search.py \
  --model "$MODEL" --prompt "$PROMPT" \
  --constraint-backend npu --execution graph \
  --batch-size 1 --beam-width 128 --input-len 128 --generated-steps 3 \
  --dynamic-beam-widths 128,64,32 --result-width 32 --print-beams 5 --no-prefill-graph \
  --profile-dir "$DYNAMIC_RUN/profile/b1_narrow" \
  --profile-warmup-runs 1 --profile-runs 5 \
  2>&1 | tee "$DYNAMIC_RUN/logs/b1_narrow_profile.log"
```

B=4:

```bash
python -u examples/offline_inference/beam_search/offline_beam_search.py \
  --model "$MODEL" --prompt "$PROMPT" \
  --constraint-backend npu --execution graph \
  --batch-size 4 --beam-width 128 --input-len 128 --generated-steps 3 \
  --dynamic-beam-widths 128,64,32 --result-width 32 --print-beams 5 --no-prefill-graph \
  --profile-dir "$DYNAMIC_RUN/profile/b4_narrow" \
  --profile-warmup-runs 1 --profile-runs 5 \
  2>&1 | tee "$DYNAMIC_RUN/logs/b4_narrow_profile.log"
```

Worker trace files and their rank/run subdirectories are under the supplied
profile directory. Startup and output printing are outside collection. Do not
interpret profiled timings as benchmark latency or combine this with `msprof`.
Graph counters include both warmup and collected batches.

#### Optional increasing schedule at capacity 256, B=1

This example uses eager execution within the B=1 capacity-256 validation scope;
it does not claim B=4 capacity-256 hardware coverage. Reuse the same path/device
setup:

```bash
python -u examples/offline_inference/beam_search/offline_beam_search.py \
  --model "$MODEL" --prompt "$PROMPT" \
  --constraint-backend npu --execution eager \
  --batch-size 1 --beam-width 256 --input-len 128 --generated-steps 3 \
  --dynamic-beam-widths 32,64,256 --result-width 32 --print-beams 5 \
  --warmup-runs 3 --repeat 20 \
  --output-json "$DYNAMIC_RUN/json/b1_capacity256_wide.json" \
  2>&1 | tee "$DYNAMIC_RUN/logs/b1_capacity256_wide.log"
```

Its Decode input widths are 32 and 64; this eager example does not request Beam
graph capture. The final stage may retain up to 256 candidates, while the API
returns at most 32 per request. Expanding a later width cannot recover prefixes
pruned by an earlier stage. A wider final stage can change the results.

#### Benchmark JSON and returned-result metadata

The `beam_benchmark` JSON log and `--output-json` file contain the same
measurements and configuration. Optional schedule fields appear only when set.

| Field | Meaning |
| --- | --- |
| `beam_width` | Engine capacity |
| `dynamic_beam_widths` | Parsed retained widths, e.g. `[128, 64, 32]`; absent for an omitted schedule |
| `result_width` | Explicit R; absent when omitted, in which case derive the default from the final width |
| `batch_size`, `input_len`, `generated_steps` | Input and generation conditions |
| `catalog` | Triples input path or `null` for full-vocabulary Beam Search |
| `repeat`, `warmup_runs` | Measured and untimed batch counts |
| `batch_latency_ms` | Mean, P50, P95, min and max batch API latency |
| `runs[].returned_beams` | Actual total valid Beams returned across the whole batch in that run |
| `requests_per_second` | Timed request throughput |
| `returned_beams_per_second` | Timed throughput based on actual returned counts, not assumed B times R |
| `npu_beam_graph` | Graph-run counters, including captured shapes and fallbacks; present for NPU graph benchmarking |

The benchmark JSON contains conditions and timing/count metadata; it is not a
serialized list of result sequences. Standard output separately prints
`request=... returned_beams=...` for each request in the last batch, followed by
up to `--print-beams` JSON records containing `request`, `rank`,
`cumulative_logprob`, `finish_reason` and `stop_reason`. The records include
`beam_token_ids` and `beam_tokens` by default. With `--catalog`, those fields
are named `sid_token_ids` and `sid_tokens`. Both include the generated tokens
and OneRec boundaries. Printing fewer ranks leaves the return counts intact.

Compare latency only with matching model, prompt, constraint settings, device,
B, capacity, input length, return limit, Prefill setting and measurement setup.
