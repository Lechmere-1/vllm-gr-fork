# OneRec benchmark acceptance

<a id="benchmark-acceptance"></a>

See [pull request checks](pr_merge_loop.md#pull-request-ci) for the CI review
workflow.

| Workload | When it runs | What it checks |
| --- | --- | --- |
| [CUDA Beam latency](#fixed-performance-baseline) | Buildkite CUDA Ready | Fixed JSON baseline for offline mean, p50 and p90 latency |
| [Ascend Beam latency](#ascend-beam-latency) | Buildkite NPU Ready | Ascend V2 Decode replay and hardware-specific calibration, followed by the same nine latency checks |
| [OneRec five-task Recall](#gpu-five-task-recall) | Buildkite CUDA Ready | Per-task SID Recall@32, input identity and graph replay |
| [Ascend five-task Recall](#ascend-five-task-recall) | Buildkite NPU Ready | Fixed inputs, SID Recall@32 and Ascend V2 Decode replay |
| [OneRec Video-100](#npu-video-100) | Buildkite [CUDA](../../../.buildkite/test-cuda-nightly.yml) / [NPU](../../../.buildkite/test-npu-nightly.yml) nightly | Offline and HTTP accuracy and performance under the resolved policy |

For CUDA Ready validation, the Buildkite Decode benchmark must pass.
CUDA and NPU Video-100 run in their Buildkite nightly pipelines.

## Benchmark gates

Each Buildkite benchmark reads its accepted baseline from the tested checkout.
Beam latency uses a fixed JSON measurement, Recall uses the calibrated
per-task baseline, and Video-100 uses the board-specific JSON thresholds.
Benchmark changes and baseline updates must retain input identity and the
applicable blocking or advisory policy.

<a id="policy-selection"></a>

Video-100 reads the model name of the visible accelerator and selects its entry
in the [JSON baseline](../../../tests/baseline/onerec_video_benchmark.json).
If the detected model has no entry, the test uses the top-level default
thresholds and emits a warning. The test log records the detected model
and whether the default baseline was used.

<a id="fixed-performance-baseline"></a>

### Beam latency

Buildkite CUDA Ready runs `tests/e2e/test_beam_v1_performance_gpu.py`
on the current checkout. Each run uses the pinned OneRec-1.7B revision,
1,024 input tokens, beam width 128, three generated SID steps, batch sizes
1/2/4, ten warmups and twenty measured calls per batch size. Prefix caching
and chunked prefill are disabled. CUDA runs with Beam graphs and native
ModelRunner V2. The measurement includes caller-side output materialization.
Graph capture configuration alone cannot establish observed replay.

The test publishes one JSON result under
`V1_PERF_OUTPUT_DIR`, named `result_{model}_{feature}_{timestamp}.json`.
The model is the model ID's final component, and the Unix timestamp is in
nanoseconds:

```text
result_OneRec-1.7B_beam_v1_performance_1796285350123456789.json
```

Its `reference` object contains timing samples, statistics, commit, GPU and
runtime information, benchmark settings and workload fingerprints. Its
`comparison` object records the comparison status, metric rows and failures.
A `candidate` object records the calibration completion, run count and
failures; it is diagnostic and does not change a passing latency verdict.
The result remains available when the accepted baseline is missing or a
latency regression fails the test. After review, complete result files can
contribute to an accepted calibration; the comparator reads its `reference`
object. A single result remains supported as a legacy baseline.

Every run publishes `beam_v1_performance.json` next to its result, and CUDA
Ready uploads `v1_performance_results/beam_v1_performance.json`. The first
measurement still determines the comparison result. The run then repeats the
same workload three more times on the same commit and uses all four runs to
generate a schema 2 candidate. Only measurements from this run contribute to
the candidate. A missing baseline or failed comparison still fails the test
after the candidate is saved. An incomplete measurement prevents publication
and is recorded as a calibration failure, which does not change a passing
latency verdict. The result file must retain the completed comparison: a run
fails when neither result update could save it.

After reviewing the four runs, download the candidate and copy it to
`tests/baseline/beam_v1_performance.json` in a separate change. Before
editing the downloaded file, record the Buildkite artifact ID, URL and
SHA256 for the candidate, fill them and the review comment URL under
`source.calibration_runs`, and update the reference table below in the same
change. The job never changes the accepted file. Each entry in
`source.calibration_runs` points to the same job and candidate artifact, in
measurement order. The artifact ID, URL, checksum and review comment URL are
null because they are unavailable when the file is written. A local run with
`V1_PERF_OUTPUT_DIR` set performs the same four measurements and writes the
same candidate beside its result.

The shared helpers in `tests/helpers/baseline.py` locate and read baseline
JSON files. `tests/helpers/result.py` constructs result filenames and writes
JSON outputs. `compare_baseline()` compares selected numeric fields in two
JSON files. Each `MetricRule` names a dot-separated field path, an inclusive
range of regression percentages and whether higher values are better:

```python
from pathlib import Path

from tests.helpers.baseline import MetricRule, compare_baseline

report = compare_baseline(
    Path("baseline.json"),
    Path("result.json"),
    [
        MetricRule("metrics.throughput", (None, 1.0), higher_is_better=True),
        MetricRule("metrics.latency.p90", (None, 1.0), higher_is_better=False),
    ],
)
assert not report["failures"], report["failures"]
```

`select_hardware_baseline(document, accelerator)` selects a model from
`hardware_baselines` and recursively merges its overrides with shared fields.
Names ignore letter case and surrounding whitespace; ambiguous names fail.
The helper returns the selected document and model name without modifying the
input. Recall, Beam latency and Video-100 use this shared selector. Recall
and Beam latency require a matching model; Video-100 explicitly enables the
default fallback and retains its warning. Beam latency accepts either a
single-model reference or `hardware_baselines`; numeric comparisons also
select that profile when `compare_baseline()` receives `accelerator`.

A positive regression percentage always means a worse result, so `(None, 1.0)`
allows at most 1% regression in either direction. `None` leaves that side
unbounded. References must be nonzero; missing or non-finite metrics fail
the comparison. Callers validate workload identity and choose blocking or
advisory handling. The latency test retains its workload checks and fixed
comparison policy, including the existing floating-point boundary tolerance.

After saving the combined JSON, the test deletes `commit.txt` and `gpu.csv`;
their contents are preserved in `reference.commit` and `reference.hardware`.
Other raw benchmark files are local intermediates. Buildkite uploads the
combined `result_*.json` and the candidate. The test compares the first run with
`tests/baseline/beam_v1_performance.json`, or the file specified by
`V1_PERF_BASELINE_FILE`. Each batch size's mean, p50 and p90 latency must be
within +3% of the reference.
Equality passes; a latency decrease does not fail the gate. CV is diagnostic only.
The GPU model (`runtime.device`), benchmark settings, offline timing protocol,
prompt token IDs and normalized constraint workload must match the reference.
The offline protocol `beam-compact-decode-sync-v1` times compact Beam search,
token and score materialization, text decoding and accelerator synchronization.
Change the protocol and recalibrate when the timed work or boundaries change.
Driver SHA256 values remain mandatory provenance. A/B runs and measurements
within a calibration must use identical drivers. Untagged recordings require
the same driver digest except for the reviewed original L4 calibration.
`reference.hardware` retains the recorded `gpu.csv` text, including the NVIDIA
driver version, as provenance for the accepted measurements. A later driver
update on the same GPU model keeps the existing calibration.
Keep the accepted baseline outside the measurement output directory.

The checked-in L4 performance baseline combines three complete measurements
from [Buildkite build 124](https://buildkite.com/vllm/vllm-gr/builds/124) and
the complete measurement from
[build 129](https://buildkite.com/vllm/vllm-gr/builds/129).
Each reference metric is the arithmetic mean of that metric across the four
runs. In particular, reference p50 and p90 are averages of the per-run
percentiles, rather than percentiles of pooled samples. All four measurements
were recorded on vLLM 0.30.0 with ModelRunner V1. The gate compares
ModelRunner V2 runs against this calibration until a new calibration replaces it.

| Batch size | Mean reference (ms) | p50 reference (ms) | p90 reference (ms) |
| --- | ---: | ---: | ---: |
| 1 | 97.257418 | 96.961540 | 99.149592 |
| 2 | 172.837519 | 172.674549 | 175.067753 |
| 4 | 333.370514 | 333.285773 | 335.910447 |

The calibration review considered changes in both directions. Across these
nine metrics, observed run-to-reference changes span -3.1347% to +2.5728%.
The +3% regression limit leaves about 0.43 percentage points of headroom above
the largest observed increase. Test execution retains the existing rule:
only an excessive latency increase fails, and latency decreases remain valid
improvements. These four measurements do not establish a confidence interval
or prove that all differences are random noise.

Baseline schema 2 retains all four original measurements, including each
run's twenty samples per batch size, under `calibration.measurements`.
The reader recomputes each run's statistics and their arithmetic means,
rejecting inconsistent references or workloads. Aggregate references do not
contain synthetic timing samples. Source commits and job IDs are recorded
under `source.calibration_runs`. A CI-generated candidate records the build
and leaves the artifact ID, URL and SHA256 null until the promotion change
fills them.
The report's `baseline_commits` lists all measured commits; `baseline_commit`
is the first measurement's provenance anchor. Neither is a version-equality
gate. Reference CV is the average within-run CV.

After reviewing at least three complete measurements for the same hardware
and workload, use `make_calibrated_baseline()` in
`tests/e2e/beam_performance_gate.py` to generate an accepted calibration.
Legacy schema 1 baselines remain supported with a +3% latency limit.
All four recorded measurements pass the calibrated comparison. This is
artifact re-evaluation, not a fresh GPU run or a claim that the original
failed jobs passed. A normal test run saves its result before failing if
the accepted baseline is missing and never updates that baseline.

Run the same test locally in a prepared CUDA environment with access to the
OpenOneRec dataset and pinned model:

```bash
V1_PERF_OUTPUT_DIR=v1_performance_results \
  pytest --run-slow -sv tests/e2e/test_beam_v1_performance_gpu.py
```

The JSON stores timing samples, statistics, workload fingerprints, source
commit, GPU identity and runtime provenance. It contains no constraint
tensor payload. Keep baseline measurements specific to their recorded
hardware and workload; an incompatible reference fails the comparison.

### Ascend Beam latency

The [NPU Beam Search Performance Test](../../../.buildkite/test-npu-ready.yml)
runs the [L4 latency test](../../../tests/e2e/test_beam_search_performance_npu.py)
on one Ascend device. It uses the CUDA test's pinned OneRec-1.7B revision,
fixed prompt and video constraints. The video Parquet supplies the constraint
catalog. Each request uses the text from
`tests/resources/single_one_rec_prompt.txt` with a request index, truncated
or padded to 1,024 tokens including the SID begin token. The test checks the
ordered token IDs and normalized constraint digest against the shared workload.

Each batch size (1, 2 and 4) starts a fresh engine process because Ascend
captures an exact Decode batch size. The driver sets `beam_batch_sizes` to
that single batch size. The test requires the native
`vllm_gr.platforms.npu.platform.AscendPlatform` and
`vllm_gr.platforms.npu.model_runner.AscendModelRunner` on every worker, runs
native Prefill and captures xLLM Decode at the requested batch size and beam
width 128. Prefix caching and chunked prefill are disabled. After ten
warmups, each case times twenty calls to the same offline Beam measurement
function as CUDA. Timing includes output materialization and synchronization.
Three generated SID steps require two Decode replays per call. Each worker
must report exactly 40 FULL Decode replays, zero Decode fallbacks and exactly
one captured Decode shape, `(batch_size, 128)`, between the two counter
snapshots.

Each saved run records the native platform identity, runner class, NPU device
and native V2 check for every worker in `runtime.worker_identities`. The gate
requires `runtime.platform` to be the native Ascend platform, every runner
class to be the native Ascend ModelRunner V2, and the identities to match
`runtime.runner_classes` and `runtime.runner`. The gate verifies
both the expected and observed replay counts against the workload. Each run's
hardware label must match its device model and CANN version. A newer CANN
version can reuse the baseline for the same device model.

#### Check for a regression

When the accepted baseline has a profile for the measured device, the first
run compares against its entry in
[`tests/baseline/beam_search_performance_npu.json`](../../../tests/baseline/beam_search_performance_npu.json).
The gate uses the same nine latency checks as CUDA. For each batch size,
mean, p50 and p90 must each stay within +3% of the reference. Equality
passes. CV is diagnostic only. An invalid or incompatible profile fails the
comparison. The CUDA reference supplies workload identity only.

The schema version 2 baseline starts with an empty `hardware_baselines`
object. When a device has no profile, the test collects four calibration
runs and publishes the candidate
without reading or scoring a profile. The result records
`"mode": "calibration"`. This lets an unprofiled device such as Ascend910B3
produce measurements on the shared a2b3 queue without failing before review.
Before calibration, the gate validates every stored profile as a native
Ascend calibrated profile and requires each `hardware_baselines` key to match
its `reference.runtime.device`. An empty schema version 2 object is accepted
as calibration-only. A missing, unreadable, invalid or mismatched baseline
fails comparison after the candidate is saved.

Run the job in a fresh output directory on one Ascend device.
`V1_PERF_BASELINE_FILE` can select a separate reference outside that directory.

```bash
VLLM_GR_TARGET_DEVICE=npu VLLM_PLUGINS=vllm_gr,vllm_gr_ascend \
  PERF_OUTPUT_DIR=performance_results_npu \
  python -m pytest --run-slow --strict-test-levels -sv -m 'l4 and npu_test' \
  tests/e2e/test_beam_search_performance_npu.py
```

#### Compare two Ascend versions offline

Use independent directories for each version, input length and graph mode.
Run each pair on the same physical NPU with the same CANN version, environment
settings, model files and catalog. Use identical copies of
`tests/e2e/run_beam_performance_npu.py` and
`benchmarks/beam_search/measure_latency.py` in both checkouts. Record the
source commits and device assignment alongside the results. A local model
directory is supported for this comparison.

Run the following in each checkout, setting `MODEL`, `TRIPLES` and a fresh
`OUT` first. Use `PROFILE=full` for one exact aggregate Prefill bucket per
batch or `PROFILE=decode` for native Prefill. Both require xLLM FULL Decode.

```bash
set -e
export VLLM_GR_TARGET_DEVICE=npu VLLM_ENABLE_V1_MULTIPROCESSING=0
export VLLM_PLUGINS=vllm_gr_ascend,vllm_gr
unset VLLM_USE_V2_MODEL_RUNNER
mkdir "$OUT"
python -m benchmarks.beam_search.measure_latency prepare \
  --model "$MODEL" --triples "$TRIPLES" \
  --prompt tests/resources/single_one_rec_prompt.txt --output-dir "$OUT" \
  --input-len 1024 --max-model-len 8192 --beam-width 128 \
  --generated-steps 3 --warmup-runs 10 --measured-runs 20
for b in 1 2 4; do
  python -m tests.e2e.run_beam_performance_npu \
    "$OUT/setup.json" "$b" "$OUT/b$b" --profile "$PROFILE"
done
```

For a longer full-graph run, change the two length arguments to
`--input-len 10240 --max-model-len 10368`. The driver increases the batched
token budget to fit an unchunked batch. B4 needs space for 40,960 prompt tokens.

Compare the two completed directories with the current checkout.

```bash
python -m tests.e2e.compare_beam_performance_npu reference candidate --output report.json
```

Standalone measurements use in-process EngineCore by default and reject
explicit multiprocessing so allocator peaks include the model. The worker
device UUID must match across batches and both runs. Recordings validate
and retain the raw artifact and tokenizer digests within each run. Across
versions the comparator checks the normalized table contents, ordered
prompt IDs, model, driver, runtime and graph settings. It ignores changes
limited to tokenizer metadata. It counts replays between the snapshots taken
after warmup and after measurement. Full mode requires 20 Prefill replays
per worker and decode mode requires zero. Both require 40 Decode replays
and no Decode fallback. Incompatible or incomplete runs stop the comparison.
An increase above 3% in any mean, p50 or p90 writes the report and returns
a nonzero exit code. Repeat flagged cases in reverse order to check for
run-to-run variation. Peak allocated and reserved bytes describe the PyTorch
NPU allocator during the measurement window, including live weights and KV.
They do not measure total device memory. Standalone reports cannot replace
a reviewed Ready baseline.

#### Review the current PR's measurements

The job saves the first measurement and, in comparison mode, its comparison
in `result_*.json` before collecting three additional runs on the same
checkout. The later runs do not change the verdict. Buildkite publishes the
following artifacts under `performance_results_npu/`.

| Artifact | Contents |
| --- | --- |
| `result_*.json` | First run, nine comparisons or an error, and any later measurement failure |
| `beam_search_performance_npu.json` | Schema 2 candidate with four complete runs and their per-metric arithmetic means |
| `run-*/result.json` | Validated samples, statistics, runtime and Decode replay evidence for each run |
| `run-*/b*/measurement.json` and worker logs | Per-batch samples and graph counter snapshots |

The test checks that the output directory is empty before writing or deleting
anything, so a rejected rerun preserves the previous candidate and results.
For a profiled device, a regression or an unavailable baseline still fails the
job after it saves the candidate. Calibration mode does not score latency and
fails only for an invalid measurement or an incomplete candidate. An
incomplete run prevents publication of the candidate.
Review the measured device, CANN version, worker classes, workload digests,
replay counts and timing variation before accepting an update. Each entry in
`source.calibration_runs` records the path and SHA256 of its run's JSON file.

The calibration candidate has top-level `schema_version`, `reference`,
`calibration` and `source`; it is not itself the checked-in baseline layout.
To propose an update for the same device, place the reviewed candidate
document under `hardware_baselines` keyed by its exact
`reference.runtime.device`, keep top-level `schema_version: 2`, and preserve
existing entries for other devices. This wrapper is required even for a
single device:

```python
baseline = {
    "schema_version": 2,
    "hardware_baselines": {
        **existing_hardware_baselines,
        candidate["reference"]["runtime"]["device"]: candidate,
    },
}
```

Write the result to `tests/baseline/beam_search_performance_npu.json`; the job
never writes to that path. The previous vendor-runner profile was removed, so
this change includes no native hardware calibration result; run the NPU Ready
job in a fresh output directory to produce the first native candidate. The
committed baseline records the combined driver SHA256 in
`settings.benchmark_driver_sha256`. Host tests check that the NPU measurement
records both drivers and preserves the shared workload and timing protocol. Later candidates record Buildkite build, job and
artifact provenance in `source.calibration_runs`. A different device,
including Ascend910B3, requires its own measurements. For multiple devices,
keep each reviewed candidate under its exact `runtime.device` key in
`hardware_baselines` with top-level `schema_version: 2`.

The nightly offline matrix measures a different workload with prefix
caching. Its dashboard results and the Video-100 limits cannot supply
the fixed latency reference.

### GPU five-task Recall

The CUDA runner evaluates OneRec-1.7B with ModelRunner V2, batch size 4,
beam width 128, and 1,000 fixed samples per task. Video, ad, label_cond, and
interactive use SID-to-PID mapping. Product uses SID-to-IID.

The historical calibration used vLLM 0.30 ModelRunner V1. The current gate
uses the same five tasks and fixed inputs and checks actual native
ModelRunner V2 FULL replay for every batch of four.

The L4 Ready lane passes `V1_RECALL_PREFILL_TOKEN_BUCKETS="12288 16384 22808"`
to bound the ModelRunner V2 capture plan. The runtime also adds its short bucket and
clamps the requested sizes to each group's scheduler budget. The comparison
checks the requested override and the calibrated input identities.

CI checks SID Recall@32 for each task against the
[calibrated baseline](../../../tests/baseline/beam_v1_recall.json).
A first result below a task's floor triggers two fresh runs. The Recall check
fails when the same task is below its floor in all three runs. Equality passes.
PID Recall is diagnostic. Input identity, graph capture, and batch-size-4
replay are separate blocking checks.

The baseline file stores per-model calibrations in `hardware_baselines`,
currently `NVIDIA A100-PCIE-40GB` and `NVIDIA L4`. The benchmark records
`torch.cuda.get_device_name(0)` in `runtime_provenance.accelerator`; the
comparator uses that measured model name to select the reference, ignoring
only letter case and surrounding whitespace. It never selects by host or Pod
identity. The JSON and text reports record `baseline_hardware`. A model with
no configured reference fails explicitly instead of using another GPU's
calibration. Legacy single-model files are accepted only for their recorded GPU.

Each hardware profile retains its own commit, runtime, raw input digests,
calibration measurements and source artifacts. Fixed input identities and
request settings are shared where they agree. The A100 profile preserves the
original calibration values and GitHub Actions artifact provenance. The L4
profile records four complete five-task measurements: three separate attempts
of Buildkite build 125 and the single completed attempt of build 129.
Its `source_ci.calibration_runs` identifies each attempt and its artifacts.
All four measurements have identical SID and PID Recall@32 on every task,
so including the fourth measurement leaves the numeric floors unchanged.
Each task's SID floor defaults to the minimum of the selected profile's
recorded values. A hardware profile can specify an explicit floor for a task
in `sid_recall32_floor_overrides`. Calibration requires at least three actual
measurements. The gate uses the effective floor for the screening run and both
confirmation runs.

Recall compares ordered input token hashes, including SID boundary token IDs,
and a normalized digest of the constraint metadata and tensor payload. The
constraint digest excludes the embedded tokenizer digest. Whole-file and
tokenizer digests are checked when reading the generated artifact and remain
in result metadata; they do not need to match across baseline environments.
Changing actual prompt tokens, their order, SID boundaries or constraint
contents still fails input validation. Results without the workload digests
must be regenerated before comparison.

#### Reproduce the CUDA gate

The checked-in baseline records the model revision, dataset and artifact
identities, runtime versions and each GPU model's calibration measurements.
Reproduce the check with the recorded runtime, pinned snapshot and prepared
data on CUDA.

```bash
V1_RECALL_OUTPUT_DIR=v1_recall_results \
  pytest --run-slow -sv tests/e2e/test_beam_search_recall_gpu.py
```

The pytest case prepares the pinned model and constraints, starts each task
group in a fresh Python process, retains its logs and timings, and writes the
comparison reports before asserting the gate result. A below-floor screening
run triggers two fresh confirmation runs. `V1_RECALL_REPEATS` can explicitly
request at least three runs. `V1_RECALL_BASELINE_FILE` overrides the accepted
baseline path; the default is `tests/baseline/beam_v1_recall.json`.

Historical calibration count does not control test repetitions. The build 129
Decode job completed one screening run: `repeat_count=1`,
`confirmation_required=false`, no suspected tasks and no baseline failures.
Its measured run took 1,343 seconds (22 min 23 s), including two fresh engine
groups; the whole CI job took about 23 min 51 s. Five-task inference consumed
about 756 seconds, surrounding task work about 23 seconds, and remaining
engine/constraint/graph setup and group overhead about 564 seconds. The other
88 seconds were outside the measured run. These setup differences are timing
residuals, not separately measured component costs. Updating the calibration
does not shorten this already successful single run; confirmation would add
two more complete runs only after a below-floor result.

### Ascend five-task Recall

The [NPU Ready job](../../../.buildkite/test-npu-ready.yml) runs an L4
[pytest case](../../../tests/e2e/test_beam_search_recall_npu.py) on one Ascend
device. Every worker must run the vendor ModelRunner V2 on NPU.

The two platforms share the pinned OneRec-1.7B snapshot, task groups,
constraint conversion, scoring, and confirmation policy. For video, ad,
product and label_cond, sample 1,000 original row IDs per test Parquet
without replacement using pandas `random_state=42`. The interactive split
has exactly 1,000 rows, so it keeps source order. The shared workload
fixes the ordered IDs, source hashes,
ordered prompt tokens, SID boundaries, constraint contents and truncation.
Use B=4, beam width 128, temperature 0.6 and three SID steps. Each run
processes 5,000 requests in 1,250 batches.

On Ascend, round scheduler capacity up to a multiple of 128 without changing
the prompts. Use native Prefill with GR Prefill capture disabled. The xLLM
Decode path must capture (4, 128). For each task, measure counter deltas
around the 250 full batches. Each worker must report exactly 500 FULL Decode
replays and zero Decode fallbacks. CUDA keeps its separate FULL Prefill check.

#### Establish the first device reference

Use a fresh output directory. The Ready job explicitly requests calibration
until a reviewed Ascend profile is available.

```bash
V1_RECALL_NPU_CALIBRATE=1 V1_RECALL_OUTPUT_DIR=v1_recall_results_npu \
  python -m pytest --run-slow --strict-test-levels -sv -m 'l4 and npu_test' \
  tests/e2e/test_beam_search_recall_npu.py
```

Calibration runs all tasks three times in fresh processes, rejects invalid
inputs, missing replay evidence and zero SID hits per task, and writes
`b4_baseline_candidate.json`. This mode has no historical SID floor.
Review each task's measurements together with the commit, actual device,
runner classes, input digests, group logs and Buildkite artifacts. Keep
the raw evidence with the calibration provenance. Never substitute the
Video-100 thresholds or a CUDA model profile.

Commit the reviewed candidate as `tests/baseline/beam_v1_recall_npu.json`
and remove `V1_RECALL_NPU_CALIBRATE` from NPU Ready in the same change.
Run the command again without that variable in a fresh output directory.
The gate requires a baseline for the measured device. A first result
below its task floor triggers two complete confirmation runs. Equality
passes. Three misses on the same task fail. Inspect `b4_repeat_summary.json`
and `b4_repeat_summary.md` for the decision. The job never updates the
accepted file.

### OneRec Video-100

<a id="npu-video-100"></a>

The [Video-100 test](../../../tests/e2e/test_onerec_video_benchmark.py) evaluates
100 video prompts offline and over HTTP at beam width 128. Both measurements
must meet the pass@1, pass@32, and recall@32 floors in the
[Video-100 baseline](../../../tests/baseline/onerec_video_benchmark.json). Equality passes.
An accuracy result below a blocking threshold fails the pytest case.

#### Ascend sampler warmup policy

The Ascend Video-100 gate uses `gr.beam_only: true` for both offline and HTTP
engines. The HTTP warmup, latency, and accuracy requests all use GR Beam.
The OneRec [public API and graph-shape tests](../../../tests/e2e/test_onerec_public_api_npu.py)
and [session tests](../../../tests/e2e/test_onerec_sessions_npu.py) use the same
mode. These engines skip the native sampler profile during Worker startup
and retain GR Beam warmup and automatic KV graph-memory profiling.

The [dynamic Beam graph test](../../../tests/e2e/test_dynamic_beam_npu.py)
checks eager and graph execution at different widths. Native Ascend accepts
Beam requests only. The scheduler rejects ordinary generation before it
reaches the Worker.

#### Accuracy and performance

CUDA uses single-request graph captures with Prefill token buckets
`[1024, 2048, 4096, 8192]` for both offline batch size 1 and HTTP concurrency 1.
This bounds graph capture memory on L4 while covering the offline context limit.

The default floors were calibrated using L20 and A100 measurements after
the parent-score correction in `0f5018516f82`. The baseline also defines
board-specific Ascend accuracy overrides. Online request failures are
blocking; performance thresholds are advisory. For non-streaming Beam
Completions, reported TTFT measures time to the complete response; TPOT
does not measure individual Decode steps. The test log records the
thresholds used for each measured metric.

The L4 accuracy floors and performance limits use three complete Video-100 measurements at commit
`b8504706d3695591fd5718d989dc87699406d198` from Buildkite builds
[133](https://buildkite.com/vllm/vllm-gr/builds/133#01a23f78-1f3d-4753-9103-b6e907cef23f),
[134](https://buildkite.com/vllm/vllm-gr/builds/134#01a23f92-c84c-4758-8806-ce1db4855176)
and [135](https://buildkite.com/vllm/vllm-gr/builds/135#01a23f9d-e145-4d22-aef6-4e407cf678be).
Each run evaluated 100 prompts offline and 100 over HTTP; serving latency used
ten measured requests after five warmups, with concurrency 1 and request rate
0.5/s. The offline elapsed mean was 51.682 seconds (50.906-52.569), the online
mean was 30.740 seconds (30.501-30.904), and the mean of the three per-run P99
response latencies was 364.42 ms (343.94-403.28). The L4 limits are 60 seconds
offline, 35 seconds online and 450 ms P99: approximately 10% above the observed
maxima, rounded upward. They remain advisory and do not establish a statistical
confidence bound.

The L4 accuracy gate requires Pass@1 >= 0.12, Pass@32 >= 0.30 and
SID Recall@32 >= 0.04315079365079367. Equality passes. The Recall floor
matches the L4 offline result for PR #1044, 0.1 percentage points below
the original calibration minimum of 0.04415079365079366.

The original calibration recorded offline means of 0.12666666666666668,
0.3033333333333333 and 0.0441878306878307 for Pass@1, Pass@32 and
Recall@32 respectively. The corresponding online means were 0.13, 0.30
and 0.04415079365079366.

The CUDA and NPU nightly pipelines run this test for main-branch builds with
`NIGHTLY=1` and non-draft main-target PRs labeled `nightly-test`.

The test loads `benchmark_data` from the gated `OpenOneRec/OpenOneRec-RecIF`
dataset through the Hugging Face cache (`HF_HUB_CACHE`, or `$HF_HOME/hub`
by default). It uses an available Hugging Face token without requiring one
when the requested data is already cached. Set `HF_HUB_OFFLINE=1` before
starting pytest to use only cached files; the model and dataset must both
be available locally. Downloads of uncached gated files require a token
with access to the dataset.

To use an existing dataset directory, set `VLLM_GR_ONEREC_DATASET_DIR`
to the parent of `benchmark_data`. Video-100, Beam latency and Recall tests
share this helper and skip dataset downloads when this path is set.

On a prepared CUDA runner with the model available, run:

```bash
pytest -sv --run-slow --strict-test-levels \
  -m 'l4 and gpu_test' tests/e2e/test_onerec_video_benchmark.py
```

On a prepared Ascend runner, run:

```bash
python -m pytest -sv --run-slow --strict-test-levels \
  -m 'l4 and npu_test' tests/e2e/test_onerec_video_benchmark.py
```

## Changing a policy

Update the policy, resolver and corresponding tests together when their
contract changes. For a threshold change, review the policy diff alongside
the resolver's effective settings. For a new
baseline, record its calibration revision, input identities and raw results.

When comparing performance or Recall, record both code revisions, imported
package, runtime versions, device, model/tokenizer/catalog, inputs, batch and
beam sizes, runner, graph settings, commands, and raw output locations. Hold
the workload constant and report latency, graph replay and Recall separately.
Use [benchmark setup](../../benchmarking/README.md) for data preparation.

## Review a baseline change

For PRs changing `tests/baseline/`, the **Baseline review** workflow writes
an advisory GitHub Actions job summary. It compares the PR base and merge
checkout using the checkout's gate code. No GPU job is started and no
acceptance threshold or blocking check is changed.

The default report replays the proposed JSON's recorded calibration data
against both policies. This shows the effect of changing the baseline on
those samples. It is in-sample evidence and cannot establish the performance
or accuracy of the PR revision. Provide independent results for acceptance.
The report adds precision when rounding would make different limits or
measurements in a row look identical.

- Beam latency shows the maximum allowed milliseconds per batch and metric
  for each recorded run. The existing comparator makes both decisions.
  Historical replay uses the selected device's schema. Schema 1 replays only
  its reference run, even if it inherits calibration data. Schema 2 replays
  each calibration measurement.
- OneRec shows each task's effective SID floor and the first three
  observations in order. When these runs span commits, the report identifies
  each source by calibration run number. Later samples can affect the floor
  but are not replayed. A first miss with fewer than three observations
  stays pending. A confirmed failure becoming a pass is highlighted.
  Both profiles need valid PID references for diagnostics. Only SID is gated.
- Review added or removed files and devices, unsupported baselines and
  incomplete or incompatible results manually. For changes to model, inputs,
  engine settings or hardware, include the reason and matched recalibration
  artifacts. Do not infer a performance improvement from a threshold change.

From the repository root with pytest installed, use the merge base and
committed HEAD to reproduce the summary. To use fresh CUDA Ready results,
supply the exact latency result file or the Recall output directory.
Set the completed repeat count and the actual bucket grid for Recall.
For `--recall-dir`, every task in every run must report `native_v2` graph
statistics and the commit in the recording directory's `commit.txt`.
That commit can differ from both baseline revisions.
For 1,000 samples at batch size 4, the recorded batch histogram must show
exactly 250 batches of four. Each worker needs a matching runner profile,
FULL capture buckets and at least one B=4 capture. The requested grid may
include buckets above the effective token budget, but every captured shape
must fit within it. The expected and observed replay counts must both equal
250 times the number of workers.
Historical calibration replay does not require V2 recordings.

```bash
base=$(git merge-base origin/main HEAD)
python -m tools.ci.review_baselines --base "$base"
python -m tools.ci.review_baselines --base "$base" \
  --latency-result "$LATENCY_RESULT_JSON" \
  --recall-dir v1_recall_results --repeats 3 \
  --prefill-bucket-grid 12288,16384,22808
```

## Local validation

```bash
python tools/ci/resolve_benchmark_policy.py \
  --policy-file .github/benchmark-gate.yaml --validate-only
python -m pytest -q tests/benchmarks/open_one_rec/test_benchmark_policy_cli.py \
  tests/benchmarks/open_one_rec/test_benchmark_branch_policy.py \
  tests/benchmarks/open_one_rec/test_benchmark_metrics.py \
  tests/ci/test_ready_label_ci.py tests/buildkite/test_buildkite_pipelines.py \
  tests/benchmarks/test_performance_baseline.py \
  tests/benchmarks/beam_search/test_performance_npu.py \
  tests/helpers/test_baseline.py
```

The resolver also accepts `--github-env` for shell consumers and
`--github-output` for GitHub Actions. Both use the same validated values.
The explicit `--bootstrap-strict` CLI option remains available for existing
standalone callers; CI does not select it automatically.

Independent runners should load the policy and resolver from the same
checkout they test and record the revision and effective settings.
