# OneRec benchmark acceptance

<a id="benchmark-acceptance"></a>

See [pull request checks](pr_merge_loop.md#pull-request-ci) for the CI review
workflow.

| Workload | When it runs | What it checks |
| --- | --- | --- |
| [CUDA Beam latency](#fixed-performance-baseline) | Buildkite CUDA Ready | Fixed JSON baseline for offline mean, p50 and p90 latency |
| [Ascend Beam latency](#ascend-beam-latency) | Buildkite NPU Ready | Ascend V2 Decode replay and hardware-specific calibration, followed by the same nine latency checks |
| [OneRec five-task Recall](#gpu-five-task-recall) | CUDA Ready, Merge and Nightly | Per-task SID Recall@32, input identity and graph replay |
| [OneRec full-split Recall](#weekly-full-split-recall) | Buildkite CUDA and NPU Weekly | Per-task SID and item Recall@32 in both catalog modes |
| [Ascend five-task Recall](#ascend-five-task-recall) | NPU Ready, Merge and Nightly | Fixed inputs, SID Recall@32 and Ascend V2 Decode replay |
| [OneRec Video-100](#npu-video-100) | Buildkite [CUDA](../../../.buildkite/test-cuda-nightly.yml) / [NPU](../../../.buildkite/test-npu-nightly.yml) nightly | Offline and HTTP accuracy and performance under the resolved policy |

Ready keeps a one-prompt offline/online parity check on each device.
The [PR labels](pr_merge_loop.md#recall-on-pull-requests) select disjoint
Recall datasets. File paths only affect the extra L3 integration tests
on Ready.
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
1/2/4, ten warmups and twenty measured calls per batch size. On NVIDIA L4
each pass runs **B=4, then B=2, then B=1** without a cooldown. This puts the
heaviest batch first to reduce its exposure to clock drift under sustained
load. Results retain the execution order in `settings.batch_sizes`. The L4
gate accepts the original 1/2/4 calibration, and all runs within a new
calibration must use the same order. Prefix caching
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

To collect H100 data, set `VLLM_GR_CALIBRATE_H100=1` on a separate Buildkite
build of the target commit. The optional `beam-h100-calibration` job runs
four passes on one H100 and uploads `beam_h100_calibration/beam_v1_performance.json`.
It skips comparison and can soft-fail. Check the job and artifact directly.
The required Ready job stays on L4 until a reviewed H100 profile is available.

After reviewing the four runs, update the matching device profile in
`tests/baseline/beam_v1_performance.json` in a separate change. For the first
H100 profile, put the existing L4 profile and the candidate under
`hardware_baselines`, keyed by their exact `reference.runtime.device` values.
Keep the top-level `schema_version` and the L4 profile used by NPU workload
preparation. Verify all nine latency rows for each profile before switching Ready.

Before editing the candidate, record its Buildkite artifact ID, URL and
SHA256 under `source.calibration_runs`. Set `source.comment_url` to the
review comment URL and update the reference table below in the same change.
The job never changes the accepted file. Each entry in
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
`V1_PERF_BASELINE_FILE`. The default limit is +3% for each of mean, p50 and p90.
On NVIDIA L4, the limits are +3% for B=1, +4% for B=2 and +5% for B=4.
Other devices retain +3% at every batch size.
The top-level `comparison.max_regression_percent` records the default.
Each comparison row records its effective `max_regression_percent`.
Equality passes; a latency decrease does not fail the gate. CV is diagnostic only.
The GPU model (`runtime.device`), benchmark settings, offline timing protocol,
prompt token IDs and normalized constraint workload must match the reference.
The offline protocol `beam-compact-decode-sync-v1` times compact Beam search,
token and score materialization, text decoding and accelerator synchronization.
Every candidate must produce its text before synchronization.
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
The original +3% limit left about 0.43 percentage points above the largest
observed increase. Later [L4 diagnostics](https://github.com/vllm-project/vllm-gr/pull/1337)
showed B=4 latency increasing as SM clocks fell under sustained load.
With B=4 first, the three first-run B=2 metrics in
[Build 892](https://buildkite.com/vllm/vllm-gr/builds/892#01a2c0a3-d7d4-4434-b901-d2744a478bb6)
rose by 3.42% to 3.63% relative to the same baseline. The higher limits
reduce sensitivity to variation but can also hide real regressions above
3% and up to 4% for B=2 or 5% for B=4.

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
Legacy schema 1 baselines use the same per-device and per-batch limits.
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
`vllm_ascend_native.platform.AscendPlatform` and
`vllm_ascend_native.worker.model_runner.AscendModelRunner` on every worker, runs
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

When reading a saved schema-2 reference, the gate also accepts the exact
platform and runner pair recorded by either previous native V2 layout.
Mixed identities fail. Live measurements and new candidates require the
current pair above.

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
`"mode": "calibration"`. An unprofiled device can produce measurements
on the shared A2 queue before a baseline has been reviewed.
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
source commits and device assignment alongside the results. The example
assumes that `MODEL` points to a local snapshot directory. For
`MODEL=OpenOneRec/OneRec-1.7B`, add
`--revision cc4d0b5b7294ecf75e40be1c77fa6b7d284bb84b` to the `prepare`
command in both checkouts.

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

For longer inputs, change the two length arguments to
`--input-len 10240 --max-model-len 10368`. Both profiles increase the batched
token budget to fit an unchunked batch and all Decode beams. B4 needs space
for 40,960 prompt tokens. For 64-token prompts at B4 with Beam 128, Decode
needs 512 slots while the full Prefill bucket stays at 256 tokens.

Compare the two completed directories with the current checkout.

```bash
python -m tests.e2e.compare_beam_performance_npu reference candidate --output report.json
```

Standalone measurements use in-process EngineCore by default and reject
explicit multiprocessing so allocator peaks include the model. The worker
device UUID must be nonzero and match across batches and both runs.
The standalone comparator accepts known native V2 platform and runner
pairs from before the class renames. Live Ready checks require the current
pair. Recordings validate
and retain the raw artifact and tokenizer digests within each run. Across
versions the comparator checks the normalized table contents, ordered
prompt IDs, resolved SID begin and end IDs, model, driver, runtime and graph
settings. Regenerate measurements that lack SID boundary IDs. The comparator
ignores changes limited to tokenizer metadata. It counts replays between the snapshots taken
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

Run the NPU Ready job in a fresh output directory to produce a candidate.
After review, write the result to `tests/baseline/beam_search_performance_npu.json`.
The job never writes to that path. The committed baseline records the combined
driver SHA256 in `settings.benchmark_driver_sha256`. Host tests check that the
NPU measurement records both drivers and preserves the shared workload and
timing protocol. Later candidates record Buildkite build, job and artifact
provenance in `source.calibration_runs`. Each device model requires its own
measurements. Keep each reviewed candidate under its exact `runtime.device` key in
`hardware_baselines` with top-level `schema_version: 2`.

The nightly offline matrix measures a different workload with prefix
caching. Its dashboard results and the Video-100 limits cannot supply
the fixed latency reference.

### GPU five-task Recall

The CUDA runner evaluates OneRec-1.7B with ModelRunner V2, batch size 4,
beam width 128, and 1,000 fixed samples per task. Video, ad, label_cond, and
interactive use SID-to-PID mapping. Product uses SID-to-IID.

The historical calibration used vLLM 0.30 ModelRunner V1. The current gate
covers those five tasks across three levels and checks actual native
ModelRunner V2 FULL replay for every batch of four.

The NVIDIA L4 job passes `V1_RECALL_PREFILL_TOKEN_BUCKETS="12288 16384 22808"`
to bound the ModelRunner V2 capture plan. The runtime also adds its short bucket and
clamps the requested sizes to each group's scheduler budget. The comparison
checks the requested override and the calibrated input identities.

CI checks SID Recall@32 for each task against the
[calibrated baseline](../../../tests/baseline/beam_v1_recall_gpu.json).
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

CUDA and Ascend use the same [ordered sample IDs](../../../tests/baseline/beam_v1_recall_sample_ids.json).
Each task lists 1,000 source rows in the original calibration order. Both gates
pass this file to the measurement process with `--sample-ids-file`. Each device
keeps its own accuracy floors, calibration data and engine settings.

For offline replay, keep the shared file beside any baseline that references
it through `sample_ids_file`. Each hardware profile must cover all five tasks
after inheriting shared fields. References using the shared file cannot also
set inline IDs. Earlier references with inline `sample_ids` remain self-contained.

The checked-in baseline records the model revision, dataset and artifact
identities, runtime versions and each GPU model's calibration measurements.
Reproduce the check with the recorded runtime, pinned snapshot and prepared
data on CUDA.

```bash
V1_RECALL_OUTPUT_DIR=v1_recall_results \
  pytest --run-slow --strict-test-levels -sv -m 'l2 and gpu_test' tests/e2e/test_beam_search_recall_gpu.py
```

Use `l3` for Merge or `l4` for Nightly. Omit `-m` to run all three levels locally.
The pytest case prepares the pinned model and constraints, starts each task
group in a fresh Python process, retains its logs and timings, and writes the
comparison reports before asserting the gate result. A below-floor screening
run triggers two fresh confirmation runs. `V1_RECALL_REPEATS` can explicitly
request at least three runs. `V1_RECALL_BASELINE_FILE` overrides the accepted
baseline path. The CUDA default is `tests/baseline/beam_v1_recall_gpu.json`.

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

#### Recall job layout

| Tier | Test level | Fixed samples per round | CUDA job | Ascend job |
| --- | --- | --- | --- | --- |
| Ready | L2 | `video`, 1,000 | [`l2-decode-benchmark`](../../../.buildkite/test-cuda-ready.yml) | [`l2-npu-decode-benchmark`](../../../.buildkite/test-npu-ready.yml) |
| Merge | L3 | `ad` and `product`, 1,000 each | [`l3-decode-benchmark`](../../../.buildkite/test-cuda-merge.yml) | [`l3-npu-decode-benchmark`](../../../.buildkite/test-npu-merge.yml) |
| Nightly | L4 | `label_cond` and `interactive`, 1,000 each | [`decode-benchmark`](../../../.buildkite/test-cuda-nightly.yml) | [`npu-decode-benchmark`](../../../.buildkite/test-npu-nightly.yml) |

Each job uses one device. The target is under 25 minutes per step, including
setup and both confirmation rounds. Keep the timeout at 90 minutes until
cold and warm runs with `V1_RECALL_REPEATS=3` meet the target and a recovered
first-round miss produces a final verdict. In [build #974](https://buildkite.com/vllm/vllm-gr/builds/974/list),
CUDA Ready took 10m 35s and all three CUDA steps took 44m 39s in total for
one round. At the observed Nightly inference times, three rounds would take
25m 49s before engine startup. Track aggregate device time alongside Ready
latency and record queue delay separately.

The job prepares only the required mappings. Merge runs
`ad` and then `product` in separate engines on that device. Nightly runs
both tasks in one engine. The SID-to-PID engine keeps the calibrated budget of
22,808 tokens on CUDA and 22,912 after Ascend alignment, even when a shorter
task runs alone. Product keeps its own 8,192-token budget. The test level L4
and the NVIDIA L4 device name are independent.

Each job measures once. If a task falls below its SID Recall@32 floor, the
same job repeats its tier twice with identical inputs. For example, a low
`ad` score repeats `ad` and `product` only. A task fails accuracy if its
score is below the floor in all three rounds. Execution errors, missing
results and invalid replay evidence fail the job immediately. The gate
validates each round before starting the next. All rounds and the final
verdict stay in one Buildkite step.

The job writes metrics, logs, `commit.txt`, `source_ci.json` and summaries
in `<V1_RECALL_OUTPUT_DIR>/<tier>/`. Download that directory with its
`runs/` subdirectory. To replay a CUDA Merge result locally, use the same
Prefill grid and the actual number of rounds.

```bash
V1_RECALL_PREFILL_TOKEN_BUCKETS="12288 16384 22808" \
  python -m benchmarks.beam_search.compare_recall_baseline \
  --device cuda --tier merge --result-dir v1_recall_results/merge --repeats 1
```

For Ascend, use `--device npu` and the matching directory under
`v1_recall_results_npu/`. Specify `--tier ready` or `--tier nightly` for the
other levels. Omit `--tier` only for an existing five-task
recording. The comparator checks the task set, commit and native V2 graph
statistics. Exit code 2 for a below-floor first round means two more rounds
are required.

#### Two-GPU CUDA Recall experiment

For a local Merge experiment, use two assigned GPUs of the same calibrated
model and a fresh output directory. Replace `5,2` with their allocated indices.
The first GPU runs ad and the second runs product. Each group starts with its own
empty prefix calibration cache and reuses it across repeats, including
confirmation runs. Both groups must finish before comparison or another
repeat. The replay checks and confirmation policy stay in effect.
Buildkite jobs and Ascend ignore this local opt-in.

```bash
(
  set -e
  export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=5,2
  CI_CUDA_MAPPING_FILE=$(mktemp)
  export CI_CUDA_MAPPING_FILE
  trap 'rm -f -- "$CI_CUDA_MAPPING_FILE"' EXIT
  python tools/ci/check_cuda_device_mapping.py --output "$CI_CUDA_MAPPING_FILE"
  export PYTHONPATH="$PWD/tools/ci${PYTHONPATH:+:$PYTHONPATH}"
  export V1_RECALL_GPU_MEMORY_UTILIZATION=0.7
  export V1_RECALL_PREFILL_TOKEN_BUCKETS="12288 16384 22808"
  V1_RECALL_PARALLEL_GROUPS=1 V1_RECALL_OUTPUT_DIR=v1_recall_parallel \
    python -m pytest --run-slow --strict-test-levels -sv -m 'l3 and gpu_test' tests/e2e/test_beam_search_recall_gpu.py
)
```

Compare against a serial run on one assigned GPU with the same revision,
inputs, runtime settings and cache conditions. Each CUDA repeat writes
`merge/runs/run-*/group_timing.json`. The sum of the two group durations in minutes
estimates active device-minutes. The allocated estimate charges the full
repeat wall time for one GPU in serial mode or two in parallel mode,
including idle time within the repeat. Measure queue and input setup
separately. Record differences in compilation cache warmth when comparing runs.

### Weekly full-split Recall

The [L5 CUDA pipeline](../../../.buildkite/test-cuda-weekly.yml) and the
[L5 NPU pipeline](../../../.buildkite/test-npu-weekly.yml) each evaluate all
130,259 test samples twice, with and without catalog constraints. Both use
Beam width 128, candidate width 128 and eager execution. Only the first 32
ranked sequences count toward Recall@32. Scores must be non-increasing across
all 128 sequences. In constrained mode, every SID must be well formed and
present in the catalog, including ranks 33 through 128. In unconstrained
mode, a malformed five-token SID or a missing token earns no SID or item
credit. The candidate keeps its rank, so rank 33 cannot move into the top 32.
Product uses IID and requires `answer_iid`. The other four tasks use PID
and require `answer_pid`. For a shared SID, select the most frequent item
after downsampling and break ties by the smallest numeric item ID.

Each platform runs three parallel single-device jobs. The Kubernetes
scheduler keeps concurrent jobs for the same platform and build on
different hosts. All three must pass. Each task runs in both catalog modes
on one job, with its own SID and item Recall@32 checks.

| Parallel job | Tasks | Samples per mode | Scores |
| --- | --- | ---: | ---: |
| 0 | `video` | 38,781 | 4 |
| 1 | `ad` (PID), `product` (IID) | 55,587 | 8 |
| 2 | `label_cond`, `interactive` | 35,891 | 8 |

The weekly steps set `V1_FULL_RECALL_SHARDED=1`. The gate validates the
[Buildkite job index and count](https://buildkite.com/docs/pipelines/best-practices/parallel-builds)
before downloading inputs. Each job saves its JSON before checking its
assigned scores against the device reference under `tests/baseline/`.
Buildkite collects the result and worker logs even if a score fails.
For each task, catalog mode and metric, compute the drop in percentage
points as `100 * (baseline - measured)`. Scores must be JSON numbers in
`[0, 1]`, and each baseline must be positive. Boolean values are invalid.
A drop of 0.1 percentage points or more in any score fails the job.
For a 5.00% baseline, 4.90% fails and 4.91% passes. A score equal to or
higher than its baseline always passes the score check.

| Device | Reference and result filename | Artifact directory |
| --- | --- | --- |
| CUDA | `beam_search_recall_accuracy_full_gpu.json` | `full_recall_results/shard-<index>/` |
| Ascend | `beam_search_recall_accuracy_full_npu.json` | `full_recall_results_npu/shard-<index>/` |

Each job has a 24-hour Buildkite timeout. The pipeline adds
60 minutes for startup when setting the Kubernetes Job deadline (90,000
seconds). The [per-job override](https://buildkite.com/docs/agent/self-hosted/agent-stack-k8s/long-running-jobs)
requires Agent Stack for Kubernetes 0.24.0 or later.

Local runs default to all five tasks on one device and write directly
to a fresh output directory. Full Recall and offline replay require Python
assertions. Unset `PYTHONOPTIMIZE` and omit `-O` and `-OO`. With an output
directory set, the L5 runner requires a CUDA or NPU target for execution
and fails if no tests match. Run the command for the available device.

```bash
VLLM_GR_TARGET_DEVICE=cuda V1_FULL_RECALL_OUTPUT_DIR="$(mktemp -d)" bash tools/ci/run_test_level.sh l5
VLLM_GR_TARGET_DEVICE=npu V1_FULL_RECALL_OUTPUT_DIR="$(mktemp -d)" bash tools/ci/run_test_level.sh l5
```

The gate exclusively locks the directory before checking for existing
results or logs and holds the lock through result validation. A competing
run or an existing artifact stops the gate before it downloads snapshots
or starts a worker. If a process is killed and leaves `.full-recall.lock`,
retry in a fresh directory to preserve the earlier run's files.

Weekly and sampled Recall use the same cached OneRec-1.7B snapshot
(`cc4d0b5b7294ecf75e40be1c77fa6b7d284bb84b`). The H20 and 910B4 calibrations
used `be2a2a5bb3bf913f0e72e3ab0d5385797d8b11a2`. Both revisions contain
identical weights, configuration and tokenizer files. Both platforms exclude the
model card, license, Git attributes and illustrations from downloads so
offline caches only need the model files. The weekly job rejects
model overrides that differ from the selected reference. It still loads the
full test splits at the dataset revision recorded in that reference.
Before starting any worker, each job checks its assigned Parquet files
against the per-task `source_sha256` values in the corresponding
sampled baseline, `beam_v1_recall_gpu.json` or `beam_v1_recall_npu.json`.
These hashes cover the complete files, including the answer labels, before
sampling.

When replaying a result, the CUDA check requires a nonempty CUDA version.
Ascend verifies the V2 workers and records the native worker identities,
device, Torch NPU and vLLM versions. A missing device reference stops
the job before inference. Neither platform falls back to the other.
Register the [NPU schedule](../../../.buildkite/schedules/weekly-npu-recall.json)
with `WEEKLY_NPU_RECALL=1` after validation on the target Ascend queue.
The NPU schedule requests one Ascend A2/B3 card per job at the same
weekly time as CUDA. A weekly run skips regular Merge and Nightly jobs. An NPU-only
run skips the CUDA image unless L1 parity or H100 calibration also needs
it. Neither platform updates its reference.

The [CUDA reference](../../../tests/baseline/beam_search_recall_accuracy_full_gpu.json)
and the
[Ascend reference](../../../tests/baseline/beam_search_recall_accuracy_full_npu.json)
retain their original scores for `video`, `ad` and `product`. The top-level
`runtime` and `vllm_gr_commit` describe those calibrations on H20-3e and
Ascend 910B4, respectively. The original Ascend run used 16 shards at
[50e460c](https://github.com/vllm-project/vllm-gr/commit/50e460c4ef3c6af731fa8ad532880fb00590d3e9).

For `label_cond` and `interactive`, both modes use the eight scores per
platform from shard 2 of Buildkite #1015 at merge commit `85205e4b`.
The [NVIDIA L4 job](https://buildkite.com/vllm/vllm-gr/builds/1015/canvas?jid=01a2ca5a-6833-4815-99c1-fdb38f0852b9&tab=output)
and [Ascend 910B3 job](https://buildkite.com/vllm/vllm-gr/builds/1015/canvas?jid=01a2ca60-58ee-4eea-8986-dcd725101929&tab=output)
each evaluated 34,891 `label_cond` prompts and 1,000 `interactive` prompts
per mode. Both jobs completed inference and failed the previous cutoffs
for unconstrained `interactive` SID and item Recall@32.

Both platforms use the same ordered prompts, catalogs, scoring rules and settings.
Before inference and during offline replay, Ascend checks the workload
and search settings against the CUDA reference. This check covers all five
tasks, including each task's sample count, item type and ordered prompt
digest, even when replaying a single shard. Scores and runtime checks
use the selected device's reference.
Each task records an ordered prompt digest. Each catalog records a
tokenizer-independent constraint digest and a separate digest of the
SID-to-item mapping used for scoring. Both modes hash the selected PID or
IID for every SID in numeric SID order. The mapping digests must match
across modes and agree with the shared workload, even when all scores are
within tolerance. Raw artifact and tokenizer digests stay in the result for
diagnostics and may differ across environments. Device runtime fields may
also differ from the corresponding calibration. A failure can reflect a GPU, NPU or
runtime change. Inspect the recorded device and settings before attributing
a difference to a code change.

Each weekly CUDA job uses `V1_RECALL_GPU_MEMORY_UTILIZATION=0.7` on `l4_1`.
The default outside this queue is 0.9, as in the H20 calibration. The job
records the effective memory fraction separately from the search settings.
It checks the resolved model length (40,960), batched token budget (65,536),
length penalty (1.0), dtype and entrypoint. Each completed task writes both
scores and elapsed wall time to its group log.

Before enabling the schedule, trigger a manual build on `main` with
`WEEKLY_GPU_RECALL=1` on `l4_1`. Check startup and peak memory for both
catalogs, confirm that all three jobs finish within 1,440 minutes and
inspect all 20 scores against the CUDA reference. Validate L4 memory
headroom, runtime and numeric agreement across all three shards.

After a successful L4 run, register the
[schedule payload](../../../.buildkite/schedules/weekly-gpu-recall.json)
once using the [Buildkite schedules API](https://buildkite.com/docs/apis/rest-api/pipeline-schedules#create-a-pipeline-schedule)
or configure the same values in Settings > Schedules. Buildkite stores
schedules outside the checkout. Use `30 23 * * 6 Asia/Shanghai` (Saturday at
23:30 Beijing time) with `WEEKLY_GPU_RECALL=1` on `main`. This selects the
weekly CUDA pipeline independently of Ready, Merge and Nightly.

To run both full-split checks on a non-draft PR targeting `main`, add
the `weekly-test` label. It selects both CI images and the CUDA and NPU
weekly pipelines without requiring either schedule flag.

### Ascend five-task Recall

Each [NPU Recall job](#recall-job-layout) runs the matching
[pytest case](../../../tests/e2e/test_beam_search_recall_npu.py) on one Ascend
device. The [worker checks](../../../benchmarks/beam_search/runtime_checks_npu.py)
require the native `AscendModelRunner` on every NPU worker.

The two platforms share the pinned OneRec-1.7B snapshot, task groups,
constraint conversion, scoring, and confirmation policy. Both gates read
the same ordered source rows. The original calibration sampled 1,000 rows
without replacement from each of video, ad, product and label_cond using
pandas `random_state=42`. The interactive split has exactly 1,000 rows
and retains source order. The shared workload also fixes source hashes,
ordered prompt tokens, SID boundaries, constraint contents and truncation.
Use B=4, beam width 128, temperature 0.6 and three SID steps. One round across all three levels
covers 5,000 requests in 1,250 batches per platform.

On Ascend, round scheduler capacity up to a multiple of 128 without changing
the prompts. Use native Prefill with GR Prefill capture disabled. The xLLM
Decode path must capture (4, 128). For each task, measure counter deltas
around the 250 full batches. Each worker must report exactly 500 FULL Decode
replays and zero Decode fallbacks. CUDA keeps its separate FULL Prefill check.

#### Ascend accuracy reference

Ready, Merge, Nightly, local pytest and offline replay with `--device npu`
use [`beam_v1_recall_npu.json`](../../../tests/baseline/beam_v1_recall_npu.json).
The comparator selects the profile for the measured accelerator. The file
covers `Ascend910B3`. A missing file or unrecognized model fails the gate.
CUDA continues to use [its own profiles](../../../tests/baseline/beam_v1_recall_gpu.json).

The Ascend SID Recall@32 floor for each task is the minimum of three full
measurements from [Buildkite #889](https://buildkite.com/vllm/vllm-gr/builds/889/list).
[Buildkite #974](https://buildkite.com/vllm/vllm-gr/builds/974/list) supplies the
reference scores and an independent replay across all three levels. The file
records job and artifact IDs for both builds. PID Recall@32 is diagnostic.
The confirmation rule is the [same on both platforms](#recall-job-layout).

The Ascend report also compares the median SID Recall@32 with the NVIDIA L4
floor on matching inputs. The JSON field `nvidia_l4_diagnostic` records the
floor and the signed difference in percentage points, including the L4
`label_cond` override. If the L4 reference is unavailable or the inputs
differ, the report marks the comparison unavailable. Only the measured
device's own baseline determines confirmation and failure.

Set `V1_RECALL_BASELINE_FILE` to compare against a compatible calibration
for the measured device. Tiered runs still take the scheduler budget from
the committed platform workload. Ascend checks the fixed inputs even with
a custom file.

To reproduce Nightly on Ascend, run the L4 test.

```bash
output=$(mktemp -d) &&
  env -u V1_RECALL_BASELINE_FILE -u V1_RECALL_REPEATS \
    -u VLLM_GR_TEST_MODEL -u V1_RECALL_MODEL_REVISION \
    VLLM_GR_TARGET_DEVICE=npu VLLM_PLUGINS=vllm_gr,vllm_gr_ascend \
    V1_RECALL_OUTPUT_DIR="$output" \
    python -m pytest --run-slow --strict-test-levels -sv -m 'l4 and npu_test' \
    tests/e2e/test_beam_search_recall_npu.py
```

Check `b4_repeat_summary.json` and `b4_repeat_summary.md` under `$output/nightly/`
for the selected reference, accelerator, per-task scores and verdict.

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
committed HEAD to reproduce the summary. To use fresh CUDA results,
supply the exact latency result file or the Recall directory for one recording.
To compare both policies on one tier, pair `--recall-dir` with `--recall-tier`
and choose `ready`, `merge` or `nightly`. Omit the tier for a five-task recording.
For a single policy, use the [tier replay command](#recall-job-layout).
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
  --recall-dir v1_recall_results/nightly --recall-tier nightly --repeats 1 \
  --prefill-bucket-grid 12288,16384,22808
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
