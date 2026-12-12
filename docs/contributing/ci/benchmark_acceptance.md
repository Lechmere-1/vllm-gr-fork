# OneRec benchmark acceptance

<a id="benchmark-acceptance"></a>

See [pull request checks](pr_merge_loop.md#pull-request-ci) for the CI review
workflow.

| Workload | When it runs | What it checks |
| --- | --- | --- |
| [Beam latency](#fixed-performance-baseline) | Buildkite CUDA Ready | Fixed JSON baseline for offline mean, p50 and p90 latency |
| [OneRec five-task Recall](#gpu-five-task-recall) | Buildkite CUDA Ready | Per-task SID Recall@32, input identity and graph replay |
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
once on the current checkout. This uses the pinned OneRec-1.7B revision,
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
The result remains available when the accepted baseline is missing or a
latency regression fails the test. After review, complete result files can
contribute to an accepted calibration; the comparator reads its `reference`
object. A single result remains supported as a legacy baseline.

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
Other raw benchmark files are local intermediates; Buildkite uploads only
the combined `result_*.json`. The test compares the run with
`tests/baseline/beam_v1_performance.json`, or the file specified by
`V1_PERF_BASELINE_FILE`. Each batch size's mean, p50 and p90 latency must be
within +3% of the reference.
Equality passes; a latency decrease does not fail the gate. CV is diagnostic only.
The GPU model (`runtime.device`), benchmark settings, benchmark driver digest,
prompt token IDs and normalized constraint workload must match the reference.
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
contain synthetic timing samples. Source commits, job IDs, artifact
URLs and SHA256 values are retained under `source.calibration_runs`.
The report's `baseline_commits` lists all measured commits; `baseline_commit`
is the first measurement's provenance anchor. Neither is a version-equality
gate. Reference CV is the average within-run CV.

After reviewing at least three complete measurements for the same hardware
and workload, use `make_calibrated_baseline()` in
`tests/e2e/test_beam_v1_performance_gpu.py` to generate an accepted calibration.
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

### GPU five-task Recall

The CUDA runner evaluates OneRec-1.7B with ModelRunner V2, batch size 4,
beam width 128, and 1,000 fixed samples per task. Video, ad, label_cond, and
interactive use SID-to-PID mapping. Product uses SID-to-IID.

The historical calibration used vLLM 0.30 ModelRunner V1. The 0.34 gate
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
  pytest --run-slow -sv tests/e2e/test_beam_v1_recall_gpu.py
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
issues ordinary `generate()` requests before and after Beam requests in
the same GR engine. The [engine sequence test](../../../tests/e2e/test_engine_sequence_npu.py)
uses ordinary generation in both GR and native engines. These tests keep
native sampler profiling and protect ordinary generation and graph isolation.

The sampler profile runs before the engine can accept requests. Deployments
that serve only Beam can set `gr.beam_only: true`. Deployments that accept
ordinary generation retain the default setting and its sampler peak-memory
measurement. Before making Beam-only the default, confirm that supported
OneRec callers no longer use ordinary generation, then review whether the
mixed-path tests are still needed. Removing tests alone leaves existing
callers able to submit ordinary requests.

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

## Local validation

```bash
python tools/ci/resolve_benchmark_policy.py \
  --policy-file .github/benchmark-gate.yaml --validate-only
python -m pytest -q tests/benchmarks/open_one_rec/test_benchmark_policy_cli.py \
  tests/benchmarks/open_one_rec/test_benchmark_branch_policy.py \
  tests/benchmarks/open_one_rec/test_benchmark_metrics.py \
  tests/ci/test_ready_label_ci.py tests/buildkite/test_buildkite_pipelines.py \
  tests/benchmarks/test_performance_baseline.py \
  tests/helpers/test_baseline.py
```

The resolver also accepts `--github-env` for shell consumers and
`--github-output` for GitHub Actions. Both use the same validated values.
The explicit `--bootstrap-strict` CLI option remains available for existing
standalone callers; CI does not select it automatically.

Independent runners should load the policy and resolver from the same
checkout they test and record the revision and effective settings.
