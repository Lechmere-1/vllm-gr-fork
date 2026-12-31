# Pull request checks

Use this guide to prepare a pull request and read its checks in GitHub.

## Pull request CI

For targeted reruns, see [running Buildkite jobs from a PR comment](comment_jobs.md).

Run the relevant [local tests](local_runner.md) or
[documentation checks](../pre_commit_setup.md#documentation-checks) before
marking the PR ready for review. Include the commands, outcomes and any
checks you could not run in the PR description.

GitHub shows the checks that apply to the target branch and changed files.
The [pre-commit workflow](../../../.github/workflows/pre-commit.yaml)
runs static checks on non-draft PRs without requiring a `ready` label.
It also checks documentation: Markdown, YAML, spelling, allowed characters,
filenames, line endings and whitespace. It checks all tracked files, including
documentation in mixed code changes. After the text checks, it builds the
complete site with `mkdocs build --strict`, so missing pages, broken internal
links and stale legacy redirect anchors fail the PR. These checks do not
require an accelerator. The
[wheel contents](../../../.github/workflows/wheel-contents.yml) and
[wheel build](../../../.github/workflows/build_wheel.yml) workflows have
their own triggers. Maintainers apply any required labels and arrange
hardware runs that need shared infrastructure.

[Buildkite](../../../.buildkite/pipeline.yml) checks the diff for PRs targeting
`main` before building CUDA or NPU CI images or uploading the `ready`,
`merge-test`, `nightly-test`, and [`weekly-test`](benchmark_acceptance.md#weekly-full-split-recall)
pipelines. A PR skips those steps if every
changed path is under `docs/`, ends in `.md`, or is the root `mkdocs.yml`.
Changes to `docs/design/runtime_patch_inventory.md` or
`docs/design/patch_inventory.yaml` use the usual Buildkite flow because the
CUDA `ready` pipeline checks both files for consistency.
Files under `docs/cli/patches/` also require CI because the images use them.
Both paths of a rename must qualify. GitHub still runs the applicable
documentation and static checks.

After a PR merges into `main`, Buildkite can also skip the CUDA and NPU
image builds and merge tests. For a push webhook, the selector checks the
first-parent diff locally. Only if it contains documentation changes alone
does the selector query GitHub's public repository activity to confirm that
the diff covers the entire PR merge. Mixed changes, direct pushes, missing
or ambiguous activity, and lookup failures keep the usual CI steps.
Scheduled builds, nightly runs on `main`, and manual rebuilds still run.

The CUDA and NPU `ready` pipelines each run a single L2 OneRec offline/online
parity case on their respective devices. Both start separate engines with
separate compile caches and compare ordered beam tokens and scores for one
prompt. The CUDA case uses constrained Beam Search with ModelRunner V2 and the
default capture batch sizes. The NPU case uses the native `AscendModelRunner`
with graph replay. This L2 smoke test catches disagreements between the two
paths. The [tiered Recall gate](#recall-on-pull-requests) measures
SID Recall@32 against fixed floors on a separate schedule. Broader OneRec integration
coverage runs in L3 Merge.

See the [CPU L1 comparison](l1_parity.md) for the optional paired test on main.

### CUDA image canary

Set `VLLM_GR_CUDA_CI_LAYERED=1` at the Buildkite build level to try
[the layered CUDA recipe](../../../docker/Dockerfile.ci.candidate).
The image builder, L4 jobs, CPU parity job and opt-in H100 calibration job
(`h100_1`) use `vllm-gr-<commit>-layered` for the trial. Leave the flag unset
for the original `vllm-gr-<commit>` image.
Both builds can use the same image repository, including on retries. NPU
builds ignore the flag.

On a fresh builder, check that both recipes install the same runtime and
provide the same FlashInfer kernels. With a warm cache, edit a GR source file
and check that the `cuda-deps` install stays cached while the wheel rebuilds.
A change to a CUDA requirement must invalidate the install. Compare selected
test IDs, skips, outcomes and benchmark evidence before promotion.

#### Shared BuildKit cache

The layered build starts without a remote cache. To try sharing one, provision
a separate registry repository and set `VLLM_GR_CUDA_CACHE_REPOSITORY` to its
untagged path at build level, for example `registry.example.org/gr/cuda-cache`.
Keep `VLLM_GR_CUDA_CI_LAYERED=1` for producers and consumers.

1. Enforce the boundary at the registry before enabling the trial. Give PR
   agents pull access to the cache and push access to the test image repository.
   Grant cache writes only to the protected `main` image job through a trusted
   agent identity. Keep that identity out of PR jobs, including forks. Verify
   that a PR identity cannot push a cache tag even with a modified build script.
2. On a push to `main`, the uploader resolves the CUDA base and serializes
   publishers with the same dependency key. The key covers the target platform,
   base digest, recipe (including Python and the wheel hash), ignore file,
   requirements and project metadata. The worker checks the key again. PRs,
   rebuilds and comment jobs can only import. Every build pushes its own
   commit-tagged image.
3. Check the `CUDA cache` JSON line in the image job. Compare the digest used
   for import with the publisher's export digest. Check `import_status`
   separately from `stages` because local hits can mask a failed registry
   import. For a cached step, `phases` spans the earliest start through the
   final completion, including download and extraction. Compare timestamps on
   a shared timeline because cache export and image push can overlap.
   Missing byte counters or export metadata appear as `null`. Use registry
   transfer logs when BuildKit omits byte counts.

If lookup fails the job builds from the checkout. A late cache blob read
failure triggers one cold retry. Cache export is best effort. To stop sharing,
unset `VLLM_GR_CUDA_CACHE_REPOSITORY`. Unset the layered flag to restore the
original CUDA build and cache namespace.

### Additional Ready tests for runtime changes

On a non-draft PR targeting `main` with the `ready` label, the
[Buildkite selector](../../../.buildkite/common/scripts/upload_pipeline.py)
uses the same PR diff as the documentation check to add L3 jobs. All
existing Ready tests still run.

| Changed code | Additional Ready coverage |
| --- | --- |
| Scheduler, engine, configuration, runtime initialization or shared Beam, worker, attention, operator or constraint code | Both jobs below |
| The public Beam API in `vllm_gr/entrypoints/llm.py`, requests and sessions under `vllm_gr/entrypoints/beam_search/`, or sampling parameters in `vllm_gr/sampling_params.py` | Both jobs below |
| CUDA worker, backend, operator, platform or Beam prefix calibration and policy | [OneRec scheduler](../../../.buildkite/test-cuda-merge.yml) on L4 |
| Ascend worker, backend, operator, platform or NPU build tools | [NPU E2E](../../../.buildkite/test-npu-merge.yml) on A2 |

For example, a change to `vllm_gr/v1/core/sched/scheduler_patch.py` selects
both jobs. A change under `vllm_gr/v1/worker/cuda/` selects only the extra
CUDA job. The selector considers both sides of a rename and combines
platforms across files. If Git cannot resolve the PR diff, Ready includes
both jobs. A path match alone cannot start device tests on an unlabeled PR.

When Merge runs, it supplies both L3 jobs. With `ready` and `nightly-test`
but no `merge-test`, [native NPU Nightly](../../../tools/ci/run_native_npu_tests.sh)
already covers the NPU L3 tests. Ready still adds the CUDA scheduler job
for CUDA or shared changes because CUDA Nightly omits it.

### Recall on pull requests

Each matching pipeline runs one [OneRec Recall@32](benchmark_acceptance.md#recall-job-layout)
job per platform. CUDA and Ascend use the same fixed rows and select
SID floors from their respective hardware calibrations.

| PR label | Test level | Datasets | Samples per platform per round |
| --- | --- | --- | ---: |
| `ready` | L2 | `video` | 1,000 |
| `merge-test` | L3 | `ad` and `product` | 2,000 |
| `nightly-test` | L4 | `label_cond` and `interactive` | 2,000 |

Labels select independent sets. For example, `ready` plus `merge-test` covers
three datasets on each device. A regular push to `main` selects Merge. A
scheduled build with `NIGHTLY=1` selects Nightly. Video-100 is a separate
Nightly benchmark.

For changes to Beam selection, constraints or scheduling that could affect
ranking across datasets, request all three labels before merging. Check that
Ready, Merge and Nightly passed on both platforms at the same PR head.
Ready and Merge alone omit `label_cond` and `interactive`. A scheduled
Nightly run on another commit cannot establish coverage for this revision.

The documentation-only exemption, PR authorization rules, additional L3
integration tests and Ready latency jobs still apply. The file diff only
affects the extra integration tests. It cannot change the Recall dataset list.

### Ready coverage experiment

Set `VLLM_GR_READY_SHADOW=1` to add an advisory Buildkite annotation for
webhook PR builds with only the `ready` label. The selector lists proposed
skips and their reasons. It always uploads the original steps, including
CPU L1 on the CUDA image and any additional L3 jobs. An annotation failure
does not block the upload.

Both sides of a rename and every other changed path must match the same
explicit `SHADOW_PATHS` allowlist. Unresolved diffs and unlisted paths
produce no proposed skips. Drafts, rebuilds, retries, combined labels and
nightly builds are outside the experiment. Compare the proposed job keys
with actual failures on the same revision before considering a routing change.

### Buildkite nightly tests

The [CUDA nightly](../../../.buildkite/test-cuda-nightly.yml) and
[NPU nightly](../../../.buildkite/test-npu-nightly.yml) pipelines run L4
device tests by directory, with separate jobs for full-model E2E tests.
CUDA tests that inspect the in-process engine run in a separate kernel job.
The E2E jobs upload JSON results from their pytest temporary directories.
The dedicated [NPU offline benchmark](../../../tests/e2e/test_npu_offline_benchmark.py)
job checks for a visible device before starting pytest. A missing runtime
or unavailable device fails the job. Local host runs can still skip the test.

Both pipelines run on `main` builds with `NIGHTLY=1`, or non-draft PRs
targeting `main` with the `nightly-test` label. Nightly uploads depend on
their corresponding CUDA or NPU CI image build. A Buildkite schedule must
set `NIGHTLY=1` to select these pipelines.

### CPU usage charts

CUDA and NPU test steps using `mirror_hardwares` sample CPU accounting in
their command container once per second. The pipeline uploader wraps the
original command with `.buildkite/common/scripts/monitor_cpu.py`; existing
artifact patterns and scoped Hugging Face credentials are preserved. Shell
commands use `BUILDKITE_SHELL`, or Buildkite's default `/bin/bash -e -c` when
unset, empty, or whitespace-only. The wrapper does not add `pipefail`; a custom
shell configuration may explicitly enable it. Command lists retain their order and fail-fast behavior.

Plotting dependencies are declared in `requirements/ci-cpu-monitor.txt` and
installed into the standalone `/opt/vllm-gr-cpu-monitor` virtual environment in
both CI images, using `/usr/bin/python3` to match the distro `python3-venv`
package. Its interpreter runs the collector in isolated mode (`-I`),
ignoring Python path overrides for monitoring, without activating that environment
or changing the test command's `PATH`. Plotting's NumPy dependency
therefore does not replace NumPy in the CUDA/NPU inference environment.

Each invocation creates `cpu-metrics/<BUILDKITE_JOB_ID>/run-<unique>/` and writes
`cpu.csv`, `cpu.png`, and
`summary.json`. The chart shows total, user, and system CPU cores used, plus
CPU throttling time per sample. One core means one CPU-second consumed per
wall-clock second (equivalent to 100% of one logical CPU). The summary includes
time-weighted average over all intervals, plus peak and sample P95 over complete
one-second sampling intervals, using the nearest-rank P95 definition. The final
partial interval is marked separately
in the CSV and chart. Jobs shorter than one sampling interval report null peak
and P95 values rather than treating the partial interval as a full sample.
These are container totals, including test workers and the small monitoring
overhead, rather than node totals.

Every 60 seconds, a separate publishing thread uploads a uniquely named PNG
and refreshes a collapsed, job-specific build annotation. Open the build's
Annotations tab to view the latest chart while tests run. The final chart, CSV, and summary
are available in the job's Artifacts after completion. Uploaded snapshot copies
are removed locally. After workers stop, the wrapper explicitly uploads the
completed CSVs and only the summary/charts successfully generated by that
finalization, prioritizing both CSVs and
the JSON summary before PNG files, with a separate shared
40-second final-upload budget. The pipeline adds no monitor artifact wildcards and preserves existing unrelated
artifact rules. For a comment build that loads this selector from `main` while the checkout still uses an
older monitor, a short shell tail uploads that monitor's legacy `cpu.csv`, `cpu.png` and
`summary.json` from `cpu-metrics/<BUILDKITE_JOB_ID>/` after the command, gated on the
checkout using a legacy monitor and bounded by one shared 30-second timeout so a stalled
agent cannot hold the job open. When the current monitor runs, the fallback is skipped so
stale fixed-name files are not selected. Paths are scoped to the current
job ID, so other attempts' files are not selected. The shell traps TERM/INT with a no-op
command rather than ignoring them, so cancellation during monitor startup stops the
monitor before the command launches while keeping the shell alive for monitor cleanup
and final uploads once the command is running.
Temporary snapshot copies are also removed after failed uploads;
remote snapshots remain available at the one-minute cadence. Upload or annotation
failures include captured diagnostics in the logs and do not change the test
result. Sampling continues independently while a snapshot is rendered or uploaded. If the publishing thread
or a sampler does not stop within the shutdown wait, final rendering, JSON
and PNG uploads are skipped to avoid concurrent writes. Each stopped sampler's
CSV can still be uploaded independently; files belonging to live samplers are
excluded. The most recent uploaded snapshot remains available.

Numeric summary tests run without matplotlib. PNG regression tests use the
isolated monitor interpreter when present, otherwise the test interpreter if
matplotlib is installed (and skip only the PNG case when neither is available).
For a dedicated local test environment, install `requirements/ci-cpu-monitor.txt`
and the pytest development dependencies before running `tests/buildkite`.

The collector supports visible cgroup v1 and v2 CPU accounting without elevated
container privileges. Mount selection prefers namespace roots over subgroup
bind mounts and does not depend on mountinfo ordering. A mount whose root is
above or beside the reported membership (for example the inherited `/..` root
or a sibling cgroup) is rejected rather than treated as the current cgroup. On hybrid hierarchies,
v2 is preferred over visible v1 accounting only when its `cgroup.controllers`
lists `cpu`; otherwise v1 accounting and throttling are used.
Missing accounting disables monitoring with a log message;
it does not produce a synthetic zero-usage chart. The current L4 CPU request of
10 cores is a scheduling request, not a CPU limit or a utilization denominator.

Collection covers command execution, not pod scheduling, image pulls, checkout,
or the separate Docker Buildx image builder. Normal failures and forwarded
termination signals retain the command exit status and attempt final rendering.
A forcibly killed pod or lost node may leave only the most recently uploaded
snapshot. Cluster-side monitoring is needed for complete pod lifecycle coverage.

### Container RAM charts

The same command wrapper samples the command container's memory cgroup every
second against monotonic deadlines from the start, including a starting
observation and a final observation for short commands. Wall-clock and elapsed
timestamps are captured at the same observation point, and a slow read skips
missed deadlines instead of shifting the schedule. The initial wall-clock
timestamp is captured with the initial reading, before the child starts. CPU and RAM collection are
independent: an unavailable controller
or failed sampler does not disable the other resource. This is container RAM
accounting, including charged caches and kernel memory where the kernel accounts
for them, excluding swap. It is not process RSS, host-wide memory or GPU VRAM.

RAM results share the invocation's `cpu-metrics/<BUILDKITE_JOB_ID>/run-<unique>/` directory:

| Artifact | Contents |
| --- | --- |
| `memory.csv` | Wall-clock Unix timestamps, elapsed seconds, RAM bytes, limit state, historical peak and raw cumulative event counters. |
| `memory.png` | Usage, the job's sampled peak, available limit and event changes during the command. |
| `summary.json` | Existing CPU fields plus a `memory` section with source cgroup, availability, peaks, event deltas and collection errors. |

The refresh schedule uses monotonic 60-second deadlines rather than waiting
another minute after each upload. CPU and RAM share a 40-second agent-call
budget per cycle; slow or failed calls can leave an annotation unchanged.
Rendering time is not bounded by that budget.

Every 60 seconds, RAM uses a separate collapsed job annotation and uniquely
named image snapshot. A final chart is published when collection and rendering
finish. Existing CPU charts, artifacts, command shell and signal/exit behavior
are preserved. Plotting and uploads do not hold sampling locks. CPU and RAM use separate
CSV locks, so a stalled RAM write or flush cannot block CPU sampling.
During a periodic refresh, waiting for a CSV lock is bounded by a share of the
remaining publication budget; a still-busy metric is skipped for that cycle
and retried on the next refresh. Finalization reads after the samplers stop.

The reader supports visible cgroup v1 and v2 memory controllers, including
separate v1 memory mounts and hybrid hosts. Optional fields can be absent on
older kernels. The limit state distinguishes a finite byte limit, unlimited
memory and an unavailable limit; this is the visible cgroup's local limit,
not a reconstruction of inaccessible ancestor limits. An unavailable field is
empty in CSV and null in JSON, rather than a synthetic zero.

`sampled_peak_bytes` is the maximum observed during the command window, including
the initial and final samples. One-second sampling can miss shorter spikes.
`kernel_peak_bytes`, when available, is the kernel's historical cgroup peak
since creation or an external reset. It is explicitly separate from the job
peak. The monitor never resets counters or writes cgroup controls.

Each refresh captures each CSV once, writes one combined summary, and passes
the captured data to both chart renderers. Rendering does not reread CSVs or
rewrite the summary.

Event summaries subtract the initial counter from the final counter. Missing
observations or decreasing counters make the affected job delta unavailable.
Final summaries also record `window_complete`: if the sampler could not write,
flush and close its final observation, all job-wide event deltas are null and
collection errors are retained. Incomplete CSV rows are excluded from
aggregation and invalidate event deltas. Valid observations and sampler errors
are preserved when a trailing row is truncated. If no valid RAM rows were
persisted, finalization uses the saved sampler state, reports zero persisted
samples and an incomplete window, and retains null event deltas. If the final
CSV read itself fails, the saved-state fallback still runs; the read error is
retained, `samples` is null instead of a confirmed zero and the window is
incomplete. Observed usage peaks remain available even if
the last observation could not be persisted. Periodic snapshots still report
deltas through their latest captured sample.
OOM allocation events, killed-process counts, available group OOM kills and
limit hits remain separate:
for example, v1 `memory.failcnt` counts limit hits, not OOM kills. A process exit
code of 137 alone is not interpreted as an OOM event. Optional v1 OOM kill
counts are reported only when the kernel exposes them. In `memory.png`, limit hits use a separate right-hand axis with distinct color and line
style from OOM counters, both axes share one combined legend, and the window totals
are written in the panel title so a kill stays visible when limit hits are
much larger.

Each invocation exclusively creates a fresh output directory. It never scans,
reuses or deletes previous output files, including similarly named user files.
Readers, chart publication and final uploads use only that invocation directory.
Older runs remain on disk and are not selected by monitor uploads. If directory
creation fails, monitoring is disabled while the command still runs.
Thread construction and startup failures are isolated per worker; only started
workers are joined. Baselines are captured before the child starts and the
monitoring workers (all CSV files included) are started only after it has
launched, so monitoring does not consume the descriptors or task slots that
`Popen` needs under a low open-file or process limit. A worker that cannot
start is non-fatal.

Collection, rendering and upload failures are logged without replacing the
command exit status. A closed stderr pipe is handled as a best-effort warning
write and does not change that status either. After sampling starts, a failed RAM read leaves an explicit
error observation and preserves earlier samples, then retries at the next
interval while the command is running. Missing event observations keep the
affected event deltas unavailable even after sampling recovers. Initial controller or usage
failures are logged and disable only RAM collection. Numerical summaries are saved before optional
plotting imports. Missing matplotlib therefore does not discard numeric data.
If the whole command container is killed, the monitor may be killed too; only
previously uploaded snapshots can remain. The wrapper cannot guarantee a final
OOM observation or artifacts after pod/node loss.

Regression coverage uses controlled v1/v2 cgroup files, failure injection,
command exit/signal checks, real PNG generation in the isolated plotting
interpreter and pipeline artifact checks. Changes should also include a bounded
Linux sampling smoke. Actual Buildkite artifact/annotation checks require access
to the corresponding CI jobs; local agent simulations do not establish live CI
upload or Kubernetes validation.

### CUDA L4 job credentials

The CUDA L4 preset keeps the `l4-k8s` agent queue and schedules pods onto
`vllm.ai/ci-pool: l4-isolated` with service account `l4-job`, no Kubernetes
API token, and restricted container privileges. The command container receives
`hf-readonly-token/token` as `VLLM_CI_HF_TOKEN`. The uploader exports that
value as `HF_TOKEN` when the job starts, after Buildkite merges build-level
environment variables, so a stale scheduled token cannot replace the secret.
Cluster admission must permit this alias before those jobs can start. The
token only authorizes repositories granted to that account. It does not
automatically unlock gated models. L4 jobs do not mount a shared host
Hugging Face cache. NPU presets are unchanged.

CUDA Ready still runs the required `Beam Search Performance Test` and
`Decode benchmark` jobs on L4. Only the opt-in
[Beam Search calibration](benchmark_acceptance.md) uses the `h100_1` preset.
Set `VLLM_GR_CALIBRATE_H100=1` on a separate Buildkite build to run it.

### Rerun validation

After pushing a fix, check the results for the new head commit. A rerun
tests the original run's commit. If a check needs a retry and GitHub does
not give you that option, ask a maintainer in the PR.

## Before merging

1. Review the latest diff and resolve outstanding review comments. If the PR
   head has moved since review, check the new changes.
2. Open the checks for the latest PR revision. For changes to OneRec
   thresholds, review the
   [baseline and measurements](benchmark_acceptance.md).
3. Verify that the PR meets the target branch's required checks and review requirements.

After merge, [Buildkite Merge](../../../.buildkite/ci-steps.yml) covers L3
on regular pushes to `main`. Nightly runs L4. Use those runs to follow up
on regressions.
See [test levels](test_levels.md#running-by-level) for device coverage and
how to reproduce a run.

## Failure diagnostics and agent retries

CUDA and Ascend retry explicit agent-loss signals at most once per rule.
The `-1` rule requires `signal_reason: none`, excluding `stack_error`
provisioning failures. Ascend does not retry exit status 128: its failure source has not been verified.
Ordinary test failures, OOM and timeouts have no added automatic retry rule.
A below-floor SID score triggers two more rounds for that tier in the same
device job. Agent retry rules are independent of this accuracy check.

Device jobs upload per-attempt start/finish JSON and links to the redacted Buildkite job logs under
`ci-diagnostics/<job-id>/`. A CPU summary runs after the dynamically uploaded
jobs, even on failure, and includes retried artifacts. It preserves the first
recorded failure and latest outcome; a passing retry is not evidence of a fix.
Raw command output is never written to diagnostic artifacts. Diagnostic file or
upload errors do not change command execution or its exit status. Missing
finish records require checking Buildkite for agent loss, timeout or cancellation.
Jobs lost before uploading their start record have no artifact and must be
investigated through Buildkite. Artifact/reporting errors are logged without
changing a test's exit status. The summary does not clear failed build status.

Diagnostic agent calls are bounded to 20 seconds. Missing earlier attempts
are shown using the recorded retry count, without inferring their cause.
Unreadable records are reported as incomplete evidence; other attempts remain
visible. A report-file failure does not suppress console output or annotation.
The CUDA `-1` rule is intentionally narrowed to `signal_reason: none`, as on
Ascend; CUDA's separate exit-128 retry rule remains unchanged.
