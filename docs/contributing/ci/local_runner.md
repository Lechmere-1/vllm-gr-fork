# Running tests locally

Select the test level and device for your change before running the suite locally.

## Prerequisites

Prepare the development environment for [CUDA](../../getting_started/installation/gpu.md)
or [Ascend](../../getting_started/installation/npu.md). Identify the devices
assigned to your job.

## Run the test suite

Use this command from the repository root to select device 0.

```bash
./tools/run_test.sh --device-id 0
```

For multiple assigned devices, pass a comma-separated list such as
`--device-id 0,2`. Add `--wheel` to run the wheel smoke test after the checks
succeed. For OneRec tests that use a local checkpoint, set
`VLLM_GR_TEST_MODEL` to the snapshot directory. See the
[OneRec checkpoint instructions](../../getting_started/quickstart.md#download-onerec)
or the [Ascend system tests](../../../tests/e2e/test_onerec_public_api_npu.py).

## CUDA and Ascend checks

| Platform | What the runner executes |
| --- | --- |
| CUDA | Runs `pre-commit run --all-files` on the selected devices, including the test hook. |
| Ascend NPU | Checks the prepared native runtime and runs the Ascend Ready tests. The wheel option selects the Merge tests. |

### Ascend test runtime

Use the [Ascend A2 image](../../getting_started/installation/npu.md#build-the-a2-image)
or an equivalent native runtime with the ops-rec operators already installed.
Run from the checkout root on a device assigned by the scheduler.

```bash
export VLLM_GR_TARGET_DEVICE=npu
export VLLM_PLUGINS=vllm_gr,vllm_gr_ascend
bash tools/ci/run_native_npu_tests.sh ready
```

The native runner preserves `ASCEND_RT_VISIBLE_DEVICES`. An explicit
`--device-id` for `tools/run_test.sh` must match an existing allocation.
For Merge or Nightly tests, set `ONEREC_MODEL` to the checkpoint directory
to avoid downloading the model.

### Diagnose OneRec score changes on Ascend

Use the same local checkpoint, path, device type, tokenizer and XAttention
operators in both environments. Verify the weight checksums separately.
Run the same test helpers in each checkout with its matching runtime.
Choose a new absolute output directory for each version. Run each mode
in a fresh process from the repository root. Keep Python assertions enabled
for the recorder (no `-O`, `-OO` or `PYTHONOPTIMIZE`). Run this block as a Bash
script so a failed recording stops the script with its original exit code.

```bash
export VLLM_GR_TEST_MODEL=/path/to/OneRec-1.7B
export VLLM_ENABLE_V1_MULTIPROCESSING=1 VLLM_WORKER_MULTIPROC_METHOD=spawn
unset VLLM_GR_TEST_PADDED_PREFILL
out=/tmp/onerec-reference  # Use /tmp/onerec-candidate in the other environment.
for mode in eager graph user-kv; do
  python -m tests.e2e.run_onerec_scores_npu "$mode" "$out" || exit $?
done
```

Compare the two complete recordings on a CPU.

```bash
python -m tests.e2e.compare_onerec_scores_npu \
  /tmp/onerec-reference /tmp/onerec-candidate --output /tmp/onerec-diff.json
```

The probe uses FP16, Beam 8 and the small synthetic OneRec catalog. It
synchronizes the device to read the surviving SA and SB prefixes before
buffer reuse. Use the public output for SC. Do not time inference with
this probe enabled.

- With cold caches, compare the shared first prompt in B2 and B1 and
  check both prompts when returning to B2. Each prompt has 128 tokens
  including the SID begin token.
- At B1, use the same 256-token input for a cold request and an automatic
  prefix cache (APC) hit with 128 cached tokens. Compare User KV reuse
  with the native hit, and a different user's miss with the cold request.
  Each User KV case in `scores.json` records the observed Prefill fields
  `computed_tokens`, `user_kv_managed` and `user_kv_cached_tokens`. Re-record
  older runs without these fields before comparing them.
- Compare identical cases across versions. Inspect `first_change`,
  `first_set_change`, shared-prefix score deltas and final ranks. A null
  maximum means the two candidate sets have no common prefix at that step.
  The comparator rejects any SB or SC prefix whose parent is absent from
  the preceding stage of the same prompt.

Same-shape controls require identical ordered SIDs and cumulative scores
within the public API tolerances (absolute 1e-4, relative 1e-5). Native APC
cold versus warm requires identical ordered SIDs in this fixture. Its
score deltas, cross-batch comparisons and version differences are reported
separately. A successful exit alone does not establish version parity.

## Cambricon MLU checks

Use the Cambricon runtime from the [compatibility table](../../getting_started/installation.md#runtime-compatibility)
and set `MLU_VISIBLE_DEVICES` to the device IDs assigned to your job.
`VLLM_GR_TARGET_DEVICE=mlu bash tools/ci/run_test_level.sh pr-device`
selects L1 MLU and L2 MLU or CPU tests. Device-independent MLU checks under
`tests/mlu/` retain `cpu_test` and can run in the host lane.

The separate L3 eager Beam regression exercises the frontend, scheduler and
Worker. It compares Beam results against two full-prefix references produced
by a native engine. Prepare the
[OneRec-1.7B checkpoint](../../getting_started/quickstart.md#download-onerec)
at revision `cc4d0b5b7294ecf75e40be1c77fa6b7d284bb84b`. The regression does not
download weights and skips without `--run-slow`, a `VLLM_GR_TEST_MODEL` path,
or the required MLU runtime or device. To run it and show skip reasons:

```bash
VLLM_GR_TARGET_DEVICE=mlu VLLM_GR_TEST_MODEL=/path/to/onerec-1.7b \
  python -m pytest --strict-test-levels --run-slow -rs -m 'l3 and mlu_test' \
  tests/mlu/e2e/test_beam_reorder_mlu.py
```

The default 250-second pytest timeout applies to the entire case, including
startup and model loading for both engines. The MLU integration team should
run the regression on assigned hardware when verifying MLU Beam changes and
require a pass, not a skip. The hosted checks do not currently run this case.
Integration and maintenance of a dedicated MLU runner, including provisioning
the pinned snapshot, should follow when MLU CI hardware is available.

## Select devices and test levels

On shared machines, pass the IDs allocated to your job. The runner uses
`--device-id` to set `CUDA_VISIBLE_DEVICES` or `ASCEND_RT_VISIBLE_DEVICES`
for the tests. On CUDA without that option, the runner
first runs resource probes, then waits for an idle device from the visible
set. A probe on multi-GPU hosts can temporarily select GPU 1. Automatic
selection gives no exclusive reservation for the suite.

The [optional resource helpers](../../../tools/devices/resource.sh) are for
single-host development. Use the scheduler or reservation mechanism to
allocate devices on shared hosts. Callers own cleanup of processes started
by the lock helpers.

An unset visibility mask allows all enumerated devices, and an empty mask
exposes none. Malformed masks stop selection. The helpers intersect valid
masks with the available devices and skip devices whose telemetry is missing
or invalid. CUDA locks verify the physical device UUID. Ascend locks use
sleep processes as advisory markers.

Buildkite runs L1 CPU and L2 CUDA and Ascend tests in the Ready pipelines,
and L3 CUDA and Ascend tests in the Merge pipelines. The GitHub Actions
device job prepares and
checks the accelerator and runs the isolated resource probe for automatic
runs. CUDA Recall and performance A/B gates remain in GitHub Actions;
the NPU Video-100 workload runs in Buildkite nightly. See
[benchmark acceptance](benchmark_acceptance.md).
The separate Pre-commit checks workflow runs static hooks on Ubuntu for
non-draft PRs without waiting for the `ready` label.
By default the local test hook runs the full pytest suite with `--run-slow`
and `--strict-test-levels`. Set
`VLLM_GR_TEST_LEVEL=pr` to select L1 and L2. For a CUDA level run, set
`VLLM_GR_TARGET_DEVICE=cuda` to select CPU and CUDA tests within those levels.
The Ascend runner sets its target automatically. See
[running by level](test_levels.md#running-by-level) for other selections.

## CUDA process inspection and cleanup

Run the read-only process check on GPUs allocated to your job. From the
repository root, replace `0` with the numeric device index assigned to you.

```bash
(
  set -e
  export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0
  CI_CUDA_MAPPING_FILE=$(mktemp)
  export CI_CUDA_MAPPING_FILE
  trap 'rm -f -- "$CI_CUDA_MAPPING_FILE"' EXIT
  python tools/ci/check_cuda_device_mapping.py --output "$CI_CUDA_MAPPING_FILE"
  python tools/ci/gpu_process_guard.py check
)
```

The [cleanup wrapper](../../../scripts/kill_vllm_on_device.sh) sends SIGTERM
to matching EngineCore processes and fails if compute processes remain.
Confirm job ownership and replace the final command with
`bash scripts/kill_vllm_on_device.sh --yes` only when you intend to clean those
devices. The wrapper requires `--yes` before querying devices or signaling processes.
