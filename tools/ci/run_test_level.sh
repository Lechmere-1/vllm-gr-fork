#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
set -uo pipefail

usage() {
  echo "Usage: $0 {pr|pr-device|l1|l2|l3|l4|l5} [pytest arguments...]" >&2
}

level=${1:-pr}
if [[ $# -gt 0 ]]; then shift; fi
case "$level" in
  pr) expression='l1 or l2' ;;
  pr-device) expression='l2 or (l1 and (gpu_test or npu_test or mlu_test))' ;;
  l1|l2|l3|l4|l5) expression="$level" ;;
  *) usage; exit 2 ;;
esac

# Both full Recall cases write the same worker log names. Collection can still list both.
run_full_recall=0
if [[ "$level" == l5 && -n "${V1_FULL_RECALL_OUTPUT_DIR:-}" ]]; then
  run_full_recall=1
  for arg in "$@"; do
    case "$arg" in
      --collect-only|--collectonly|--co) run_full_recall=0 ;;
      --) break ;;
    esac
  done
  if [[ "$run_full_recall" == 1 && "${VLLM_GR_TARGET_DEVICE:-}" != cuda &&
        "${VLLM_GR_TARGET_DEVICE:-}" != npu ]]; then
    echo "Set VLLM_GR_TARGET_DEVICE=cuda or VLLM_GR_TARGET_DEVICE=npu to run full Recall." >&2
    exit 2
  fi
fi

# Hardware tiers describe eligibility, while levels describe CI cost. Run
# CPU tests alongside tests for the selected accelerator. A function-level
# accelerator marker overrides a module-level cpu_test marker.
cpu_expression='cpu_test and not gpu_test and not npu_test and not mlu_test'
case "${VLLM_GR_TARGET_DEVICE:-}" in
  cuda) expression="($expression) and (($cpu_expression) or gpu_test)" ;;
  npu) expression="($expression) and (($cpu_expression) or npu_test)" ;;
  mlu) expression="($expression) and (($cpu_expression) or mlu_test)" ;;
  cpu) expression="($expression) and ($cpu_expression)" ;;
  '') ;;  # Preserve unfiltered local runs when no platform was selected.
  *) echo "Unsupported VLLM_GR_TARGET_DEVICE: $VLLM_GR_TARGET_DEVICE" >&2; exit 2 ;;
esac

if [[ "${VLLM_GR_TARGET_DEVICE:-}" == cuda &&
      "${VLLM_GR_EXCLUDE_MIGRATED_GPU_TESTS:-}" == 1 ]]; then
  expression="($expression) and not ((l2 or l3) and gpu_test)"
fi

if [[ "${VLLM_GR_EXCLUDE_CPU_TESTS:-}" == 1 ]]; then
  expression="($expression) and not ($cpu_expression)"
fi

pytest_args=(-x --run-slow --strict-test-levels --durations=10 -s -m "$expression")

# The opt-in tiny-model tests inspect the in-process vLLM engine directly.
# Isolate them from tests that exercise the multiprocess engine, preserving
# the same pytest arguments and level selection in both invocations.
if [[ "${VLLM_GR_TARGET_DEVICE:-}" == npu ]]; then
  export VLLM_PLUGINS=vllm_gr,vllm_gr_ascend
  if [[ "$level" == l4 ]]; then
    # The system tests use the root configuration and its --run-slow option.
    python3 -m pytest "${pytest_args[@]}" \
      tests/e2e/test_beam_search_recall_npu.py tests/e2e/test_onerec_video_benchmark.py \
      tests/e2e/test_onerec_public_api_npu.py tests/e2e/test_dynamic_beam_npu.py "$@"
  elif [[ "$level" == l5 ]]; then
    python3 -m pytest "${pytest_args[@]}" tests/e2e/test_beam_search_recall_full_npu.py "$@"
  else
    python3 -m pytest -c tests/ascend/pytest.ini -p tests.level_plugin \
      -x --strict-test-levels --durations=10 -s -m "$expression" tests/ascend \
      --ignore=tests/ascend/test_installed_gr_runtime.py "$@"
  fi
  status=$?
  # A filter may match only one suite. Preserve failures and return 5 only
  # when every invocation collected no tests.
  run_npu_subset() {
    if [[ $status -ne 0 && $status -ne 5 ]]; then exit "$status"; fi
    "$@"
    local subset_status=$?
    if [[ $subset_status -ne 5 ]]; then status=$subset_status; fi
  }
  if [[ -n "${V1_RECALL_OUTPUT_DIR:-}" &&
        ( "$level" == pr || "$level" == pr-device || "$level" == l2 || "$level" == l3 ) ]]; then
    # Recall uses the root pytest configuration, separate from tests/ascend.
    run_npu_subset python3 -m pytest "${pytest_args[@]}" tests/e2e/test_beam_search_recall_npu.py "$@"
  fi
  if [[ "$level" == l3 && -n "${ONEREC_MODEL:-}" ]]; then
    run_npu_subset bash tools/ci/run_npu_wheel_tests.sh -x -m "$expression" "$@"
  fi
elif [[ "${VLLM_GR_RUN_MODEL_SMOKE:-}" == 1 ]]; then
  selection_plugin=(-p tools.ci.inproc_test_selection)
  VLLM_GR_INPROC_TEST_SELECTION=exclude python3 -m pytest "${selection_plugin[@]}" \
    "${pytest_args[@]}" tests "$@"
  status=$?
  # Exit code 5 means no tests matched; the isolated subset may still match.
  if [[ $status -ne 0 && $status -ne 5 ]]; then
    exit "$status"
  fi
  VLLM_GR_INPROC_TEST_SELECTION=include VLLM_ENABLE_V1_MULTIPROCESSING=0 \
    python3 -m pytest "${selection_plugin[@]}" "${pytest_args[@]}" tests "$@"
  inproc_status=$?
  if [[ $inproc_status -ne 0 && $inproc_status -ne 5 ]]; then
    exit "$inproc_status"
  fi
  if [[ $status -eq 0 || $inproc_status -eq 0 ]]; then
    status=0
  else
    status=5
  fi
else
  python3 -m pytest "${pytest_args[@]}" tests "$@"
  status=$?
fi
if [[ "$level" == l5 && $status -eq 5 && "$run_full_recall" == 0 ]]; then
  message='No L5 tests are currently collected; no stability tests were run.'
  echo "::warning::$message"
  if [[ -n "${GITHUB_STEP_SUMMARY:-}" ]]; then
    echo "$message" >> "$GITHUB_STEP_SUMMARY"
  fi
  exit 0
fi
exit "$status"
