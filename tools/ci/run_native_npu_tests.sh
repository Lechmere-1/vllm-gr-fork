#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

set -euo pipefail

phase=${1:-ready}
case "$phase" in
    ready|merge|nightly) ;;
    *) echo "Usage: $0 [ready|merge|nightly]" >&2; exit 2 ;;
esac

export VLLM_GR_TARGET_DEVICE=npu
export VLLM_PLUGINS=vllm_gr,vllm_gr_ascend
export VLLM_WORKER_MULTIPROC_METHOD=spawn

# A local wheel may lack the image's chip and OPP defaults. Set them before
# torch_npu can cache the vendor list, including for all subsequent tests.
source tools/npu/ops_rec_env.sh
load_ops_rec_env

# This is a prepared native NPU image, not a legacy vendor runtime.
# Do not select physical devices here: CI provides device visibility.
# Importing ops_rec succeeds without an operator when its loader selects a
# chip family that the image does not carry, so the required operators are
# resolved explicitly.
python3 - <<'PY'
import importlib.util

import torch
import torch_npu
import ops_rec
from vllm_ascend_native.ops.xllm.loader import REQUIRED_OPS, require_ops

assert importlib.util.find_spec("vllm_ascend") is None
assert torch.npu.is_available()
require_ops(*REQUIRED_OPS)
PY
runtime_spec=$(mktemp)
if ! python3 tools/ci/resolve_runtime.py resolve --device npu --output "$runtime_spec"; then
    rm -f "$runtime_spec"
    exit 1
fi
rm -f "$runtime_spec"

if [[ "$phase" == ready ]]; then
    # Host contracts and representative real device kernels; no weights.
    python3 -m pytest --strict-test-levels -sv -m 'l2 and npu_test' \
        tests/engine/test_native_engine_args_example.py \
        tests/v1/worker/test_ascend_v2_terminal_npu.py
    exec python3 -m pytest -c tests/ascend/pytest.ini -p tests.level_plugin \
        --strict-test-levels --durations=10 -sv -m 'l1 or (l2 and not model_test)' tests/ascend
fi

# The gRPC entrypoint is optional for local runs and required in this image.
python3 -c 'import smg_grpc_servicer'

# Required model qualification must not silently skip because weights are
# missing. A CI-provided checkpoint avoids downloading the same model again.
if [[ -z "${ONEREC_MODEL:-}" ]]; then
    # The offline CI cache is populated with the OneRec recall gate revision.
    ONEREC_MODEL=$(python3 -c 'from huggingface_hub import snapshot_download; print(snapshot_download("OpenOneRec/OneRec-1.7B", revision="cc4d0b5b7294ecf75e40be1c77fa6b7d284bb84b"))')
fi
test -d "$ONEREC_MODEL"
export ONEREC_MODEL HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1

levels='l2 or l3'
if [[ "$phase" == nightly ]]; then
    levels='l1 or l2 or l3'
fi

python3 -m pytest -c tests/ascend/pytest.ini -p tests.level_plugin \
    --strict-test-levels --durations=10 -sv -m "$levels" tests/ascend \
    --ignore=tests/ascend/test_installed_gr_runtime.py

# Exercise the public entrypoints with a tiny local model and the pinned OneRec checkpoint.
e2e=(tests/e2e/test_onerec_public_api_npu.py::test_onerec_npu_user_kv_graph_b1
     tests/e2e/test_onerec_public_api_npu.py::test_onerec_npu_public_api_end_to_end
     tests/e2e/test_onerec_sessions_npu.py
     tests/e2e/test_engine_entrypoint_startup_npu.py)
if [[ "$phase" == nightly ]]; then
    e2e+=(tests/e2e/test_onerec_public_api_npu.py::test_onerec_npu_graph_shape_switch
          tests/e2e/test_dynamic_beam_npu.py::test_npu_dynamic_beam_full_model_eager_graph
          tests/v1/worker/test_ascend_v2_terminal_npu.py)
fi
VLLM_GR_TEST_MODEL="$ONEREC_MODEL" python3 -m pytest --run-slow --strict-test-levels \
    -sv -m 'npu_test and (l3 or l4)' "${e2e[@]}"

exec bash tools/ci/run_npu_wheel_tests.sh -v
