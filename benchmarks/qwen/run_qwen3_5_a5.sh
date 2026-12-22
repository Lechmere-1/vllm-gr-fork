#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
set -eo pipefail
cd "$(dirname "$0")/../.."
source benchmarks/qwen/qwen3_5_execution.sh
export ASCEND_RT_VISIBLE_DEVICES="${GR_QWEN3_5_DEVICE:-0}"
qwen35_configure_execution "devices=$ASCEND_RT_VISIBLE_DEVICES TP=1 SP=1 EP=1" "$@"

: "${GR_QWEN3_5_MODEL:?Set GR_QWEN3_5_MODEL to the local checkpoint}"
: "${GR_QWEN3_5_ARTIFACT:?Set GR_QWEN3_5_ARTIFACT to the matching SID directory}"
: "${GR_QWEN3_5_OPP:?Set GR_QWEN3_5_OPP to the custom_transformer vendor directory}"
# shellcheck source=/dev/null
source "${Q35_CANN_ENV:-/usr/local/Ascend/ascend-toolkit/set_env.sh}"
# shellcheck source=/dev/null
source "${Q35_ATB_ENV:-/usr/local/Ascend/nnal/atb/set_env.sh}" --cxx_abi=1
fla=$(python -c 'import importlib.util,pathlib;print(pathlib.Path(importlib.util.find_spec("fla_npu").origin).parent/"opp/vendors/fla_npu_transformer")')
for dir in "$fla" "$GR_QWEN3_5_OPP"; do
    test -s "$dir/op_api/lib/libcust_opapi.so" || { echo "Missing op API in $dir"; exit 2; }
    export ASCEND_CUSTOM_OPP_PATH="$dir:${ASCEND_CUSTOM_OPP_PATH:-}"
    export LD_LIBRARY_PATH="$dir/op_api/lib:${LD_LIBRARY_PATH:-}"
done
export PYTHONPATH="$PWD:${PYTHONPATH:-}" HF_HUB_OFFLINE=1
export VLLM_ENABLE_V1_MULTIPROCESSING=0
export GR_QWEN3_5_XATTENTION="${GR_QWEN3_5_XATTENTION:-0}"
exec python -u benchmarks/qwen/benchmark_qwen3_5.py
