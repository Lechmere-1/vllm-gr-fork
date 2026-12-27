#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
set -eo pipefail
cd "$(dirname "$0")/../.."
source benchmarks/qwen/qwen3_5_execution.sh
export ASCEND_RT_VISIBLE_DEVICES="${GR_QWEN3_5_DEVICE:-0}"
if [[ ! $ASCEND_RT_VISIBLE_DEVICES =~ ^[0-9]+$ ]]; then
    echo "GR_QWEN3_5_DEVICE must be a single nonnegative integer" >&2
    exit 2
fi
qwen35_configure_execution "devices=$ASCEND_RT_VISIBLE_DEVICES TP=1" "$@"

: "${GR_QWEN3_5_MODEL:?Set GR_QWEN3_5_MODEL to the local checkpoint}"
: "${GR_QWEN3_5_ARTIFACT:?Set GR_QWEN3_5_ARTIFACT to the matching SID directory}"
export VLLM_GR_TARGET_DEVICE=npu
export VLLM_PLUGINS=vllm_gr,vllm_gr_ascend
export PYTHONPATH="$PWD:${PYTHONPATH:-}" HF_HUB_OFFLINE=1
export VLLM_ENABLE_V1_MULTIPROCESSING=0
export GR_QWEN3_5_XATTENTION="${GR_QWEN3_5_XATTENTION:-0}"
exec python -u benchmarks/qwen/benchmark_qwen3_5.py
