#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

# Print the launch plan and exit, or export the mode before loading Ascend.
qwen35_configure_execution() {
    local policy=$1 flag requested="" plan=0 mode
    shift
    for flag in "$@"; do
        case "$flag" in
            --plan) plan=1 ;;
            --graph|--eager)
                if [[ -n $requested && $requested != "$flag" ]]; then
                    echo "--graph and --eager are mutually exclusive" >&2
                    return 2
                fi
                requested=$flag
                ;;
            *) echo "Unknown option: $flag" >&2; return 2 ;;
        esac
    done
    # Explicit flags override the legacy environment variable.
    case "$requested" in
        --graph) GR_QWEN3_5_EAGER=0 ;;
        --eager) GR_QWEN3_5_EAGER=1 ;;
        *) GR_QWEN3_5_EAGER=${GR_QWEN3_5_EAGER:-0} ;;
    esac
    case "$GR_QWEN3_5_EAGER" in
        0) mode=graph ;;
        1) mode=eager ;;
        *) echo "GR_QWEN3_5_EAGER must be 0 or 1" >&2; return 2 ;;
    esac
    if (( plan )); then
        echo "$policy execution=$mode"
        exit 0
    fi
    export GR_QWEN3_5_EAGER
}
