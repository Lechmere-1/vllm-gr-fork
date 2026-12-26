#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

set -euo pipefail

# Keep custom indexes isolated from the public mirrors.
indexes=("$PYPI_INDEX_URL")
if [[ ${PYPI_INDEX_URL%/} == https://pypi.tuna.tsinghua.edu.cn/simple ]]; then
    indexes+=(
        https://mirrors.ustc.edu.cn/pypi/simple/
        https://repo.huaweicloud.com/repository/pypi/simple/
    )
fi

# Try one index at a time. pip considers all --extra-index-url candidates together.
for index in "${indexes[@]}"; do
    if [[ $index != "$PYPI_INDEX_URL" ]]; then
        echo "Retrying pip install with $index" >&2
    fi
    if env -u PYTHONPATH "$@" --index-url "$index" --timeout 30 --retries 5; then
        exit 0
    else
        status=$?
    fi
done
exit "$status"
