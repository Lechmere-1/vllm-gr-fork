# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Check direct library imports without importing the library or its dependencies."""

import ast
import os
import sys
from pathlib import Path

HUB_APIS = {
    "HfApi",
    "HfFileSystem",
    "hf_hub_download",
    "snapshot_download",
    "list_repo_files",
    "file_exists",
    "try_to_load_from_cache",
    "list_repo_refs",
    "repo_exists",
    "get_safetensors_metadata",
}

# Individual kernels outside vllm_gr/ops/cuda/ that use device Triton.
TRITON_KERNELS = {
    "vllm_gr/platforms/npu/gr/beam/catalog_mask.py",
    "vllm_gr/platforms/npu/gr/beam/catalog_scoring.py",
    # The paired kernel and its JIT helper use Triton-Ascend CANN slice intrinsics.
    "vllm_gr/platforms/npu/ops/paired_kv.py",
    "vllm_gr/platforms/npu/ops/repeat_delta_kernel.py",
    "vllm_gr/v1/attention/backends/beam_prefix_kernels.py",
    "vllm_gr/v1/attention/backends/beam_short_suffix.py",
    "vllm_gr/v1/attention/backends/beam_short_suffix_fa2.py",
    "vllm_gr/v1/worker/cuda/beam_final_output.py",
    "vllm_gr/v1/worker/cuda/beam_search_runner.py",
    "vllm_ascend_native/ops/triton/beam_kernel.py",
    "vllm_ascend_native/ops/triton/candidate_topk.py",
    "vllm_ascend_native/ops/triton/qkv_kernel.py",
}


def violation(module: str, name: str, path: str) -> str | None:
    root = module.partition(".")[0]
    if root == "vllm_gr" and path.startswith("vllm_ascend_native/"):
        return "Pass GR policy through the native execution interfaces."
    if root == "base64":
        return "Use pybase64 for runtime encoding and decoding."
    if root == "triton" and path not in TRITON_KERNELS and not path.startswith("vllm_gr/ops/cuda/"):
        return "Keep direct Triton imports in device kernels or use vllm.triton_utils."
    if root == "tilelang":
        return "Use vllm.tilelang_utils for platform-specific TileLang loading."
    if root == "huggingface_hub" and (name == "*" or name in HUB_APIS):
        return "Use vLLM repository helpers for Hub operations or prepare inputs outside GR."
    return None


def check_file(path: Path) -> list[str]:
    path = Path(os.path.abspath(path))
    repo = Path.cwd()
    if path.suffix != ".py" or not path.is_relative_to(repo):
        return []
    relative = path.relative_to(repo).as_posix()
    if not relative.startswith(("vllm_gr/", "vllm_ascend_native/")):
        return []
    try:
        tree = ast.parse(path.read_bytes(), filename=str(path))
    except (SyntaxError, ValueError, OSError) as exc:
        return [f"{path}: {exc}"]
    errors = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imports = [(item, item.name, "") for item in node.names]
        elif isinstance(node, ast.ImportFrom) and not node.level:
            imports = [(item, node.module or "", item.name) for item in node.names]
        else:
            continue
        for item, module, name in imports:
            reason = violation(module, name, relative)
            if reason:
                symbol = f"{module}.{name}" if name else module
                errors.append(f"{path}:{item.lineno}: {symbol}: {reason}")
    return errors


def main(files: list[str]) -> int:
    errors = [error for filename in files for error in check_file(Path(filename))]
    for error in errors:
        print(error, file=sys.stderr)
    return int(bool(errors))


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
