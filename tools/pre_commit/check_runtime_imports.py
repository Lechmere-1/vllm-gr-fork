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

# Individual kernels outside ops/cuda/ that use device Triton.
TRITON_KERNELS = {
    "platforms/npu/ops/beam_kernel.py",
    "platforms/npu/ops/candidate_topk.py",
    "platforms/npu/ops/catalog_mask.py",
    "platforms/npu/ops/catalog_scoring.py",
    "platforms/npu/ops/qkv_kernel.py",
    "platforms/npu/ops/repeat_delta_kernel.py",
    "v1/attention/backends/beam_prefix_kernels.py",
    "v1/attention/backends/beam_short_suffix.py",
    "v1/attention/backends/beam_short_suffix_fa2.py",
    "v1/worker/cuda/beam_final_output.py",
    "v1/worker/cuda/beam_search_runner.py",
}


def violation(module: str, name: str, path: str) -> str | None:
    root = module.partition(".")[0]
    if root == "base64":
        return "Use pybase64 for runtime encoding and decoding."
    if root == "triton" and path not in TRITON_KERNELS and not path.startswith("ops/cuda/"):
        return "Keep direct Triton imports in device kernels or use vllm.triton_utils."
    if root == "tilelang":
        return "Use vllm.tilelang_utils for platform-specific TileLang loading."
    if root == "huggingface_hub" and (name == "*" or name in HUB_APIS):
        return "Use vLLM repository helpers for Hub operations or prepare inputs outside GR."
    return None


def check_file(path: Path) -> list[str]:
    path = Path(os.path.abspath(path))
    package = Path.cwd() / "vllm_gr"
    if not path.is_relative_to(package) or path.suffix != ".py":
        return []
    relative = path.relative_to(package).as_posix()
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
