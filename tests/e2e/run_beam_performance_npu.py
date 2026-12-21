# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Measure one exact Ascend Decode batch size in a fresh engine process."""

import argparse
import glob
import hashlib
import os
import platform
from importlib.metadata import version
from pathlib import Path
from typing import Any

from benchmarks.beam_search.compare_latency_ab import COUNTS, artifact_workload_digest
from benchmarks.beam_search.measure_latency import _measure_offline_batch, write_json
from tests.e2e.run_offline_benchmark_npu import (
    read_graph_execution,
    validate_runner_environment,
    verify_npu_workers,
)
from tests.helpers.paths import REPO_ROOT
from tests.helpers.result import read_json


def prompt_rows(tokenizer: Any, setup: dict[str, Any]) -> list[list[int]]:
    # Match the pinned CUDA driver's four-row prompt file even for B=1 and B=2.
    text = Path(setup["prompt"]).read_text(encoding="utf-8").strip()
    newline = tokenizer.encode("\n", add_special_tokens=False)
    if not text or len(newline) != 1:
        raise ValueError("Expected a fixed prompt and a single newline token")
    length = setup["input_tokens_including_sid_begin"] - 1
    rows = []
    for index in range(max(COUNTS)):
        ids = tokenizer.encode(f"{text}\nRequest {index}", add_special_tokens=False)[-length:]
        rows.append([int(newline[0])] * (length - len(ids)) + list(map(int, ids)))
    return rows


def engine_config(setup: dict[str, Any], count: int) -> dict[str, Any]:
    """Build one engine configuration without mutating the prepared setup."""
    table = setup["gr"]["constraint_table"]
    return dict(
        setup["gr"],
        constraint_table={**table, "backend": "platform"},
        beam_batch_sizes=[count],
        decode_graph_batch_size=count,
        decode_graph_widths=[setup["beam_width"]],
        prefill_graph_enabled=False,
    )


def _model_digest(root: Path) -> str:
    """Identify the local weights even when a model has no Hub revision."""

    # Match the default loader's auto selection. An index can name nested
    # shards and omit alternative weights stored beside the selected ones.
    def discover(pattern: str) -> list[Path]:
        # Match DefaultModelLoader: shell globs ignore hidden backup files.
        return sorted(root / name for name in glob.glob(pattern, root_dir=root))

    weights = discover("consolidated*.safetensors")
    index = root / (
        "consolidated.safetensors.index.json" if weights else "model.safetensors.index.json"
    )
    if index.is_file():
        weight_map = read_json(index).get("weight_map")
        if not isinstance(weight_map, dict) or not weight_map:
            raise ValueError(f"Invalid weight map in {index}")
        shards = set()
        for name in weight_map.values():
            if not isinstance(name, str) or not name.endswith(".safetensors"):
                raise ValueError(f"Invalid shard name in {index}")
            path = Path(name)
            if path.anchor or ".." in path.parts:
                raise ValueError(f"Expected a relative shard path in {index}")
            shards.add(root / path)
        weights = sorted(shards)
    elif not weights:
        weights = discover("*.safetensors")
        if not weights:
            from vllm.model_executor.model_loader.weight_utils import (
                filter_files_not_needed_for_inference,
            )

            files = discover("*.bin") or discover("*.pt")
            weights = [
                Path(f) for f in filter_files_not_needed_for_inference(list(map(str, files)))
            ]
    if not weights:
        raise ValueError(f"No model weights found in {root}")
    digest = hashlib.sha256()
    for path in [root / "config.json", *weights]:
        with path.open("rb") as stream:
            digest.update(hashlib.file_digest(stream, "sha256").digest())
    return digest.hexdigest()


def _worker_uuid(worker: Any) -> str:
    from vllm_gr.platforms import get_vendor_platform

    device = getattr(worker, "worker", worker).device
    index = device.index
    if index is None:
        import torch_npu

        index = torch_npu.npu.current_device()
    return str(get_vendor_platform().get_device_uuid(index))


def _constraint_digest(table: dict[str, Any]) -> str:
    path = Path(table["path"])
    digests = table["digests"]
    digest: str = artifact_workload_digest(
        path.parent,
        {"artifact_digest": digests["artifact"], "tokenizer_digest": digests["tokenizer"]},
        artifact_path=path,
    )
    return digest


def _profile_workload(
    setup: dict[str, Any], config: dict[str, Any], model: Path, max_tokens: int
) -> dict[str, Any]:
    # Ignore machine-local paths. Bind the profile to the actual timed code.
    from benchmarks.beam_search import measure_latency

    driver = hashlib.sha256(Path(__file__).read_bytes())
    driver.update(Path(measure_latency.__file__).read_bytes())
    table = config["constraint_table"]
    return {
        "driver_sha256": driver.hexdigest(),
        "constraint_digest": _constraint_digest(table),
        "timing_protocol": measure_latency.OFFLINE_TIMING_PROTOCOL,
        "model_sha256": _model_digest(model),
        "input_tokens": setup["input_tokens_including_sid_begin"],
        "max_model_len": setup["max_model_len"],
        "max_num_batched_tokens": max_tokens,
        "gpu_memory_utilization": setup["gpu_memory_utilization"],
        "warmup_runs": setup["warmup_runs"],
        "measured_runs": setup["measured_runs"],
        "gr": {**config, "constraint_table": {k: v for k, v in table.items() if k != "path"}},
    }


def measure_batch(
    setup: dict[str, Any], count: int, output: Path, *, profile: str | None = None
) -> None:
    # The caller samples its own allocator. Keep EngineCore in this process.
    os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    validate_runner_environment()
    import torch
    import torch_npu
    from huggingface_hub import snapshot_download
    from torch_npu.utils import get_cann_version

    from vllm_gr.entrypoints import gr
    from vllm_gr.sampling_params import BeamSearchParams

    if not Path(gr.__file__).resolve().is_relative_to(REPO_ROOT / "vllm_gr"):
        raise RuntimeError(f"Unexpected GR runtime: {gr.__file__}")
    table = setup["gr"].get("constraint_table")
    if (
        not torch_npu.npu.is_available()
        or not isinstance(table, dict)
        or table.get("backend") != "npu"
    ):
        raise RuntimeError("Expected Ascend hardware and the NPU constraint backend")
    model = (
        setup["model"]
        if profile and Path(setup["model"]).is_dir()
        else snapshot_download(repo_id=setup["model"], revision=setup["revision"])
    )
    width = setup["beam_width"]
    steps = setup["generated_steps"]
    config = engine_config(setup, count)
    max_tokens = setup["max_model_len"]
    if profile:
        # Both standalone profiles prefill the entire batch without chunking.
        tokens = count * setup["input_tokens_including_sid_begin"]
        max_tokens = max(max_tokens, tokens, count * width)
        if profile == "full":
            config.update(prefill_graph_enabled=True, prefill_token_buckets=[tokens])
    workload = _profile_workload(setup, config, Path(model), max_tokens) if profile else None
    params = BeamSearchParams(
        beam_width=width,
        max_tokens=steps + 2,
        temperature=0.0,
        ignore_eos=True,
        include_stop_str_in_output=True,
        begin_token="<|sid_begin|>",
        end_token="<|sid_end|>",
    )
    with gr.GRLLM(
        model=model,
        trust_remote_code=True,
        gr=config,
        attention_config={"backend": "CUSTOM"},
        async_scheduling=True,
        enable_prefix_caching=False,
        enable_chunked_prefill=False,
        max_model_len=setup["max_model_len"],
        max_num_batched_tokens=max_tokens,
        max_num_seqs=max(COUNTS),
        max_logprobs=width,
        gpu_memory_utilization=setup["gpu_memory_utilization"],
        enforce_eager=False,
        seed=0,
    ) as llm:
        from vllm_gr.platforms import get_vendor_platform

        platform_cls = type(get_vendor_platform())
        platform_identity = f"{platform_cls.__module__}.{platform_cls.__qualname__}"
        workers = verify_npu_workers(llm)
        if profile:
            workers = [
                {**identity, "device_uuid": uuid}
                for identity, uuid in zip(workers, llm.collective_rpc(_worker_uuid), strict=True)
            ]
        tokenizer = llm.get_tokenizer()
        if workload is not None:
            from vllm_gr.entrypoints.beam_search.boundary_tokens import (
                boundary_token_id,
            )

            # The prompt file excludes the boundaries resolved by the input processor.
            workload["sid_begin_id"] = boundary_token_id(
                tokenizer, params.begin_token, "begin_token"
            )
            workload["sid_end_id"] = boundary_token_id(tokenizer, params.end_token, "end_token")
        rows = prompt_rows(tokenizer, setup)
        prompt_file = output / "prompt_token_ids.json"
        write_json(
            prompt_file,
            {
                "input_tokens_including_sid_begin": setup["input_tokens_including_sid_begin"],
                "prompts": rows,
            },
        )
        prompts = [{"prompt_token_ids": tokens} for tokens in rows[:count]]

        def call() -> float:
            return float(
                _measure_offline_batch(llm, prompts, params, tokenizer, rows, count, width)
            )

        for _ in range(setup["warmup_runs"]):
            call()
        if profile:
            torch_npu.npu.reset_peak_memory_stats()
        before = read_graph_execution(llm, required=True)
        samples = [call() for _ in range(setup["measured_runs"])]
        after = read_graph_execution(llm, required=True)
        report = {
            "batch_size": count,
            "samples_ms": samples,
            "prompt": "sha256:" + hashlib.sha256(prompt_file.read_bytes()).hexdigest(),
            "runtime": {
                "python": platform.python_version(),
                "torch": torch.__version__,
                "torch_npu": torch_npu.__version__,
                "cann": get_cann_version("CANN"),
                "vllm": version("vllm"),
                "vllm_gr": version("vllm-gr"),
                "platform": platform_identity,
                "device": torch_npu.npu.get_device_name(0),
                "runner": workers[0]["runner"],
                "runner_classes": [worker["runner"] for worker in workers],
                "worker_identities": workers,
            },
            "before": before,
            "after": after,
        }
        if profile:
            report["profile"] = profile
            report["workload"] = workload
            report["peak_allocated_bytes"] = torch_npu.npu.max_memory_allocated()
            report["peak_reserved_bytes"] = torch_npu.npu.max_memory_reserved()
        write_json(output / "measurement.json", report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("setup", type=Path)
    parser.add_argument("batch_size", type=int, choices=COUNTS)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--profile",
        choices=("decode", "full"),
        help="Record a standalone comparison with native or graph Prefill and FULL Decode.",
    )
    args = parser.parse_args()
    measure_batch(read_json(args.setup), args.batch_size, args.output, profile=args.profile)
