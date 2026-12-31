# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Measure the full OneRec splits in a fresh engine per catalog and mode."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import time
from collections.abc import Iterator
from functools import lru_cache
from importlib.metadata import version
from pathlib import Path
from typing import Any, Literal

from benchmarks.beam_search.compare_latency_ab import artifact_workload_digest
from benchmarks.beam_search.recall_diagnostics import (
    prompt_workload_digest,
    token_digest,
)
from benchmarks.beam_search.sid_validation import SID_PATTERN, validate_sid_tokens
from benchmarks.open_one_rec.tasks.recommendation import utils as sid
from benchmarks.open_one_rec.tasks.recommendation import utils_by_pid as item
from tests.helpers.result import write_json

# Each parallel job owns complete tasks. Product uses a separate IID catalog.
SHARDS: tuple[dict[str, tuple[str, ...]], ...] = (
    {"PID": ("video",)},
    {"PID": ("ad",), "IID": ("product",)},
    {"PID": ("label_cond", "interactive")},
)
GROUPS = {
    kind: tuple(task for shard in SHARDS for task in shard.get(kind, ())) for kind in ("PID", "IID")
}
MODES = ("constrained", "unconstrained")
METRICS = ("sid_recall@32", "item_recall@32")
ITEM_MAPPING = "Maximum count_after_downsample, then smallest numeric item ID on ties."
WIDTH = 128
RECALL_K = 32
MAX_MODEL_LEN = 40960
TOKEN_BUDGET = 65536
SETTINGS: dict[str, Any] = {
    "beam_width": WIDTH,
    "candidate_width": WIDTH,
    "sid_steps": 3,
    "max_tokens": 5,
    "temperature": 0,
    "length_penalty": 1.0,
    "max_model_len": MAX_MODEL_LEN,
    "max_num_batched_tokens": TOKEN_BUDGET,
    "ignore_eos": True,
    "seed": 0,
    "batch_sizes": [4, 2, 1],
    "tensor_parallel_size": 1,
    "enable_prefix_caching": True,
    "async_scheduling": True,
    "enable_chunked_prefill": False,
    "enforce_eager": True,
    "beam_graph_enabled": False,
    "prefill_graph_enabled": False,
    "input_truncation": False,
    "sid_stage_vocab": False,
}


def groups_for_shard(shard: int | None) -> dict[str, tuple[str, ...]]:
    if shard is None:
        return GROUPS
    if not 0 <= shard < len(SHARDS):
        raise ValueError(f"Invalid full Recall shard: {shard}")
    return SHARDS[shard]


def _choose_item(entries: list[dict[str, int]]) -> int:
    # Preserve the calibration tie break even when the JSON lists a larger ID first.
    return min(
        (
            (-row["count_after_downsample"], int(row.get("pid", row.get("iid", 0))))
            for row in entries
        ),
        default=(0, 0),
    )[1]


def _item_mapping_digest(mapping: dict[int, int]) -> str:
    """Hash the effective SID-to-item pairs in numeric SID order."""
    digest = hashlib.sha256()
    for code in sorted(mapping):
        digest.update(f"{code}:{mapping[code]}\n".encode("ascii"))
    return "sha256:" + digest.hexdigest()


def _compile_table(
    model: Path, tokenizer: Any, mapping: dict[int, int], path: Path
) -> dict[str, str]:
    from transformers import AutoConfig

    from benchmarks.open_one_rec.tools.convert_catalog import _build_sid_tokens
    from vllm_gr.constraints.artifact import save_constraint_table_artifact
    from vllm_gr.constraints.artifact_compiler import ConstraintTableArtifactCompiler
    from vllm_gr.constraints.tokenizer_digest import compute_tokenizer_digest

    digest = compute_tokenizer_digest(tokenizer)
    compiler = ConstraintTableArtifactCompiler(
        tokenizer, int(AutoConfig.from_pretrained(model).vocab_size), tokenizer_digest=digest
    )
    table = compiler.compile_catalog([_build_sid_tokens(k)[1:4] for k in sorted(mapping)])
    artifact_digest = save_constraint_table_artifact(table, path)
    # The whole-file digest embeds runtime tokenizer metadata. Keep the raw
    # digests for diagnostics and compare the tokenizer-independent payload.
    workload_digest = artifact_workload_digest(
        path.parent,
        {"artifact_digest": artifact_digest, "tokenizer_digest": digest},
        artifact_path=path,
    )
    return {"artifact": artifact_digest, "tokenizer": digest, "workload": workload_digest}


def _batches(prompts: list[list[int]]) -> Iterator[tuple[int, int]]:
    start = 0
    while start < len(prompts):
        for size in SETTINGS["batch_sizes"]:
            end = start + size
            # One extra SID begin token per prompt. Never discard a short tail.
            if end <= len(prompts) and sum(len(p) + 1 for p in prompts[start:end]) <= TOKEN_BUDGET:
                yield start, end
                start = end
                break
        else:
            raise ValueError(f"Prompt {start} exceeds the prefill budget")


def _measure_task(
    engine: Any,
    params: Any,
    tokenizer: Any,
    rows: list[dict[str, Any]],
    mapping: dict[int, int],
    kind: str,
    constrained: bool,
) -> dict[str, Any]:
    @lru_cache(maxsize=131072)
    def decode(tokens: tuple[int, ...]) -> tuple[str, int]:
        if constrained:
            validate_sid_tokens(tokenizer, list(tokens), "Full Recall")
        text = tokenizer.decode(list(tokens), skip_special_tokens=False)
        # Both extractors accept partial SIDs. Keep malformed beams in their
        # original positions so a lower-ranked match cannot enter the top 32.
        if not constrained and (len(tokens) != 5 or SID_PATTERN.fullmatch(text) is None):
            return "", 0
        codes = item.extract_sid_codes_from_text(text)
        key = item.encode_sid(*codes) if codes is not None else None
        if constrained and key not in mapping:
            raise ValueError(f"Constrained SID outside catalog: {text!r}")
        return sid.extract_id_from_generation(text), mapping.get(key, 0) if key is not None else 0

    answer_key = {"PID": "answer_pid", "IID": "answer_iid"}[kind]
    prompts = [tokenizer.encode(row["prompt"], add_special_tokens=False) for row in rows]
    if not prompts or any(not p or len(p) + params.max_tokens > MAX_MODEL_LEN for p in prompts):
        raise ValueError("Empty split or invalid prompt length, refusing to truncate")
    sid_total = item_total = 0.0
    next_log = 4096
    for start, end in _batches(prompts):
        batch = [{"prompt_token_ids": ids} for ids in prompts[start:end]]
        outputs = engine.beam_search(batch, params, output_mode="compact")
        for request, row, output in zip(batch, rows[start:end], outputs, strict=True):
            if output.prompt_token_ids != tuple(request["prompt_token_ids"]):
                raise ValueError("Beam result does not match the submitted prompt")
            beams = output.sequences
            if len(beams) != WIDTH or any(not math.isfinite(b.cumulative_logprob) for b in beams):
                raise ValueError(f"Expected {WIDTH} finite beam scores for each prompt")
            if any(a.cumulative_logprob < b.cumulative_logprob for a, b in zip(beams, beams[1:])):
                raise ValueError("Beam scores must be in non-increasing order")
            if constrained:
                for beam in beams[RECALL_K:]:
                    decode(tuple(beam.token_ids))
            # Beam width is the search budget. Only the first 32 ranked outputs count.
            sids, items = zip(*(decode(tuple(b.token_ids)) for b in beams[:RECALL_K]), strict=True)
            truth = row["metadata"][answer_key]
            if isinstance(truth, str):
                truth = json.loads(truth)
            sid_total += sid.compute_recall_at_k(
                list(sids), sid.extract_ids_from_answer(row["ground_truth"]), RECALL_K
            )
            item_total += item.compute_recall_at_k(
                list(items), item.extract_ids_from_answer(truth), RECALL_K
            )
        if end >= next_log:
            next_log += 4096
            print(f"Scored {end}/{len(rows)} prompts", flush=True)
    return {
        "metrics": {
            "sid_recall@32": sid_total / len(rows),
            "item_recall@32": item_total / len(rows),
        },
        "prompt_workload_digest": prompt_workload_digest(
            (token_digest(prompt) for prompt in prompts),
            tokenizer.convert_tokens_to_ids(params.begin_token),
            tokenizer.convert_tokens_to_ids(params.end_token),
        ),
    }


def _memory_utilization() -> float:
    value = float(os.environ.get("V1_RECALL_GPU_MEMORY_UTILIZATION", "0.9"))
    if not 0 < value < 1:
        raise ValueError("V1_RECALL_GPU_MEMORY_UTILIZATION must be between 0 and 1")
    return value


def _check_catalog(constraint: Any, mode: str, artifact_digest: str | None) -> str:
    expected = "table" if mode == "constrained" else "none"
    actual: str = constraint.mode.value
    if actual != expected:
        raise ValueError(f"Expected constraint mode {expected}, got {actual}")
    table = constraint.table
    if expected == "table":
        if table is None or not table.enabled:
            raise ValueError("Constrained Recall requires an enabled table")
        if not artifact_digest or table.artifact_digest != artifact_digest:
            raise ValueError("Resolved constraint table differs from the compiled artifact")
    elif table is not None and table.enabled:
        raise ValueError("Unconstrained Recall has an active table")
    return actual


def _effective_settings(config: Any, gr: Any, params: Any) -> dict[str, Any]:
    deploy = gr.deployment
    scheduler = config.scheduler_config
    steps = gr.beam_max_decode_steps
    if (
        deploy.beam_width != (params.beam_width,) * steps
        or deploy.candidate_width != (WIDTH,) * steps
    ):
        raise ValueError(
            f"Unexpected Beam schedules: {deploy.beam_width}, {deploy.candidate_width}"
        )
    return {
        "beam_width": params.beam_width,
        "candidate_width": deploy.candidate_width[0],
        "sid_steps": steps,
        "max_tokens": params.max_tokens,
        "temperature": params.temperature,
        "length_penalty": params.length_penalty,
        "max_model_len": config.model_config.max_model_len,
        "max_num_batched_tokens": scheduler.max_num_batched_tokens,
        "ignore_eos": params.ignore_eos,
        "seed": config.model_config.seed,
        "batch_sizes": sorted(deploy.beam_batch_sizes, reverse=True),
        "tensor_parallel_size": config.parallel_config.tensor_parallel_size,
        "enable_prefix_caching": config.cache_config.enable_prefix_caching,
        "async_scheduling": scheduler.async_scheduling,
        "enable_chunked_prefill": scheduler.enable_chunked_prefill,
        "enforce_eager": config.model_config.enforce_eager,
        "beam_graph_enabled": gr.beam_graph_enabled,
        "prefill_graph_enabled": deploy.prefill_graph_enabled,
        "input_truncation": False,
        "sid_stage_vocab": gr.beam_sid_stage_vocab,
    }


def _gr_settings(
    device: Literal["cuda", "npu"], table_path: Path, digests: dict[str, str] | None
) -> dict[str, Any]:
    steps = SETTINGS["sid_steps"]
    gr: dict[str, Any] = {
        "worker_decision": True,
        "beam_width": [WIDTH] * steps,
        "candidate_width": [WIDTH] * steps,
        "max_decode_steps": steps,
        "beam_graph_enabled": SETTINGS["beam_graph_enabled"],
        "prefill_graph_enabled": SETTINGS["prefill_graph_enabled"],
        "sid_stage_vocab": SETTINGS["sid_stage_vocab"],
        "constraint_mode": "table" if digests is not None else "none",
    }
    if digests is not None:
        gr["constraint_table"] = {
            "path": str(table_path),
            "format": "constraint_table_v1",
            "backend": "platform" if device == "npu" else "cuda",
            "max_top_k": WIDTH,
            "digests": {"artifact": digests["artifact"], "tokenizer": digests["tokenizer"]},
        }
    return gr


def measure_group(
    model: Path,
    data: Path,
    kind: str,
    mode: str,
    output: Path,
    *,
    device: Literal["cuda", "npu"] = "cuda",
    shard: int | None = None,
) -> None:
    import pyarrow.parquet as pq
    import torch
    from transformers import AutoTokenizer

    from benchmarks.open_one_rec.open_one_rec_loader import DataLoaderWrapper
    from vllm_gr.config import GRConfig
    from vllm_gr.entrypoints.gr import GRLLM
    from vllm_gr.sampling_params import BeamSearchParams

    if device == "npu":
        import torch_npu

        from benchmarks.beam_search.runtime_checks_npu import verify_npu_workers

        if not torch_npu.npu.is_available():
            raise RuntimeError("Ascend full Recall requires an available NPU")

    tasks = groups_for_shard(shard)[kind]
    started = time.monotonic()
    memory = 0.5 if device == "npu" else _memory_utilization()
    tokenizer = AutoTokenizer.from_pretrained(model)
    raw = item.load_pid_mapping(str(data / f"sid2{kind.lower()}.json"))
    mapping = {code: _choose_item(entries) for code, entries in raw.items()}
    del raw
    constrained = mode == "constrained"
    table_path = output.with_suffix(".safetensors")
    result: dict[str, Any] = {"tasks": {}, "item_mapping_digest": _item_mapping_digest(mapping)}
    if constrained:
        result["digests"] = _compile_table(model, tokenizer, mapping, table_path)

    params = BeamSearchParams(
        beam_width=WIDTH,
        max_tokens=SETTINGS["max_tokens"],
        temperature=SETTINGS["temperature"],
        ignore_eos=SETTINGS["ignore_eos"],
        length_penalty=SETTINGS["length_penalty"],
        begin_token="<|sid_begin|>",
        end_token="<|sid_end|>",
        include_stop_str_in_output=True,
    )
    with GRLLM(
        model=str(model),
        dtype="bfloat16",
        gr=_gr_settings(device, table_path, result.get("digests")),
        attention_config={"backend": "CUSTOM"},
        tensor_parallel_size=SETTINGS["tensor_parallel_size"],
        seed=SETTINGS["seed"],
        async_scheduling=SETTINGS["async_scheduling"],
        enable_prefix_caching=SETTINGS["enable_prefix_caching"],
        enable_chunked_prefill=SETTINGS["enable_chunked_prefill"],
        enforce_eager=SETTINGS["enforce_eager"],
        max_model_len=MAX_MODEL_LEN,
        max_num_batched_tokens=TOKEN_BUDGET,
        max_num_seqs=WIDTH,
        max_logprobs=2 * WIDTH,
        gpu_memory_utilization=memory,
    ) as engine:
        config = engine.llm_engine.vllm_config
        if config.cache_config.gpu_memory_utilization != memory:
            raise ValueError("GPU memory utilization differs from the requested fraction")
        resolved = GRConfig.from_vllm_config(config)
        result["constraint_mode"] = _check_catalog(
            resolved.constraint_config, mode, result["digests"]["artifact"] if constrained else None
        )
        result["settings"] = _effective_settings(config, resolved, params)
        if result["settings"] != SETTINGS:
            raise ValueError(f"Unexpected effective Recall settings: {result['settings']}")
        if device == "npu":
            workers = verify_npu_workers(engine)
            print(f"Verified Ascend V2 workers: {workers}", flush=True)
            platform = {
                "device": torch_npu.npu.get_device_name(0),
                "torch_npu": str(torch_npu.__version__),
                "worker_identities": workers,
            }
        else:
            platform = {"device": torch.cuda.get_device_name(0), "cuda": torch.version.cuda}
        result["runtime"] = {
            **platform,
            "torch": str(torch.__version__),
            "vllm": version("vllm"),
            "entrypoint": engine.beam_search.__qualname__,
            "dtype": str(config.model_config.dtype).removeprefix("torch."),
            "gpu_memory_utilization": config.cache_config.gpu_memory_utilization,
        }
        print(
            f"Initialized {kind} {mode} in {time.monotonic() - started:.2f}s: "
            f"{result['runtime']} {result['settings']}",
            flush=True,
        )
        loader = DataLoaderWrapper(tokenizer=tokenizer, data_dir=str(data))
        for task in tasks:
            task_start = time.monotonic()
            count = pq.read_metadata(data / task / f"{task}_test.parquet").num_rows
            rows = loader.load_data(task, split="test", sample_ids=list(range(count)))
            if len(rows) != count:
                raise ValueError(f"{task}: loaded {len(rows)} of {count} test rows")
            print(f"Measuring {task} {mode} on all {count} prompts", flush=True)
            measurement = _measure_task(
                engine, params, tokenizer, list(rows.values()), mapping, kind, constrained
            )
            result["tasks"][task] = {
                "sample_count": count,
                "prompt_workload_digest": measurement["prompt_workload_digest"],
                "metrics": measurement["metrics"],
            }
            print(
                f"Completed {task} {mode} count={count} elapsed={time.monotonic() - task_start:.2f}s "
                f"metrics={measurement['metrics']}",
                flush=True,
            )
            del rows
    write_json(output, result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cuda", "npu"), default="cuda")
    parser.add_argument("--shard", type=int, choices=range(len(SHARDS)))
    parser.add_argument("model", type=Path)
    parser.add_argument("data", type=Path)
    parser.add_argument("kind", choices=GROUPS)
    parser.add_argument("mode", choices=MODES)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    measure_group(
        args.model,
        args.data,
        args.kind,
        args.mode,
        args.output,
        device=args.device,
        shard=args.shard,
    )
