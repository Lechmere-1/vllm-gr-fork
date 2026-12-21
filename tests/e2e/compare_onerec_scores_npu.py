# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Compare matched OneRec recordings without loading a model or NPU runtime."""

import argparse
import math
from pathlib import Path
from typing import Any

from tests.helpers.result import read_json, write_json

_STAGES = ("SA", "SB", "SC")
_SWITCH = {"first": (2, 0), "single": (1, 0), "last": (2, 0)}
_KV = {"cold": (1, 0), "populate": (1, 0), "warm": (1, 128), "reuse": (1, 128), "miss": (1, 0)}
_MODES = {"eager": _SWITCH, "graph": _SWITCH, "user-kv": _KV}


def _scores(rows: list[list[Any]], step: int, width: int) -> dict[tuple[int, ...], float]:
    if not rows or len(rows) != width:
        raise ValueError(f"Expected {width} beams at step {step}")
    result = {}
    for row in rows:
        if len(row) != step + 1 or any(type(t) is not int or t < 0 for t in row[:-1]):
            raise ValueError(f"Invalid SID prefix at step {step}")
        key, score = tuple(row[:-1]), row[-1]
        if key in result or type(score) not in (int, float) or not math.isfinite(score):
            raise ValueError(f"Duplicate prefix or invalid score at step {step}")
        result[key] = float(score)
    return result


def _history(
    case: dict[str, Any], index: int, width: int
) -> dict[str, dict[tuple[int, ...], float]]:
    history: dict[str, dict[tuple[int, ...], float]] = {}
    for j, stage in enumerate(_STAGES):
        scores = _scores(case["stages"][j][index], j + 1, width)
        if j:
            parents = history[_STAGES[j - 1]]
            for prefix in scores:
                if prefix[:-1] not in parents:
                    prompt = case["prompt_sha256"][index]
                    raise ValueError(f"Missing parent for prompt {prompt} at {stage}: {prefix}")
        history[stage] = scores
    return history


def compare_cases(
    left: dict[str, Any], right: dict[str, Any], *, width: int = 8, cross_batch: bool = False
) -> list[dict[str, Any]]:
    """Align by prompt and SID prefix. Only the shared first prompt crosses batches."""
    for case in (left, right):
        ids = case["prompt_sha256"]
        if (
            not ids
            or not all(ids)
            or len(set(ids)) != len(ids)
            or len(case["stages"]) != 3
            or any(len(batch) != len(ids) for batch in case["stages"])
        ):
            raise ValueError("Incomplete prompt or stage data")
    ids = left["prompt_sha256"]
    if cross_batch:
        if len(ids) <= 1:
            raise ValueError("Expected a multi-request reference")
        ids = ids[:1]
    if ids != right["prompt_sha256"]:
        raise ValueError("Cannot compare different prompts or batch order")

    rows = []
    for i, prompt in enumerate(ids):
        stages: dict[str, Any] = {}
        first = None
        first_set_change = None
        left_history = _history(left, i, width)
        right_history = _history(right, i, width)
        for stage in _STAGES:
            a, b = left_history[stage], right_history[stage]
            shared = a.keys() & b.keys()
            if first_set_change is None and len(shared) != width:
                first_set_change = stage
            worst = max(sorted(shared), key=lambda k: abs(a[k] - b[k]), default=None)
            delta = abs(a[worst] - b[worst]) if worst is not None else None
            stages[stage] = {"overlap": len(shared), "width": width, "max_abs_delta": delta}
            if worst is not None and delta:
                stages[stage]["largest_change"] = {
                    "prefix": list(worst),
                    "left": a[worst],
                    "right": b[worst],
                }
            # Intermediate buffers are in execution order. Only SC is ranked.
            if stage == "SC":
                stages[stage].update(
                    same_rank=sum(x == y for x, y in zip(a, b, strict=True)),
                    top1=next(iter(a)) == next(iter(b)),
                    scores_close=len(shared) == width
                    and all(abs(a[k] - b[k]) <= max(1e-4, 1e-5 * abs(a[k])) for k in shared),
                )
            if first is None and (
                len(shared) != width
                or delta != 0
                or (stage == "SC" and stages[stage]["same_rank"] != width)
            ):
                first = stage
        rows.append(
            {
                "prompt_sha256": prompt,
                "first_change": first,
                "first_set_change": first_set_change,
                "stages": stages,
            }
        )
    return rows


def _load(root: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    data = {}
    metadata: dict[str, Any] = {}
    for mode, expected in _MODES.items():
        recording = read_json(root / mode / "scores.json")
        cases = recording.pop("cases")
        if recording.pop("mode") != mode or cases.keys() != expected.keys():
            raise ValueError(f"Incorrect or incomplete cases in {root / mode}")
        if metadata and metadata != recording:
            raise ValueError(f"Mixed environments in {root}")
        metadata = recording
        if not all(
            metadata[key] for key in ("model", "device", "versions", "dtype", "cann")
        ) or not all(metadata["digests"][key] for key in ("artifact", "tokenizer")):
            raise ValueError(f"Missing environment identity in {root}")
        for name, (batch, cached) in expected.items():
            case = cases[name]
            if (
                len(case["prompt_sha256"]) != batch
                or case["cached_tokens"] != cached
                or case["query_tokens"] != (256 if mode == "user-kv" else 128) - cached
                or case["prefill_layout"] != (None if mode == "eager" else "TND")
                or case["full_dispatches"] != (0 if mode == "eager" else 2)
                or case["fallbacks"] != 0
            ):
                raise ValueError(f"Unexpected shape, cache or graph evidence: {mode}/{name}")
            if mode == "user-kv":
                managed = name in ("populate", "reuse", "miss")
                observed = case.get("user_kv_cached_tokens")
                if (
                    type(case.get("computed_tokens")) is not int
                    or case["computed_tokens"] != cached
                    or case.get("user_kv_managed") is not managed
                    or "user_kv_cached_tokens" not in case
                    or (managed and type(observed) is not int)
                    or observed != (cached if managed else None)
                ):
                    raise ValueError(f"Missing or invalid User KV evidence: {mode}/{name}")
        data[mode] = cases
    if data["user-kv"]["populate"]["prompt_sha256"] == data["user-kv"]["warm"]["prompt_sha256"]:
        raise ValueError("Expected a different suffix after the shared prefix")
    return metadata, data


def compare(reference: Path, candidate: Path) -> dict[str, Any]:
    a, left = _load(reference)
    b, right = _load(candidate)
    for key in ("device", "model", "dtype", "digests"):
        if a[key] != b[key]:
            raise ValueError(f"Different {key} across recordings")
    comparisons = {}
    failures = []

    def add(
        label: str, x: dict[str, Any], y: dict[str, Any], policy: str, *, cross_batch: bool = False
    ) -> None:
        rows = compare_cases(x, y, cross_batch=cross_batch)
        comparisons[label] = {"policy": policy, "rows": rows}
        for i, row in enumerate(rows):
            final = row["stages"]["SC"]
            if policy != "diagnostic" and (
                final["same_rank"] != final["width"]
                or (policy == "scores" and not final["scores_close"])
            ):
                failures.append(f"{label}[{i}]")

    for side, data in (("reference", left), ("candidate", right)):
        for case in _SWITCH:
            add(f"{side}/eager-graph/{case}", data["eager"][case], data["graph"][case], "scores")
        for mode in ("eager", "graph"):
            sweep = data[mode]
            add(f"{side}/{mode}/return", sweep["first"], sweep["last"], "scores")
            add(
                f"{side}/{mode}/batch",
                sweep["first"],
                sweep["single"],
                "diagnostic",
                cross_batch=True,
            )
        kv = data["user-kv"]
        add(f"{side}/apc", kv["cold"], kv["warm"], "tokens")
        add(f"{side}/user-hit", kv["warm"], kv["reuse"], "scores")
        add(f"{side}/user-miss", kv["cold"], kv["miss"], "scores")
    for mode, cases in _MODES.items():
        for case in cases:
            add(f"version/{mode}/{case}", left[mode][case], right[mode][case], "diagnostic")
    return {"reference": a, "candidate": b, "comparisons": comparisons, "failures": failures}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = compare(args.reference, args.candidate)
    write_json(args.output, report)
    for label, group in report["comparisons"].items():
        for i, row in enumerate(group["rows"]):
            if row["first_change"]:
                sc = row["stages"]["SC"]
                print(
                    f"{label}[{i}] first={row['first_change']} overlap={sc['overlap']}/{sc['width']} "
                    f"same_rank={sc['same_rank']} max_abs_delta={sc['max_abs_delta']}"
                )
    if report["failures"]:
        raise SystemExit(f"Failed controls: {report['failures']}")


if __name__ == "__main__":
    main()
