# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Replay both baseline policies on one set of observations for PR review."""

import argparse
import subprocess
from decimal import Decimal
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory

from benchmarks.baseline import read_baseline, write_json
from benchmarks.beam_search.compare_recall_baseline import (
    RECALL_SAMPLE_IDS,
    TASKS,
    TIER_TASKS,
    _select_recall_baseline,
    check_run_commit,
    has_ready_graph_stats,
    read_recall_baseline,
    recall_floors,
    recall_verdict,
    summarize,
)

# Use the shared gate when available. Before #1154 the GPU test owns these helpers.
if find_spec("tests.e2e.beam_performance_gate") is not None:
    from tests.e2e import beam_performance_gate as performance_gate
else:
    from tests.e2e import test_beam_v1_performance_gpu as performance_gate

RECALL = "tests/baseline/beam_v1_recall_gpu.json"
LEGACY_RECALL = "tests/baseline/beam_v1_recall.json"
SAMPLE_IDS = Path(RECALL).with_name(RECALL_SAMPLE_IDS.name).as_posix()
LATENCY = "tests/baseline/beam_v1_performance.json"
ERRORS = (ValueError, KeyError, TypeError, AttributeError, IndexError, OSError, OverflowError)


def literal(value):
    """Keep filenames, device names and diagnostics inside one Markdown code span."""
    return "`" + " ".join(str(value).split()).replace("`", "'") + "`"


def row(metric, old, new, measured, before, after, *, percent=False):
    values = [old, new, *measured]
    rendered = [format(value, ".6%" if percent else ".8g") for value in values]
    # Do not let rounding hide a difference that the gate evaluated.
    if len(set(rendered)) < len(set(values)):
        rendered = [f"{Decimal(str(value)):%}" if percent else str(value) for value in values]
    old, new, *observations = rendered
    measured = ", ".join(observations)
    flag = ""
    if after == "PASS":
        if before == "FAIL":
            flag = "**FAIL -> PASS**"
        elif before == "PENDING":
            flag = "**Confirmation no longer required**"
    return f"| {metric} | {old} | {new} | {measured} | {before} | {after} | {flag} |"


def table(unit, rows):
    return [
        "",
        f"| Metric ({unit}) | Old limit | New limit | Measured | Old | New | Review |",
        "| --- | ---: | ---: | ---: | --- | --- | --- |",
        *rows,
    ]


def calibration_source(profile):
    """Match the first three observations to run numbers, independent of metadata order."""
    source = profile.get("source_ci", {})
    default = source.get("commit", profile.get("commit"))
    overrides = {}
    for run in source.get("calibration_runs", []):
        number = run["number"]
        if type(number) is not int or number < 1 or number in overrides:
            raise ValueError("Invalid or duplicate calibration run number")
        overrides[number] = run.get("commit", default)
    commits = [overrides.get(number, default) for number in (1, 2, 3)]
    if not all(isinstance(commit, str) and commit.strip() for commit in commits):
        raise ValueError("Missing calibration source commit")
    if len(set(commits)) == 1:
        return f"Source commit {literal(commits[0])}"
    runs = [f"Run {number} {literal(commit)}" for number, commit in enumerate(commits, 1)]
    return f"Source commits ({', '.join(runs)})"


def recall_rows(old, new, device, args):
    profiles = [
        _select_recall_baseline(read_recall_baseline(path), device)[0] for path in (old, new)
    ]
    tier = args.recall_tier
    selected = TASKS if tier is None else TIER_TASKS[tier]
    if args.recall_dir:
        candidate, result, _, _ = summarize(args.recall_dir, args.repeats, tier=tier)
        if candidate["runtime_provenance"]["accelerator"].strip().casefold() != device.casefold():
            raise ValueError("Recordings are for a different accelerator")
        runs = result["runs"]
        for run in runs:
            check_run_commit(run, candidate["commit"])
        if not has_ready_graph_stats(runs, "cuda"):
            raise ValueError("CUDA Recall recordings require native_v2 graph statistics")
        source = f"Source commit {literal(candidate['commit'])}"
        values = {task: [run["tasks"][task]["recall@32"] for run in runs] for task in selected}
    else:
        candidate = profiles[1]
        source = calibration_source(candidate)
        values = candidate["calibration_sid_recall32"]
    floors = []
    for profile in profiles:
        for key in ("metric_scale", "sample_selection"):
            if profile.get(key) != candidate.get(key):
                raise ValueError(f"Recall input differs in {key}")
        limits, _ = recall_floors(
            profile, candidate, prefill_bucket_grid=args.prefill_bucket_grid, tier=tier
        )
        floors.append(limits)

    notes = []
    if args.prefill_bucket_grid:
        notes.append(f"Both policies use the supplied grid {literal(args.prefill_bucket_grid)}.")
    for key in ("runtime_provenance", "environment_binding"):
        if profiles[0].get(key) != profiles[1].get(key):
            notes.append(f"Review changed {literal(key)} before accepting the calibration.")
    rows = []
    for task in selected:
        observations = values[task][:3]
        before, after = (limits[task] for limits in floors)
        rows.append(
            row(
                task,
                before,
                after,
                observations,
                recall_verdict(observations, before),
                recall_verdict(observations, after),
                percent=True,
            )
        )
    return [
        *notes,
        f"{source}. "
        "The first run screens each task. Only three misses on that task confirm failure.",
        *table("SID Recall@32 minimum", rows),
    ]


def latency_rows(old, new, device, args):
    accepted = performance_gate.load_baseline(old, accelerator=device)
    proposed = performance_gate.load_baseline(new, accelerator=device)
    if args.latency_result:
        measurements = [performance_gate.load_baseline(args.latency_result)["reference"]]
    elif proposed["schema_version"] == performance_gate.CALIBRATED_SCHEMA_VERSION:
        measurements = proposed["calibration"]["measurements"]
    else:
        # A single-run device override can inherit calibration from the shared profile.
        measurements = [proposed["reference"]]
    lines = []
    if accepted["reference"]["runtime"] != proposed["reference"]["runtime"]:
        lines.append("Runtime provenance changed. Review the calibration environment.")
    for index, measurement in enumerate(measurements, 1):
        if measurement["runtime"]["device"].strip().casefold() != device.casefold():
            raise ValueError("Recordings are for a different accelerator")
        with TemporaryDirectory() as scratch:
            result = Path(scratch) / "measurement.json"
            write_json(result, performance_gate.make_baseline(measurement))
            a, b = (
                performance_gate.compare_performance_baseline(path, result) for path in (old, new)
            )
        rows = [
            row(
                f"B={x['batch_size']} {x['metric']}",
                x["baseline_ms"] * (1 + x["max_regression_percent"] / 100),
                y["baseline_ms"] * (1 + y["max_regression_percent"] / 100),
                [x["measured_ms"]],
                x["status"],
                y["status"],
            )
            for x, y in zip(a["rows"], b["rows"], strict=True)
        ]
        lines.extend(
            [
                f"Run {index}, commit {literal(measurement['commit'])}.",
                *table("latency maximum, ms", rows),
                "",
            ]
        )
    return lines


def devices(path, kind):
    doc = read_baseline(path)
    if "hardware_baselines" in doc:
        names = doc["hardware_baselines"].keys()
    elif kind == RECALL:
        names = [doc["runtime_provenance"]["accelerator"]]
    else:
        names = [doc["reference"]["runtime"]["device"]]
    models = {name.strip().casefold(): name.strip() for name in names}
    if not models or "" in models or len(models) != len(names):
        raise ValueError("Missing or duplicate hardware profile")
    return models


def compare_files(kind, old, new, args):
    lines = []
    before, after = devices(old, kind), devices(new, kind)
    recorded = args.recall_dir if kind == RECALL else args.latency_result
    evaluate = recall_rows if kind == RECALL else latency_rows
    for key, device in (before | after).items():
        lines.extend(["", f"#### {literal(device)}", ""])
        if key not in before or key not in after:
            change = "Added" if key in after else "Removed"
            lines.append(f"{change} device. No paired baseline. Review calibration evidence.")
            continue
        if recorded:
            lines.append(f"Recorded results from {literal(recorded)}.")
        else:
            lines.append("Historical replay of proposed calibration data. No new GPU run.")
        try:
            lines.extend(evaluate(old, new, device, args))
        except ERRORS as exc:
            lines.append(f"**Not comparable** {literal(exc)}. Review or recalibrate this workload.")
    return lines


def git(*args):
    return subprocess.check_output(["git", *args])


def snapshot(directory, revision, name):
    """Keep each policy and its optional sample list at the same Git revision."""
    directory.mkdir()
    path = directory / Path(name).name
    path.write_bytes(git("cat-file", "blob", f"{revision}:{name}"))
    if name in (RECALL, LEGACY_RECALL) and git("ls-tree", revision, "--", SAMPLE_IDS):
        path.with_name(RECALL_SAMPLE_IDS.name).write_bytes(
            git("cat-file", "blob", f"{revision}:{SAMPLE_IDS}")
        )
    return path


def report(args):
    head = git("rev-parse", "HEAD").decode("ascii").strip()
    changes = git(
        "diff", "--no-renames", "--name-status", "-z", args.base, head, "--", "tests/baseline/"
    ).split(b"\0")[:-1]
    if not changes:
        return ""
    lines = [
        "## Baseline review",
        "",
        f"Base {literal(args.base)} and checkout {literal(head)}. Advisory only.",
        "Both decisions apply the checkout's gate logic to the same observations.",
    ]
    files = {
        raw.decode("utf-8", errors="replace"): status
        for status, raw in zip(changes[::2], changes[1::2], strict=True)
    }
    # Moving the IDs out of the GPU reference defeats Git's rename detection.
    previous_recall = RECALL
    if files.get(LEGACY_RECALL) == b"D" and files.get(RECALL) == b"A":
        previous_recall = LEGACY_RECALL
        del files[LEGACY_RECALL]
        files[RECALL] = b"M"
    if SAMPLE_IDS in files and RECALL not in files and git("ls-tree", head, "--", RECALL):
        # ID-only changes affect both devices even when their thresholds are unchanged.
        files[RECALL] = b"M"
    for name, status in files.items():
        lines.extend(["", f"### {literal(name)}", ""])
        if name == SAMPLE_IDS:
            lines.append("Shared CUDA and Ascend Recall inputs. Review both calibrations.")
        if status != b"M" or name not in (RECALL, LATENCY):
            lines.append(f"Manual review required (git status {literal(status.decode())}).")
            continue
        with TemporaryDirectory() as directory:
            previous = previous_recall if name == RECALL else name
            old = snapshot(Path(directory) / "old", args.base, previous)
            new = snapshot(Path(directory) / "new", head, name)
            try:
                lines.extend(compare_files(name, old, new, args))
            except ERRORS as exc:
                lines.append(f"**Not comparable** {literal(exc)}. Check baseline format.")
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", required=True, help="Full PR base commit SHA")
    parser.add_argument("--latency-result", type=Path, help="Beam result_*.json")
    parser.add_argument("--recall-dir", type=Path, help="Root of the Recall runs")
    parser.add_argument(
        "--recall-tier", choices=TIER_TASKS, help="Tier in --recall-dir. Omit for all five tasks."
    )
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--prefill-bucket-grid", help="Effective Recall grid, comma separated")
    args = parser.parse_args()
    if len(args.base) != 40 or any(c not in "0123456789abcdef" for c in args.base.lower()):
        parser.error("--base must be a full commit SHA")
    if not args.recall_dir and (args.recall_tier or args.prefill_bucket_grid or args.repeats != 1):
        parser.error("Recall overrides require --recall-dir")
    print(report(args), end="")


if __name__ == "__main__":
    main()
