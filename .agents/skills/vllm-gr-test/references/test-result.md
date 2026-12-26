# Write a reproducible Test Result

Return Markdown for the [PR template](../../../../.github/PULL_REQUEST_TEMPLATE.md).
Fill in the block below from observed results. Group checks that share a
revision and environment. Omit inapplicable fields and flag missing evidence
explicitly.

````markdown
## Test Result

- Base `<sha>`, head `<sha>`. Tested `<sha or local patch on sha>`.
- Environment: <OS, Python, packages and relevant settings>.
- Device runs: <hardware, driver, runtime versions, model ID and revision, runner and graph mode>.

### <Check> - <passed | failed | skipped | not-run>

**Command**

```bash
# Paste the command you ran from the repository root.
```

- Evidence: <input, expected vs observed result, counts and artifact link or output path>.
- Coverage gap: <what remains unverified and why>.

**Follow-up** on <required environment>

```bash
# Paste the exact command to run next.
```
````

Use `Command` only for commands that ran. Omit it for `not-run` checks.
Put proposed commands only under `Follow-up`. Keep multiline commands in
fenced `bash` blocks so copying from the rendered PR preserves line breaks.

Use full SHAs when available. For CI, identify the checkout the job used,
including a synthetic merge and its parents. For local edits, supply the
patch or a stable link including relevant untracked files. Record required
environment variables without secrets. If the tested revision differs from
the proposed change, including after a rebase, attribute results to the
tested revision and identify which paths still need verification.

- Use `passed` only for assertions that ran and held. Report collection or
  setup errors as `failed` at that step and the unexecuted test as `not-run`.
- Use `skipped` for a runner-reported skip and include the reason. Split
  mixed outcomes by case or parameter. An empty selection leaves the
  intended check `not-run`.

## Match each claim to its evidence

Follow the [project reporting rules](../../../../AGENTS.md#validation-and-reporting)
and [benchmark acceptance guide](../../../../docs/contributing/ci/benchmark_acceptance.md).

| Claim | Include in the report |
| --- | --- |
| Correctness | Trigger reaching the change, expected and observed tokens, scores, order or state. Identify mocks and any bypassed operators. |
| Graph replay | Phase, shape, mode and measured per-worker replay and fallback deltas or dispatch logs. Exclude warmup. |
| Accuracy | Per-task metric, ordered input identity, constraints and beam width. For comparisons, identify the matching device baseline by path and revision. Label SID and item Recall separately. |
| Performance or memory | Base and head on the same hardware and workload, warmup, repetitions and raw measurements. Separate kernel timing from end-to-end results. |

## Two Ascend examples

These are hypothetical outcomes for the same change. Report them separately.

1. **Eager KV reorder passed, Decode replay not-run.** Both requests read
   their own parents' keys and values in the eager operator test. Even if
   graph capture succeeded at startup, this run supplied no measured
   [replay counters](../../vllm-gr-pr-review/references/review-cases.md#cuda-and-ascend-replay).
2. **Calibration passed, historical SID floor not-run.** Suppose the
   [Ascend Recall job](https://github.com/vllm-project/vllm-gr/issues/1142)
   verified Decode replay. Link `b4_repeat_summary.json` for the per-worker
   replay and fallback counts in `runs[].tasks.<task>.graph_runtime.decode_workers`.
   Link `b4_baseline_candidate.json` for the proposed baseline. Calibration
   had no historical floor to compare against.

For follow-up on a prepared Ascend device, copy the applicable command from
the acceptance guide. [Calibration](../../../../docs/contributing/ci/benchmark_acceptance.md#establish-the-first-device-reference)
can verify Decode replay before a baseline exists.
[Enforcement](../../../../docs/contributing/ci/benchmark_acceptance.md#enforce-the-reviewed-ascend-baseline)
checks both replay and the historical SID floors once a reviewed baseline
matches the device.
