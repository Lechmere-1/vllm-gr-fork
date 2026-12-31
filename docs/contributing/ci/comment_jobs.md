# Run Buildkite jobs from a PR comment

Authorized maintainers can request one or more jobs in a single PR comment.
Post one command per line, without Markdown fences or other text. Blank
lines are ignored. For example, this requests one NPU job and two CUDA jobs.

```text
/ci-npu npu-decode-benchmark
/ci-cuda l3-gpu-engine-entrypoint-startup
/ci-cuda unit-tests
```

Use the exact, case-sensitive YAML `key` or `label` of a command step on
`main`. For example, the following comment requests the same jobs by label.
The CUDA Ready and Merge files both have a `Unit tests` step, so specify
the tier with `ready/`, `merge/` or `nightly/` to resolve a duplicate name.

```text
/ci-npu NPU Decode benchmark (L4 - label_cond, interactive)
/ci-cuda Engine Entrypoint Startup Test
/ci-cuda ready/Unit tests
```

You can also copy the two generated Ready L3 labels directly from Buildkite.
`/ci-cuda Ready L3: OneRec V1 Scheduler Test` selects `l3-gpu-onerec-v1-scheduler`,
and `/ci-npu Ready L3: NPU Native E2E Test` selects `l3-npu-e2e`. Each refers
to the original Merge job, so requesting both its label and key runs it once.

Each platform resolves its own commands independently and builds one
shared image. Repeating a job by key or label runs it once. Each job keeps
its usual hardware, timeout, retries and artifacts. An unknown or ambiguous
name, a group, or a job with extra dependencies or conditions prevents all
uploads for that platform. A malformed command line fails both selectors.

## Operator setup

Create **two separate pipelines** named `vllm-gr-cuda-comment` and
`vllm-gr-npu-comment`. Keep the existing full pipeline and its required
status unchanged. Enable commit statuses on the new pipelines with
distinct contexts `buildkite/vllm-gr-cuda-comment` and
`buildkite/vllm-gr-npu-comment`. Neither belongs in the required checks.

1. Configure [GitHub comment triggers](https://buildkite.com/docs/pipelines/source-control/github)
   with the respective command word `/ci-cuda` or `/ci-npu` and contains
   matching. Enable [issue comments and pull requests on the webhook](https://buildkite.com/docs/pipelines/source-control/github#configure-the-github-webhook-for-issue-comments).
   Buildkite needs a pull request event to identify the branch and commit.
   After enabling these events, open a new PR or push a commit to an
   existing PR before posting its first command.
   Disable ordinary push and PR builds, merge checkouts, and skipping
   repeated builds for one commit on these two pipelines.
2. Set `GR_CI_MAINTAINER_IDS` in protected pipeline settings to a
   space-separated list of authorized numeric GitHub user IDs. The
   selector checks these in addition to Buildkite's trusted-author check.
   Use isolated agents with repository hooks disabled. Never put tokens
   in the selector or use a PR-supplied selector.
3. Run the following command in the **Buildkite Steps editor** on the
   CPU queue with Git, Python and PyYAML. Keep the command in pipeline
   settings. Fetch the protected base from the upstream repository and
   leave the working directory at the original PR checkout. Keep the
   [double dollar signs](https://buildkite.com/docs/pipelines/configure/environment-variables#runtime-variable-interpolation)
   so the shell expands `$trusted` after `mktemp` runs.

```bash
set -euo pipefail
trusted=$(mktemp -d)
git fetch --no-tags https://github.com/vllm-project/vllm-gr.git refs/heads/main
git archive FETCH_HEAD .buildkite | tar -x -C "$$trusted"
python3 -I "$$trusted/.buildkite/common/scripts/comment_job.py"
```

The selector reads the [original webhook](https://buildkite.com/docs/pipelines/configure/build-meta-data)
and matches its comment ID to `BUILDKITE_GITHUB_COMMENT_ID`. The trigger
commit must match the checkout. Every uploaded step checks that SHA again
before running any script from the checkout. No step resolves a moving PR branch. A missing
webhook, a changed checkout or an unrecognized command fails the
comment build. Post a fresh command after updating the PR.

Choose the [Recall job key](benchmark_acceptance.md#recall-job-layout)
for the desired level. For example, `/ci-npu l2-npu-decode-benchmark` runs
video on Ready and `/ci-cuda l3-decode-benchmark` runs ad and product on Merge.
The original keys `/ci-cuda decode-benchmark` and `/ci-npu npu-decode-benchmark`
select Nightly with a 90-minute timeout. The previous labels `Decode benchmark`
and `NPU Decode benchmark` also select these jobs.

The older commands `/ci-cuda ready/decode-benchmark` and
`/ci-npu ready/npu-decode-benchmark` select Ready on a tiered checkout.
To run all five datasets on a tiered checkout, request the three jobs for
that platform in one comment. For example, use these commands for CUDA.

```text
/ci-cuda l2-decode-benchmark
/ci-cuda l3-decode-benchmark
/ci-cuda decode-benchmark
```

On a checkout without the tier marker, the old Ready selectors and the
unprefixed keys run the full L4 gate with the previous 360-minute timeout.
Explicit L2 and L3 Recall selectors require a tiered checkout. On an older
checkout the selector rejects them before upload and prints the full gate command.
The NPU command also enables calibration when the pinned gate supports it
and its separate Ascend baseline is missing.

Before opening access, try the mixed comment above on a test PR. Verify
that each platform builds one image and runs only its requested jobs. Check that each
reports only its own status on the triggering commit and that a full
build is still required. Test with an unlisted account and a conflicting
head SHA. Neither should upload test jobs.
