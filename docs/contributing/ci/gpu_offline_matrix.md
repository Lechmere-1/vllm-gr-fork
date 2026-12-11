# GPU nightly offline matrix

The Buildkite `gpu-e2e-benchmark` job runs the GPU dashboard daily workloads
with Model Runner V2, OneRec-1.7B, and the pinned OpenOneRec-RecIF Video data.
The measurement driver was imported from
[DINGEde/vllm-gr-performance-dashboard](https://github.com/DINGEde/vllm-gr-performance-dashboard/tree/4c32a8af0bd8a8034c52f317781124aba94f6541/tools/daily_benchmark).
It preserves canonical probe-free paired cold/hit measurements, 100 prompts,
four warmup batches, concurrency one and 20 post-canonical diagnostic batches.
Each diagnostic miss/hit call contains 1/2/4 requests for batch size 1/2/4;
20 batches therefore cover 20/40/80 requests per side of the pair.
The driver uses `--diagnostic-batches`; `--diagnostic-prompts` remains an alias.
V2 attempts post-canonical stage diagnostics; failures are recorded separately
without discarding canonical E2E results. The standalone Worker CPU diagnostic
process from the dashboard is not part of this job.

The 34 scenarios in `tests/e2e/gpu_offline_scenarios.py` match all GPU V2
scenarios displayed by the dashboard rebuilt from `runs/` at the revision above:

- For each batch size 1/2/4, beam 128/256 at input 128/512/1024/5120/10240:
  30 scenarios.
- Batch 1 additionally runs beam 64 at input 1024 and beam 128 at input
  2048/4096: three scenarios.
- Batch 4 additionally runs the customer scenario at beam capacity 1024,
  input 4096: retained widths 256/512/1024, per-parent widths 256/128/64,
  three generated steps and 1000 returned results.

The totals are 13/10/11 scenarios for batch 1/2/4. This is a superset of the
nine defaults in the dashboard's `daily_runner.sh`; the committed page JSON
is not the source of truth because site publishing rebuilds it from `runs/`.

Run in a prepared CUDA environment with access to the gated dataset:

```bash
python -m pytest -sv --run-slow --strict-test-levels \
  -m 'l4 and gpu_test' tests/e2e/test_offline_benchmark_gpu.py
```

`GPU_BENCHMARK_SPECS` accepts space-separated entries from the checked-in matrix
(`beam:input:batch[:customer]`). `GPU_BENCHMARK_BATCH_SIZE` filters the default
matrix by 1, 2 or 4. `GPU_BENCHMARK_SCENARIO_TIMEOUT` defaults to 1500 seconds.
`VLLM_GR_TEST_MODEL` can supply a local model directory.

The Buildkite job timeout is 120 minutes. The matrix test timeout is 110
minutes, leaving time for job teardown and artifact upload.

Each scenario starts a separate driver process. On timeout or exit, its process
group is cleaned up. Failed scenarios do not stop the remaining matrix, but
fail the job at the end. Old artifacts are cleared even for subset runs.
Only completed raw `vllm-gr.offline.raw.v2` documents enriched with Buildkite
provenance are published to
`generated_data/benchmark_gpu_e2e/<slug>/vllm-gr-gpu-e2e.json`.
Buildkite archives those documents for downstream dashboard ingestion.
This job produces measurements; it does not add performance thresholds or
publish changes to the dashboard repository.

Standalone CLI runs default to V2 and normalize boolean runner spellings.
Explicit V1 selection is only for compatible historical runtime snapshots.
Nightly captures only its scenario's logical batch size to avoid unused Prefill
and Decode graphs. The active batch/input workload and timing protocol remain
unchanged; actual L4 capacity and replay still require hardware validation.
A shared compiled constraint artifact is reused only after validating the
catalog, tokenizer, vocabulary and artifact digests. Results are published by
atomic replacement, with UTF-8 JSON preserved.

Diagnostic raw results explicitly report `num_batches`, `num_requests` (per
miss/hit side) and `sample_unit: logical-batch`. For example, 20 batch-4 samples
mean 80 requests per side; phase arrays still have 20 observations. The legacy
raw.v2 `diagnostic.num_prompts` field remains a deprecated batch-count alias:
the existing dashboard summary multiplies it by the scenario batch size.
Consumers should use `num_requests` directly when present, without multiplying
it again. Disabled or discarded diagnostics report zero batches and requests.

Nightly passes `--gpu-memory-utilization 0.9` to fit the 24 GB L4 resource.
Buildkite #309 failed 24 scenarios at startup with insufficient KV cache using
the dashboard's 0.5 fraction; the standalone CLI retains that dashboard default.
The allocation fraction is recorded in each result's `engine_config`. This
resource-budget difference must be considered when comparing with L20 history;
the model length, batch, beam, capture shapes and input workload are unchanged.
The increased budget still requires a fresh L4 matrix run for validation.
