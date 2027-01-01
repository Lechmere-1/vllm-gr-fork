# Native Ascend backend

The vLLM-GR wheel ships `vllm_ascend_native` alongside `vllm_gr`. Native modules
can import their runtime dependencies and each other. They must load with
the entire `vllm_gr` package unavailable. The [boundary tests](../tests/platforms/test_runtime_boundaries.py)
check imports and exercise worker startup and shutdown in an isolated process.

The [GR worker](../vllm_gr/platforms/npu/gr/worker.py) extends the
[native worker](worker/worker.py). GR supplies model capabilities, a
[constraint provider](../vllm_gr/platforms/npu/gr/beam/provider.py) and a
stage adapter to one [native runner](worker/model_runner.py). External GR
platforms reusing this worker for Beam or CUSTOM attention must supply
`get_stage_adapter()`. The GR worker checks the adapter before installing
the platform in the process.

- [GR stage handling](../vllm_gr/platforms/npu/gr/runner.py) pairs execution
  with sampling and retirement. After model loading, [GR configuration](../vllm_gr/platforms/npu/gr/config.py)
  checks the stage LM head and [SID parsing](../vllm_gr/platforms/npu/gr/sid_vocab.py)
  validates token names. [Projection](../vllm_gr/platforms/npu/gr/beam/projection.py)
  checks IDs against the logical vocabulary before indexing device weights.
- [Beam execution](../vllm_gr/platforms/npu/gr/beam/runner.py) owns one session
  and selects table, SID or unconstrained candidates.
  [GR output handling](../vllm_gr/platforms/npu/gr/output.py) builds normal,
  rejected and retirement responses and formats terminal results.
- [GR graph configuration](../vllm_gr/platforms/npu/gr/graph.py) translates
  deployment policy into native graph settings. The [graph manager](graph/manager.py)
  owns capture buffers and replay. The runner releases its resources at shutdown.
- [Async output](worker/async_output.py) owns the transfer until the copy
  event completes. A failed wait preserves the session and buffers. After
  a successful wait, even a formatting error releases ownership exactly once.

## Upstream contracts and local changes

Check the revisions in the [NPU image](../docker/Dockerfile.npu.ci)
and the [runtime version checks](../vllm_gr/platforms/compat.py) together on upgrades.
The current image builds vLLM `v0.36.0` (`770a0d5e`) with the empty target
and the Beam operators from ops-rec `9203d491`.

| Upstream source or interface | Local adaptation |
| --- | --- |
| vLLM `platforms/interface.py` and `v1/worker/worker_base.py` | [Platform](platform.py) selects the native worker and maps the previous worker path. [Worker](worker/worker.py) initializes one Ascend rank and owns device teardown. |
| vLLM `v1/core/sched/output.py` and `v1/outputs.py` | [Model runner](worker/model_runner.py) builds native empty outputs. Async Beam completion implements `AsyncModelRunnerOutput`. |
| vLLM `v1/attention/backend.py` and `v1/kv_cache_interface.py` | [Attention](attention/backend.py) handles paged Prefill KV. [Graph management](graph/manager.py) keeps capture and replay buffers alive. |
| ops-rec operator schemas | [Operator loading](ops/xllm/loader.py), [XAttention](ops/xllm/xattention.py) and [Beam selection](ops/xllm/beam.py) adapt Decode inputs and reorder suffix KV. |

See [UPSTREAM.md](UPSTREAM.md) for the tracked hardware helper, manual
ports and focused upgrade tests.

## Upgrade checks

From the repository root, check import isolation and run the host contracts.

```bash
python -m pytest --strict-test-levels tests/platforms/test_runtime_boundaries.py
python -m pytest -c tests/ascend/pytest.ini -p tests.level_plugin --strict-test-levels \
  -m 'cpu_test and (l1 or l2 or l3)' tests/ascend
```

On a [prepared A2](../docs/getting_started/installation/npu.md), run
the Ready selection for real operators and async transfers. With the OneRec
model available, also check graph shape changes and dynamic Beam output.

```bash
bash tools/ci/run_native_npu_tests.sh ready
python -m pytest --strict-test-levels --run-slow \
  tests/e2e/test_onerec_public_api_npu.py::test_onerec_npu_graph_shape_switch \
  tests/e2e/test_dynamic_beam_npu.py::test_npu_dynamic_beam_full_model_eager_graph
```
