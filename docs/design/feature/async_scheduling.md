# Asynchronous scheduling

Each beam Decode consumes token IDs selected by the previous stage. EngineCore
can issue the next stage before the worker acknowledges the previous one, so
the CUDA worker prepares the next input layout while the GPU is still selecting
beams. Selected tokens stay on the device. CUDA and Ascend share the scheduler
but implement the handoff differently.

## Scheduling model

### Batch ownership

The GR scheduler gives one fixed batch at a time ownership of native
scheduling. With the default FCFS policy, waiting batches are selected in
submission order. With the priority policy, the first request in each batch
sets its order by numeric priority, arrival time and request ID. Lower
priority values are selected first. While a batch owns execution, the native
scheduler can see and schedule only that batch's members: ordinary requests
are held back, and any allocation outside the owner raises. Up to two stages
of the owning batch can await acknowledgement. The scheduler selects waiting
batches when unpaused and can reconsider its selection until the first stage
is issued.

### Native request accounting

The native scheduler tracks one request per prompt and allocates paged KV for
the prompt plus every reserved Decode position in the first allocation. Prefill
selects the first token for each retained beam. Each subsequent Decode advances
the native request by one position while the worker evaluates that request's
surviving beams.

For a 128-token prompt and a three-token output, the reservation covers 130
positions: the prompt plus two Decode inputs. Cached prefix blocks count toward
that reservation. The scheduler rejects a batch whose full extent exceeds the
model context or the KV block pool, and rejects a native split of the batch or
a partial Prefill after generation has started.

## CUDA dispatch timeline

Preparing the layout for step *k+1* depends on the scheduled shape, and running
its forward depends on the tokens selected at step *k*. The figure follows two
nonterminal steps from left to right; arrows show dependencies. The status copy
uses its own stream.

![Swimlane timeline: the worker host prepares layout k+1 while the compute stream selects tokens for k, and the copy stream records status.](../../assets/async_scheduling_timeline.svg)

| Color | Meaning |
| --- | --- |
| Green | Execution context: worker host, compute stream or copy stream. |
| Pink | Sampling and token selection. |
| Orange | Host layout preparation and the next Decode. |
| Cyan | Status copy on its own stream. |

The CUDA ModelRunner V2 can update native request state as soon as the first
Decode layout is ready. Native Prefill builds a fresh `InputBatch` for every
step, so the native-output fence over Prefill inputs is a no-op. GR Decode
still reuses two pinned host slots and waits for a slot's previous H2D copy
when necessary before overwriting it.

## Ascend stage execution

One Ascend runner handles every stage of the batch. It samples its pending
forward before accepting another stage, returns a receipt to EngineCore and
keeps the selected token IDs on the NPU. Two prompts with input width three
advance one position each in the scheduler and produce six physical Decode
rows. See [Ascend Decode execution](npu_decode_execution.md).

## Completion and cancellation

![Beam session lifecycle: normal completion moves through Admitted, Owned, Issuing and Draining. Retirement follows confirmed release, with a separate cleanup step when needed. Dashed red paths show queued and active cancellation.](../../assets/async_scheduling_lifecycle.svg)

| Color or line | Meaning |
| --- | --- |
| Green | Admitted batch. |
| Pink | Ownership and release bookkeeping. |
| Orange | Stage issue or drain. |
| Cyan | Retired terminal state. |
| Dashed red | Cancellation path. |

EngineCore delivers the terminal result after issued stages drain and the
worker confirms release for the matching session and owner generation. On
Ascend, final sampling builds the result, releases the Beam state and sets
`resources_released` in the same receipt. If stages have drained but the worker
still owns resources, the scheduler issues a zero-token cleanup and waits for
its acknowledgement. The native member requests are then finished and
suppressed; the frontend-visible finish reason is synthesized as `LENGTH` on
success and `ERROR` on failure.

A queued cancellation can finish immediately. For an active cancellation, the
scheduler stops issuing stages, drains outstanding work, discards a late
success and releases the owner before admitting the next batch. See
[Beam state lifetime](../module/beam_state.md#streams-graphs-and-retirement).

## Configuration

Use the [asynchronous scheduling settings and token budgets](../../configuration/README.md#asynchronous-scheduling).

## Performance

Use the [Beam performance workload](../../benchmarking/throughput.md#controlled-beam-latency) to
measure a specific scheduler revision. Keep the model, prompt, batch size,
beam width and Prefill mode fixed across runs. The workload reports JSON
timings and does not emit a timeline; use an external profiler to check whether
host preparation overlaps the previous GPU stage.

## Validation

The [OneRec scheduler system test](../../../tests/e2e/test_onerec_scheduler_gpu.py)
covers offline and online execution on the CUDA ModelRunner V2, including retirement
at result delivery; on Ascend, the
[V2 worker tests](../../../tests/v1/worker/test_ascend_v2_execution_capacity.py)
cover session row order, request-slot release and the rejection of stages that
miss a required graph, and the
[dynamic-width](../../../tests/e2e/test_dynamic_beam_npu.py) test covers eager
and graph execution.

## Source map

| File | Responsibility |
| --- | --- |
| [GR scheduler](../../../vllm_gr/v1/core/sched/beam_async_scheduler.py) | Stage issue, ownership filtering, acknowledgements and retirement. |
| [CUDA stage runner](../../../vllm_gr/v1/worker/cuda/gpu_beam_stage_runner.py) | Orders device work and status copies. |
| [CUDA hooks](../../../vllm_gr/v1/worker/cuda/v2/gpu_beam_stage_runner_v2.py) | Native Prefill builds a fresh `InputBatch`, so the Prefill fence is a no-op; GR Decode reuses pinned host slots. |
| [Ascend Beam runner](../../../vllm_gr/v1/worker/npu/v2/beam_runner.py) | Executes and samples a pending stage. |

[Beam batch execution](beam_batch_execution.md#validation-boundaries) defines
admission. The [constraint-table example](../../configuration/constraint_tables.md#configure-the-engine) shows
a complete request.
