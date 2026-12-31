# Runtime patch inventory

This page records active patch IDs, ownership, installers, process roles and
the upstream assumption each hook protects. The
[machine inventory](patch_inventory.yaml) records native targets, activation
conditions, validation coverage and removal conditions. The
[upstream patch contract test](../../tests/contract/test_upstream_patch_contracts.py)
checks that the active IDs, ordering, scope and backend IDs match. See
[patch activation and maintenance](#activation-and-maintenance) for the
process lifecycle.

## Activation and maintenance

For vLLM 0.36.0, native Ascend uses the empty-device build and the GR
platform plugin. `AscendGRPlatform.prepare_gr_engine` installs GR-PATCH-016
and GR-PATCH-024. `AscendWorker.init_device` also ensures allocator cleanup
is installed. GR-PATCH-026 runs only during native Ascend model construction.
GR-PATCH-019, GR-PATCH-021 and GR-PATCH-023 are retired.

Verify ownership with `tests/contract/test_upstream_patch_contracts.py`.
Run `bash tools/ci/run_native_npu_tests.sh ready` for the native contracts
and the installed wheel tests for spawned EngineCore and User KV coverage.

vLLM loads the GR general plugin in the processes that run inference. The
plugin discovers an independent GR platform and checks runtime compatibility. See the
[GR platform integration guide](module/platform_backend.md) for platform
selection and ownership.

| Process | Activation |
| --- | --- |
| Frontend | The frontend patch plan installs the GR configuration and request adapters before native engine construction. |
| EngineCore | EngineCore selects the scheduler class and verifies dispatch hooks, then checks actual Worker readiness before accepting requests. |
| Worker | The selected GR Worker constructs its ModelRunner subclass and installs the remaining compatibility hooks at the required lifecycle points. Model loading constructs backend-owned Attention Impls and initializes runner-owned constraints. |

Backend ownership identifies the shipped platform class responsible for a
hook. Its installer can run later, for example when a Worker initializes its
device or when native configuration becomes available. The patch modules
verify native bindings so repeated initialization can reuse existing wrappers.

The ROCm platform owns no hooks of its own. It selects the CUDA Worker, so the
CUDA-owned hooks also run on ROCm, and the machine inventory records its runtime
pin under `rocm` in `current_runtime`.

## Maintaining a patch

1. Update the [machine inventory](patch_inventory.yaml) and the
   [runtime patch inventory](#active-patches) together when
   changing a target, owner, activation or removal condition.
2. Check the native methods, descriptors, wire values and direct import
   bindings for the [supported runtime](../getting_started/installation.md#runtime-compatibility).
3. Run the [contract test](../../tests/contract/test_upstream_patch_contracts.py)
   and the validation listed for the changed hook. Retired IDs remain in the
   machine inventory for traceability. Benchmark-only shims belong to their
   benchmark and do not participate in production startup.

## Checked fields

| Field | Meaning |
| --- | --- |
| Scope and backend ID | `core` patches are owned by `vllm_gr`; `backend` patches are attributed to the shipped platform class that owns each inventoried hook. |
| Owner and installer | The module that owns the behavior and the callable that installs it. |
| Risk | `critical` hooks can change upstream control flow or wire values; `high` hooks change scheduling, loading or device setup; `medium` hooks are bounded adapters. |
| Process roles | Processes that must install or verify the hook. |

## Active patches

### GR-PATCH-000 — Runtime Plugin Activation

Scope: `core`; backend ID: `null`

Owner: `vllm_gr/plugin.py`

Installer: `vllm_gr.platforms.install_gr_platform_on_worker` (attention seam)
and `vllm_gr.plugin.register` (runtime patch plan)

The plugin discovers an independent `current_gr_platform`. External GR
platform entry points are filtered by native `VLLM_PLUGINS` before loading
or probing, while selection retains distribution origins and ambiguity checks.
GR Worker construction installs it as that worker process's `current_platform`,
so vLLM's native selector consults `GRPlatform.get_attn_backend_cls`, and writes
the engine's Beam intent into `attention_config.backend`. That field is part of
the selector cache key. `CUSTOM` is also vLLM's slot for separately registered
native backends, so the override answers `CUSTOM` with the Beam backend only
while vLLM builds an engine whose GR settings select it, read from the current
vLLM configuration; everything else defers to the vendor platform through
`super()`. The selector cache is not keyed on the engine, so it is cleared
when the GR Worker installs the platform and again when the GR model load
ends, whether or not the load succeeded. The installed platform must extend
the process's vendor platform, which is recorded for state vLLM caches per
platform class. Non-worker processes keep the vendor platform and the CUSTOM
registry is never claimed.

Risk: `high`; process roles: `main`, `engine_core`, `worker`

### GR-PATCH-004 — OpenAI Beam Serving Override

Scope: `core`; backend ID: `null`

Owner: `vllm_gr/entrypoints/openai/serving_engine.py and protocol.py`

Installer: `vllm_gr.entrypoints.openai.beam_search_patch.patch_beam_search and patch_sampling`

Risk: `high`; process roles: `api_server`

The serving frontend adapts native OpenAI-compatible Beam requests to
grouped sessions. The startup verifier checks the Beam dispatch, Chat and
Completion sampling bindings and the Completion `vllm_xargs` schema for
integer lists. It also checks the preflight and both render wrappers used to
count prompt rows before admission. An incomplete binding or mismatched schema triggers repair.
See the [HTTP Beam contract](../serving/completions.md).

### GR-PATCH-005 — EngineArgs Configuration Override

Scope: `core`; backend ID: `null`

Owner: `vllm_gr/engine/arg_utils.py`

Installer: `vllm_gr.engine.arg_utils.patch_create_engine_config`

GR finalization publishes the selected platform's Beam limits. Remote admission
uses that snapshot; local admission before publication queries the selected
platform. Device names do not select capabilities or default to CUDA.

For opt-in User KV, EngineArgs validates platform support, graph mode, and
rank count before starting Workers.

Risk: `high`; process roles: `main`, `api_server`

GR serve and `GRLLM` pass a validated snapshot through native
`EngineArgs.additional_config`. The `create_engine_config` hook finalizes
platform settings, selects the native `worker_cls` unless explicitly specified,
and publishes compact Beam admission limits before Worker startup.

### GR-PATCH-007 — EngineCore Client and AsyncLLM Extensions

Scope: `core`; backend ID: `null`

Owner: `vllm_gr/v1/engine/core_client.py, core_client_patch.py, beam_session_client.py, and output_processor.py`

Installer: `vllm_gr.patch.install_engine_session_hooks`

The static `EngineCoreClient.make_client` factory selects `GRInprocClient`
for synchronous in-process engines with explicit GR configuration. This
subclass creates one `GREngineCore` and owns Beam submission and failure
handling. The native `InprocClient` class remains unchanged. Ordinary
engines and multiprocess clients use the original factory. GR sends one Beam
batch through the native MP client after checking that the route targets a
single Core. The native MP client classes remain unchanged.

When frontend queue limits are enabled, `OutputProcessor` counts extra Beam
members alongside native requests. The finish and abort hooks release their
queue usage before native admission statistics are published.

When GR rejects an ordinary `ADD`, the native output processor converts
`RequestError` into a `VLLMValidationError` for the matching async collector.
For synchronous multiprocess generation (SyncMP), the native processor
returns a finished `RequestOutput` with `finish_reason="error"` on the
completion. The detailed reason is available in the engine log.
Synchronous in-process calls raise `GRAdmissionError` directly.
Only Beam sessions carry
`gr_batch_result` in `kv_transfer_params`.

Risk: `critical`; process roles: `main`, `api_server`

Client extensions submit a whole Beam session and route its wait, abort and
release operations. A rejected submission must preserve the identity that the
frontend uses to complete the request.

### GR-PATCH-009 — EngineCore Lifecycle and Socket Processing

Scope: `core`; backend ID: `null`

Owner: `vllm_gr/v1/engine/core.py, core_proc.py, core_socket.py, engine_core_patch.py, and hot_update.py`

Shared helpers: `vllm_gr/v1/engine/user_kv_init.py` and `vllm_gr/v1/engine/worker_readiness.py`

Installer: `vllm_gr.patch.install_engine_session_hooks` calls
`vllm_gr.v1.engine.engine_core_patch.patch_engine_core_process_entrypoint`.

Only `EngineCoreProc.run_engine_core` is replaced on the native Core classes.
An ordinary configuration calls the prepared native or vendor delegate once.
Data-parallel engines without Beam, CUSTOM attention or User KV keep that
delegate and both rank arguments even when they carry a GR configuration.
Beam and User KV require DP size 1 and rank 0. Without Beam, CUSTOM attention
on dense models uses one independent GR Core per DP rank. Each Core retains
its global engine index and local device rank and checks Worker readiness
before READY. Coordinated MoE DP requires a different process lifecycle and
is unsupported for CUSTOM attention.
Both synchronous and asynchronous clients use the native manager, handshake,
busy loop and shutdown state machine.

`GREngineCoreProc(EngineCoreProc, GREngineCore)` runs the same startup checks as
the in-process GR client before READY. The GR Core selects the scheduler, checks
opt-in User KV settings, verifies Worker readiness and binds live Trie capacity.
A failed constructor releases its own resources. After construction, the child
entry owns signal handling, failure notification and cleanup. Direct construction
of native `EngineCore` does not activate GR. A cleanup error overrides a
successful loop exit. A runtime failure or nonzero exit keeps its original status.

The spawned entry exposes its delegate during `prepare_gr_engine_child()`.
It restores cooperative outer wrappers afterwards. GR can replace a vendor
entry only when the platform returns that exact callable. The default hook
returns `None` and supports the native vLLM entry. MLU registers its hooks here.
Native Ascend uses the standard vLLM process entry and reads GR settings
directly from `additional_config`. Unsupported vendor targets fail before GR
model loading.

At startup, Beam readiness requires a live EngineCore BatchQueue and at least two
configured slots. A bounded queue must hold all configured slots.

Risk: `critical`; process roles: `engine_core`

EngineCore admits grouped submissions and routes their terminal results and
retirement acknowledgements. Native socket dispatch and output collection must
keep ordinary requests progressing alongside GR work.
The GR pause methods reject a cache clear while keeping an active GR
session before changing the pause state.

Worker readiness records the Backend/Impl classes constructed by native Attention
and each Impl's resolved decode mode. The runner validates these pairs without
selecting or rebinding a separate attention execution object. Model load failure,
reload cleanup, and selector-cache fences remain active.

### GR-PATCH-010 — Beam KV and waiting queue guards

Scope: `core`; backend ID: `null`

Owner: `vllm_gr/v1/core/sched/gr_scheduler.py and beam_async_scheduler.py`

Installer: `GRSchedulerMixin.schedule`, `gr_admission` and `_install_gr_prompt_cache_guard`

Beam engines select an importable scheduler class through `scheduler_cls` at
configuration time and recheck it before EngineCore construction. Native
Scheduler classes are never modified. Native FCFS and priority queues keep
their identity and methods. Empty queues and a single waiting owner take
the direct path. Other batches are suspended only where present. The
scheduler defers new arrivals at `_enqueue_waiting_request` until the native
pass exits and preserves native reordering of remaining requests. Beam
uses the standard async scheduler or an explicit platform composition
with GRSchedulerMixin. Engines without Beam retain their native scheduler selection.
The manager prompt guard persists across output handling. The coordinator
guard and allocation overrides are restored when scheduling exits.

The scheduler delegates User KV work to the Beam scheduler lifecycle.
During native scheduling, it supplies computed blocks and retries allocation
after reclaiming idle history. If an idle hit pins unused pages and blocks
the first Prefill allocation, the scheduler may reclaim the hit and try one
cold Prefill on the next schedule. An unserviceable request finishes through
the User KV admission failure path. The lifecycle publishes staged history
only after the Worker has retired and the session has succeeded. A busy reset is rejected,
and a failed native reset restores the directory pins.

The MLU Beam scheduler combines the Cambricon scheduling policy with shared GR
admission, dispatch metadata and retirement. The focused scheduler test covers
the MLU selection and the Beam integration test exercises the live instance.

Risk: `critical`; process roles: `engine_core`

Scheduling attaches Beam stage and retirement metadata to native scheduler
outputs. Logical token accounting and outstanding worker receipts must agree
before the next owner can be admitted.

### GR-PATCH-015 — Sliced Vocabulary Projection

Scope: `core`; backend ID: `null`

Owner: `vllm_gr/v1/worker/sliced_logits_patch.py`

Installer: `vllm_gr.v1.worker.sliced_logits_patch.apply_sliced_logits_patch`

CUDA Beam Prefill and Decode enter the vocabulary window scope for their
logits projection. Ordinary generation calls the native full-vocabulary
projection and sampler. Integrations that use only full-vocabulary logits
can disable the installer with `enable_sliced_logits_patch`.

Risk: `medium`; process roles: `worker`

The worker binds the loaded table's token window to each model's logits
processor. Processors without a window use native full-vocabulary projection.
Sliced projection also adapts log-probability collection. Head-derived caches
must stay valid across native weight reload.

### GR-PATCH-016 — NPU-aware Spawn Start Method

Scope: `backend`; backend ID: `ascend`

Owner: `vllm_ascend_native/runtime/spawn_patch.py`

Installer: `vllm_ascend_native.runtime.spawn_patch.apply_npu_spawn_patch`

Risk: `medium`; process roles: `main`, `engine_core`

Ascend subprocesses must use a compatible start method when the parent has
initialized the device. The Ascend integration installs spawn protection before
native Worker initialization.

### GR-PATCH-024 — Ascend Allocator Cleanup Compatibility

Scope: `backend`; backend ID: `ascend`

Owner: `vllm_ascend_native/runtime/runtime.py`

Installer: `vllm_ascend_native.runtime.runtime.install_npu_allocator_compat`

The independent Ascend integration routes native Torch accelerator cache
cleanup to `torch.npu.empty_cache()` for the NPU allocator only. Other devices
retain the original behavior. Remove this compatibility hook when TorchNPU
implements the native DeviceAllocator contract.

Risk: `medium`; process roles: `main`, `engine_core`, `worker`

### GR-PATCH-025 — MLU additional_config Filter

Scope: `backend`; backend ID: `mlu`

Owner: `vllm_gr/platforms/mlu/config_patch.py`

Installer: `vllm_gr.platforms.mlu.config_patch.apply_mlu_config_patch`

When the mapping contains GR transport keys, the vendor parser receives a
shallow copy with only those keys removed. Non-mappings and native-only
mappings reach the vendor unchanged. The paired vendor parser copies the
mapping and does not cache the input config identity. Its indexer compatibility
path can replace `attention_config`; the filter propagates that replacement to
the live config without replacing its `additional_config` mapping.

Risk: `high`; process roles: `main`, `engine_core`, `worker`

### GR-PATCH-026 - Ascend JIT model construction

Scope: `backend`; backend ID: `ascend`

Owner: `vllm_ascend_native/compilation/compiler.py`

Installer: `vllm_ascend_native.compilation.compiler.jit_model_construction`

Only in `VLLM_COMPILE` mode with the Ascend compiler, the wrapper disables AOT during
native model construction for the selected
Ascend compilation config before vLLM builds its compiler manager and Dynamo
callable. The initializer is restored even if construction fails. Remove this
hook once vLLM offers an equivalent backend option before initialization.

Risk: `high`; process roles: `worker`

## Retired patches

Retired IDs stay in the YAML inventory for traceability. Their historical targets have no active installer.

| ID | Historical target | Why it was removed |
| --- | --- | --- |
| `GR-PATCH-003` | `FlatLogprobs.append_fast` | vLLM 0.36 writes packed prompt and sample logprobs through `append_rows`. |
| `GR-PATCH-008` | `EngineCoreRequestType` extension | GR decodes its own submission byte without modifying the native enum. |
| `GR-PATCH-006` | `OpenAIServingModels.__init__` | Legacy Catalog serving patch and its tests were removed; canonical V1 constraints load in the worker |
| `GR-PATCH-014` | `LMCache RequestTracker, ReqMeta, and LMCacheConnectorV1Impl` | Experimental LMCache integration removed; no supported version pin or vLLM 0.30 validation |
| `GR-PATCH-017` | Ascend worker memory profiling | Allocator counters are available directly from the runtime. |
| `GR-PATCH-019` | Ascend configuration sanitizer | Native Ascend reads GR settings directly from `additional_config`. |
| `GR-PATCH-021` | Contiguous paged KV allocation | The native Ascend runner owns the paged KV layout. |
| `GR-PATCH-020` | `vllm.config.ModelConfig.maybe_untie_word_embeddings` | Model-specific tied-embedding compatibility was retired with its deployment recipe |
| `GR-PATCH-002` | `NPUWorker.init_device` | `AscendWorker` initializes `AscendModelRunner` directly |
| `GR-PATCH-011` | NumPy array staging | vLLM 0.34 stages arrays and token buffers natively |
| `GR-PATCH-012` | Ascend stage projection weight hooks | Ascend V2 owns graph teardown and projection refresh around native weight updates |
| `GR-PATCH-018` | `penalties_triton_warmup` | Native Ascend serves Beam requests and owns its postprocessing warmup |
| `GR-PATCH-022` | Prefix-cache hash memoization | Native 0.34 hash chains keep frontend and EngineCore consistent |
| `GR-PATCH-023` | Ascend request ordering | Ascend V2 selects Prefill logits and assembles Decode prefix tables in Beam session order. It validates retirement frames before releasing native request slots |
| `GR-PATCH-001` | `vllm.v1.attention.selector._cached_get_attn_backend` | Native platform inheritance publishes the Beam backend through `GRPlatform.get_attn_backend_cls`; the Worker no longer patches the native selector cache |
| `GR-PATCH-013` | `AttentionBackendEnum.CUSTOM` Beam registration | Beam attention resolves through the native platform attention seam instead of the shared CUSTOM slot of the native registry |
