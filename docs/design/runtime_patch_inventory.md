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

vLLM loads the GR general plugin in the processes that run inference. The
plugin discovers an independent GR platform and checks runtime compatibility. See the
[GR platform integration guide](module/platform_backend.md) for platform
selection and ownership.

| Process | Activation |
| --- | --- |
| Frontend | The frontend patch plan installs the GR configuration and request adapters before native engine construction. |
| EngineCore | EngineCore installs and verifies the dispatch and scheduling hooks, then checks actual Worker readiness before accepting requests. |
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

### GR-PATCH-003 — FlatLogprobs Fast Append Override

Scope: `core`; backend ID: `null`

Owner: `vllm_gr/v1/engine/logprobs_patch.py`

Installer: `vllm_gr.v1.engine.logprobs_patch.patch_flat_logprobs`

Risk: `medium`; process roles: `offline_frontend`, `api_server`

The frontend appends flattened log probabilities through the GR implementation
of the native fast-append method in
[logprobs_patch.py](../../vllm_gr/v1/engine/logprobs_patch.py).
Its arguments and the upstream flattened representation must stay compatible.
The patch test checks offsets, ranks, and decoded tokens for empty and nonempty
entries and omitted optional columns.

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

When frontend queue limits are enabled, `OutputProcessor` counts extra Beam
members alongside native requests. The finish and abort hooks release their
queue usage before native admission statistics are published.

Risk: `critical`; process roles: `main`, `api_server`

Client extensions submit a whole Beam session and route its wait, abort and
release operations. A rejected submission must preserve the identity that the
frontend uses to complete the request.

### GR-PATCH-008 — EngineCoreRequestType Extension

Scope: `core`; backend ID: `null`

Owner: `vllm_gr/v1/engine/wire.py`

Installer: `vllm_gr.v1.engine.wire.register_engine_core_request_types`

Risk: `critical`; process roles: `api_server`, `engine_core`

GR adds a wire discriminator for grouped session submission to the native
request type. An upstream enum value collision could send a valid message to
the wrong handler.

### GR-PATCH-009 — EngineCore Lifecycle and Socket Processing

Scope: `core`; backend ID: `null`

Owner: `vllm_gr/v1/engine/core.py, core_socket.py, engine_core_patch.py, and hot_update.py`

Installer: `vllm_gr.v1.engine.engine_core_patch.apply_engine_core_request_patches`

With `gr.user_kv.enabled`, the constructor also checks static requirements
before native startup, including for direct EngineCore callers. After Worker
readiness, `vllm_gr/v1/engine/user_kv_init.py` checks native KV storage and
binds the directory with the Ascend V2 policy for exact TND Prefill and xllm
Beam Decode FULL captures at B=1. The policy reads bounds and shapes from live
graphs. A shape or binding miss for a managed request produces a terminal
failure receipt with zero sampled tokens. Already issued stages drain before
Worker retirement releases the session.

Risk: `critical`; process roles: `engine_core`

EngineCore admits grouped submissions and routes their terminal results and
retirement acknowledgements. Native socket dispatch and output collection must
keep ordinary requests progressing alongside GR work.
The native pause methods reject a cache clear while keeping an active GR
session before changing the pause state.

Worker readiness records the Backend/Impl classes constructed by native Attention
and each Impl's resolved decode mode. The runner validates these pairs without
selecting or rebinding a separate attention execution object. Model load failure,
reload cleanup, and selector-cache fences remain active.

### GR-PATCH-010 — Scheduler Beam Override

Scope: `core`; backend ID: `null`

Owner: `vllm_gr/v1/core/sched/scheduler_patch.py and beam_async_scheduler.py`

Installer: `vllm_gr.v1.core.sched.scheduler_patch.apply_scheduler_patch`

The Scheduler hook delegates User KV work to the Beam scheduler lifecycle.
During native scheduling, it supplies computed blocks and retries allocation
after reclaiming idle history. If an idle hit pins unused pages and blocks
the first Prefill allocation, the scheduler may reclaim the hit and try one
cold Prefill on the next schedule. An unserviceable request finishes through
the User KV admission failure path. The lifecycle publishes staged history
only after the Worker has retired and the session has succeeded. A busy reset is rejected,
and a failed native reset restores the directory pins.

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
projection and sampler.

Risk: `medium`; process roles: `worker`

The worker binds the loaded table's token window to each model's logits
processor. Processors without a window use native full-vocabulary projection.
Sliced projection also adapts log-probability collection. Head-derived caches
must stay valid across native weight reload.

### GR-PATCH-016 — NPU-aware Spawn Start Method

Scope: `backend`; backend ID: `ascend`

Owner: `vllm_gr/platforms/ascend/spawn_patch.py`

Installer: `vllm_gr.platforms.ascend.spawn_patch.apply_npu_spawn_patch`

Risk: `medium`; process roles: `main`, `engine_core`

Ascend subprocesses must use a compatible start method when the parent has
initialized the device. The Ascend integration installs spawn protection before
native Worker initialization.

### GR-PATCH-019 — Ascend additional_config Sanitizer

Scope: `backend`; backend ID: `ascend`

Owner: `vllm_gr/platforms/ascend/config_compat.py`

Installer: `vllm_gr.platforms.ascend.config_compat.apply_engine_core_config_sanitizer and install_ascend_config_filter`

Risk: `high`; process roles: `main`, `engine_core`, `worker`

The [Ascend configuration patch](../../vllm_gr/platforms/ascend/config_compat.py)
retains GR settings while filtering keys passed to the native configuration
reader. Fresh EngineCore processes install the common plan before native
construction. Worker startup also refreshes the filter's native bindings.

### GR-PATCH-021 — Contiguous Beam Prefix KV

Scope: `backend`; backend ID: `ascend`

Owner: `vllm_gr/v1/worker/npu/v2/kv_cache.py`

Installer: `vllm_gr.v1.worker.npu.v2.kv_cache.install_beam_kv_allocation_policy`

`AscendGRModelRunner.initialize_kv_cache` installs the policy before the
vendor V2 runner allocates its Beam KV cache. The policy wraps
`vllm_ascend.worker.v2.attn_utils.requires_contiguous_pa_kv_cache`.

Risk: `high`; process roles: `npu_worker`

The [V2 cache policy](../../vllm_gr/v1/worker/npu/v2/kv_cache.py) selects the
vendor's separate paged K/V allocation for GR Beam layers and preserves the
native allocation decision for other layers. Graph capture reserves private
padding pages and checks the padded KV length against the capture capacity.

The contiguous Beam prefix policy accepts the exact `AscendBeamAttentionImpl`
class. Other implementations and subclasses retain native allocation policy.
This guard follows the Ascend backend selected through the native platform seam.

### GR-PATCH-023 — Ascend Allocator Cleanup Compatibility

Scope: `backend`; backend ID: `ascend`

Owner: `vllm_gr/platforms/npu/runtime.py`

Installer: `vllm_gr.platforms.npu.runtime.install_npu_allocator_compat`

The independent Ascend integration routes native Torch accelerator cache
cleanup to `torch.npu.empty_cache()` for the NPU allocator only. Other devices
retain the original behavior. Remove this compatibility hook when TorchNPU
implements the native DeviceAllocator contract.

Risk: `medium`; process roles: `worker`

## Retired patches

Retired IDs stay in the YAML inventory for traceability. They have no active
installer and no entry in the checked list above.

| ID | Historical target | Why it was removed |
| --- | --- | --- |
| `GR-PATCH-006` | `OpenAIServingModels.__init__` | Legacy Catalog serving patch and its tests were removed; canonical V1 constraints load in the worker |
| `GR-PATCH-014` | `LMCache RequestTracker, ReqMeta, and LMCacheConnectorV1Impl` | Experimental LMCache integration removed; no supported version pin or vLLM 0.30 validation |
| `GR-PATCH-017` | `NPUWorker.profile_memory in vllm_ascend.worker.worker or vllm_ascend.worker.worker_v1` | Removal condition met by the 0.30 upgrade; vllm-ascend 0.30.0rc2 replaced profile_memory with log_memory_stats, which reads the two allocator counters directly, and the installer found no native method to wrap on that runtime |
| `GR-PATCH-020` | `vllm.config.ModelConfig.maybe_untie_word_embeddings` | Model-specific tied-embedding compatibility was retired with its deployment recipe |
| `GR-PATCH-002` | `NPUWorker.init_device` | Replaced by direct initialization in the `AscendGRWorker` subclass |
| `GR-PATCH-011` | NumPy array staging | vLLM 0.34 stages arrays and token buffers natively |
| `GR-PATCH-012` | Ascend stage projection weight hooks | Ascend V2 owns graph teardown and projection refresh around native weight updates |
| `GR-PATCH-018` | `penalties_triton_warmup` | Ascend V2 skips native sampler warmup for Beam-only deployments and keeps it for mixed serving |
| `GR-PATCH-022` | Prefix-cache hash memoization | Native 0.34 hash chains keep frontend and EngineCore consistent |
| `GR-PATCH-023` | Ascend V1 `NPUModelRunner._may_reorder_batch` | Ascend V2 selects Prefill logits and assembles Decode prefix tables in Beam session order |
