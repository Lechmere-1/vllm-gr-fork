# GR platform integration

vLLM owns the native hardware platform. GR discovers a separate
`current_gr_platform`, following vLLM-Omni's combination of platform inheritance
and independent discovery. Worker initialization installs the selected GR
platform as the process-global `vllm.platforms.current_platform`. A frontend
in a separate process retains the native platform. When the frontend,
EngineCore and Worker share one process, they share the installed GR platform
after Worker initialization. The selected platform supplies configuration and
implementation choices; concrete Worker and ModelRunner subclasses own the
engine's runtime resources.

## Discovery

Discovery and the built-in probe table live in
[platforms/__init__.py](../../../vllm_gr/platforms/__init__.py). Installed
`vllm_gr.platform_plugins` entry points and built-ins expose zero-argument probes
returning a qualified platform class name or `None`. A probe can inspect the
native vLLM platform without importing its GR kernels or Worker.

External entry points are filtered through native `vllm.envs.VLLM_PLUGINS`
before loading their modules or calling their probes:

| `VLLM_PLUGINS` | Eligible external GR plugins |
| --- | --- |
| Unset | All installed entry points in `vllm_gr.platform_plugins`. |
| Empty string | None. |
| Comma-separated names | Only entry points whose names appear in the list. |

Names are entry-point names, not distribution names, module paths or
`backend_id` values. Entries from different distributions remain separate even
when their names are equal, so two allowed matching entries still cause an
ambiguity. The allowlist does not directly filter the built-in probe table or
force an allowed external plugin to match.

Set the variable before process startup. It also controls native vLLM plugins:
include any required native platform plugins and the `vllm_gr` general plugin
when using its automatic initialization. Disabling a native vendor plugin can
make its corresponding built-in GR integration unavailable. A selected GR
platform remains cached; changing the variable does not switch an initialized
process to another platform.

On Ascend, set `VLLM_PLUGINS=vllm_gr,vllm_gr_ascend`. The GR wheel ships
both entry points. The [Ascend platform plugin](../../../vllm_gr/platforms/npu/__init__.py)
requires explicit selection even when a device is visible.

| Allowed external matches | Built-in matches | Result |
| --- | --- | --- |
| One | Any | Select the external implementation. |
| More than one | Any | Fail with the matching plugin origins. |
| None | One | Select the built-in implementation. |
| None | More than one | Fail with an ambiguity. |
| None | None | Use `UnspecifiedGRPlatform` for imports; explicit GR initialization fails. |

Failures loading or executing a probe are logged. A malformed result,
incompatible selected class or constructor failure is an error, not a fallback.
The winning instance is cached under a lock. Spawned processes discover their
own platform; forked children clear the inherited cache and lock. Discovery is
outside token execution.

## Platform classes

[GRPlatform](../../../vllm_gr/platforms/interface.py) extends vLLM's `Platform`.
[CudaGRPlatform](../../../vllm_gr/platforms/cuda/platform.py) also inherits the
concrete native `CudaPlatform`. [AscendGRPlatform](../../../vllm_gr/platforms/npu/gr/platform.py)
inherits the [native AscendPlatform](../../../vllm_ascend_native/platform.py)
shipped in the GR wheel.
[RocmGRPlatform](../../../vllm_gr/platforms/rocm/platform.py) inherits the native
`RocmPlatform`. ROCm tensors use CUDA placement, so it reuses the CUDA Worker,
graphs and constraint kernels. The settings the two platforms share live in
[`vllm_gr/platforms/cuda_family.py`](../../../vllm_gr/platforms/cuda_family.py), which
imports no vendor platform, so the ROCm platform loads on a build without vLLM's CUDA
extension. Its other differences live in
[`vllm_gr/platforms/rocm/`](../../../vllm_gr/platforms/rocm/). ModelRunner V2 is the
only runner it supports.

[MLUGRPlatform](../../../vllm_gr/platforms/mlu/platform.py) inherits
`vllm_mlu.platforms.mlu.MLUPlatform`. Discovery checks the native device and
platform class before loading the GR MLU platform.

| Platform method | Responsibility |
| --- | --- |
| `get_gr_worker_cls()` | Return the Worker class path used for a GR engine. Explicit user Worker classes take precedence. |
| `get_gr_scheduler_cls(native_scheduler_cls)` | Optionally select a [GR composition](../feature/async_scheduling.md#scheduler-selection) for a vendor scheduler. Standard async platforms need no override. |
| `check_environment()` | Validate the supported runtime before engine creation. |
| `prepare_gr_engine()` | Install necessary process compatibility hooks, such as Ascend spawn protection. |
| `prepare_gr_engine_child()` | Prepare vendor hooks and return the exact vendor callable that GR can replace. Default to `None` for native vLLM. |
| `prepare_gr_core_config(config)` | Apply any required vendor initialization before GR constructs the local single-rank Core. |
| `check_and_update_gr_config(config)` | Validate and finalize GR device settings after native configuration. |
| `get_attn_backend_cls(...)` | Native platform seam: answer the Beam backend path for this engine's GR CUSTOM attention, defer to the vendor platform otherwise. |
| `get_beam_limits(config)` / `validate_gr_request(config, request)` | Advertise portable admission limits and enforce the platform's authoritative request policy. |
| `requested_decode_mode(gr)` | Return the explicit mode to verify during worker readiness, or `None` for automatic selection. |
| `supports_online_trie_reload` | Allow replacement only for the platform's canonical constraint backend. |
| `collect_attention_by_kind(runner)` | Report initialized backend names by KV kind. MLU and MUSA read a single spec per attention group. Native Ascend and CUDA use per-layer specs. |
| `create_constraint_backend(...)` | Construct a worker-owned canonical operator when `constraint_table.backend=platform`. |

The canonical loader resolves `auto` through the active GR platform. CUDA
selects `cuda`. Native Ascend and MLU select `platform`, which delegates
construction to `AscendGRPlatform.create_constraint_backend` or
`MLUGRPlatform.create_constraint_backend`, respectively.

## Configuration and ownership

```mermaid
flowchart TD
    N[vLLM native current_platform] --> P[Allowed external probes and built-in probes]
    P --> G[Cached current_gr_platform]
    G --> C[GR configuration hooks]
    C --> V[VllmConfig: GR settings, worker_cls, Beam limits]
    V --> E[Shared EngineCore and Beam scheduler]
    E --> W[Selected Worker subclass]
    W --> R[Concrete GR ModelRunner subclass]
    R --> A[Canonical constraints and graph resources]
    V --> B[Concrete Attention Backend]
    B --> I[Concrete Impl owns kernel calls]
    B --> M[Concrete MetadataBuilder]
    R --> S[Shared Beam stage and graph algorithms]
    R --> Q[Actual readiness report]
    Q --> E
```

`GRConfig` is the GR settings representation in
`VllmConfig.additional_config`. The native `parallel_config.worker_cls` selects
the Worker. Engine configuration publishes the selected platform's
`get_beam_limits(config)` result as the `vllm_gr_limits` mapping in
`additional_config`. This record lets a remote frontend enforce
portable budgets and capabilities without loading the device plugin. SID stage
vocabulary support is an explicit capability; a device name does not grant it.
EngineCore validates the
selected platform's device-specific request rules before allocating work.
Admission reads the published `vllm_gr_limits` snapshot on remote frontends.
Before publication, local callers ask the selected platform for its limits.
Missing snapshots never grant capabilities from a device name or default to
CUDA; a local caller without a supported integration fails discovery. Vendor
request hooks match the snapshot's platform class, not just its device type.

[v1/beam/admission.py](../../../vllm_gr/v1/beam/admission.py) owns `BeamLimits`
and the portable admission checks used by frontends and EngineCore.
[platforms/npu/gr/platform.py](../../../vllm_gr/platforms/npu/gr/platform.py)
validates Ascend requests and supplies the local KV geometry.

CUDA and Ascend construct their runners through `_make_model_runner()` after
device initialization. CUDA constructs `CudaGRModelRunnerV2` for GR.
[AscendGRWorker](../../../vllm_gr/platforms/npu/gr/worker.py) inherits device
initialization and KV budgeting from [AscendWorker](../../../vllm_ascend_native/worker/worker.py).
It supplies the stage adapter, model capabilities and constraint provider to
one [AscendModelRunner](../../../vllm_ascend_native/worker/model_runner.py).
The [GR graph adapter](../../../vllm_gr/platforms/npu/gr/graph.py) resolves
capture settings. The native runner owns graph capture, replay and teardown.
The [native package](../../../vllm_ascend_native/README.md) runs without importing
`vllm_gr`.
See [ModelRunner selection](../../configuration/README.md#modelrunner-selection)
for startup settings.

Before loading weights, [model features](../../../vllm_gr/models/__init__.py)
select precision defaults and compatible operators. After loading, use
`projection_capabilities(model)` to check the actual logits implementation.
An unknown or overridden implementation keeps its own `compute_logits`.
Backends still validate the tensor layout, precision, parallelism and graph
constraints for each optimization.

<a id="mlu-beam-profile"></a>

MLU selects [MLUGRModelRunner](../../../vllm_gr/v1/worker/mlu/model_runner.py)
through the vendor ModelRunner V2 factory. The built-in Beam path in this
integration is eager BF16, with one request, a single Trie, three generated
tokens, and width four. Leave `gr.result_width` unset: this configuration
returns up to four sequences and does not support a separate result width.
Set `enforce_eager=True`, `gr.worker_decision: true`, and `gr.head_slice: 0`.
Disable both graphs with `gr.beam_graph_enabled: false` and
`gr.prefill_graph_enabled: false`. The MLU build uses the prepared
[vendor runtime](../../getting_started/installation.md#mlu-runtime).

In an MLU child, `prepare_gr_engine_child()` imports `vllm_mlu.mlu_hijack`
and installs the [GR key filter](../../../vllm_gr/platforms/mlu/config_patch.py)
on `MluConfig.from_vllm_config` before routing the process entry. Ordinary
engines still call the vendor entry. A single-rank GR engine constructs
`GREngineCoreProc` directly. MLU inherits the no-op `prepare_gr_core_config`
because the integration needs the filter whenever the vendor parses the
configuration. Calling the parser eagerly would run it an extra time and
can change the attention configuration.

This relies on the pinned vendor entry having no additional single-rank
initialization before Core construction. The host tests cover import order
and routing only. Verify that assumption against the installed
`vllm-mlu` wrapper and smoke-test both an ordinary and a GR child on MLU.
If the wrapper performs required initialization, reproduce that step in
`MLUGRPlatform.prepare_gr_core_config` before bypassing it.

[MLUGRAsyncScheduler](../../../vllm_gr/v1/core/sched/mlu_scheduler.py) composes
the GR scheduler mixin with the vendor's asynchronous scheduler. GR selects
this class per Beam engine. The composition preserves the vendor's
`SchedulerWithProfiler.schedule` and asynchronous placeholder updates.
Startup and admission require a native EngineCore batch queue with at least
two configured slots. A bounded queue must be able to hold all configured
slots. Restart the MLU engine to load a different Catalog.

Offline shutdown still drops the engine and runs GC in `GRLLM`. The platform
then handles idle allocator cache. A separate MLU EngineCore owns its cleanup.
For an in-process EngineCore, the MLU platform releases any idle cache left
in the initialized frontend allocator after GR drops its engine references.

Loading a model initializes its canonical constraints and constructs each
Attention Impl through its selected Backend. The runner validates the actual
Backend/Impl pairs before publishing readiness. Failed loads unwind acquired
resources. Reload waits for the previous execute/sample dispatch to finish and
releases old resources before replacement. Separate runners own separate
state; the cached platform does not own an engine's models, tables or graphs.

Before serving, EngineCore gathers actual Worker reports. It checks the selected
platform, configured Worker class, runtime/plugin versions, GR settings,
constraint artifact, requested attention/decode selection, graph outcomes and
agreement across ranks. Positive native `max_model_len` reductions within the
configured limit are valid. Failed readiness shuts down the executor.

Attention backends identify themselves through vLLM's `full_cls_name()` method.
The Worker requires a `(module, qualname)` tuple of two non-empty strings before
recording the dotted backend name in its readiness report.

## Attention selection

A GR engine carries its Beam intent in the native `attention_config.backend`
field, which is part of vLLM's selector cache key. The GR Worker writes `CUSTOM`
there from the engine's GR settings and installs the selected platform as its
worker process's `current_platform`, so vLLM's native selector consults the
platform's `get_attn_backend_cls` (the public Platform contract). `CUSTOM` is
also vLLM's public slot for separately registered native backends, so the
backend argument alone cannot tell a GR engine from an ordinary one. The GR
override answers the Beam backend for `CUSTOM` only while vLLM is building an
engine whose GR settings select it. It reads that from the current
configuration, which vLLM sets for model construction, and defers to the vendor
platform through `super()` for everything else.

The selector cache does not key on the engine and vLLM offers no public way to
extend its key. An ordinary engine that uses the native `CUSTOM` slot would
therefore share one entry with a GR engine of the same attention geometry. Two
fences keep those entries apart: the GR Worker clears the cache before its
engine resolves attention, and the GR model load clears it again when it ends,
whether or not the load succeeded, so a later ordinary `CUSTOM` engine is not
answered with the Beam class. This relies on engines being constructed one at
a time in a process, which is also what vLLM's global current configuration
assumes.

The installed platform must extend the vendor platform of its process, and
the installation records that vendor platform: state vLLM caches per platform
class, such as the global graph pool, is read through the recorded vendor. A
GR platform found in the slot without that record is refused, because the
vendor platform it replaced is then unknown. The override names the upstream
parameters explicitly, and a contract test pins them, so a changed vLLM
signature fails loudly instead of leaving Beam silently unselected.

Engine creation validates the request and raises `ValueError` when an
explicit native attention backend, global or per attention kind, is combined
with GR CUSTOM attention. `auto` requests automatic selection and is not an
explicit native backend. The Worker re-checks the configuration it receives
and raises `RuntimeError`. The shared CUSTOM registry slot is never claimed,
and non-worker processes keep the vendor platform untouched.

On Ascend, a configured Beam width implies GR CUSTOM attention. The Worker
selects `AscendAttentionBackend`. By default, the scheduler admits only Beam
requests. The offline thinking example enables full-vocabulary generation
for its own engine unless `gr.beam_only` is explicitly set to `true`.
The engine publishes that decision in `gr.beam_only`. Both Core admission
and the Ascend worker use this snapshot. The synchronous frontend validates
all child seeds before registering a parallel sampling request. The Core
binds the platform's optional `get_ordinary_request_validator` at startup
and checks ordinary requests before scheduler admission. Beam members use
batch admission and can still request their internal logprobs.

Workers classify retirement frames first, then Beam stages, then ordinary
frames. CUDA and MLU delegate ordinary frames to their native runners.
Ascend runs its own full-vocabulary sampler. The offline example controls
the thinking prompt, stopping and truncation, and the token IDs passed to
a fresh SID Beam Prefill.

## External platforms

A vendor package registers a probe:

```toml
[project.entry-points."vllm_gr.platform_plugins"]
my_accelerator = "my_gr_backend:probe"
```

This entry point is enabled by including `my_accelerator` in `VLLM_PLUGINS`,
alongside other plugins required by the deployment, or by leaving the variable
unset.

```python
def probe():
    from vllm.platforms import current_platform
    if current_platform.device_type == "my_accelerator":
        return "my_gr_backend.platform.MyGRPlatform"
    return None
```

The class extends `GRPlatform` and may also inherit its vendor's native
`Platform`, as the built-ins do. Declare `native_platform_type` to validate
compatibility. A vendor reusing CUDA can subclass `CudaGRPlatform` and override
only the relevant methods. Plugins target a specific vllm-gr release;
compatibility is enforced structurally at discovery (a `GRPlatform` subclass,
a zero-argument probe, and the declared `native_platform_type`), not by a
version number.

Plugins import the `get_beam_limits()` return type from its owning module:

```python
from vllm_gr.v1.beam.admission import BeamLimits
```

[v1/beam/admission.py](../../../vllm_gr/v1/beam/admission.py) defines this
dataclass, portable admission checks, and limit serialization.

Install the vendor's native vLLM platform and GR platform package in each engine
and worker environment. See the
[installation guide](../../getting_started/installation.md) for runtime setup.

## Runtime compatibility

Native Ascend accepts GR settings in `additional_config` directly. It uses
the shared GR EngineCore entry point and the NPU allocator compatibility hook.
With request draining disabled, native Ascend allows 15 seconds for EngineCore
to release device resources. Set `VLLM_WORKER_SHUTDOWN_TIMEOUT_SECONDS` to
override that window. A positive request timeout keeps its original deadline.

During native Ascend compilation, importing `npugraph_ex` can replace the
EngineCore SIGTERM and SIGINT handlers. [AscendCompiler](../../../vllm_ascend_native/compilation/compiler.py)
and the [Static Kernel loader](../../../vllm_ascend_native/graph/manager.py)
share a main-thread guard. It restores a saved handler only if the compiler's
own callback is still installed. The compiler keeps its `atexit` cleanup.
A signal already consumed during import cannot be replayed.

See [vLLM-Ascend #22908](https://github.com/vllm-project/vllm-ascend/issues/22908),
[the Worker workaround](https://github.com/vllm-project/vllm-ascend/pull/24968)
and [TorchAir #4124](https://gitcode.com/Ascend/torchair/merge_requests/4124).
Remove the guard once the supported torch-npu runtime preserves the caller's
handlers and shutdown tests pass without it.

[vllm_ascend_native/runtime/spawn_patch.py](../../../vllm_ascend_native/runtime/spawn_patch.py)
extends vLLM's multiprocessing check to force `spawn` when the parent has
already initialized NPU. The hook updates both the native helper and its
executor binding. See the
[runtime patch inventory](../runtime_patch_inventory.md#activation-and-maintenance)
for hook activation, ownership, and runtime compatibility constraints.

## Attention implementation families

For a GR engine, native `CUSTOM` selection calls `GRPlatform.get_attn_backend_cls`.
Each platform supplies `beam_attention_backend_cls`: CUDA selects
`CudaBeamAttentionBackend`, Ascend selects `AscendAttentionBackend` and ROCm selects
`RocmBeamAttentionBackend`, a CUDA backend subclass whose Impl rejects logits
soft-capping and whose KV blocks are 128 tokens (the CK paged kernel). A plugin
supplies its own qualified backend class path. A platform without
this declaration rejects GR CUSTOM instead of inheriting a built-in layout.

Each concrete backend implements vLLM's `get_impl_cls()` and `get_builder_cls()`.
The shared `BeamAttentionImpl` owns session validation, pool lookup, and Beam
versus ordinary attention routing. Its hooks delegate cache views, cache
writes, row selection, and attention calls to the concrete implementation.
Concrete Impls import their own kernels.

The [native Ascend attention implementation](../../../vllm_ascend_native/attention/backend.py)
consumes GR Prefill and Decode metadata during eager execution and graph replay.

CUDA dense-prefill selection lives in
[attention/backends/cuda/beam_attn.py](../../../vllm_gr/v1/attention/backends/cuda/beam_attn.py).
[Ascend Beam Decode](../../../vllm_ascend_native/ops/xllm/xattention.py)
uses the ops-rec XAttention operator with shared paged prompt KV and per-beam suffix KV.

`BeamAttentionMetadata` contains shared batch geometry and Beam session state.
Concrete builders construct their own metadata types on ordinary builds, graph
capture, and block-table updates. `CudaBeamAttentionMetadata` owns FlashAttention
scheduling, split counts, and prefix-plan settings. The Ascend V2 runner builds
`AscendAttentionMetadata` for Prefill and `BeamDecodeMetadata` for Decode.
These types carry the FIA inputs, TND/BSND graph state, and suffix caches.
The shared tensor helpers build geometry only; CUDA's builder attaches and
caches its scheduler results after those tensors are ready.

Neither shared initialization nor shared routing reads a hardware name or
requires a FlashAttention version. Concrete Impls implement the cache-write and
attention hooks directly. CUDA checks its own kernel availability and resolves
FlashAttention versions before capture. Ascend calls the native XAttention adapter directly.
A vendor can extend `BeamAttentionBackend` and supply its own native Impl and
Builder, including a shared `BeamAttentionImpl` subclass when Beam routing is
useful. A vendor can extend shared metadata and choose
it with its builder's `metadata_cls`, while reusing request segmentation and
tensor construction.

The Worker readiness RPC exposes `attention_implementations`, a list of
`{backend, impl, decode_mode}` records for the Beam layers actually loaded.
Backend names use vLLM's `AttentionBackend.full_cls_name()` contract, joined
as `module.qualname`. Impl names identify the actual loaded implementation class.
All ranks must agree on these records, including when the engine selects its
decode mode automatically.

GR CUSTOM requires a Beam backend for every decoder attention kind and at
least one Beam layer. Engine creation rejects explicit native backend overrides,
including entries in `attention_config.backend_per_kind`. For example, a hybrid
decoder cannot combine CUSTOM full attention with native sliding attention.
The Worker rechecks this policy before model construction. Its post-load check
rejects a native decoder, a Beam backend that returns the shared base Impl, or
a mismatched Impl. Independently selected native encoder and
cross-attention layers do not use Beam decoder KV and are excluded from this
post-load check. Clearing readiness does not close a module:
contexts, graph runners, and constraints retain ownership of their resources.
Ascend's graph capture context manager sets capture-scoped state and restores
it when capture ends.

Beam backends inherit vLLM's `AttentionBackend.validate_configuration()` as their
capability-validation API. It checks the concrete backend's capability methods,
including dtype, head size, KV-cache dtype and kernel block sizes. Plugins extend
these native capability methods and use
`supports_combination()` for restrictions involving multiple options. CUDA also
uses that hook to require an available FlashAttention varlen implementation.
Before returning the selected GR CUSTOM backend, `GRPlatform.get_attn_backend_cls()`
calls its `validate_configuration()` with the native selector configuration and
the selected platform's device capability. Invalid configurations raise `ValueError`
with the backend class and rejection reasons. Platforms without CUDA-style compute
capabilities pass `None`; their backends decide whether that is supported. CUDA
requires a known supported compute capability. The same validation applies to
external backends, including their capability overrides and combination restrictions.
Backend import and validation dependency failures include the selected backend in
the error. Device capability queries run after backend import and propagate their
own errors without being reported as an unsupported attention configuration.
The native Ascend backend specifies its supported head sizes, KV layout and
kernel block size in `AscendAttentionBackend`.
Ordinary vLLM engines defer to their vendor platform without loading the GR backend.
Concrete Impls also validate their options during initialization. Unsupported Ascend options,
including attention sinks, fail before kernel imports and layer initialization,
including under optimized Python execution.

The shared `BeamAttentionContext` owns pool geometry, the session registry,
decision state, and common scratch buffers. `_create_beam_context` derives the
dimensions from the model and accepts an explicit context class and options.
It does not infer execution capabilities from the allocation device.

- CUDA runner paths select `CudaBeamAttentionContext`. It validates short-suffix
  attention and allocates stable all-layer pointer tables before graph capture.
  Whether short-suffix attention is enabled follows the platform capability
  `supports_short_suffix_attention` (CUDA `True`; ROCm `False`, since the fused kernel
  needs NVIDIA Gluon). The ROCm Impl takes
  [its own kernels](../../../vllm_gr/platforms/rocm/attention.py) as `_ops` (FA2 only,
  no sinks), and the shared GPU primitives take that FlashAttention's entry points as
  an `ops` argument.
- Ascend V2 owns its Beam state and prepares fixed-address Decode inputs
  in its graph manager for XAttention.
- A plugin can supply its own context subclass and options while reusing shared
  pool/session allocation. Selecting an allocation device alone enables no
  backend-specific resources.

Shared graph diagnostics collect common CUDA counters and can delegate extra
fields to the runner's `gr_graph_runtime_stats` method. The Ascend V2 worker
reports graph shapes and fallbacks directly from the Beam runner.
