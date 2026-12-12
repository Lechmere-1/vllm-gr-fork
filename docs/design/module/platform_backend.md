# GR platform integration

vLLM owns the native hardware platform. GR discovers a separate
`current_gr_platform`, following vLLM-Omni's combination of platform inheritance
and independent discovery. GR Worker processes run with the selected platform
as `vllm.platforms.current_platform`; the main and EngineCore processes keep the
vendor platform. The selected platform supplies configuration and implementation
choices; concrete Worker and ModelRunner subclasses own the engine's runtime
resources.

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

| Allowed external matches | Built-in matches | Result |
| --- | --- | --- |
| One | Any | Select the external implementation, including on CUDA and Ascend. |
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
concrete native `CudaPlatform`; [AscendGRPlatform](../../../vllm_gr/platforms/ascend/platform.py)
also inherits `vllm_ascend.platform.NPUPlatform`. This reuses native hardware
methods while keeping GR-specific methods on the independent GR object.
[RocmGRPlatform](../../../vllm_gr/platforms/rocm/platform.py) inherits the native
`RocmPlatform`. ROCm tensors use CUDA placement, so it reuses the CUDA Worker,
graphs and constraint kernels. The settings the two platforms share live in
[`vllm_gr/platforms/cuda_family.py`](../../../vllm_gr/platforms/cuda_family.py), which
imports no vendor platform, so the ROCm platform loads on a build without vLLM's CUDA
extension. Its other differences live in
[`vllm_gr/platforms/rocm/`](../../../vllm_gr/platforms/rocm/). ModelRunner V2 is the
only runner it supports.

| Platform method | Responsibility |
| --- | --- |
| `get_gr_worker_cls()` | Return the Worker class path used for a GR engine. Explicit user Worker classes take precedence. |
| `check_environment()` | Validate the supported runtime before engine creation. |
| `prepare_gr_engine()` | Install necessary process compatibility hooks, such as Ascend spawn protection. |
| `check_and_update_gr_config(config)` | Validate and finalize GR device settings after native configuration. |
| `get_attn_backend_cls(...)` | Native platform seam: answer the Beam backend path for this engine's GR CUSTOM attention, defer to the vendor platform otherwise. |
| `get_beam_limits(config)` / `validate_gr_request(config, request)` | Advertise portable admission limits and enforce the platform's authoritative request policy. |
| `create_constraint_backend(...)` | Construct a worker-owned canonical operator when `constraint_table.backend=platform`. |

CUDA and Ascend reuse the canonical constraint loader and select its existing
`cuda` or `npu` implementation. A vendor may reuse these algorithms or implement
the `platform` operator. Algorithm selection follows platform selection.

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
[platforms/ascend/admission.py](../../../vllm_gr/platforms/ascend/admission.py)
owns Ascend-specific request validation and local KV geometry checks.

Both workers use the native 0.34 `_make_model_runner()` factory after device
initialization. CUDA constructs `CudaGRModelRunnerV2` for GR. vLLM 0.34.0
removed Model Runner V1, so the Worker does not select a runner. The retired
`VLLM_USE_V2_MODEL_RUNNER` variable fails native environment validation with
any value other than `1`, and `1` only logs a warning that it is redundant.
Ascend calls the vendor factory, then binds the GR Beam
execution methods on the resulting runner instance when the configuration
enables Beam. Native device initialization and workspace allocation remain
with each platform worker.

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
vLLM-Ascend resets the native field on every `VllmConfig` post-init, which is
why the Worker, not engine creation, writes it.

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

On Ascend, a configured Beam width implies GR CUSTOM attention. The worker
selects `AscendBeamAttentionBackend`, a subclass of the vendor's V2 backend,
for the GR model. It delegates ordinary requests to the vendor implementation.
Ordinary engines continue to select the native backend.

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

[platforms/ascend/config_compat.py](../../../vllm_gr/platforms/ascend/config_compat.py)
owns Ascend configuration filtering and the EngineCore entry wrapper.
`install_ascend_config_filter()` excludes GR configuration and transport keys
only during native Ascend validation. It preserves the `VllmConfig` identity
and restores the original `additional_config` mapping on success or failure.

`apply_engine_core_config_sanitizer()` installs `_sanitize_engine_core_entry`
on `EngineCoreProc.run_engine_core`. Ascend engine preparation and config
finalization assert this wrapper after native plugin initialization. In the
child process, it installs the config filter and initializes GR EngineCore
patches before delegating to the native Ascend entrypoint.

[platforms/ascend/spawn_patch.py](../../../vllm_gr/platforms/ascend/spawn_patch.py)
extends vLLM's multiprocessing check to force `spawn` when the parent has
already initialized NPU. The hook updates both the native helper and its
executor binding. See the
[runtime patch inventory](../runtime_patch_inventory.md#activation-and-maintenance)
for hook activation, ownership, and runtime compatibility constraints.

## Attention implementation families

For a GR engine, native `CUSTOM` selection calls `GRPlatform.get_attn_backend_cls`.
Each platform supplies `beam_attention_backend_cls`: CUDA selects
`CudaBeamAttentionBackend`; Ascend selects `AscendBeamAttentionBackend`; ROCm selects
`RocmBeamAttentionBackend`, a CUDA backend subclass whose Impl rejects logits
soft-capping and whose KV blocks are 128 tokens (the CK paged kernel). A plugin
supplies its own qualified backend class path. A platform without
this declaration rejects GR CUSTOM instead of inheriting a built-in layout.

Each concrete backend implements vLLM's `get_impl_cls()` and `get_builder_cls()`.
The shared `BeamAttentionImpl` owns session validation, pool lookup, and Beam
versus ordinary attention routing. Its hooks delegate cache views, cache
writes, row selection, and attention calls to the concrete implementation.
Concrete Impls import their own kernels. Ascend resolves cascade/xllm once from
the engine configuration, sharing that resolved choice with its context and KV
layout policy.

The Ascend backend extends the vendor V2 implementation. The Ascend runner
builds GR Prefill and Decode metadata for its own eager and graph execution
paths. The concrete Ascend V2 attention implementation selects cascade or
xllm during layer construction and delegates ordinary metadata to the
vendor implementation.

CUDA dense-prefill selection lives in
[attention/backends/cuda/beam_attn.py](../../../vllm_gr/v1/attention/backends/cuda/beam_attn.py).
Ascend decode selection lives in
[attention/backends/ascend/decode.py](../../../vllm_gr/v1/attention/backends/ascend/decode.py);
its context factory and `AscendBeamAttentionContext` live in
[attention/backends/ascend/context.py](../../../vllm_gr/v1/attention/backends/ascend/context.py).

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
FlashAttention versions before capture. Ascend stores its selected kernel module
on the Impl.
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
The active Ascend V2 Beam backend inherits native Ascend geometry and dtype checks
and rejects batch-invariant mode: its Beam execution paths do not guarantee batch
invariance. The vendor's ordinary attention backend remains unchanged.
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
  in its graph manager for the engine's cascade or xllm implementation.
- A plugin can supply its own context subclass and options while reusing shared
  pool/session allocation. Selecting an allocation device alone enables no
  backend-specific resources.

Shared graph diagnostics collect common CUDA counters and can delegate extra
fields to the runner's `gr_graph_runtime_stats` method. The Ascend V2 worker
reports graph shapes and fallbacks directly from the Beam runner.
