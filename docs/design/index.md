# Design documents

Start with the [architecture overview](architecture_overview.md) to follow a
OneRec request from the frontend through EngineCore to the device worker.

The pages under `docs/design/feature/` follow individual operations from
request admission through device execution and online updates. Module design
covers the interfaces, data layouts and lifecycle that they share. For startup
settings and supported combinations, see
[configuration](../configuration/README.md) and
[feature compatibility](../user_guide/feature_compatibility.md).

## Feature design

### Requests and scheduling

- [Beam batch execution](feature/beam_batch_execution.md) defines what a frontend submits, what EngineCore admits and what the caller receives.
- [Asynchronous scheduling](feature/async_scheduling.md) explains batch ownership, native request reservation and the CUDA and Ascend stage handoff.

### Prefill execution

- [CUDA Prefill graph capture](feature/cuda_prefill_graph.md) covers token buckets, padded replay and the fresh-prompt requirement for dense attention.
- [Ascend BSND Prefill graphs](feature/npu_prefill_bsnd.md) describes how complete prompts fit into fixed per-request regions and when the worker falls back.

### Decode attention

- [CUDA Beam Decode attention](feature/cuda_decode_attention.md) follows the shared prompt pages and per-beam suffix KV through attention and the final merge.
- [Ascend Beam Decode execution](feature/npu_decode_execution.md) covers ops-rec XAttention, parent KV reordering and output ownership.

### KV and memory

- [Ascend Beam KV startup plans](feature/ascend_kv_startup_plan.md) explains how the Ascend Beam worker folds its resolved memory plan into the native vLLM startup-plan fingerprint.

### Online updates

- [Model and catalog updates](feature/weight_update.md) describes rolling checkpoint reloads, online Trie replacement and recovery after an interrupted update.

## Module design

| Component | Responsibility |
| --- | --- |
| [Beam state](module/beam_state.md) | CUDA and Ascend NPU candidate state, parent history and buffer lifetime |
| [Constraint tables](module/constraint_tables.md) | Catalog layout and per-prompt Trie routing |
| [CUDA ModelRunner V2](module/model_runner_v2.md) | Native request integration, graph ownership and cleanup |
| [GR platform integration](module/platform_backend.md) | Independent platform discovery, Worker and ModelRunner construction, and device-specific operations |
| [Runtime patches](runtime_patch_inventory.md#activation-and-maintenance) | Patch activation, process ownership and maintenance |

The [runtime patch inventory](runtime_patch_inventory.md) pairs each hook's
rationale with the checked patch ID, scope and backend ownership. The
[machine inventory](patch_inventory.yaml) records native targets, activation
conditions and validation coverage.

## Diagram conventions

Design pages use two kinds of figures.

- **Architecture and flow figures** are SVG files under `docs/assets/`. Pastel
  colors identify the layer: green for shared inputs and execution contexts,
  pink for selection and partial state, orange for work in flight, cyan for
  outputs and fused paths, yellow diamonds for dispatch checks and red for
  fallback. Each figure has a legend table with its exact mapping.
- **Sequence diagrams** are Mermaid. Participants are grouped by process and
  numbered arrows follow call order.

Keep labels in the page's vocabulary, and update the legend whenever a color or
path changes.

[Development navigation](../contributing/development.md) maps code changes to their owning modules and tests.
