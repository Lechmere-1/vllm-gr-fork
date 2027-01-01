# Feature compatibility

To run Beam search, use the [offline quickstart](../getting_started/quickstart.md)
or send an [HTTP Beam request](../serving/completions.md#request). Use the
matrix to choose settings for your device.

The [ModelRunner selection reference](../configuration/README.md#modelrunner-selection)
describes the ModelRunner V2 that each platform uses for a Python integration or server.
CPU packages support packaging and host checks only.
CUDA, ROCm, and Ascend require vLLM 0.36.0.
ROCm reuses the CUDA-placement Worker and ModelRunner V2 path, with a ROCm
FlashAttention backend. The ROCm installation guide records the hardware that
has been validated and the features that remain unvalidated.
The [native Ascend backend](../getting_started/installation/npu.md) supports
single-rank Beam requests. Ordinary generation is unsupported.

## Support matrix

| Feature | CUDA | ROCm | Ascend NPU | Details |
| --- | --- | --- | --- | --- |
| vLLM ModelRunner | ModelRunner V2 for the Python and CLI entry points | ModelRunner V2 through the shared CUDA-placement Worker | Native `AscendModelRunner` for Beam execution | [ModelRunner selection](../configuration/README.md#modelrunner-selection), [ROCm installation](../getting_started/installation/rocm.md), [example runner](../../examples/README.md#modelrunner) |
| Catalog-constrained Beam (constraint table) | Supported | Supported through the shared CUDA constraint path | Supported | [Configure a constraint table](../configuration/README.md#constraint-table) |
| Full-vocabulary Beam without a catalog | Supported | Supported through the shared CUDA execution path | Supported within the NPU execution limits | [Ascend execution limits](../configuration/README.md#ascend-npu-execution-limits) |
| Dynamic Beam widths | Supported | Supported through the shared CUDA execution path | Supported with or without a table | [Beam settings](../configuration/README.md#beam-settings), [Ascend execution limits](../configuration/README.md#ascend-npu-execution-limits) |
| Independent per-parent candidate widths | Supported | Supported through the shared CUDA execution path | Supported with or without a table | [Beam settings](../configuration/README.md#beam-settings) |
| Beam Decode graphs | Supported | Supported through the shared CUDA graph path | FULL replay for eligible captures | [CUDA ModelRunner V2](../design/module/model_runner_v2.md), [Ascend capture and fallback](../design/feature/npu_decode_execution.md#decode-graph-capture) |
| Prefill graphs | Supported; explicit capture configuration | Supported through the shared CUDA graph path | TND and opt-in BSND Prefill graphs | [Prefill capture](../design/feature/cuda_prefill_graph.md), [BSND Prefill](../design/feature/npu_prefill_bsnd.md) |
| Asynchronous scheduling | Supported | Supported | Supported | [Configuration](../configuration/README.md#asynchronous-scheduling) |
| Multi-Trie selection per request | Supported | Supported | Supported | [Constraint tables](../configuration/constraint_tables.md) |
| gRPC transport | Experimental, requires the `grpc` extra | Experimental and not validated in the ROCm guide | Experimental; Ascend-specific validation remains to be documented | [gRPC token inputs and CUDA example](../serving/grpc.md) |
| Checkpoint updates on running instances | Drain the instance; requires gRPC and an admin listener | Not validated in the ROCm guide | Drain the instance; gRPC deployment validation remains undocumented | [Serving prerequisites](weight_update.md#serving-prerequisites) |
| Online catalog replacement | Asynchronous Beam with gRPC and an admin listener | Not validated in the ROCm guide | Asynchronous Beam with a platform table. Active sessions retain their version. | [Serving prerequisites](weight_update.md#serving-prerequisites) |
| NPU Decode | Not applicable | Not applicable | ops-rec XAttention only | [Decode execution](../design/feature/npu_decode_execution.md) |
| SID stage projection for catalog-free generation | Not applicable | Not applicable | Supported | [SID token families](../configuration/README.md#sid-token-families-without-a-catalog) |
| Caller-owned XAttention output binding | Not applicable | Not applicable | The native path copies into the caller's output tensor | [XAttention output](../design/feature/npu_decode_execution.md#caller-owned-xattention-output) |

## How to read this matrix

- "Supported" describes a documented execution path. The linked guides record
  the validation scope, including model and graph configurations where applicable.
- A feature can be supported on a device and still be excluded for a specific
  model geometry or execution mode. Check the linked page before relying on a
  combination that is not listed here.
- Startup and request validation reject unsupported configurations. A valid
  request can still fall back to native dispatch when it misses a graph capture.
- ROCm uses the CUDA-placement Beam implementation and has platform-specific
  limits. See the ROCm installation guide's [Current limitations](../getting_started/installation/rocm.md#current-limitations)
  section for details.

<a id="related"></a>

## See also

- [GR platform integration](../design/module/platform_backend.md) for how GR matches the
  native vLLM platform to a built-in or independently installed implementation.
- [Supported models](README.md#models) for the model list.
