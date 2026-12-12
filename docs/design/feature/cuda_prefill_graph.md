# CUDA Prefill graph capture

CUDA workers capture Prefill at selected request counts and token budgets. A
later batch can replay a captured graph even when its prompt lengths differ
from the capture inputs. Padding fixes the execution shape, attention uses the
real lengths, and only real tokens write to the KV cache.

## Capture shape selection

A FULL shape is the pair of request count `B` and scheduled-token bucket `T`.
It must fit the token budget, request capacity and model context, and have at
least one token per request. ModelRunner V2 pads every request up to the shape;
how the dummy tokens are split across request rows is owned by the pinned vLLM
version. V2 then finds the smallest bucket that fits the scheduled tokens, and
FULL replay additionally requires a successful capture at that request count
and a compatible Prefill batch.

The V2 Prefill plan is installed only for a single rank with no data-parallel
ubatching, LoRA, speculative decoding, auxiliary hidden states, multimodal
input or `enforce_eager`. On other configurations GR Prefill graphs do not
exist and execution stays native.

The diagram follows V2 dispatch when its GR Prefill plan is installed.

![Flow: an eligible batch selects the smallest token bucket; a FULL miss tries PIECEWISE at that bucket, then eager execution.](../../assets/cuda_prefill_dispatch.svg)

| Color or shape | Meaning |
| --- | --- |
| Green | Admitted Prefill batch. |
| Yellow diamond | Dispatch check. |
| Cyan | Graph replay. |
| Orange | Alternative graph replay. |
| Red | Eager fallback. |

## Replay with prompt history

A graph records its attention path at capture. With dense Prefill enabled,
FULL replay requires zero computed tokens for every request. A batch with
history uses PIECEWISE at the selected bucket instead, and native execution
when that capture is unavailable. See [ModelRunner V2](../module/model_runner_v2.md).

A prefix-cache hit can move a batch into a smaller token bucket. Each
request's KV length includes both cached and scheduled tokens. GR does not
control the attention coverage of a V2 capture: `gr.prefill_kv_bound` does
not widen it. The setting only adds the small 1- and 16-token capture buckets
that serve prefix-cache-hit tails, and only while `gr.prefill_token_buckets`
is a GR list. With `gr.prefill_token_buckets: null` the native capture list
is used unchanged.

## Where attention reads the prompt

Paged attention reads KV from the cache. For a fresh, complete prompt, dense
attention can read contiguous K/V from the current layer's projection. Both
paths populate the real KV cache for Decode. Only the GR fresh-Prefill capture
scope on CUDA ModelRunner V2 permits dense attention during graph capture.

Dense Prefill requires prefix caching, chunked Prefill and KV connectors to be
disabled. The worker checks live context and scheduled lengths. Batch-invariant
mode, sliding windows, ALiBi, softcap, sinks, quantized KV and KV sharing retain
paged attention.

## Configuration

| Startup setting | Behavior |
| --- | --- |
| `gr.prefill_token_buckets` is a list (packaged default) | Filters by the token budget `min(max_num_batched_tokens, max(batch_sizes) * max_model_len)` and filters batch sizes by `max_num_seqs`. |
| `gr.prefill_token_buckets: null` | Uses native `compilation_config.prefill_cudagraph_capture_token_sizes` (legacy `cudagraph_capture_sizes` only while that list is unset). An absent list uses the fallback grid; an explicitly empty native list stays empty. |

`gr.prefill_graph_enabled` controls GR Prefill capture.
`gr.prefill_kv_bound` adds the small 1- and 16-token capture buckets that
serve prefix-cache-hit tails when `gr.prefill_token_buckets` is a GR list. It
does not change a native capture list and does not widen the attention
coverage of a captured graph. The independent `gr.dense_prefill` option
selects attention on eligible fresh prompts.

| `gr.dense_prefill` | Attention path |
| --- | --- |
| `off` (default) | Paged attention. |
| `fa2` | Dense FlashAttention 2. |
| `cudnn` | cuDNN SDPA for supported single-request shapes of at least 64 tokens. Other eligible shapes use dense FA2. |

## Performance

A token bucket can serve several nearby prompt lengths with one capture.
Closer bucket spacing reduces padding and increases the number of graphs the
worker may need to capture and keep. Prefix-cache hits can reduce the selected
bucket size. When `gr.prefill_kv_bound` adds the small buckets, confirm that
cache-hit tails replay in them; they add captures without changing attention
coverage.

## Validation

The [runner tests](../../../tests/v1/worker/test_prefill_graph_runner_v2_gpu.py)
cover bucket selection and replay fallback; the [dense Prefill tests](../../../tests/kernels/attention/test_beam_dense_prefill_gpu.py)
compare attention outputs on CUDA.

## Source map

| File | Responsibility |
| --- | --- |
| [Prefill graph runner](../../../vllm_gr/v1/worker/cuda/v2/gpu_prefill_graph_runner_v2.py) | Builds the FULL and PIECEWISE plan and selects a descriptor at dispatch. |
| [Shared Prefill graph utilities](../../../vllm_gr/v1/worker/prefill_graph_common.py) | Resolves bucket limits, allocates buffers and matches live token counts. The [Ascend V2 graph manager](npu_prefill_bsnd.md) also takes its default Prefill buckets from here. |
| [Dense Prefill attention](../../../vllm_gr/v1/attention/backends/beam_attn_gpu.py) | Checks whether attention can use projected KV. |

The next generation stage uses [CUDA Decode attention](cuda_decode_attention.md).
