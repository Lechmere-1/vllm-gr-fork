# User guide

For a first request, follow [Getting started](../getting_started/quickstart.md).
Once your environment is ready, choose a guide for your task.

## Models

[OneRec-1.7B](../models/onerec.md) generates ranked recommendation candidates
on CUDA and Ascend NPU. A catalog can restrict which items it recommends.

[MiniOneRec](https://huggingface.co/kkknight/MiniOneRec) supports offline Beam
search on a single Ascend NPU with the unquantized Qwen2 causal LM.
Use `model_impl="auto"` or `model_impl="transformers"` with the generation
runner and no embedding or classification conversion. The explicit Transformers
backend requires a checkpoint that declares `Qwen2ForCausalLM`.

Use the tokenizer, history prompt and catalog from the same category. If the
checkpoint sets `use_cache` to `null`, set it to `true` in a local copy of `config.json`.

For MiniOneRec evaluation, set both `gr.beam_width` and `gr.candidate_width`
to `[50, 50, 50]` at startup. In both modes below, use `BeamSearchParams` with
`beam_width=50`, `max_tokens=3`, `ignore_eos=True`, `begin_token=None`,
`end_token=None` and `length_penalty=0.0`.

To restrict predictions to catalog SIDs, build a [constraint table](../configuration/constraint_tables.md)
and set `constraint_mode: table` with `constraint_table.backend: platform`
and `constraint_table.max_top_k` of at least 50.
For full-vocabulary generation, set `constraint_mode: none` and omit the table.
This mode can return sequences outside the catalog.

## Inference and serving

| I want to | Guide |
| --- | --- |
| Check device and runner support | [Feature compatibility](feature_compatibility.md) |
| Configure Beam width and candidate selection | [Configuration](../configuration/README.md#beam-settings) |
| Recommend items from my catalog | [Constraint tables](../configuration/constraint_tables.md) |
| Configure Ascend Beam limits or SID token families | [Ascend configuration](../configuration/README.md#ascend-npu-execution-limits) |
| Start a server and send a request | [Online serving](../serving/README.md) |
| Look up a command or option | [CLI reference](../cli/README.md) |

## Deployment and operations

| I want to | Guide |
| --- | --- |
| Update weights or switch catalogs on running instances | [Weight and catalog updates](weight_update.md) |
| Monitor a running server | [Serving metrics](../serving/README.md#read-prometheus-metrics) |
| Measure accuracy or throughput | [Benchmarking](../benchmarking/README.md) |

<a id="related"></a>

## See also

- [Design documents](../design/index.md) explain the implementation behind these tasks.
