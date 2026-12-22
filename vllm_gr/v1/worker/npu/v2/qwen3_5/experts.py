# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Build rank-local Qwen3.5 modules before the native loader reads weights."""

from functools import cache


@cache
def _local_runner_cls():
    from vllm_ascend.ops.fused_moe.fused_moe import AscendMoERunner

    class LocalMoERunner(AscendMoERunner):
        # Ascend 0.34 reduces on the global TP group even when reduce_results
        # is false. These experts are replicated and SP ranks own distinct rows.
        def _maybe_reduce_final_output(self, states, trunc_size, output_is_reduced=None):
            if trunc_size is not None and trunc_size > 0:
                return states[..., :trunc_size]
            return states

    return LocalMoERunner


def local_experts(mlp, config, prefix):
    from vllm.model_executor.models.qwen3_next import FusedMoEFactory, Qwen3NextMLP
    from vllm_ascend.ops.fused_moe.router.router_factory import (
        create_ascend_fused_moe_router,
    )

    if mlp.is_fused_shared_expert_enabled or mlp.enable_eplb or mlp.is_sequence_parallel:
        raise ValueError("Replicated experts require independent shared experts and local rows")
    # Ascend 0.34 assigns TP to a shared_expert prefix even with disable_tp.
    # Select its local linear policy. The checkpoint attribute stays shared_expert.
    shared = Qwen3NextMLP(
        hidden_size=config.hidden_size,
        intermediate_size=config.shared_expert_intermediate_size,
        hidden_act=config.hidden_act,
        reduce_results=False,
        expert_gate=mlp.shared_expert_gate,
        disable_tp=True,
        prefix=f"{prefix}.local_mlp",
    )
    if any(proj.tp_size != 1 for proj in (shared.gate_up_proj, shared.down_proj)):
        raise ValueError("Expected both shared expert projections to be replicated")
    normalize = getattr(config, "norm_topk_prob", True)
    router = create_ascend_fused_moe_router(
        top_k=config.num_experts_per_tok,
        global_num_experts=config.num_experts,
        renormalize=normalize,
        num_logical_experts=config.num_experts,
    )
    runner = FusedMoEFactory(
        gate=mlp.gate,
        shared_experts=shared,
        shared_expert_prefix=f"{prefix}.shared_expert",
        hidden_size=config.hidden_size,
        intermediate_size=config.moe_intermediate_size,
        num_experts=config.num_experts,
        top_k=config.num_experts_per_tok,
        renormalize=normalize,
        prefix=f"{prefix}.experts",
        tp_size=1,
        reduce_results=False,
        runner_cls=_local_runner_cls(),
        router=router,
    )
    moe = runner.moe_config
    if moe.tp_size != 1 or moe.ep_size != 1 or not moe.skip_final_all_reduce:
        raise ValueError("Expected replicated experts without TP or EP reduction")
    return shared, runner


def replicate_text_layers(model, vllm_config, prefix):
    """Keep native attention, gates and checkpoint names on this new model."""
    from copy import copy

    from vllm.model_executor.layers.vocab_parallel_embedding import (
        ParallelLMHead,
        VocabParallelEmbedding,
    )

    lm = model.language_model
    config = lm.config
    lm.model.embed_tokens = VocabParallelEmbedding(
        config.vocab_size, config.hidden_size, disable_tp=True
    )
    lm.lm_head = ParallelLMHead(
        config.vocab_size,
        config.hidden_size,
        disable_tp=True,
        prefix=f"{prefix}.language_model.lm_head".lstrip("."),
    )
    if config.tie_word_embeddings:
        lm.lm_head = lm.lm_head.tie_weights(lm.model.embed_tokens)

    # vLLM registers each MoE runner by prefix at construction. Build the
    # replacements in a private registry and retain the native dispatch order.
    original = vllm_config.compilation_config
    local = copy(vllm_config)
    local.compilation_config = copy(original)
    local.compilation_config.static_forward_context = {}
    local.compilation_config.static_all_moe_layers = []
    install_local_experts(model, original, local)


def install_local_experts(model, original, local):
    """Publish completed layers in order and immediately release their unloaded shards."""
    from vllm.config import set_current_vllm_config

    lm = model.language_model
    with set_current_vllm_config(local):
        for index, layer in enumerate(lm.model.layers):
            mlp = layer.mlp
            name = mlp.experts.layer_name
            if (
                not name.endswith(".experts")
                or original.static_forward_context.get(name) is not mlp.experts
                or lm.moe_layers[index] is not mlp.experts
                or model.moe_layers[index] is not mlp.experts
            ):
                raise RuntimeError(f"Unexpected Qwen3.5 expert binding for {name}")
            shared, runner = local_experts(mlp, lm.config, name.removesuffix(".experts"))
            if local.compilation_config.static_forward_context.get(name) is not runner:
                raise RuntimeError(f"Missing replicated MoE dispatch for {name}")
            mlp.shared_expert, mlp.experts = shared, runner
            lm.moe_layers[index] = model.moe_layers[index] = runner
            original.static_forward_context[name] = runner
