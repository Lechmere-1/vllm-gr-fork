# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Capture-only Qwen3 attention for in-process A2 Beam inference."""

from copy import copy
from types import MethodType

import torch
from torch import nn

from vllm_ascend_native.attention.backend import AscendAttentionImpl
from vllm_ascend_native.attention.metadata import BeamDecodeMetadata


def _with_child(module, name, child):
    view = copy(module)
    view._modules = {**module._modules, name: child}
    return view


class _Attention(nn.Module):
    def __init__(self, source, meta, paged, eps, tables):
        super().__init__()
        self.source = source
        self.meta = meta
        self.paged = paged
        self.eps = eps
        self.tables = tables

    def forward(self, positions, hidden_states):
        from ..ops.paired_kv import project

        src, meta = self.source, self.meta
        packed = src.qkv_proj(hidden_states)[0]
        table = src.rotary_emb._match_cos_sin_cache_dtype(packed)
        # Caches exist only for one capture-time forward, never across inputs.
        # ACL records a live gather from the positions updated at replay time.
        key = (table.data_ptr(), positions.data_ptr())
        if key not in self.tables:
            self.tables[key] = (table, positions, table.index_select(0, positions))
        phases = self.tables[key][2]
        scale = src.attn.impl.scale
        if isinstance(meta, BeamDecodeMetadata):
            from vllm_ascend_native.ops.xllm.loader import require_ops

            sk, sv = meta.suffix_caches[src.attn.layer_name]
            q = project(
                packed,
                src.q_norm.weight,
                src.k_norm.weight,
                phases,
                self.eps,
                sk,
                sv,
                meta.step_tensor,
                None,
            )
            del packed
            out = require_ops("x_attention").x_attention(
                q,
                self.paged[0],
                self.paged[1],
                sk.flatten(0, 1),
                sv.flatten(0, 1),
                meta.block_table,
                None,
                meta.prefix_lens,
                meta.step_tensor,
                float(scale),
            )
        else:
            entry = meta.graph_prefill
            kc, vc = self.paged.unbind(0)
            q = project(
                packed,
                src.q_norm.weight,
                src.k_norm.weight,
                phases,
                self.eps,
                kc,
                vc,
                meta.slot_mapping,
                entry.zero_cache.num_blocks * 128,
            )
            del packed
            out = torch.empty_like(q)
            entry.fia(
                dict(
                    query=q,
                    key=kc.view(kc.shape[0], 128, -1),
                    value=vc.view(vc.shape[0], 128, -1),
                    input_layout="TND",
                    block_table=meta.block_table,
                    block_size=128,
                    actual_seq_qlen=list(meta.query_start_loc[1:]),
                    actual_seq_kvlen=list(meta.seq_lens),
                    atten_mask=meta.causal_mask,
                    num_query_heads=16,
                    num_key_value_heads=8,
                    softmax_scale=scale,
                    sparse_mode=3,
                ),
                out,
            )
        return src.o_proj(out.view(len(q), -1))[0]


def _matches(t, shape, dtype, device):
    return (
        t is not None
        and t.shape == shape
        and t.dtype == dtype
        and t.device == device
        and t.is_contiguous()
    )


def _native_dispatch(module, *methods):
    method = getattr(module, "_forward_method", None)
    return (
        isinstance(method, MethodType)
        and method.__self__ is module
        and method.__func__ in methods
        and "forward" not in vars(module)
        and getattr(module, "_compiled_call_impl", None) is None
    )


def _native_preparation(src, eps, device):
    # In vLLM 0.36, disabling Q/K normalization omits both RMSNorm modules.
    # Inspect the flag before accessing either child, even on the final layer.
    if not getattr(src, "qk_norm", False):
        return False
    from vllm.model_executor.layers.layernorm import RMSNorm

    from vllm_ascend_native.ops.layers import AscendRotaryEmbedding

    for name in ("q_norm", "k_norm"):
        norm = getattr(src, name, None)
        if (
            type(norm) is not RMSNorm
            # The stock OOT dispatcher delegates to forward_native.
            or not _native_dispatch(norm, RMSNorm.forward_native, RMSNorm.forward_oot)
            or "forward_native" in vars(norm)
            or norm.variance_epsilon != eps
            or norm.variance_size_override is not None
            or not norm.pass_weight
            or not _matches(norm.weight, (128,), torch.bfloat16, device)
        ):
            return False
    # Bypassing RoPE is valid only for the dense Ascend NeoX half layout.
    # Scaled variants and custom-op opt-outs can expose an identical cache
    # shape but use a different forward, including different rounding.
    rope = src.rotary_emb
    if (
        type(rope) is not AscendRotaryEmbedding
        or not _native_dispatch(rope, AscendRotaryEmbedding.forward_oot)
        or not rope.is_neox_style
        or rope.rotary_dim != 128
        or rope.head_size != 128
        or "forward" in vars(src.attn)
        or getattr(src.attn, "_compiled_call_impl", None) is not None
    ):
        return False
    table = getattr(rope, "cos_sin_cache", None)
    return (
        table is not None
        and len(table.shape) == 2
        and table.shape[0] > 0
        and table.shape[1] == 128
        and table.is_contiguous()
    )


def uses_ascend_norms(config) -> bool:
    """Require the worker's resolved and active Ascend IR providers."""
    from vllm import ir

    from vllm_ascend_native.ops.layers import (
        IR_PROVIDER,
        ascend_fused_add_rms_norm,
        ascend_rms_norm,
    )

    kernel = getattr(config, "kernel_config", None)
    priorities = getattr(kernel, "ir_op_priority", None)
    # This capture skips compiled fragments. Preserve explicit overrides of
    # Q/K RMSNorm and residual normalization, including temporary IR contexts.
    for name, implementation in (
        ("rms_norm", ascend_rms_norm),
        ("fused_add_rms_norm", ascend_fused_add_rms_norm),
    ):
        configured = getattr(priorities, name, None)
        if (
            not isinstance(configured, (list, tuple))
            or not configured
            or configured[0] != IR_PROVIDER
        ):
            return False
        op = getattr(ir.ops, name, None)
        if (
            op is None
            or op.impls.get(IR_PROVIDER) is not implementation
            or not implementation.supported
        ):
            return False
        active = op.get_priority()
        if not active or active[0] != IR_PROVIDER:
            return False
    return True


def paired_model(runner, device):
    """Check the loaded model before KV budgeting and again at capture."""
    if not uses_ascend_norms(runner.vllm_config):
        return None
    from vllm.model_executor.models.qwen3 import (
        Qwen3Attention,
        Qwen3DecoderLayer,
        Qwen3ForCausalLM,
    )

    get_model = getattr(runner, "get_model", None)
    if not callable(get_model):
        return None
    model = get_model()
    if type(model) is not Qwen3ForCausalLM:
        return None
    # A direct call to the kernel bypasses the Q/K norm and attention modules.
    # Keep normal module dispatch when observers have registered hooks.
    hooks = nn.modules.module
    if hooks._global_forward_hooks or hooks._global_forward_pre_hooks:
        return None
    for m in model.modules():
        if m._forward_hooks or m._forward_pre_hooks:
            return None
        # vLLM wraps Qwen3Model.__call__ at class level. An instance-level
        # callable, however, can stay bound to the original tree after copy().
        if (
            m is model or m is model.model or isinstance(m, (Qwen3Attention, Qwen3DecoderLayer))
        ) and ("forward" in vars(m) or getattr(m, "_compiled_call_impl", None) is not None):
            return None

    eps = getattr(runner.vllm_config.model_config.hf_text_config, "rms_norm_eps", None)
    if eps is None:
        return None
    for layer in model.model.layers:
        if type(layer) is not Qwen3DecoderLayer:
            return None
        src = layer.self_attn
        if type(src) is not Qwen3Attention or type(src.attn.impl) is not AscendAttentionImpl:
            return None
        impl = src.attn.impl
        if (
            "forward" in vars(impl)
            or (src.q_size, src.kv_size) != (2048, 1024)
            or (impl.num_heads, impl.num_kv_heads, impl.head_size) != (16, 8, 128)
            or not _native_preparation(src, eps, device)
        ):
            return None
    return (model, eps) if len(model.model.layers) else None


def capture_view(manager, entry, meta):
    """Bind a capture-local view only after checking the complete native tree.

    The manager's zero-page policy already checks in-process offline A2, single
    rank, constrained Beam, BF16 Qwen3 and exclusion of prefix or user KV.
    """
    n = entry.positions.numel()
    device = entry.positions.device
    runner = manager.runner
    cache = runner.kv_cache
    if (
        not manager.use_zero_page
        or cache is None
        or cache.block_size != 128
        or not 128 <= n <= 81920
        or n % 128
        or not _matches(entry.positions, (n,), torch.long, device)
        or not _matches(entry.ids, (n,), torch.long, device)
    ):
        return None

    decode = isinstance(meta, BeamDecodeMetadata)
    if decode:
        bank = entry.suffix_bank
        batch = n // 128
        # _capture_decode creates request-major arange slots and a one-based
        # step tensor. _replay_decode bounds-checks the step before refilling it.
        if (
            entry.metadata is not meta
            or meta.suffix_caches is not bank.caches
            or bank.batch_size != batch
            or bank.beam_width != 128
            or bank.steps != 2
            or not _matches(meta.step_tensor, (1,), torch.int32, device)
            or not _matches(meta.prefix_lens, (batch,), torch.int32, device)
            or not _matches(meta.beam_slots, (batch,), torch.int32, device)
        ):
            return None
    else:
        batch = len(meta.seq_lens)
        if (
            entry.layout != "TND"
            or entry.capacity != n
            or entry.zero_cache is not cache
            or meta.graph_prefill is not entry
            or meta.slot_mapping is not entry.slots
            or not _matches(entry.slots, (n,), torch.int32, device)
        ):
            return None

    table = meta.block_table
    if (
        table is None
        or len(table.shape) != 2
        or not table.shape[1]
        or not _matches(table, (batch, table.shape[1]), torch.int32, device)
    ):
        return None

    resolved = paired_model(runner, device)
    if resolved is None:
        return None
    model, eps = resolved
    bindings = []
    for layer in model.model.layers:
        src = layer.self_attn
        name = src.attn.layer_name
        paged = cache.caches.get(name)
        if not _matches(paged, (2, cache.num_blocks + 1, 128, 8, 128), torch.bfloat16, device):
            return None
        if decode:
            pair = meta.suffix_caches.get(name)
            if (
                not isinstance(pair, tuple)
                or len(pair) != 2
                or not all(
                    _matches(t, (batch, 128, 8, 2, 128), torch.bfloat16, device) for t in pair
                )
            ):
                return None
        bindings.append((layer, paged))

    layers = []
    tables: dict[tuple[int, int], tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
    for layer, paged in bindings:
        attn = _Attention(layer.self_attn, meta, paged, eps, tables)
        layers.append(_with_child(layer, "self_attn", attn))
    core = _with_child(model.model, "layers", nn.ModuleList(layers))
    view = _with_child(model, "model", core)

    def run(**kwargs):
        from vllm.forward_context import get_forward_context

        # A captured view must not use a compiled callable of the dense model.
        ctx = get_forward_context()
        original = ctx.skip_compiled
        ctx.skip_compiled = True
        try:
            return view(**kwargs)
        finally:
            ctx.skip_compiled = original
            tables.clear()

    return run
