# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Run GR Beam frames alongside the official Ascend V2 attention backend."""

from __future__ import annotations

from dataclasses import dataclass
from importlib import import_module
from typing import TYPE_CHECKING

import torch
from vllm.v1.attention.backend import AttentionMetadata, AttentionType
from vllm_ascend.attention.attention_v1 import (
    AscendAttentionBackend,
    AscendAttentionBackendImpl,
)

if TYPE_CHECKING:
    from vllm_gr.v1.worker.npu.v2.acl_graph import PrefillGraph


@dataclass
class AscendAttentionMetadata(AttentionMetadata):
    query_start_loc: tuple[int, ...]
    seq_lens: tuple[int, ...]
    block_table: torch.Tensor | None
    slot_mapping: torch.Tensor | None
    causal_mask: torch.Tensor | None = None
    graph_prefill: PrefillGraph | None = None


@dataclass
class BeamDecodeMetadata(AttentionMetadata):
    block_table: torch.Tensor
    prefix_lens: torch.Tensor
    suffix_caches: dict[str, tuple[torch.Tensor, torch.Tensor]]
    decode_step: int
    slot_mapping: None = None
    step_tensor: torch.Tensor | None = None
    beam_slots: torch.Tensor | None = None
    prefix_lens_cpu: tuple[int, ...] | None = None


def create_causal_mask(device: torch.device) -> torch.Tensor:
    # FIA's right-down causal mode consumes the compressed 2048-square mask,
    # including contexts longer than 2048 and Prefix Cache suffix queries.
    return torch.ones((2048, 2048), dtype=torch.int8, device=device).triu_(1)


class AscendBeamAttentionBackend(AscendAttentionBackend):
    @classmethod
    def supports_batch_invariance(cls) -> bool:
        # Beam uses its own FIA/cascade or XAttention execution; the vendor's
        # batch-invariance guarantee does not cover these paths.
        return False

    @staticmethod
    def get_impl_cls() -> type[AscendBeamAttentionImpl]:
        return AscendBeamAttentionImpl


class AscendBeamAttentionImpl(AscendAttentionBackendImpl):
    def __init__(
        self,
        num_heads: int,
        head_size: int,
        scale: float,
        num_kv_heads: int,
        alibi_slopes: list[float] | None,
        sliding_window: int | None,
        kv_cache_dtype: str,
        logits_soft_cap: float | None,
        attn_type: str,
        kv_sharing_target_layer_name: str | None,
        sinks: torch.Tensor | None = None,
        **kwargs,
    ) -> None:
        if sinks is not None:
            raise ValueError("Ascend Beam attention does not support sinks")
        if logits_soft_cap not in (None, 0.0):
            raise ValueError("Ascend Beam attention does not support nonzero logits_soft_cap")
        super().__init__(
            num_heads,
            head_size,
            scale,
            num_kv_heads,
            alibi_slopes,
            sliding_window,
            kv_cache_dtype,
            logits_soft_cap,
            attn_type,
            kv_sharing_target_layer_name,
            sinks=sinks,
            **kwargs,
        )

        if (
            self.attn_type != AttentionType.DECODER
            or self.sliding_window is not None
            or self.alibi_slopes is not None
            or self.use_bnsd_kv_cache
            or self.kv_sharing_target_layer_name is not None
            or self.kv_cache_dtype not in (torch.float16, torch.bfloat16)
        ):
            raise ValueError("Ascend Beam requires full decoder attention and NHD FP16/BF16 KV")

        from vllm.config import get_current_vllm_config_or_none

        from vllm_gr.v1.attention.backends.ascend.decode import engine_mode

        self.decode_mode = engine_mode(get_current_vllm_config_or_none())
        module = "xattention" if self.decode_mode == "xllm" else "cascade"
        self._ops = import_module(f"vllm_gr.v1.attention.backends.ascend.{module}")
        if not self._ops.is_available():
            raise RuntimeError("The configured Ascend Beam attention implementation is unavailable")

    def forward(
        self,
        layer,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        kv_cache,
        attn_metadata,
        output: torch.Tensor | None = None,
        output_scale: torch.Tensor | None = None,
        output_block_scale: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if not isinstance(attn_metadata, (AscendAttentionMetadata, BeamDecodeMetadata)):
            return super().forward(
                layer,
                query,
                key,
                value,
                kv_cache,
                attn_metadata,
                output,
                output_scale,
                output_block_scale,
            )
        if output is None:
            raise ValueError("Ascend Beam requires a caller-owned output buffer")
        import torch_npu

        if output_scale is not None or output_block_scale is not None:
            raise NotImplementedError("Ascend V2 does not support quantized attention outputs")
        if isinstance(attn_metadata, BeamDecodeMetadata):
            suffix_k, suffix_v = attn_metadata.suffix_caches[layer.layer_name]
            return self._ops.decode(
                query, key, value, kv_cache, suffix_k, suffix_v, attn_metadata, self.scale, output
            )
        metadata = attn_metadata
        block_table = metadata.block_table
        if block_table is not None:
            if metadata.slot_mapping is None:
                raise ValueError("Paged Ascend Beam Prefill requires a slot mapping")
            key_cache, value_cache = kv_cache[0], kv_cache[1]
            torch_npu.npu_scatter_pa_kv_cache(
                key=key.contiguous(),
                value=value.contiguous(),
                key_cache=key_cache,
                value_cache=value_cache,
                slot_mapping=metadata.slot_mapping.contiguous(),
                cache_mode="Norm",
            )
            block_size = key_cache.shape[1]
            flat_key = key_cache.view(key_cache.shape[0], block_size, -1)
            flat_value = value_cache.view(value_cache.shape[0], block_size, -1)

        entry = metadata.graph_prefill
        mask = metadata.causal_mask
        if mask is None:
            mask = create_causal_mask(query.device)
        kwargs = dict(
            atten_mask=mask,
            num_query_heads=self.num_heads,
            num_key_value_heads=self.num_kv_heads,
            softmax_scale=self.scale,
            sparse_mode=3,
        )
        if entry is not None and entry.layout == "BSND":
            shape = (entry.batch, entry.capacity // entry.batch)
            kwargs.update(
                query=query.reshape(*shape, self.num_heads, query.shape[-1]).contiguous(),
                key=key.reshape(*shape, self.num_kv_heads, key.shape[-1]).contiguous(),
                value=value.reshape(*shape, self.num_kv_heads, value.shape[-1]).contiguous(),
                input_layout="BSND",
            )
            entry.fia(kwargs, output.view(*shape, self.num_heads, output.shape[-1]))
            return output

        # Use the same batched TND kernel in eager execution and ACL replay.
        # Switching FIA layouts here changes FP16 rounding and can reorder SIDs.
        q_ends = list(metadata.query_start_loc[1:])
        kwargs.update(query=query.contiguous(), input_layout="TND", actual_seq_qlen=q_ends)
        if block_table is not None:
            kwargs.update(
                key=flat_key,
                value=flat_value,
                block_table=block_table,
                block_size=block_size,
                actual_seq_kvlen=list(metadata.seq_lens),
            )
        else:
            kwargs.update(key=key.contiguous(), value=value.contiguous(), actual_seq_kvlen=q_ends)
        if entry is not None:
            entry.fia(kwargs, output)
        else:
            result, _ = torch_npu.npu_fused_infer_attention_score_v2(**kwargs)
            output.copy_(result)
        return output
