# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Eager Ascend full decoder attention using public TorchNPU paged operators."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
from vllm.v1.attention.backend import (
    AttentionBackend,
    AttentionImpl,
    AttentionMetadata,
    AttentionMetadataBuilder,
    AttentionType,
)
from vllm.v1.attention.backends.registry import register_backend
from vllm.v1.kv_cache_layout import KVCacheLayout

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.v1.attention.backend import CommonAttentionMetadata
    from vllm.v1.kv_cache_interface import KVCacheSpec

    from .acl_graph import PrefillGraph


@dataclass
class AscendAttentionMetadata(AttentionMetadata):
    query_start_loc: tuple[int, ...]
    seq_lens: tuple[int, ...]
    block_table: torch.Tensor | None
    slot_mapping: torch.Tensor | None
    causal_mask: torch.Tensor | None = None
    graph_prefill: PrefillGraph | None = None
    fresh_disjoint: bool = False


@dataclass
class BeamDecodeMetadata(AttentionMetadata):
    block_table: torch.Tensor
    prefix_lens: torch.Tensor
    suffix_caches: dict[str, tuple[torch.Tensor, torch.Tensor]]
    decode_step: int
    slot_mapping: None = None
    step_tensor: torch.Tensor | None = None
    beam_slots: torch.Tensor | None = None


def create_causal_mask(device: torch.device) -> torch.Tensor:
    # FIA's right-down causal mode consumes the compressed 2048-square mask,
    # including contexts longer than 2048 and Prefix Cache suffix queries.
    return torch.ones((2048, 2048), dtype=torch.int8, device=device).triu_(1)


class AscendMetadataBuilder(AttentionMetadataBuilder[AscendAttentionMetadata]):
    def __init__(
        self,
        kv_cache_spec: KVCacheSpec,
        layer_names: list[str],
        vllm_config: VllmConfig,
        device: torch.device,
    ) -> None:
        super().__init__(kv_cache_spec, layer_names, vllm_config, device)

    def build(
        self,
        common_prefix_len: int,
        common_attn_metadata: CommonAttentionMetadata,
        fast_build: bool = False,
    ) -> AscendAttentionMetadata:
        raise NotImplementedError(
            "Native Ascend attention uses build_native with exact host lengths"
        )

    @staticmethod
    def build_native(
        query_start_loc: tuple[int, ...],
        seq_lens: tuple[int, ...],
        block_table: torch.Tensor | None,
        slot_mapping: torch.Tensor | None,
        causal_mask: torch.Tensor,
        *,
        graph_prefill: PrefillGraph | None = None,
    ) -> AscendAttentionMetadata:
        """Build from the native Runner's host lengths and device buffers."""
        return AscendAttentionMetadata(
            query_start_loc,
            seq_lens,
            block_table,
            slot_mapping,
            causal_mask,
            graph_prefill=graph_prefill,
        )


@register_backend("ASCEND_EAGER")
class AscendAttentionBackend(AttentionBackend):
    @staticmethod
    def get_name() -> str:
        return "ASCEND_EAGER"

    @staticmethod
    def get_impl_cls() -> type[AscendAttentionImpl]:
        return AscendAttentionImpl

    @staticmethod
    def get_builder_cls() -> type[AscendMetadataBuilder]:
        return AscendMetadataBuilder

    @classmethod
    def get_supported_head_sizes(cls) -> list[int]:
        from vllm.config import get_current_vllm_config_or_none

        from .beam.registry import resolve_beam_model

        # Hybrid GQA uses its own forward and never binds the 128-wide paged cache.
        if resolve_beam_model(get_current_vllm_config_or_none()) is not None:
            return [256]
        return [128]

    @classmethod
    def get_supported_kernel_block_sizes(
        cls, kv_cache_spec: KVCacheSpec | None = None
    ) -> list[int]:
        return [128]

    @classmethod
    def supported_kv_cache_layouts(cls) -> tuple[KVCacheLayout, ...]:
        return (KVCacheLayout.LBNHC,)


class AscendAttentionImpl(AttentionImpl[AscendAttentionMetadata]):
    decode_mode = "xllm"

    def __init__(
        self,
        num_heads: int,
        head_size: int,
        scale: float,
        num_kv_heads: int | None = None,
        alibi_slopes: list[float] | None = None,
        sliding_window: int | None = None,
        kv_cache_dtype: str = "auto",
        logits_soft_cap: float | None = None,
        attn_type: str = AttentionType.DECODER,
        kv_sharing_target_layer_name: str | None = None,
    ) -> None:
        if (
            attn_type != AttentionType.DECODER
            or alibi_slopes is not None
            or sliding_window is not None
            or logits_soft_cap
            or kv_sharing_target_layer_name is not None
            or kv_cache_dtype not in ("auto", "float16", "bfloat16")
        ):
            raise NotImplementedError("Ascend V2 supports unquantized full decoder attention only")
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads or num_heads
        self.head_size = head_size
        self.scale = scale

    def forward(
        self,
        layer,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        kv_cache: torch.Tensor,
        attn_metadata: AscendAttentionMetadata | BeamDecodeMetadata | None,
        output: torch.Tensor,
        output_scale: torch.Tensor | None = None,
        output_block_scale: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if output_scale is not None or output_block_scale is not None:
            raise NotImplementedError("Ascend V2 does not support quantized attention outputs")
        if isinstance(attn_metadata, BeamDecodeMetadata):
            from .ops import xattention

            suffix_k, suffix_v = attn_metadata.suffix_caches[layer.layer_name]
            result = xattention.xattention_decode(
                query,
                key,
                value,
                kv_cache,
                attn_metadata.block_table,
                attn_metadata.prefix_lens,
                suffix_k,
                suffix_v,
                attn_metadata.decode_step,
                self.scale,
                **(
                    {
                        "step_tensor": attn_metadata.step_tensor,
                        "beam_slots": attn_metadata.beam_slots,
                    }
                    if attn_metadata.step_tensor is not None
                    else {}
                ),
            )
            output.copy_(result)
            return output
        if attn_metadata is None:
            raise ValueError("Ascend attention requires ModelRunner metadata")
        import torch_npu

        metadata = attn_metadata
        block_table = metadata.block_table
        if block_table is not None:
            if metadata.slot_mapping is None:
                raise ValueError("Paged Ascend attention requires a slot mapping")
            key_cache, value_cache = kv_cache.unbind(0)
            owner = getattr(metadata.graph_prefill, "zero_cache", None)
            if owner is not None:
                from .ops.zero_page import write_live_rows

                write_live_rows(
                    key.contiguous(),
                    value.contiguous(),
                    key_cache,
                    value_cache,
                    metadata.slot_mapping,
                    owner.num_blocks,
                )
            else:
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
        # Per-request BNSD and batched TND round differently in FP16. Use
        # the replay layout for paged eager Prefill as well.
        if entry is not None or (
            query.dtype == torch.float16
            and block_table is not None
            and metadata.causal_mask is not None
        ):
            if entry is not None and entry.layout == "BSND":
                shape = (entry.batch, entry.capacity // entry.batch)
                kwargs = {
                    "query": query.reshape(*shape, self.num_heads, query.shape[-1]).contiguous(),
                    "key": key.reshape(*shape, self.num_kv_heads, key.shape[-1]).contiguous(),
                    "value": value.reshape(*shape, self.num_kv_heads, value.shape[-1]).contiguous(),
                    "input_layout": "BSND",
                }
                graph_output = output.view(*shape, self.num_heads, output.shape[-1])
            else:
                kwargs = {
                    "query": query.contiguous(),
                    "key": flat_key,
                    "value": flat_value,
                    "input_layout": "TND",
                    "block_table": metadata.block_table,
                    "block_size": block_size,
                    "actual_seq_qlen": list(metadata.query_start_loc[1:]),
                    "actual_seq_kvlen": list(metadata.seq_lens),
                }
                graph_output = output
            kwargs.update(
                atten_mask=metadata.causal_mask,
                num_query_heads=self.num_heads,
                num_key_value_heads=self.num_kv_heads,
                softmax_scale=self.scale,
                sparse_mode=3,
            )
            if entry is None:
                result, _ = torch_npu.npu_fused_infer_attention_score_v2(**kwargs)
                output.copy_(result)
            else:
                entry.fia(kwargs, graph_output)
            return output

        mask = metadata.causal_mask
        for i, seq_len in enumerate(metadata.seq_lens):
            start, end = metadata.query_start_loc[i : i + 2]
            q_len = end - start
            q = query[start:end].transpose(0, 1).unsqueeze(0).contiguous()
            kwargs = {
                "input_layout": "BNSD",
                "num_heads": self.num_heads,
                "num_key_value_heads": self.num_kv_heads,
                "scale": self.scale,
                "actual_seq_lengths": [q_len],
                "actual_seq_lengths_kv": [seq_len],
                "sparse_mode": 3 if q_len > 1 else 0,
            }
            if q_len > 1:
                if mask is None:
                    raise ValueError("Ascend Prefill requires the ModelRunner causal mask")
                kwargs["atten_mask"] = mask
            if block_table is not None:
                blocks = (seq_len + block_size - 1) // block_size
                kwargs["block_table"] = block_table[i : i + 1, :blocks].contiguous()
                kwargs["block_size"] = block_size
                k, v = flat_key, flat_value
            else:
                if seq_len != q_len:
                    raise ValueError("Unpaged Ascend attention requires equal query and KV lengths")
                k = key[start:end].transpose(0, 1).unsqueeze(0).contiguous()
                v = value[start:end].transpose(0, 1).unsqueeze(0).contiguous()
            # BNSD paged FIA supports both FP16 and BF16 on A2. Right-down
            # causal masking aligns an uncached suffix with its cached prefix.
            result, _ = torch_npu.npu_fused_infer_attention_score(q, k, v, **kwargs)
            output[start:end].copy_(result.squeeze(0).transpose(0, 1))
        return output
