# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Qwen3.5 attention geometry for a full model or one TP rank."""

from dataclasses import dataclass, replace

from ..parallel.layout import ParallelLayout


@dataclass(frozen=True)
class Layout:
    hidden: int
    q_heads: int
    v_heads: int
    layers: tuple[int, int, int]
    kv_heads: int = 2
    k_heads: int = 16

    def for_rank(self, tp: ParallelLayout) -> "Layout":
        """Use vLLM's local heads, including replicated KV heads for TP > 2."""
        return replace(
            self,
            q_heads=tp.head_slice(self.q_heads)[1],
            kv_heads=tp.head_slice(self.kv_heads)[1],
            k_heads=tp.head_slice(self.k_heads)[1],
            v_heads=tp.head_slice(self.v_heads)[1],
        )

    @property
    def key_dim(self):
        return self.k_heads * 128

    @property
    def value_dim(self):
        return self.v_heads * 128

    @property
    def conv_dim(self):
        return 2 * self.key_dim + self.value_dim

    @property
    def gated_qkv(self):
        return 2 * (self.q_heads + self.kv_heads) * 256


DENSE_08 = Layout(1024, 8, 16, (24, 18, 6))
MOE_35B = Layout(2048, 16, 32, (40, 30, 10))
