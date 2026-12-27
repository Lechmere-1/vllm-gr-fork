# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Qwen3.5 attention geometry for the dense text decoder."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Layout:
    hidden: int
    q_heads: int
    v_heads: int
    layers: tuple[int, int, int]
    kv_heads: int = 2
    k_heads: int = 16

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
