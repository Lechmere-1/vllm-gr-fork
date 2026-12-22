# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Immutable MoE placement for the Ascend Beam scheduler and NPU workers."""

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True, slots=True)
class MoEParallelPolicy:
    """Select exactly one owner for token sharding and expert communication."""

    tp_size: int
    sequence_parallel: bool
    replicated_experts: bool = False

    def __post_init__(self) -> None:
        if type(self.tp_size) is not int or self.tp_size not in (1, 2, 4, 8):
            raise ValueError("TP must use 1, 2, 4 or 8 NPUs")
        if type(self.sequence_parallel) is not bool or type(self.replicated_experts) is not bool:
            raise ValueError("SP and expert replication require boolean flags")
        if self.tp_size == 1 and (self.sequence_parallel or self.replicated_experts):
            raise ValueError("SP and expert replication require multiple NPUs")

    @property
    def local_input_rows(self) -> bool:
        # FlashComm1 splits inside the decoder. Splitting at both
        # boundaries would drop rows and change the parent beam numbering.
        return self.replicated_experts and self.sequence_parallel

    @property
    def flashcomm(self) -> bool:
        return self.sequence_parallel and not self.replicated_experts

    @property
    def ep_size(self) -> int:
        # Ascend 0.34 requires EP for FlashComm1 on MoE models.
        return self.tp_size if self.flashcomm else 1

    def matches(self, pc: Any) -> bool:
        return (
            getattr(pc, "prefill_context_parallel_size", 1) == 1
            and getattr(pc, "tensor_parallel_size", None) == self.tp_size
            and getattr(pc, "world_size", self.tp_size) == self.tp_size
            and getattr(pc, "enable_expert_parallel", False) == (self.ep_size > 1)
        )
