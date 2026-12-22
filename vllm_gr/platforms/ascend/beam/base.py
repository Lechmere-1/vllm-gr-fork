# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Static policy for the scheduler and per-worker Beam state."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Protocol

from vllm_gr.v1.beam.capabilities import BeamCapabilities

if TYPE_CHECKING:
    from collections.abc import Callable
    from contextlib import AbstractContextManager

    import torch
    from vllm.v1.core.sched.output import SchedulerOutput

    from vllm_gr.v1.beam.dispatch import GRStageMetadata
    from vllm_gr.v1.beam.execution_batch import BeamBatchExecutionView
    from vllm_gr.v1.worker.npu.v2.parallel.partition import BeamPartition


@dataclass(frozen=True, slots=True)
class BeamStep:
    """One validated dispatch. Decode uses the preceding device winners."""

    metadata: GRStageMetadata
    view: BeamBatchExecutionView
    constrained: bool
    decode_inputs: tuple[torch.Tensor, torch.Tensor] | None


class BeamStageState(Protocol):
    """Only the model knows which tensors its next forward must inherit."""

    rank: int

    @property
    def partition(self) -> BeamPartition | None: ...

    def prepare_stage(
        self,
        frame: SchedulerOutput,
        step: BeamStep,
        *,
        model: Any,
        upload: Callable[[tuple[int, ...], torch.dtype], torch.Tensor],
    ) -> AbstractContextManager[BeamStagePlan]: ...

    def set_parents(self, tokens: torch.Tensor, parents: torch.Tensor) -> None: ...

    def bind(self, positions: torch.Tensor, parents: torch.Tensor | None) -> Any:
        """Bind model inputs and return references needed for their lifetime."""
        ...

    def forward_hidden(
        self, model: Any, ids: torch.Tensor, positions: torch.Tensor
    ) -> torch.Tensor: ...

    def snapshot(self) -> Any: ...

    def restore(self, history: Any) -> None: ...

    def finish_user_history(self, *, success: bool) -> None: ...


@dataclass(frozen=True, slots=True)
class BeamStagePlan:
    """Model input rows and history for a single forward, without owning an ACL graph."""

    view: BeamBatchExecutionView
    ids: torch.Tensor
    parents: torch.Tensor | None
    decode_mode: str
    state: BeamStageState
    positions: torch.Tensor
    # Keep checkpoint writers and suffix readers separate at the same total length.
    graph_variant: tuple[str, int] | None = None
    adaptive_graph: bool = False
    # Bind a checkpoint to a chain-owned slot only after admitting the graph.
    bind_graph_input: Callable[[Any], Any] | None = None
    split_decode: Callable[[], Any] | None = None
    # Optional model-specific Prefill bucket policy for deferred graph chains.
    bucket_prefill: type[Any] | None = None


@dataclass(frozen=True)
class AscendBeamCapabilities(BeamCapabilities):
    requires_beam_kv_allocation: bool = True
    supports_stage_projection: bool = True


class BeamModelSpec(Protocol):
    @property
    def capabilities(self) -> AscendBeamCapabilities: ...

    def model_load_context(self, config: Any) -> AbstractContextManager[None]: ...

    def create_state(self, config: Any) -> BeamStageState: ...
