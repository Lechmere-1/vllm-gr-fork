# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""GR extension points on vLLM's native platform interface."""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING

from vllm.platforms.interface import Platform

from vllm_gr.platforms.attention import collect_attention_by_kind

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.v1.attention.backends.registry import AttentionBackendEnum
    from vllm.v1.attention.selector import AttentionSelectorConfig
    from vllm.v1.executor.abstract import Executor
    from vllm.v1.request import Request

    from vllm_gr.config import GRConfig
    from vllm_gr.v1.beam.admission import BeamLimits
    from vllm_gr.v1.beam.batch_contracts import BeamBatchRequest
    from vllm_gr.v1.core.user_kv_cache import UserKVGraphPolicy


def _building_gr_attention_engine() -> bool:
    """Whether the engine vLLM is building selects GR attention.

    vLLM sets the engine's own configuration for the duration of model
    construction, which is the only time attention classes are resolved, so
    this reads the engine being built rather than process-wide state.
    """
    from vllm.config import get_current_vllm_config_or_none

    from vllm_gr.config import GRAttentionBackend, GRConfig

    config = get_current_vllm_config_or_none()
    return (
        config is not None
        and GRConfig.from_vllm_config(config).attention_backend is GRAttentionBackend.CUSTOM
    )


class GRPlatform(Platform):
    """Select concrete GR implementations; engine state belongs to the runner."""

    native_platform_type: type[Platform] | None = None
    backend_id = "unspecified"
    plugin_distribution: str | None = None
    vendor_distribution: str | None = None
    beam_attention_backend_cls: str | None = None
    canonical_constraint_backend = "platform"
    enable_sliced_logits_patch = True
    default_use_v2_model_runner: bool | None = None
    default_worker_decision = False
    requires_beam_only = False
    requires_custom_beam_attention = False
    worker_shutdown_timeout: int | None = None
    supports_sid_stage_vocab = False
    supports_unconstrained = False
    supports_dynamic_width = False
    #: The fused short-suffix Decode kernel needs NVIDIA Gluon; others use the generic cascade.
    supports_short_suffix_attention = False
    supports_online_trie_reload = False

    def beam_only_for_engine(self, additional_config):
        return self.requires_beam_only

    collect_attention_by_kind = staticmethod(collect_attention_by_kind)

    @staticmethod
    def requested_decode_mode(gr: GRConfig) -> str | None:
        """Return a mode only if the platform requires an exact worker selection."""
        return None

    def get_gr_worker_cls(self) -> str:
        raise NotImplementedError(f"{self.backend_id} has no GR Worker")

    def get_gr_scheduler_cls(self, native_scheduler_cls: type) -> type | None:
        """Return the platform's static GR composition for a nonstandard scheduler.

        Accept both the native class and the resulting composition on recheck.
        Return None for unsupported classes. The caller owns config updates.
        """
        return None

    def check_environment(self) -> dict[str, str]:
        from .compat import check_vllm_runtime

        return check_vllm_runtime()

    def check_cli_environment(self) -> dict[str, str]:
        """Run explicit diagnostics outside plugin initialization."""
        return self.check_environment()

    def prepare_gr_engine(self) -> int:
        return 0

    def prepare_gr_engine_child(self) -> Callable[..., object] | None:
        """Prepare child hooks and identify the vendor entry GR can replace.

        Return the actual callable only if GR startup covers its single-rank
        prerequisites. An ordinary engine still invokes the installed entry.
        """
        return None

    def prepare_gr_core_config(self, vllm_config: VllmConfig) -> None:
        """Run vendor configuration before constructing a local GR process."""

    def release_frontend_accelerator_memory(self, *, in_process: bool) -> None:
        """Release idle frontend allocator cache after native shutdown and GC."""
        from vllm_gr.utils.accelerator import release_accelerator_memory

        release_accelerator_memory()

    def check_and_update_gr_config(self, config: VllmConfig) -> None:
        """Validate platform-specific settings after native configuration."""

    def get_beam_limits(self, config: VllmConfig) -> BeamLimits:
        from vllm_gr.v1.beam.admission import BeamLimits

        cls = type(self)
        return BeamLimits(
            device_type=self.device_type,
            platform_class=f"{cls.__module__}.{cls.__qualname__}",
            max_decode_rows=None,
            retain_candidate_widths=False,
            constraint_backend=self.canonical_constraint_backend,
            runner_generation=(
                "v2"
                if self.device_type in ("cuda", "npu")
                or getattr(config, "use_v2_model_runner", False)
                else "v1"
            ),
            local_kv_heads=None,
            head_size=None,
            supports_unconstrained=self.supports_unconstrained,
            supports_dynamic_width=self.supports_dynamic_width,
            supports_sid_stage_vocab=self.supports_sid_stage_vocab,
        )

    def get_ordinary_request_validator(
        self, config: VllmConfig
    ) -> Callable[[Request], None] | None:
        """Bind optional checks for non-Beam requests before Core admission."""
        return None

    def validate_gr_request(self, config: VllmConfig, request: BeamBatchRequest | None) -> None:
        """Additional device checks, run by the authoritative EngineCore."""

    @classmethod
    def get_attn_backend_cls(
        cls,
        selected_backend: AttentionBackendEnum | None,
        attn_selector_config: AttentionSelectorConfig,
        num_heads: int | None = None,
    ) -> str:
        """The single Beam attention selection seam (native Platform contract).

        The Beam backend is validated and answered for CUSTOM only while vLLM is
        building an engine whose GR settings select it; everything else defers
        to the vendor platform through ``super()``. ``CUSTOM`` is also vLLM's
        public slot for separately registered native backends, so the backend
        alone cannot tell a GR engine from an ordinary one. vLLM exposes the
        engine being built through its current configuration, which it sets for
        the duration of model construction. The GR Worker writes the CUSTOM
        field from the engine's GR settings right before building its runner.
        The shared ``AttentionBackendEnum.CUSTOM`` registry slot is never
        claimed. Each platform supplies the backend compatible with its runner.
        """
        from vllm.utils.import_utils import resolve_obj_by_qualname
        from vllm.v1.attention.backends.registry import AttentionBackendEnum

        if selected_backend is AttentionBackendEnum.CUSTOM and _building_gr_attention_engine():
            if cls.beam_attention_backend_cls is None:
                raise NotImplementedError(f"{cls.__name__} has no Beam attention backend")
            try:
                backend_class = resolve_obj_by_qualname(cls.beam_attention_backend_cls)
            except (ImportError, OSError) as exc:
                raise ValueError(
                    f"Selected GR backend {cls.beam_attention_backend_cls} is not valid "
                    f"for this configuration. Reason: [{type(exc).__name__}: {exc}]"
                ) from exc
            # Query only after importing the backend. Device/driver failures must
            # propagate as such, rather than becoming backend-validation errors.
            # Preserve None for vendors without CUDA-style capabilities.
            device_capability = cls.get_device_capability()
            try:
                invalid_reasons = backend_class.validate_configuration(
                    device_capability=device_capability,
                    **attn_selector_config._asdict(),
                )
            except (ImportError, OSError) as exc:
                raise ValueError(
                    f"Selected GR backend {cls.beam_attention_backend_cls} is not valid "
                    f"for this configuration. Reason: [{type(exc).__name__}: {exc}]"
                ) from exc
            if invalid_reasons:
                raise ValueError(
                    f"Selected GR backend {cls.beam_attention_backend_cls} is not valid "
                    f"for this configuration. Reason: {invalid_reasons}"
                )
            return cls.beam_attention_backend_cls
        return super().get_attn_backend_cls(
            selected_backend, attn_selector_config=attn_selector_config, num_heads=num_heads
        )

    def validate_constraint_backend(self, *, device, dtype, max_rows, max_top_k) -> None:
        """Optionally reject unsupported device settings before reading the artifact."""

    def create_constraint_backend(self, table, *, device, dtype, max_rows, max_top_k):
        """Build a worker-owned canonical constraint operator from a validated table."""
        raise NotImplementedError(f"{self.backend_id} has no canonical constraint backend")

    def get_v1_prefill_graph_runner_cls(self) -> type:
        """Return the V1 Prefill runner; V2 uses its native graph integration."""
        raise NotImplementedError(f"{self.backend_id} has no GR prefill graph runner")

    def validate_user_kv_startup(self, config: VllmConfig) -> None:
        """Validate opt-in User KV settings before starting Workers."""
        raise ValueError("gr.user_kv is not supported on this platform")

    def get_user_kv_graph_policy(self, executor: Executor) -> UserKVGraphPolicy:
        """Read the graph policy after Worker startup and native KV validation."""
        raise NotImplementedError(f"{self.backend_id} has no User KV graph policy")


class UnspecifiedGRPlatform(GRPlatform):
    """Import and CLI support without an available GR execution platform."""

    device_type = "cpu"
