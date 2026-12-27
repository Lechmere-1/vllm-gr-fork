# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Bind the opt-in User KV directory to the ready EngineCore."""

from __future__ import annotations

from functools import partial
from typing import TYPE_CHECKING, Any

from vllm.logger import init_logger
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager
from vllm.v1.kv_cache_interface import AttentionSpec

from vllm_gr.v1.core.user_kv_cache import UserKVCache

if TYPE_CHECKING:
    from vllm_gr.config.models import GRConfig


logger = init_logger(__name__)


def _settle_correction(
    executor: Any, session_id: str, generation: int, dispatch_id: int, success: bool
) -> None:
    # Only a cold correction fill needs this control message. The worker may
    # live in another process, so send identity and disposition only.
    try:
        executor.collective_rpc(
            "settle_gr_correction", args=(session_id, generation, dispatch_id, success)
        )
    except (RuntimeError, TimeoutError):
        # The owner has already been released. An undelivered acknowledgement
        # only loses an optional fill, but raising here would also drop the
        # terminal result. Never retry an ambiguous RPC or mask a dead worker.
        if getattr(executor, "is_failed", False):
            raise
        executor.check_health()
        logger.warning("Could not settle the optional User KV correction", exc_info=True)


def init_user_kv_cache(engine: Any, config: GRConfig) -> None:
    """Validate native storage before probing captured graphs or binding the directory."""
    from vllm_gr.platforms import get_current_gr_platform

    manager = engine.scheduler.kv_cache_manager
    groups = manager.kv_cache_config.kv_cache_groups
    block_size = engine.scheduler.cache_config.block_size
    attention = getattr(engine.vllm_config, "attention_config", None)
    if len(groups) != 1:
        raise ValueError("gr.user_kv requires one dense KV group with native prefix caching")
    group = groups[0]
    if (
        group.manager_cls is not FullAttentionManager
        or group.host_resident
        or group.block_size != block_size
        or getattr(attention, "use_non_causal", None) is not False
        or not manager.enable_caching
    ):
        raise ValueError("gr.user_kv requires one dense KV group with native prefix caching")
    specs = group.kv_cache_specs
    first = next(iter(specs.values()), None)
    if (
        type(first) is not AttentionSpec
        or first.cache_role is not None
        or first.tokens_per_state != 1
        or first.block_size != block_size
        or any(spec != first for spec in specs.values())
    ):
        raise ValueError("gr.user_kv requires one dense KV group with uniform attention layers")
    max_blocks = config.user_kv.max_blocks
    assert max_blocks is not None
    if max_blocks >= manager.block_pool.num_gpu_blocks - 1:
        raise ValueError("gr.user_kv.max_blocks must leave native KV capacity available")
    platform = get_current_gr_platform(required=False)
    policy = platform.get_user_kv_graph_policy(engine.model_executor)
    engine.scheduler._gr_user_kv_cache = UserKVCache(manager, config.user_kv, block_size, policy)
    engine.scheduler._gr_settle_correction = partial(_settle_correction, engine.model_executor)
