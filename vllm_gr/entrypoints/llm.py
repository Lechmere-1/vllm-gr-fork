# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Offline vLLM entry point with persistent GR Beam Search V1 execution."""

import gc
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, Union, cast, overload

from vllm.entrypoints.generate.beam_search.utils import (
    BeamSearchOutput,
)
from vllm.entrypoints.llm import LLM
from vllm.inputs import TokensPrompt

from vllm_gr.config import GRConfig
from vllm_gr.logger import init_logger
from vllm_gr.utils.accelerator import release_accelerator_memory

if TYPE_CHECKING:
    from vllm.entrypoints.generate.beam_search.utils import BeamSearchOutput
    from vllm.inputs import TextPrompt, TokensPrompt
    from vllm.lora.request import LoRARequest
    from vllm.sampling_params import BeamSearchParams
    from vllm.v1.engine.llm_engine import LLMEngine

    from vllm_gr.entrypoints.beam_search.protocol import BeamSearchFrontend
    from vllm_gr.outputs import CompactBeamSearchOutput
    from vllm_gr.user_kv import UserKVRef

logger = init_logger("vllm_gr.entrypoints.gr")


def _install_renderer_eos_token_id_cache() -> None:
    """Cache ``Renderer.get_eos_token_id`` on the tokenizer object.

    vLLM's renderer re-reads ``tokenizer.eos_token_id`` on every request;
    for HF fast tokenizers that property re-runs
    ``convert_tokens_to_ids`` through the token-pool borrow (~0.07ms per
    request).  The value is constant for a tokenizer's lifetime, so the
    first read is cached directly on the tokenizer instance (no global
    state, no leak, lifetime tied to the tokenizer).  Idempotent; a failed
    attribute write (exotic tokenizer hosts) silently falls back to the
    uncached path.
    """
    from vllm.renderers.base import BaseRenderer

    if getattr(BaseRenderer.get_eos_token_id, "_gr_eos_cache", False):
        return

    original = BaseRenderer.get_eos_token_id

    def get_eos_token_id_cached(self):
        tok = self.tokenizer
        if tok is None:
            return original(self)
        cached = getattr(tok, "_gr_eos_token_id", None)
        if cached is not None:
            return cached
        value = original(self)
        if value is not None:
            try:
                object.__setattr__(tok, "_gr_eos_token_id", value)
            except (AttributeError, TypeError):
                pass
        return value

    get_eos_token_id_cached._gr_eos_cache = True  # type: ignore[attr-defined]
    BaseRenderer.get_eos_token_id = get_eos_token_id_cached


class GRLLM(LLM):
    """LLM subclass exposing persistent Beam Search through beam_search."""

    if TYPE_CHECKING:
        llm_engine: LLMEngine

    def __init__(
        self,
        model: str = "",
        *,
        config: str | Path | None = None,
        gr: Mapping[str, Any] | None = None,
        **kwargs,
    ):
        removed = {"catalog_path", "constraint_backend", "constrained_generation"} & kwargs.keys()
        if removed:
            raise ValueError(f"Removed GR options {sorted(removed)}; use gr or config")

        # Ensure the vllm-gr runtime patches are installed (EngineArgs
        # config finalization, worker hooks, EngineCore entrypoint) before building
        # EngineArgs.  The vLLM general-plugin loader normally does this at
        # process start, but offline GRLLM construction can precede that;
        # calling it explicitly is idempotent and self-contained.
        from vllm_gr.platforms import get_current_gr_platform
        from vllm_gr.plugin import initialize_runtime

        initialize_runtime()
        platform = get_current_gr_platform(required=False)
        self._worker_shutdown_timeout = platform.worker_shutdown_timeout
        self._shutdown_complete = False
        self._frontend_gc_registered = False

        from vllm_gr.config.parser import read_settings
        from vllm_gr.engine.startup import (
            offline_llm_construction,
            prepare_engine_settings,
            resolve_native_settings,
        )

        if model:
            kwargs["model"] = model
        additional = kwargs.get("additional_config")
        if (
            config is None
            and gr is None
            and additional is not None
            and not isinstance(additional, Mapping)
        ):
            # Leave the native extension object for vLLM to validate and hash.
            values = resolve_native_settings(None, kwargs)
        else:
            document = read_settings(config) if config is not None else None
            values, _, _ = prepare_engine_settings(document, kwargs, gr)
        values.setdefault("model", model)
        with offline_llm_construction():
            super().__init__(**values)

        _install_renderer_eos_token_id_cache()

        resolved_gr = GRConfig.from_vllm_config(getattr(self.llm_engine, "vllm_config", None))
        if resolved_gr.beam_max_width is not None:
            from vllm_gr.entrypoints.common.lifecycle import (
                acquire_frontend_startup_heap,
            )

            try:
                acquire_frontend_startup_heap()
            except Exception:
                self.shutdown()
                raise
            self._frontend_gc_registered = True

    @overload
    def beam_search(
        self,
        prompts: list[Union["TokensPrompt", "TextPrompt"]],
        params: "BeamSearchParams",
        lora_request: Union[list["LoRARequest"], "LoRARequest", None] = None,
        use_tqdm: bool = False,
        concurrency_limit: int | None = None,
        trie_ids: list[int] | tuple[int, ...] | None = None,
        *,
        output_mode: Literal["full"] = "full",
        user_kv_refs: Sequence["UserKVRef | None"] | None = None,
    ) -> list["BeamSearchOutput"]: ...

    @overload
    def beam_search(
        self,
        prompts: list[Union["TokensPrompt", "TextPrompt"]],
        params: "BeamSearchParams",
        lora_request: Union[list["LoRARequest"], "LoRARequest", None] = None,
        use_tqdm: bool = False,
        concurrency_limit: int | None = None,
        trie_ids: list[int] | tuple[int, ...] | None = None,
        *,
        output_mode: Literal["compact"],
        user_kv_refs: Sequence["UserKVRef | None"] | None = None,
    ) -> list["CompactBeamSearchOutput"]: ...

    def beam_search(
        self,
        prompts: list[Union["TokensPrompt", "TextPrompt"]],
        params: "BeamSearchParams",
        lora_request: Union[list["LoRARequest"], "LoRARequest", None] = None,
        use_tqdm: bool = False,
        concurrency_limit: int | None = None,
        trie_ids: list[int] | tuple[int, ...] | None = None,
        *,
        output_mode: Literal["full", "compact"] = "full",
        user_kv_refs: Sequence["UserKVRef | None"] | None = None,
    ) -> list["BeamSearchOutput"] | list["CompactBeamSearchOutput"]:
        """Run persistent Beam Search, keeping upstream ``full`` output by default.

        Omitting ``output_mode`` preserves the upstream vLLM contract: callers
        receive native ``BeamSearchOutput`` objects whose sequences expose text
        and prompt-plus-tail tokens. Explicit ``compact`` returns short token
        IDs, cumulative scores and stop metadata, with the accepted original
        prompt stored once per request. It never constructs full prompt-plus-tail
        tokens or text; callers decode the tail if needed. Search, ranking and
        configured begin/end/stop boundaries are identical.

        With opt-in Ascend user-history residency, each entry in
        user_kv_refs belongs to the prompt at that index.
        """
        from vllm_gr.config.execution import require_beam_config

        require_beam_config(getattr(self.llm_engine, "vllm_config", None))
        from vllm_gr.entrypoints.beam_search import run_beam_search
        from vllm_gr.entrypoints.beam_search.protocol import OfflineBeamSearchRequest

        call = OfflineBeamSearchRequest(
            prompts=prompts,
            params=params,
            lora_request=lora_request,
            use_tqdm=use_tqdm,
            concurrency_limit=concurrency_limit,
            output_mode=output_mode,
            trie_ids=trie_ids,
            user_kv_refs=user_kv_refs,
        )
        return cast(
            list["BeamSearchOutput"] | list["CompactBeamSearchOutput"],
            run_beam_search(self._create_beam_search_client(), call),
        )

    def _create_beam_search_client(self) -> "BeamSearchFrontend":
        """Create the offline A2 request/session adapter."""
        from vllm_gr.entrypoints.beam_search.client import (
            BeamSearchClient,
        )

        return BeamSearchClient(self)

    def shutdown(self) -> None:
        """Attempt native teardown once, releasing the device cache only on success.

        A native shutdown error is propagated and the engine reference is
        retained. Do not retry teardown on a partially closed native engine.
        """
        if self._shutdown_complete:
            return
        self._shutdown_complete = True

        from vllm_gr.entrypoints.common.lifecycle import shutdown_sync_engine

        engine = getattr(self, "llm_engine", None)
        device_type = getattr(
            getattr(getattr(engine, "vllm_config", None), "device_config", None),
            "device_type",
            None,
        )
        in_process = False
        try:
            if engine is not None:
                if device_type is not None:
                    from vllm.v1.engine.core_client import InprocClient

                    in_process = isinstance(getattr(engine, "engine_core", None), InprocClient)
                shutdown_sync_engine(engine, worker_timeout=self._worker_shutdown_timeout)
                self.llm_engine = None
                # A strong reference here would keep device buffers alive through GC.
                del engine
        finally:
            if getattr(self, "_frontend_gc_registered", False):
                from vllm_gr.entrypoints.common.lifecycle import (
                    release_frontend_startup_heap,
                )

                self._frontend_gc_registered = False
                release_frontend_startup_heap()

        gc.collect()
        if device_type is None:
            release_accelerator_memory()
        else:
            from vllm_gr.platforms import get_current_gr_platform

            platform = get_current_gr_platform(required=False)
            platform.release_frontend_accelerator_memory(in_process=in_process)
        logger.info("GRLLM shutdown complete")

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.shutdown()
        return False
