# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Device-neutral admission contract shared by Beam startup and scheduling."""

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class BeamCapabilities:
    parallel_sizes: tuple[tuple[str, int], ...] = ()
    supports_hybrid_text: bool = False
    supports_hybrid_cache: bool = False
    supports_hybrid_user_kv: bool = False
    hybrid_history_alignment: int = 1


_DEFAULT = BeamCapabilities()


def beam_capabilities(config: Any) -> BeamCapabilities:
    if getattr(config, "device_config", None) is None:
        return _DEFAULT

    from vllm_gr.platforms import get_current_gr_platform

    platform = get_current_gr_platform(required=False)
    return platform.get_beam_capabilities(config) or _DEFAULT
