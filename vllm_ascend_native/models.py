# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Architecture checks used by native Ascend model admission."""

from typing import Any


def is_qwen2_causal_lm(config: Any) -> bool:
    """Identify a Qwen2 causal LM that vLLM will load without task conversion."""
    if (
        config.hf_config.model_type != "qwen2"
        or getattr(config, "runner_type", None) != "generate"
        or getattr(config, "convert_type", None) != "none"
    ):
        return False
    architecture = getattr(config, "architecture", None)
    if architecture == "Qwen2ForCausalLM":
        return True
    # Explicit Transformers selection replaces the checkpoint name with a generic wrapper.
    return (
        architecture == "TransformersForCausalLM"
        and getattr(config, "model_impl", None) == "transformers"
        and getattr(config.hf_config, "architectures", None) == ["Qwen2ForCausalLM"]
    )
