# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Opt-in native vLLM loader for replicated Qwen3.5 text weights."""

from dataclasses import replace

from vllm.model_executor.model_loader import register_model_loader
from vllm.model_executor.model_loader.default_loader import DefaultModelLoader
from vllm.model_executor.model_loader.utils import initialize_model
from vllm.model_executor.models.qwen3_5 import Qwen3_5MoeForConditionalGeneration

from .experts import replicate_text_layers


class ReplicatedQwen35(Qwen3_5MoeForConditionalGeneration):
    """Apply local placement before reload metadata and weight loading."""

    def __init__(self, *, vllm_config, prefix=""):
        super().__init__(vllm_config=vllm_config, prefix=prefix)
        replicate_text_layers(self, vllm_config, prefix)


@register_model_loader("gr_qwen35_local")
class ReplicatedLoader(DefaultModelLoader):
    def __init__(self, load_config):
        super().__init__(
            replace(
                load_config,
                load_format=load_config.model_loader_extra_config["format"],
                model_loader_extra_config=load_config.model_loader_extra_config["options"],
            )
        )

    def create_model(self, vllm_config, model_config, prefix=""):
        return initialize_model(
            vllm_config,
            model_config=model_config,
            model_class=ReplicatedQwen35,
            prefix=prefix,
        )


def local_load_config(config):
    if config.load_format not in (
        "auto",
        "hf",
        "safetensors",
        "pt",
        "fastsafetensors",
        "instanttensor",
        "npcache",
    ):
        raise ValueError(f"Unsupported replicated expert weight format: {config.load_format}")
    return replace(
        config,
        load_format="gr_qwen35_local",
        model_loader_extra_config={
            "format": config.load_format,
            "options": config.model_loader_extra_config,
        },
    )
