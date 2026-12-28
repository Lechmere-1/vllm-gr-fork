# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Compare Qwen3.5 SID-only projection with native full-head selection."""

from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest
import torch

from vllm_gr.config.parser import gr_config_from_mapping
from vllm_gr.platforms.npu.beam.registry import resolve_beam_model
from vllm_gr.platforms.npu.beam_runner import AscendBeamExecution
from vllm_gr.platforms.npu.candidates import select_sid_stage_candidates
from vllm_gr.platforms.npu.gr_platform import resolve_options
from vllm_gr.platforms.npu.qwen3_5 import execution, sid_projection
from vllm_gr.v1.beam.dispatch import GRStageKind

pytestmark = [pytest.mark.cpu_test, pytest.mark.l2]


def _config(**options: object) -> NS:
    text = NS(model_type="qwen3_5_text", hidden_size=1024, num_hidden_layers=24)
    hf = NS(model_type="qwen3_5", text_config=text, gr_qwen3_5_dense=True)
    config = NS(
        model_config=NS(hf_config=hf, dtype=torch.bfloat16, get_vocab_size=lambda: 16),
        device_config=NS(device_type="npu"),
        parallel_config=NS(world_size=1, enable_expert_parallel=False),
        cache_config=NS(enable_prefix_caching=False),
        additional_config={},
    )
    gr = gr_config_from_mapping(
        {
            "gr": {
                "beam_width": [4] * 3,
                "candidate_width": [4] * 3,
                "max_decode_steps": 3,
                "beam_batch_sizes": [1],
                "worker_decision": True,
                "constraint_mode": "none",
                "sid_stage_vocab": True,
                **options,
            }
        }
    )
    gr.write_to_vllm_config(config)
    config.gr = gr
    return config


def test_projection_only_for_single_prompt_sid_families(tmp_path: Path) -> None:
    assert resolve_options(_config())["stage_lm_head"]
    assert not resolve_options(_config(npu_stage_lm_head=False))["stage_lm_head"]
    assert not resolve_options(_config(beam_batch_sizes=[1, 2]))["stage_lm_head"]
    assert not resolve_options(_config(beam_width=[256] * 3, candidate_width=[256] * 3))[
        "stage_lm_head"
    ]
    config = _config()
    config.lora_config = object()
    assert not resolve_options(config)["stage_lm_head"]
    table = {
        "path": str(tmp_path / "table.safetensors"),
        "format": "constraint_table_v1",
        "backend": "platform",
        "max_top_k": 4,
        "digests": {"artifact": "sha256:" + "a" * 64, "tokenizer": "sha256:" + "b" * 64},
    }
    constrained = _config(sid_stage_vocab=False, constraint_mode="table", constraint_table=table)
    assert not resolve_options(constrained)["stage_lm_head"]


def _execution(monkeypatch: pytest.MonkeyPatch, enabled: bool = True) -> AscendBeamExecution:
    config = _config(npu_stage_lm_head=enabled)
    # The output rows form three disjoint, unequal, noncontiguous token families.
    tokens = {"<s_a_1>": 10, "<s_a_0>": 1, "<s_b_0>": 7, "<s_c_1>": 9, "<s_c_0>": 4, "<s_c_2>": 12}
    head = NS(weight=torch.eye(16, dtype=torch.bfloat16), bias=None)
    model = NS(
        lm_head=head,
        logits_processor=NS(scale=1.0, soft_cap=None),
        compute_logits=lambda hidden: torch.nn.functional.linear(hidden, head.weight),
    )
    runner = NS(
        model_spec=resolve_beam_model(config),
        get_model=lambda: model,
        vllm_config=config,
        device=torch.device("cpu"),
    )
    monkeypatch.setattr(sid_projection, "_native_decoder", lambda decoder, size: decoder)
    monkeypatch.setattr(sid_projection, "set_current_vllm_config", nullcontext)
    return AscendBeamExecution(
        runner,
        config.gr,
        resolve_options(config, model=model),
        tokenizer=NS(get_vocab=lambda: tokens),
    )


def test_full_and_projected_sid_candidates_match(monkeypatch: pytest.MonkeyPatch) -> None:
    rng = torch.get_rng_state()
    full = _execution(monkeypatch, enabled=False)
    compact = _execution(monkeypatch)
    assert torch.equal(rng, torch.get_rng_state())
    assert compact.sid_vocab is not None
    assert full.projection is None and compact.projection is not None
    execute = Mock()
    monkeypatch.setattr(execution, "execute_hybrid_step", execute)
    for beam in (full, compact):
        beam._hybrid_logits(None, NS(kind=GRStageKind.PREFILL, stage_index=0), NS())
        assert execute.call_args.args[2].constrained
    for stage, rows in ((0, 1), (1, 4), (2, 3)):
        # Tied family scores, with higher-scoring tokens outside the family.
        hidden = torch.ones(rows, 16, dtype=torch.bfloat16)
        hidden[:, 0] = 99
        hidden[-1, 12] = 2
        args = (torch.tensor([0.75]), 4, stage, compact.sid_vocab)
        native = select_sid_stage_candidates(full.runner.get_model().compute_logits(hidden), *args)
        projected = select_sid_stage_candidates(
            compact._projection(stage)(hidden), *args, compact_logits=True
        )
        assert torch.equal(projected.token_ids, native.token_ids)
        assert torch.equal(projected.valid_mask, native.valid_mask)
        assert torch.equal(projected.logprobs, native.logprobs)


def test_reload_drops_stale_rows_and_falls_back_on_single_bit_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    beam = _execution(monkeypatch)
    first = beam.projection
    assert first is not None
    model = beam.runner.get_model()
    model.lm_head.weight[1, 1] = 3
    beam.refresh_projection_weights()
    assert first.weights == ()
    fresh = beam.projection
    assert fresh is not None
    assert fresh.weights[0][0, 1] == 3
    native = model.compute_logits

    def different(hidden: torch.Tensor) -> torch.Tensor:
        logits = native(hidden)
        if len(hidden) == 4:
            logits[-1, 12].view(torch.int16).bitwise_xor_(1)
        return logits

    model.compute_logits = different
    beam.refresh_projection_weights()
    assert fresh.weights == ()
    assert beam.projection is None and beam._projection(2) is None
    model.compute_logits = native
    beam.refresh_projection_weights()
    assert beam.projection is not None
