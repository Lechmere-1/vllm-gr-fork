# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""MiniOneRec-style Qwen2 inference with local random weights on Ascend."""

import json
import math
from pathlib import Path
from typing import Any

import pytest

pytestmark = [pytest.mark.l2, pytest.mark.npu_test]


@pytest.mark.parametrize("mode", ["table", "none"])  # type: ignore[misc]
def test_qwen2_beam_graph(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str) -> None:
    monkeypatch.setenv("VLLM_PLUGINS", "vllm_gr_ascend")
    monkeypatch.setenv("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    pytest.importorskip("torch_npu")
    import torch

    if not torch.npu.is_available():
        pytest.skip("No usable Ascend NPU")
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from transformers import PreTrainedTokenizerFast, Qwen2Config, Qwen2ForCausalLM
    from vllm.config import CompilationConfig, CompilationMode, CUDAGraphMode

    from tools.constraints.build_constraint_table import build_constraint_table
    from vllm_gr import GRLLM
    from vllm_gr.constraints.json_compiler import compile_relations_json
    from vllm_gr.entrypoints.beam_search.exceptions import BeamSearchRequestError
    from vllm_gr.sampling_params import BeamSearchParams

    # MiniOneRec has 12 query heads, two KV heads and no explicit head_dim.
    torch.manual_seed(42)
    model_dir = tmp_path / "qwen2"
    config = Qwen2Config(
        vocab_size=257,
        hidden_size=1536,
        intermediate_size=1024,
        num_attention_heads=12,
        num_key_value_heads=2,
        num_hidden_layers=1,
        max_position_embeddings=512,
        tie_word_embeddings=True,
        bos_token_id=1,
        eos_token_id=2,
    )
    Qwen2ForCausalLM(config).to(torch.bfloat16).save_pretrained(model_dir)
    vocab = {f"t{i}": i for i in range(config.vocab_size)}
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(WordLevel(vocab, unk_token="t0")),
        unk_token="t0",
        bos_token="t1",
        eos_token="t2",
    )
    tokenizer.save_pretrained(model_dir)
    width = 50
    gr: dict[str, Any] = {
        "beam_width": [width] * 3,
        "candidate_width": [width] * 3,
        "beam_batch_sizes": [1],
        "beam_graph_enabled": True,
        "decode_graph_batch_size": 1,
        "prefill_graph_enabled": True,
        "prefill_token_buckets": [128],
        "worker_decision": True,
        "constraint_mode": mode,
    }
    # One suffix per first token. All legal paths must survive the two Decode steps.
    allowed = {(i, i + 50, i + 100) for i in range(107, 107 + width)}
    if mode == "table":
        catalog = [[f"t{i}" for i in sid] for sid in sorted(allowed)]
        source = tmp_path / "triples.json"
        source.write_text(json.dumps(compile_relations_json(catalog)), encoding="utf-8")
        path = tmp_path / "table.safetensors"
        digest, tokenizer_digest, _ = build_constraint_table(
            triples_path=source, model=str(model_dir), revision=None, output_path=path
        )
        gr["constraint_table"] = {
            "backend": "platform",
            "path": str(path),
            "format": "constraint_table_v1",
            "max_top_k": width,
            "digests": {"artifact": digest, "tokenizer": tokenizer_digest},
        }

    def run(model_impl: str) -> list[tuple[tuple[int, ...], float]]:
        with GRLLM(
            model=str(model_dir),
            model_impl=model_impl,
            gr=gr,
            dtype="bfloat16",
            enforce_eager=False,
            compilation_config=CompilationConfig(
                mode=CompilationMode.NONE, cudagraph_mode=CUDAGraphMode.NONE
            ),
            enable_chunked_prefill=False,
            block_size=128,
            max_model_len=512,
            max_num_batched_tokens=512,
            max_num_seqs=width,
            gpu_memory_utilization=0.5,
        ) as llm:
            assert llm.llm_engine.vllm_config.model_config.model_impl == model_impl
            rpc = "get_gr_beam_graph_runtime_stats"
            before = llm.collective_rpc(rpc)[0]["replays"]
            # Reject early termination before dispatch in both catalog modes.
            with pytest.raises(BeamSearchRequestError, match="ignore_eos=True"):
                llm.beam_search(
                    [{"prompt_token_ids": [1, 12, 34, 56]}],
                    BeamSearchParams(beam_width=width, max_tokens=3, ignore_eos=False),
                    output_mode="compact",
                )
            params = BeamSearchParams(
                beam_width=width,
                max_tokens=3,
                temperature=0.0,
                ignore_eos=True,
                begin_token=None,
                end_token=None,
                length_penalty=0.0,
            )
            (output,) = llm.beam_search(
                [{"prompt_token_ids": [1, 12, 34, 56]}], params, output_mode="compact"
            )
            after = llm.collective_rpc(rpc)[0]["replays"]
            assert after["TND"] - before["TND"] == 1
            assert after["decode"] - before["decode"] == 2
            return [(tuple(s.token_ids), s.cumulative_logprob) for s in output.sequences]

    results = run("auto")
    explicit = run("transformers")
    assert explicit == results
    sequences = {ids for ids, _ in results}
    assert len(sequences) == width
    assert all(math.isfinite(score) for _, score in results)
    if mode == "table":
        assert sequences == allowed
    else:
        assert all(
            len(seq) == 3 and 0 <= min(seq) and max(seq) < config.vocab_size for seq in sequences
        )
        assert sequences - allowed
