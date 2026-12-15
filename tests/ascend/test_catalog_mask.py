# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Check the native Ascend mask against the source catalog, including ID zero."""

from __future__ import annotations

import pytest
import torch

from tests.helpers.npu import require_npu
from vllm_gr.constraints.artifact_compiler import ConstraintTableArtifactCompiler
from vllm_gr.constraints.json_compiler import compile_relations_json
from vllm_gr.constraints.table import ConstraintTable
from vllm_gr.platforms.npu.candidates import npu_trie_arrays

pytestmark = [pytest.mark.l2, pytest.mark.npu_test]

TRIPLES = (
    ((11, 7, 0), (11, 7, 451), (11, 137, 53), (237, 399, 211)),
    ((11, 7, 101), (11, 7, 211), (53, 7, 101), (53, 137, 451)),
    (
        (0, 0, 0),
        (237, 0, 101),
        (237, 7, 53),
        (237, 137, 53),
        (237, 211, 451),
        (237, 399, 0),
        (399, 137, 101),
    ),
)


class _Tokenizer:
    def convert_tokens_to_ids(self, tokens: list[str]) -> list[int]:
        return [int(token) for token in tokens]


def make_npu_tries() -> ConstraintTable:
    return ConstraintTableArtifactCompiler(
        _Tokenizer(), 512, tokenizer_digest="sha256:" + "b" * 64
    ).compile_tries(
        [
            compile_relations_json([[str(token) for token in triple] for triple in root])
            for root in TRIPLES
        ]
    )


def test_npu_catalog_mask_recovers_global_prefix_counts_across_roots() -> None:
    require_npu()
    from vllm_gr.platforms.npu.ops.catalog_mask import canonical_valid_mask

    table = make_npu_tries()
    # Include the first and last entries of a power-of-two slice, an empty
    # slice, missing pairs and out-of-range IDs. The last tile is partial.
    examples = [
        (11, 7),
        (11, 137),
        (11, 0),
        (237, 0),
        (237, 7),
        (237, 137),
        (237, 211),
        (237, 399),
        (53, 137),
        (399, 137),
        (0, 0),
        (11, 8),
        (11, 511),
        (-1, 7),
        (512, 7),
        (-(2**31), 7),
        (2**31 - 1, 7),
        (11, -(2**31)),
        (11, 2**31 - 1),
        (11, 512),
    ] * 2
    host = torch.zeros((len(examples), 6), dtype=torch.int32)
    host[:, :4:2] = torch.tensor(examples, dtype=torch.int32)
    prefixes = host.to("npu")[:, ::2]
    for root, triples in enumerate(TRIPLES):
        tables = tuple(
            torch.from_numpy(array.copy()).to("npu") for array in npu_trie_arrays(table, root)
        )
        for step in range(3):
            empty = canonical_valid_mask(prefixes[:0], tables, table.metadata, step, 7)
            assert empty.shape == (0, 7)
            assert empty.dtype == torch.bool
            assert empty.device == prefixes.device
            # Count distinct next tokens independently from the source triples.
            counts = [
                len({t[step] for t in triples if t[:step] == pair[:step]}) for pair in examples
            ]
            for top_k in (1, 7, 128, 256):
                expected = torch.arange(top_k)[None, :] < torch.tensor(counts)[:, None]
                actual = canonical_valid_mask(prefixes, tables, table.metadata, step, top_k)
                assert actual.dtype == torch.bool
                assert torch.equal(actual.cpu(), expected)


def test_npu_catalog_mask_rejects_invalid_inputs() -> None:
    require_npu()
    from vllm_gr.platforms.npu.ops.catalog_mask import canonical_valid_mask

    table = make_npu_tries()
    tables = tuple(torch.from_numpy(a.copy()).to("npu") for a in npu_trie_arrays(table, 0))
    for shape, step, top_k, error in (
        ((1, 2), -1, 1, "step"),
        ((1, 2), 3, 1, "step"),
        ((1,), 0, 1, "prefixes"),
        ((1, 1), 2, 1, "prefixes"),
        ((1, 2), 2, 0, "top_k"),
    ):
        prefixes = torch.zeros(shape, device="npu", dtype=torch.int32)
        with pytest.raises(ValueError, match=error):
            canonical_valid_mask(prefixes, tables, table.metadata, step, top_k)
