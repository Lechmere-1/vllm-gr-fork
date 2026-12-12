# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
# mypy: disable-error-code="attr-defined,no-untyped-def,no-any-return,misc,arg-type,var-annotated,union-attr,return-value,func-returns-value,no-untyped-call,operator,index,valid-type,no-redef,has-type,type-arg"
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from benchmarks.open_one_rec.tools import (
    create_task_catalog as create_task_catalog_module,
)


def test_create_task_specific_catalog(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    task = "interactive"
    parquet_path = tmp_path / task / f"{task}_test.parquet"
    parquet_path.parent.mkdir(parents=True, exist_ok=True)
    parquet_path.touch()

    df = pd.DataFrame(
        {
            "metadata": [
                json.dumps({"answer": "<|sid_begin|><s_a_1><s_b_2><s_c_3><|sid_end|>"}),
                json.dumps(
                    {
                        "answer": [
                            "<|sid_begin|><s_a_4><s_b_5><s_c_6><|sid_end|>",
                            "<|sid_begin|><s_a_4><s_b_5><s_c_6><|sid_end|>",
                        ]
                    }
                ),
                json.dumps({"answer": "no_sid_here"}),
            ]
        }
    )

    def mock_read_parquet(path: Path) -> pd.DataFrame:
        assert Path(path) == parquet_path
        return df

    monkeypatch.setattr(create_task_catalog_module.pd, "read_parquet", mock_read_parquet)

    output_path = tmp_path / "interactive_catalog.json"
    output, count = create_task_catalog_module.create_task_sid_catalog(
        task_name=task,
        split="test",
        data_dir=str(tmp_path),
        output_path=str(output_path),
        deduplicate=True,
    )

    catalog = json.loads(Path(output).read_text(encoding="utf-8"))
    expected = [
        ["<|sid_begin|>", "<s_a_1>", "<s_b_2>", "<s_c_3>", "<|sid_end|>"],
        ["<|sid_begin|>", "<s_a_4>", "<s_b_5>", "<s_c_6>", "<|sid_end|>"],
    ]

    assert output == output_path
    assert count == 2
    assert catalog == expected


def test_native_answer_array_keeps_sid_boundaries() -> None:
    first = ["<s_a_1>", "<s_b_2>", "<s_c_3>"]
    second = ["<s_a_4>", "<s_b_5>", "<s_c_6>"]
    begin, end = "<|sid_begin|>", "<|sid_end|>"
    answers = np.array(["".join(first), begin + "".join(second) + end])
    assert create_task_catalog_module._extract_sid_sequences(answers) == [
        [begin, *first, end],
        [begin, *second, end],
    ]


@pytest.mark.parametrize("column", ["metadata", "answer"])
def test_parquet_list_answers_do_not_depend_on_display_options(column: str, tmp_path: Path) -> None:
    begin, end = "<|sid_begin|>", "<|sid_end|>"
    expected = [[begin, f"<s_a_{i}>", f"<s_b_{i}>", f"<s_c_{i}>", end] for i in range(8)]
    # Keep the case small while reproducing NumPy's default long-array truncation.
    answers = ["".join(tokens) for tokens in expected]
    value = {"answer": answers} if column == "metadata" else answers
    data = tmp_path / "video_test.parquet"
    pd.DataFrame({column: [value]}).to_parquet(data, engine="pyarrow", index=False)
    with np.printoptions(threshold=4, edgeitems=1):
        path, count = create_task_catalog_module.create_task_sid_catalog(
            "video", data_dir=str(tmp_path), output_path=str(tmp_path / "catalog.json")
        )
    assert count == len(expected)
    assert json.loads(path.read_text(encoding="utf-8")) == expected


@pytest.mark.parametrize("wrapped", [True, False])
def test_parquet_token_arrays_preserve_complete_sids(wrapped: bool, tmp_path: Path) -> None:
    begin, end = "<|sid_begin|>", "<|sid_end|>"
    triples = [["<s_a_1>", "<s_b_2>", "<s_c_3>"], ["<s_a_4>", "<s_b_5>", "<s_c_6>"]]
    expected = [[begin, *triple, end] for triple in triples]
    answers = expected if wrapped else triples
    pd.DataFrame({"answer": [answers]}).to_parquet(
        tmp_path / "video_test.parquet", engine="pyarrow", index=False
    )
    path, count = create_task_catalog_module.create_task_sid_catalog(
        "video", data_dir=str(tmp_path), output_path=str(tmp_path / "catalog.json")
    )
    assert count == len(expected)
    assert json.loads(path.read_text(encoding="utf-8")) == expected


def test_parquet_struct_answers_use_only_sid_fields(tmp_path: Path) -> None:
    begin, end = "<|sid_begin|>", "<|sid_end|>"
    expected = [[begin, "<s_a_1>", "<s_b_2>", "<s_c_3>", end]]
    answers = [{"sid": "".join(expected[0]), "source": begin + "<s_a_4><s_b_5><s_c_6>" + end}]
    pd.DataFrame({"metadata": [{"answer": answers}]}).to_parquet(
        tmp_path / "video_test.parquet", engine="pyarrow", index=False
    )
    path, count = create_task_catalog_module.create_task_sid_catalog(
        "video", data_dir=str(tmp_path), output_path=str(tmp_path / "catalog.json")
    )
    assert count == len(expected)
    assert json.loads(path.read_text(encoding="utf-8")) == expected


@pytest.mark.parametrize("layout", ["mixed", "sparse_struct"])
def test_parquet_heterogeneous_answers_preserve_sids(layout: str, tmp_path: Path) -> None:
    begin, end = "<|sid_begin|>", "<|sid_end|>"
    first = [begin, "<s_a_1>", "<s_b_2>", "<s_c_3>", end]
    second = [begin, "<s_a_4>", "<s_b_5>", "<s_c_6>", end]
    answers: list[str] | list[dict[str, str]]
    if layout == "mixed":
        answers = [*first, "".join(second)]
    else:
        answers = [{"answer": "".join(first)}, {"sid": "".join(second)}]
    pd.DataFrame({"answer": [answers]}).to_parquet(
        tmp_path / "video_test.parquet", engine="pyarrow", index=False
    )
    path, count = create_task_catalog_module.create_task_sid_catalog(
        "video", data_dir=str(tmp_path), output_path=str(tmp_path / "catalog.json")
    )
    assert count == 2
    assert json.loads(path.read_text(encoding="utf-8")) == [first, second]


pytestmark = [pytest.mark.cpu_test, pytest.mark.l1]
