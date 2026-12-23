# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Native User KV admission is derived from actual captured graph shapes."""

from types import SimpleNamespace

import pytest

from vllm_gr.platforms.npu.user_kv import load_ascend_user_kv_graph_policy

pytestmark = [pytest.mark.l1, pytest.mark.cpu_test]


def test_native_policy_admits_only_exact_tnd_and_single_batch_decode() -> None:
    def collective_rpc(name: str) -> list[dict[str, object]]:
        assert name == "get_gr_beam_graph_runtime_stats"
        return [
            {
                "gr_prefill_captures": [(8, 1), (1024, 2)],
                "gr_prefill_kv_bounds": {"8:1": 512, "1024:2": 512},
                "decode_shapes": [(1, 4), (2, 8)],
            }
        ]

    policy = load_ascend_user_kv_graph_policy(SimpleNamespace(collective_rpc=collective_rpc))
    assert not policy.supports_repeat_prefill(136, 8, 136)
    policy.validate_prefill(8, 136)
    policy.validate_decode_width(4)
    for query, kv in ((16, 16), (7, 136), (8, 513)):
        with pytest.raises(ValueError, match="exact TND"):
            policy.validate_prefill(query, kv)
    with pytest.raises(ValueError, match="captured xllm"):
        policy.validate_decode_width(8)


def test_repeat_write_requires_worker_qualification_and_cold_and_suffix_graphs() -> None:
    stats: dict[str, object] = {
        "gr_prefill_captures": [(128, 1), (1152, 1)],
        "gr_prefill_kv_bounds": {"128:1": 2048, "1152:1": 2048},
        "decode_shapes": [(1, 128)],
        "user_kv_repeat_shapes": [(1152, 128)],
    }
    executor = SimpleNamespace(collective_rpc=lambda _: [stats])
    policy = load_ascend_user_kv_graph_policy(executor)
    assert policy.supports_repeat_prefill(1152, 128, 1152)
    assert not policy.supports_repeat_prefill(1152, 128, 1088)
    assert not policy.supports_repeat_prefill(1152, 64, 1152)
    assert not policy.supports_repeat_prefill(1024, 128, 1024)
    for invalid in ([(1152, 64)], [(2048, 128)], [(1152, 1152)], [("1152", 128)], [128]):
        stats["user_kv_repeat_shapes"] = invalid
        with pytest.raises(ValueError, match="invalid Ascend Worker graph report"):
            load_ascend_user_kv_graph_policy(executor)


def test_repeat_groups_require_matching_prefix_and_consistent_capture_report() -> None:
    lengths = [64, 96, 128, 192, 1088, 1120, 1152]
    groups = [(1088, 64, 1088), (1120, 96, 1120), (1152, 128, 1088)]
    stats: dict[str, object] = {
        "gr_prefill_captures": [(n, 1) for n in lengths],
        "gr_prefill_kv_bounds": {f"{n}:1": 2048 for n in lengths},
        "decode_shapes": [(1, 128)],
        "user_kv_repeat_shapes": [(n, q) for n, q, _ in groups] + [(1088, 192)],
        "user_kv_repeat_groups": groups,
    }
    executor = SimpleNamespace(collective_rpc=lambda _: [stats])
    policy = load_ascend_user_kv_graph_policy(executor)
    assert policy.supports_repeat_prefill(1152, 128, 1088)
    assert policy.supports_repeat_prefill(1088, 64, 1152)
    assert not policy.supports_repeat_prefill(1120, 96, 1088)
    assert not policy.supports_repeat_prefill(1088, 192, 1152)
    assert not policy.supports_repeat_prefill(1088, 64, 1024)
    for invalid in (
        [(1152, 128, 1088)],  # absent representative
        [*groups, (1088, 64, 1152)],  # duplicate
        [*groups, (1152, 192, 1088)],  # unverified graph
        [(1088, 64, "1088")],
    ):
        stats["user_kv_repeat_groups"] = invalid
        with pytest.raises(ValueError, match="invalid Ascend Worker graph report"):
            load_ascend_user_kv_graph_policy(executor)


@pytest.mark.parametrize(  # type: ignore[misc]
    "batch,bounds,message",
    [(2, {"1024:2": 512}, "requires B=1 TND"), (1, {}, "invalid"), (1, {"1024:1": 512}, "invalid")],
)
def test_native_policy_fails_without_required_captures(
    batch: int, bounds: dict[str, int], message: str
) -> None:
    executor = SimpleNamespace(
        collective_rpc=lambda _: [
            {
                "gr_prefill_captures": [(1024, batch)],
                "gr_prefill_kv_bounds": bounds,
                "decode_shapes": [(1, 4)],
            }
        ]
    )
    with pytest.raises(ValueError, match=message):
        load_ascend_user_kv_graph_policy(executor)
