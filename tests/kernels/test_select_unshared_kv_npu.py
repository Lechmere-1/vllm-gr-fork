# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
# Copyright 2025 The xLLM Authors. All Rights Reserved.
# Adapted from https://github.com/xLLM-AI/xllm-ops

"""NPU precision guard tests for the fused ``select_unshared_kv`` op.

Derived from xllm-ops' ``test_select_unshared_kv.py``.  The op rearranges the
unshared beam KV pools of every layer in place after a beam selection, driven
by ``group_token_num`` prefix sums.  The CPU golden is the package's own
``_select_unshared_kv_torch`` reference, whose semantics were already locked
down by ``test_onerec_decode_ops.py``.
"""

from __future__ import annotations

import pytest
import torch

from vllm_gr.ops.onerec_decode import _select_unshared_kv_torch

# mypy: disable-error-code="misc"


pytestmark = pytest.mark.npu_test


try:
    import torch_npu  # noqa: F401
except (ImportError, RuntimeError) as exc:
    pytest.skip(f"torch-npu is not installed: {exc}", allow_module_level=True)

if not hasattr(torch, "npu") or not torch.npu.is_available():
    pytest.skip("Ascend NPU is not available", allow_module_level=True)

try:
    import custom_ops_lib as custom_ops
except ImportError as exc:
    pytest.skip(f"custom_ops_lib is not installed: {exc}", allow_module_level=True)


DEVICE = torch.device("npu")


def _sorted_parents(batch: int, beam_size: int) -> torch.Tensor:
    """Beam sources per target slot, sorted ascending within each batch."""
    parents = torch.randint(0, beam_size, (batch, beam_size), dtype=torch.int32)
    return torch.sort(parents, dim=1).values


def _prefix_from_parents(parents: torch.Tensor, beam_size: int) -> torch.Tensor:
    """Request-local prefix sums consumed by select_unshared_kv."""
    counts = torch.stack([torch.bincount(row, minlength=beam_size).cumsum(0) for row in parents])
    return counts.to(torch.int32).reshape(-1)


@pytest.mark.parametrize("batch,layer_num", [(1, 1), (2, 1), (2, 2)])
@pytest.mark.parametrize("max_decode_steps", [3, 4, 6])
def test_select_unshared_kv_npu_matches_torch_reference(
    batch: int,
    layer_num: int,
    max_decode_steps: int,
) -> None:
    """Multi-step cache -> select pipeline must match the CPU reference."""
    torch.manual_seed(1234)
    dtype = torch.bfloat16

    beam_size = 128
    kv_heads = 8
    head_dim = 128
    num_blocks = batch
    pool_shape = (num_blocks, beam_size, kv_heads, max_decode_steps, head_dim)
    block_table = torch.arange(batch, dtype=torch.int32)

    golden_keys = [torch.zeros(pool_shape, dtype=dtype) for _ in range(layer_num)]
    golden_values = [torch.zeros(pool_shape, dtype=dtype) for _ in range(layer_num)]
    npu_keys = [torch.zeros(pool_shape, dtype=dtype, device=DEVICE) for _ in range(layer_num)]
    npu_values = [torch.zeros(pool_shape, dtype=dtype, device=DEVICE) for _ in range(layer_num)]

    for decode_step in range(1, max_decode_steps + 1):
        # --- cache stage: fill this step's slice for every beam (CPU fill,
        # mirrored into both pools; mirrors cache_unshared_kv semantics).
        for layer in range(layer_num):
            curr_key = torch.rand((batch * beam_size, kv_heads, head_dim), dtype=dtype)
            curr_value = torch.rand((batch * beam_size, kv_heads, head_dim), dtype=dtype)
            for batch_idx, block_idx in enumerate(block_table.tolist()):
                start = batch_idx * beam_size
                stop = start + beam_size
                golden_keys[layer][block_idx, :, :, decode_step - 1, :] = curr_key[start:stop]
                golden_values[layer][block_idx, :, :, decode_step - 1, :] = curr_value[start:stop]
            npu_keys[layer].copy_(golden_keys[layer].to(DEVICE))
            npu_values[layer].copy_(golden_values[layer].to(DEVICE))

        # --- select stage: same selection applied to both pools.
        parents = _sorted_parents(batch, beam_size)
        beam_index = parents.reshape(-1)
        group_token_num = _prefix_from_parents(parents, beam_size)

        _select_unshared_kv_torch(
            beam_index,
            golden_keys,
            golden_values,
            block_table,
            group_token_num,
            decode_step,
            beam_size,
            layer_num,
        )
        result = custom_ops.select_unshared_kv(
            beam_index.to(DEVICE),
            npu_keys,
            npu_values,
            block_table.to(DEVICE),
            group_token_num.to(DEVICE),
            decode_step,
            beam_size,
            layer_num,
        )
        torch.npu.synchronize()
        assert result is None  # in-place contract

        # Only the referenced pool slots and the already-written time steps
        # are governed by the op contract.
        for layer in range(layer_num):
            expected_key = golden_keys[layer][block_table.to(torch.int64)]
            expected_value = golden_values[layer][block_table.to(torch.int64)]
            torch.testing.assert_close(
                npu_keys[layer].cpu()[block_table.to(torch.int64)],
                expected_key,
                rtol=0,
                atol=0,
            )
            torch.testing.assert_close(
                npu_values[layer].cpu()[block_table.to(torch.int64)],
                expected_value,
                rtol=0,
                atol=0,
            )


@pytest.mark.l2
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("max_decode_steps", [3, 6])
def test_select_unshared_kv_npu_multilayer_nonzero_slot(
    dtype: torch.dtype, max_decode_steps: int
) -> None:
    """Several layers, a non-zero pool slot and every earlier step are reordered.

    Only the referenced block may change; the other blocks keep their content.
    """
    torch.manual_seed(31415)
    batch, beam_size, kv_heads, head_dim = 1, 128, 8, 128
    num_blocks, layer_num = 5, 2
    pool_shape = (num_blocks, beam_size, kv_heads, max_decode_steps, head_dim)
    block_table = torch.tensor([3], dtype=torch.int32)
    sentinel = -7.0

    golden_keys = [torch.full(pool_shape, sentinel, dtype=dtype) for _ in range(layer_num)]
    golden_values = [torch.full(pool_shape, sentinel, dtype=dtype) for _ in range(layer_num)]
    for layer in range(layer_num):
        golden_keys[layer][3] = torch.rand(pool_shape[1:], dtype=dtype) + layer
        golden_values[layer][3] = torch.rand(pool_shape[1:], dtype=dtype) - layer
    npu_keys = [tensor.clone().to(DEVICE) for tensor in golden_keys]
    npu_values = [tensor.clone().to(DEVICE) for tensor in golden_values]

    parents = _sorted_parents(batch, beam_size)
    group_token_num = _prefix_from_parents(parents, beam_size)

    _select_unshared_kv_torch(
        parents.reshape(-1),
        golden_keys,
        golden_values,
        block_table,
        group_token_num,
        max_decode_steps,
        beam_size,
        layer_num,
    )
    result = custom_ops.select_unshared_kv(
        parents.reshape(-1).to(DEVICE),
        npu_keys,
        npu_values,
        block_table.to(DEVICE),
        group_token_num.to(DEVICE),
        max_decode_steps,
        beam_size,
        layer_num,
    )
    torch.npu.synchronize()
    assert result is None  # in-place contract

    for layer in range(layer_num):
        torch.testing.assert_close(npu_keys[layer].cpu(), golden_keys[layer], rtol=0, atol=0)
        torch.testing.assert_close(npu_values[layer].cpu(), golden_values[layer], rtol=0, atol=0)
        # The xllm kernel copies the complete time axis; later steps must not
        # be left with the sentinel.
        assert not (npu_keys[layer].cpu()[3] == sentinel).any()
        assert not (npu_values[layer].cpu()[3] == sentinel).any()
        untouched = torch.full(pool_shape[1:], sentinel, dtype=dtype)
        for block in (0, 1, 2, 4):
            assert torch.equal(npu_keys[layer].cpu()[block], untouched)
            assert torch.equal(npu_values[layer].cpu()[block], untouched)


@pytest.mark.l2
def test_beam_search_group_prefix_sums_drive_select_unshared_kv() -> None:
    """The real decision chain: ``beam_search_group`` output feeds the reorder.

    The NPU worker converts the op's global parents and prefix sums to
    request-local form and calls ``select_unshared_kv`` in the same step
    (``_finalize_decision`` / ``_reorder_kv_same_step``).  This runs that chain
    with two requests on non-zero pool slots and two layers.
    """
    from vllm_gr.ops.onerec_decode import _beam_search_group_torch

    torch.manual_seed(2718)
    request_num, beam_width, current_step = 2, 128, 2
    kv_heads, head_dim, layer_num, max_decode_steps = 8, 128, 2, 6
    num_blocks = 5
    block_table = torch.tensor([3, 1], dtype=torch.int32)
    log_probs = torch.randn(request_num * beam_width, 1)
    top_tokens = torch.randint(0, 10000, (request_num * beam_width, beam_width), dtype=torch.int32)
    top_probs = torch.randn(request_num * beam_width, beam_width)
    history = torch.randint(
        0, 10000, (request_num, beam_width, current_step + 1), dtype=torch.int32
    )

    actual = custom_ops.beam_search_group(
        log_probs.to(DEVICE),
        top_tokens.to(DEVICE),
        top_probs.to(DEVICE),
        history.to(DEVICE),
        current_step,
        beam_width,
    )
    torch.npu.synchronize()
    request_offsets = torch.arange(request_num, dtype=torch.int32).unsqueeze(1) * beam_width
    local_parents = (actual[1].cpu() - request_offsets).to(torch.int32)
    local_prefix = (actual[3].cpu() - request_offsets).to(torch.int32)
    expected = _beam_search_group_torch(
        log_probs, top_tokens, top_probs, history, current_step, beam_width
    )
    torch.testing.assert_close(local_parents, expected[1] - request_offsets, rtol=0, atol=0)
    torch.testing.assert_close(local_prefix, expected[3] - request_offsets, rtol=0, atol=0)

    pool_shape = (num_blocks, beam_width, kv_heads, max_decode_steps, head_dim)
    golden_keys = [torch.rand(pool_shape, dtype=torch.bfloat16) for _ in range(layer_num)]
    golden_values = [torch.rand(pool_shape, dtype=torch.bfloat16) for _ in range(layer_num)]
    npu_keys = [tensor.clone().to(DEVICE) for tensor in golden_keys]
    npu_values = [tensor.clone().to(DEVICE) for tensor in golden_values]
    _select_unshared_kv_torch(
        local_parents.reshape(-1),
        golden_keys,
        golden_values,
        block_table,
        local_prefix.reshape(-1),
        current_step + 1,
        beam_width,
        layer_num,
    )
    result = custom_ops.select_unshared_kv(
        local_parents.reshape(-1).to(DEVICE),
        npu_keys,
        npu_values,
        block_table.to(DEVICE),
        local_prefix.reshape(-1).to(DEVICE),
        current_step + 1,
        beam_width,
        layer_num,
    )
    torch.npu.synchronize()
    assert result is None
    for layer in range(layer_num):
        torch.testing.assert_close(npu_keys[layer].cpu(), golden_keys[layer], rtol=0, atol=0)
        torch.testing.assert_close(npu_values[layer].cpu(), golden_values[layer], rtol=0, atol=0)


def test_select_unshared_kv_npu_untouched_blocks_stay_intact() -> None:
    """Blocks not referenced by block_table must not be modified."""
    torch.manual_seed(4321)
    dtype = torch.bfloat16

    batch, beam_size, kv_heads, head_dim = 1, 128, 8, 128
    max_decode_steps, num_blocks, layer_num = 2, 3, 1
    pool_shape = (num_blocks, beam_size, kv_heads, max_decode_steps, head_dim)
    block_table = torch.tensor([1], dtype=torch.int32)

    key_pool = torch.rand(pool_shape, dtype=dtype)
    value_pool = torch.rand(pool_shape, dtype=dtype)
    npu_key = key_pool.clone().to(DEVICE)
    npu_value = value_pool.clone().to(DEVICE)

    parents = _sorted_parents(batch, beam_size)
    group_token_num = _prefix_from_parents(parents, beam_size)

    custom_ops.select_unshared_kv(
        parents.reshape(-1).to(DEVICE),
        [npu_key],
        [npu_value],
        block_table.to(DEVICE),
        group_token_num.to(DEVICE),
        1,
        beam_size,
        layer_num,
    )
    torch.npu.synchronize()

    untouched = [block for block in range(num_blocks) if block not in block_table.tolist()]
    for block in untouched:
        torch.testing.assert_close(npu_key.cpu()[block], key_pool[block], rtol=0, atol=0)
        torch.testing.assert_close(npu_value.cpu()[block], value_pool[block], rtol=0, atol=0)


@pytest.mark.l2
def test_v2_xllm_decision_updates_beams_and_packed_kv(monkeypatch: pytest.MonkeyPatch) -> None:
    from types import SimpleNamespace
    from unittest.mock import Mock

    from vllm_gr.config import GRConfig
    from vllm_gr.constraints.backend import ConstraintOutput
    from vllm_gr.ops.npu import beam_ops
    from vllm_gr.ops.npu.beam_kernel import BeamAdvanceWorkspace
    from vllm_gr.v1.beam.dispatch import GRStageKind
    from vllm_gr.v1.worker.npu.v2.beam_runner import AscendBeamExecution
    from vllm_gr.v1.worker.npu.v2.beam_state import (
        BeamState,
        PackedSuffixKV,
        advance_beams,
    )

    batch, width, steps = 2, 64, 2
    workspace = BeamAdvanceWorkspace(batch, width, width, steps + 2, DEVICE)
    vllm_config = SimpleNamespace(
        additional_config={"vllm_gr": {"gr": {"npu_decode_execution": "xllm"}}}
    )
    runner = AscendBeamExecution(
        SimpleNamespace(beam_workspace=workspace, vllm_config=vllm_config), GRConfig(), {}
    )
    slots = torch.tensor([1, 0], dtype=torch.int32)
    runner._beam_slots = slots.to(DEVICE)
    runner.suffix = suffix = PackedSuffixKV(
        ("layer0", "layer1"), batch, width, 2, 3, 128, device=DEVICE, dtype=torch.bfloat16
    )
    generator = torch.Generator().manual_seed(7403)
    kv = torch.randn(suffix.storage.shape, generator=generator).to(torch.bfloat16)
    kv[:, :, :, :, :, steps:].zero_()
    suffix.storage.copy_(kv.to(DEVICE))

    previous = BeamState(
        torch.arange(batch * width * steps, dtype=torch.int32, device=DEVICE).view(
            batch, width, steps
        ),
        torch.zeros((batch, width), device=DEVICE),
        torch.arange(batch * width * steps, dtype=torch.int64, device=DEVICE).view(
            batch, width, steps
        ),
        torch.ones((batch, width), dtype=torch.bool, device=DEVICE),
    )
    runner.beams = previous
    tokens = torch.arange(batch * width * width, dtype=torch.int32).view(batch * width, width)
    logprobs = -torch.rand((batch * width, width), generator=generator)
    valid = torch.zeros_like(logprobs, dtype=torch.bool)
    valid[:3, :4] = True
    logprobs[0, 0] = float("nan")
    candidates = ConstraintOutput(tokens.to(DEVICE), logprobs.to(DEVICE), valid.to(DEVICE))
    view = SimpleNamespace(
        batch_size=batch,
        beam_width=width,
        input_width=width,
        output_width=width,
        candidate_top_k=width,
        dynamic_beam_widths=None,
        per_parent_beam_widths=None,
    )
    metadata = SimpleNamespace(kind=GRStageKind.DECODE, is_last_stage=False)
    group = Mock(wraps=beam_ops.beam_search_group)
    select_unshared_kv = beam_ops.select_unshared_kv

    def checked_reorder(
        parents: torch.Tensor,
        pools_k: tuple[torch.Tensor, ...],
        pools_v: tuple[torch.Tensor, ...],
        block_table: torch.Tensor,
        prefix: torch.Tensor,
        step: int,
        num_beams: int,
        num_layers: int,
    ) -> None:
        local_parents = parents.cpu().view(batch, width)
        assert ((0 <= local_parents) & (local_parents < width)).all()
        torch.testing.assert_close(prefix.cpu(), _prefix_from_parents(local_parents, width))
        torch.testing.assert_close(block_table.cpu(), slots)
        select_unshared_kv(
            parents, pools_k, pools_v, block_table, prefix, step, num_beams, num_layers
        )

    reorder = Mock(side_effect=checked_reorder)
    final = Mock(wraps=beam_ops.beam_search_rec_final_select)
    monkeypatch.setattr(beam_ops, "beam_search_group", group)
    monkeypatch.setattr(beam_ops, "select_unshared_kv", reorder)
    monkeypatch.setattr(beam_ops, "beam_search_rec_final_select", final)

    state = runner._advance(metadata, view, candidates)
    group.assert_called_once()
    reorder.assert_called_once()
    final.assert_not_called()
    assert state.valid_mask.sum(1).tolist() == [11, 0]
    assert not state.sequences[~state.valid_mask].any()
    assert not state.parent_history[~state.valid_mask].any()
    assert torch.isneginf(state.scores[~state.valid_mask]).all()
    local_parents = reorder.call_args.args[0].cpu().view(batch, width)
    index = local_parents[slots.argsort()].reshape(1, 1, batch, width, 1, 1, 1)
    expected_kv = kv.gather(3, index.to(torch.int64).expand_as(kv))
    torch.testing.assert_close(suffix.storage.cpu(), expected_kv, rtol=0, atol=0)
    selected_parents = state.sequences[0, state.valid_mask[0], -1].cpu().long() // width
    expected_history = previous.parent_history[0].cpu()[selected_parents]
    actual_history = state.parent_history[0, state.valid_mask[0]].cpu()
    torch.testing.assert_close(actual_history[:, :-1], expected_history)
    torch.testing.assert_close(actual_history[:, -1], selected_parents)

    runner.beams = state
    view.dynamic_beam_widths = (width, width // 2)
    assert runner._xllm_result_width(metadata, view, candidates) is None
    view.dynamic_beam_widths = None
    metadata.is_last_stage = True
    metadata.beam_params = SimpleNamespace(ignore_stop_tokens=True, stop_token_ids=())
    metadata.output_options = SimpleNamespace(num_return_sequences=31)
    assert runner._xllm_result_width(metadata, view, candidates) is None
    metadata.output_options.num_return_sequences = 32

    terminal = runner._advance(metadata, view, candidates)
    final.assert_called_once()
    group.assert_called_once()
    reorder.assert_called_once()
    expected, _ = advance_beams(
        BeamState(
            state.sequences.cpu(),
            state.scores.cpu(),
            state.parent_history.cpu(),
            state.valid_mask.cpu(),
        ),
        tokens,
        logprobs,
        valid,
        batch_size=batch,
        output_width=32,
    )
    torch.testing.assert_close(terminal.scores.cpu(), expected.scores, rtol=0, atol=1e-5)
    torch.testing.assert_close(terminal.valid_mask.cpu(), expected.valid_mask)
    torch.testing.assert_close(terminal.sequences.cpu(), expected.sequences)
    torch.testing.assert_close(terminal.parent_history.cpu(), expected.parent_history)

    runner.runner.vllm_config = SimpleNamespace(
        additional_config={"vllm_gr": {"gr": {"npu_decode_execution": "cascade"}}}
    )
    assert runner._xllm_result_width(metadata, view, candidates) is None
    runner._advance(metadata, view, candidates)
    final.assert_called_once()

    runner.runner.vllm_config = vllm_config
    runner.gr_config = GRConfig(npu_xllm_beam_decision=False)
    assert runner._xllm_result_width(metadata, view, candidates) is None
    runner._advance(metadata, view, candidates)
    final.assert_called_once()


@pytest.mark.l2
@pytest.mark.parametrize(
    "batch,width,kv_heads,use_xllm",
    [
        pytest.param(1, 128, 76, True, id="76-heads"),
        pytest.param(1, 128, 77, False, id="77-heads"),
        pytest.param(4, 128, 2, True, id="b4-w128"),
        pytest.param(1, 256, 2, False, id="wide-beam"),
    ],
)
def test_v2_xllm_middle_step_respects_suffix_capacity_and_width(
    monkeypatch: pytest.MonkeyPatch,
    batch: int,
    width: int,
    kv_heads: int,
    use_xllm: bool,
) -> None:
    from types import SimpleNamespace
    from unittest.mock import Mock

    from vllm_gr.config import GRConfig
    from vllm_gr.constraints.backend import ConstraintOutput
    from vllm_gr.ops.npu import beam_ops
    from vllm_gr.ops.npu.beam_kernel import BeamAdvanceWorkspace
    from vllm_gr.v1.beam.dispatch import GRStageKind
    from vllm_gr.v1.worker.npu.v2.beam_runner import AscendBeamExecution
    from vllm_gr.v1.worker.npu.v2.beam_state import (
        BeamState,
        PackedSuffixKV,
        advance_beams,
    )

    steps = 2
    workspace = BeamAdvanceWorkspace(batch, width, width, steps + 1, DEVICE)
    vllm_config = SimpleNamespace(
        additional_config={"vllm_gr": {"gr": {"npu_decode_execution": "xllm"}}}
    )
    runner = AscendBeamExecution(
        SimpleNamespace(beam_workspace=workspace, vllm_config=vllm_config), GRConfig(), {}
    )
    runner._beam_slots = torch.arange(batch, dtype=torch.int32, device=DEVICE)
    # Only two slots are populated, but the operator copies all five physical slots.
    runner.suffix = suffix = PackedSuffixKV(
        ("layer0",), batch, width, kv_heads, 5, 128, device=DEVICE, dtype=torch.bfloat16
    )
    generator = torch.Generator().manual_seed(6102)
    kv = torch.randn(suffix.storage.shape, generator=generator).to(torch.bfloat16)
    kv[..., steps:, :].zero_()
    suffix.storage.copy_(kv.to(DEVICE))

    history = torch.arange(batch * width * steps, dtype=torch.int64).reshape(batch, width, steps)
    previous = BeamState(
        history.to(torch.int32),
        torch.zeros((batch, width), dtype=torch.float32),
        history,
        torch.ones((batch, width), dtype=torch.bool),
    )
    runner.beams = BeamState(
        previous.sequences.to(DEVICE),
        previous.scores.to(DEVICE),
        previous.parent_history.to(DEVICE),
        previous.valid_mask.to(DEVICE),
    )
    shape = (batch * width, width)
    tokens = torch.arange(batch * width * width, dtype=torch.int32).reshape(shape)
    logprobs = -torch.randperm(tokens.numel(), generator=generator).reshape(shape).float()
    valid = torch.ones(shape, dtype=torch.bool)
    candidates = ConstraintOutput(tokens.to(DEVICE), logprobs.to(DEVICE), valid.to(DEVICE))
    view = SimpleNamespace(
        batch_size=batch,
        beam_width=width,
        input_width=width,
        output_width=width,
        candidate_top_k=width,
        dynamic_beam_widths=None,
        per_parent_beam_widths=None,
    )
    metadata = SimpleNamespace(kind=GRStageKind.DECODE, is_last_stage=False)

    unexpected = AssertionError("this shape must fall back before either xLLM operator")
    group = Mock(wraps=beam_ops.beam_search_group) if use_xllm else Mock(side_effect=unexpected)
    reorder = Mock(wraps=beam_ops.select_unshared_kv) if use_xllm else Mock(side_effect=unexpected)
    monkeypatch.setattr(beam_ops, "beam_search_group", group)
    monkeypatch.setattr(beam_ops, "select_unshared_kv", reorder)
    assert runner._xllm_result_width(metadata, view, candidates) == (width if use_xllm else None)
    actual = runner._advance(metadata, view, candidates)
    assert group.call_count == reorder.call_count == int(use_xllm)
    assert runner.suffix is suffix
    if use_xllm:
        parents, _, _, slots, prefix, *_ = reorder.call_args.args
        local_parents = parents.cpu().reshape(batch, width)
        torch.testing.assert_close(local_parents, actual.parent_history[..., -1].cpu().int())
        torch.testing.assert_close(local_parents, local_parents.sort(dim=1).values)
        torch.testing.assert_close(prefix.cpu(), _prefix_from_parents(local_parents, width))
        torch.testing.assert_close(slots.cpu(), torch.arange(batch, dtype=torch.int32))

    expected, expected_parents = advance_beams(
        previous, tokens, logprobs, valid, batch_size=batch, output_width=width
    )
    # xLLM groups by parent; unique scores give a common ranked order for comparison.
    order = actual.scores.cpu().argsort(dim=1, descending=True)
    rows = torch.arange(batch)[:, None]
    for name in ("sequences", "scores", "parent_history", "valid_mask"):
        torch.testing.assert_close(
            getattr(actual, name).cpu()[rows, order], getattr(expected, name), rtol=0, atol=0
        )
    actual_index = order.reshape(1, 1, batch, width, 1, 1, 1).expand_as(kv)
    expected_index = expected_parents.reshape(1, 1, batch, width, 1, 1, 1).expand_as(kv)
    torch.testing.assert_close(
        suffix.storage.cpu().gather(3, actual_index), kv.gather(3, expected_index), rtol=0, atol=0
    )


@pytest.mark.l2
@pytest.mark.parametrize(
    "batch,candidate_width,requested_width,stop_aware,expected_xllm_width",
    [
        pytest.param(1, 128, 32, False, None, id="over-capacity"),
        pytest.param(4, 64, 64, False, 64, id="unequal-widths"),
        pytest.param(4, 128, 32, True, 128, id="stop-aware"),
    ],
)
def test_v2_xllm_final_select_respects_capacity_and_stop_tokens(
    monkeypatch: pytest.MonkeyPatch,
    batch: int,
    candidate_width: int,
    requested_width: int,
    stop_aware: bool,
    expected_xllm_width: int | None,
) -> None:
    from types import SimpleNamespace
    from unittest.mock import Mock

    from vllm_gr.config import GRConfig
    from vllm_gr.constraints.backend import ConstraintOutput
    from vllm_gr.ops.npu import _xllm_loader, beam_ops
    from vllm_gr.ops.npu.beam_kernel import BeamAdvanceWorkspace
    from vllm_gr.v1.beam.dispatch import GRStageKind
    from vllm_gr.v1.worker.npu.v2.async_output import format_terminal
    from vllm_gr.v1.worker.npu.v2.beam_runner import AscendBeamExecution
    from vllm_gr.v1.worker.npu.v2.beam_state import BeamState, advance_beams

    width = 128
    workspace = BeamAdvanceWorkspace(batch, width, candidate_width, 2, DEVICE)
    vllm_config = SimpleNamespace(
        additional_config={"vllm_gr": {"gr": {"npu_decode_execution": "xllm"}}}
    )
    runner = AscendBeamExecution(
        SimpleNamespace(beam_workspace=workspace, vllm_config=vllm_config), GRConfig(), {}
    )
    runner._beam_slots = torch.arange(batch, dtype=torch.int32, device=DEVICE)
    rows = batch * width
    stop_token_id = rows * candidate_width
    history = torch.arange(rows, dtype=torch.int32).view(batch, width, 1)
    if stop_aware:
        # Early stops keep the top path and push raw rank 25 below the return cutoff.
        history[0, [0, 25], 0] = stop_token_id
    previous = BeamState(
        history,
        torch.zeros((batch, width), dtype=torch.float32),
        torch.arange(width, dtype=torch.int64).view(1, width, 1).repeat(batch, 1, 1),
        torch.ones((batch, width), dtype=torch.bool),
    )
    runner.beams = BeamState(
        previous.sequences.to(DEVICE),
        previous.scores.to(DEVICE),
        previous.parent_history.to(DEVICE),
        previous.valid_mask.to(DEVICE),
    )
    tokens = torch.arange(rows * candidate_width, dtype=torch.int32).view(rows, candidate_width)
    ranks = torch.arange(tokens.numel()).view(batch, candidate_width, width).transpose(1, 2)
    logprobs = -ranks.reshape_as(tokens).to(torch.float32)
    valid = torch.ones_like(tokens, dtype=torch.bool)
    candidates = ConstraintOutput(tokens.to(DEVICE), logprobs.to(DEVICE), valid.to(DEVICE))
    view = SimpleNamespace(
        batch_size=batch,
        beam_width=width,
        input_width=width,
        output_width=width,
        candidate_top_k=candidate_width,
        dynamic_beam_widths=None,
        per_parent_beam_widths=None,
    )
    metadata = SimpleNamespace(
        kind=GRStageKind.DECODE,
        is_last_stage=True,
        session_id="final-select",
        num_prompt_tokens_by_request=(1,) * batch,
        beam_params=SimpleNamespace(
            ignore_stop_tokens=not stop_aware,
            stop_token_ids=(stop_token_id,) if stop_aware else (),
            length_penalty=1.0,
        ),
        output_options=SimpleNamespace(
            num_return_sequences=requested_width,
            include_parent_beam_indices=True,
            include_cumulative_logprob=False,
            include_stop_token=True,
        ),
    )
    if expected_xllm_width is None:
        monkeypatch.setattr(
            _xllm_loader, "has_op", lambda name: name == "beam_search_rec_final_select"
        )
        final = Mock(
            side_effect=AssertionError("xLLM final select must not run above merge capacity")
        )
    else:
        final = Mock(wraps=beam_ops.beam_search_rec_final_select)
    monkeypatch.setattr(beam_ops, "beam_search_rec_final_select", final)

    runner.beams = state = runner._advance(metadata, view, candidates)
    if expected_xllm_width is None:
        final.assert_not_called()
        assert state.width == width
    else:
        final.assert_called_once()
        assert final.call_args.args[-1] == state.width == expected_xllm_width
    packed_width = width if stop_aware else requested_width
    actual = state.results(packed_width)
    expected, _ = advance_beams(
        previous, tokens, logprobs, valid, batch_size=batch, output_width=width
    )
    expected = expected.results(packed_width)
    torch.testing.assert_close(actual.sequences.cpu(), expected.sequences)
    torch.testing.assert_close(actual.parent_history.cpu(), expected.parent_history)
    torch.testing.assert_close(actual.scores.cpu(), expected.scores, rtol=0, atol=0)
    torch.testing.assert_close(actual.valid_mask.cpu(), expected.valid_mask)
    packed, steps = runner._pack_terminal(metadata)
    assert packed.shape[:2] == (batch, packed_width)
    if stop_aware:
        request_ids = tuple(f"req-{i}" for i in range(batch))
        terminal = format_terminal(packed.cpu(), metadata, request_ids, steps)
        assert terminal.output is not None
        assert len(terminal.output.items) == batch
        sequences = terminal.output.items[0].sequences
        assert isinstance(sequences, tuple)
        assert len(sequences) == requested_width
        assert sequences[0].finish_reason == "stop"
        assert sequences[0].token_ids == (stop_token_id,)
        assert sequences[-1].token_ids == (requested_width, requested_width * candidate_width)
