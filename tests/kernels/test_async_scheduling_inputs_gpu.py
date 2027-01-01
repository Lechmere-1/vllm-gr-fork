# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
# mypy: disable-error-code="no-untyped-def,no-untyped-call,misc"
"""CUDA asynchronous scheduling preparation, output drain and fixed-address graph contracts."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from threading import Event
from types import SimpleNamespace
from typing import Any

import msgspec
import pytest
import torch

from tests.helpers.gr_config import update_worker_config
from tests.kernels.beam_stage_test_utils import (
    dispatch,
    metadata,
    prepare_binding,
    runtime,
)
from vllm_gr.v1.attention.backends import beam_attn_metadata
from vllm_gr.v1.attention.backends import beam_attn_metadata_layout as layout
from vllm_gr.v1.attention.backends import beam_attn_metadata_tensors as tensors
from vllm_gr.v1.attention.backends.beam_attn_metadata import (
    BeamAttentionMetadataBuilder,
)
from vllm_gr.v1.attention.backends.beam_attn_metadata_layout import build_async_layout
from vllm_gr.v1.attention.backends.cuda import metadata as cuda_metadata
from vllm_gr.v1.attention.backends.cuda.metadata import build_async
from vllm_gr.v1.beam.dispatch import (
    GR_RETIRE_RESULT_ATTR,
    GR_WORKER_RESULT_ATTR,
    GRRetireMetadata,
)
from vllm_gr.v1.worker import gr_gc as _gc_runtime
from vllm_gr.v1.worker.cuda.gr_inputs import ERROR_DISPATCH_STATE, GRInputBuffers
from vllm_gr.v1.worker.cuda.v2.gpu_beam_stage_runner_v2 import CudaStageHooksV2

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")


@pytest.mark.parametrize("width", [1, 4, 128, 256])
@pytest.mark.parametrize("n", [2, 3, 4])
def test_each_decode_rebuilds_without_cache_or_device_reads(monkeypatch, width, n):
    buffers = GRInputBuffers(width, 96, 16, "cuda")
    binding = SimpleNamespace(session_id="session-0", native_request_id="session-0")
    # Prefix planning reads the KV geometry, never the tensor contents.
    context = SimpleNamespace(
        max_decode_steps=n,
        dtype=torch.float16,
        pools=[
            SimpleNamespace(
                unshared_key=torch.empty((1, width, 1, n, 64), device="cuda", dtype=torch.float16)
            )
        ],
    )

    def forbidden(*args, **kwargs):
        raise AssertionError(
            "Asynchronous scheduling used a cache or read generated device state on the CPU"
        )

    first = None
    for step in range(n - 1):
        m = replace(
            metadata(step + 1, n=n),
            num_prompt_tokens=17 + step,
            num_prompt_tokens_by_request=(17 + step,),
            beam_params=msgspec.structs.replace(metadata(n=n).beam_params, beam_width=width),
        )
        with monkeypatch.context() as patch:
            patch.setattr(BeamAttentionMetadataBuilder, "_geometry_cache", forbidden)
            # Future async implementations must not fall back to the legacy
            # geometry/layout caches or the H2D upload helpers.
            for module, name in (
                (beam_attn_metadata, "_geom_cache_key"),
                (layout, "_geom_cache_key"),
                (layout, "_segment_requests"),
                (layout, "_build_beam_mappings"),
                (tensors, "cached_seqlens_views"),
                (tensors, "upload_incremental_seqlens"),
                (tensors, "pack_int32_to_dev"),
                (cuda_metadata, "get_schedule"),
            ):
                patch.setattr(module, name, forbidden)
            for name in ("item", "cpu", "tolist"):
                patch.setattr(torch.Tensor, name, forbidden)
            prepared = buffers.prepare_cpu(m, binding, block_ids=[[2 + step, 4]], slot=step % 2)
            views = buffers.upload(prepared)
            built = build_async(
                layout=prepared.layout,
                views=views,
                session=SimpleNamespace(is_active=True, context=context),
                mask=torch.ones(width, device="cuda", dtype=torch.bool),
                slots=torch.full((width,), -1, device="cuda", dtype=torch.int64),
                block_size=16,
                max_model_len=96,
                num_heads=1,
                num_kv_heads=1,
            )
        assert built.num_reqs == 1
        assert built.prefix_block_table[0, :2].tolist() == [2 + step, 4]
        assert built.query_start_loc.tolist() == [0, width]
        assert built.seq_lens.tolist() == [17 + 2 * step + 1]
        assert built.suffix_seqlens_kv_device.tolist() == [step + 1] * width
        assert built.suffix_cu_seqlens_k_device.tolist() == [
            i * (step + 1) for i in range(width + 1)
        ]
        assert prepared.layout["positions"] == [17 + 2 * step] * width
        assert built.prefix_seqlens_kv_cpu == [17 + step]
        if first is not None:
            assert built is not first
            assert built.prefix_block_table.data_ptr() == first.prefix_block_table.data_ptr()
            assert first.prefix_seqlens_kv_cpu == [17 + step - 1]
        first = built


@pytest.mark.parametrize("mirror", [None, "device"])
def test_missing_cpu_mirrors_fail_without_device_fallback(mirror, monkeypatch):
    query = None if mirror is None else torch.tensor([0, 4], device="cuda")

    def forbidden(*args, **kwargs):
        raise AssertionError("device mirror was read on the Host")

    monkeypatch.setattr(torch.Tensor, "item", forbidden)
    monkeypatch.setattr(torch.Tensor, "tolist", forbidden)
    monkeypatch.setattr(torch.Tensor, "__bool__", forbidden)
    with pytest.raises(ValueError, match="CPU query/sequence mirrors"):
        build_async_layout(
            width=4,
            prompt_len=7,
            decode_step=0,
            block_ids=[1],
            max_blocks=4,
            query_start_loc_cpu=query,
            seq_lens_cpu=None,
        )


def test_staging_slot_waits_for_its_own_h2d_before_host_write():
    buffers = GRInputBuffers(4, 64, 16, "cuda")
    binding = SimpleNamespace(session_id="session-0", native_request_id="session-0")
    first = buffers.prepare_cpu(metadata(1), binding, block_ids=[[1]], slot=0)
    buffers.upload(first)
    torch.accelerator.synchronize()
    saved = buffers.host[0].clone()
    waiting, allow = Event(), Event()

    class DelayedCopy:
        def query(self):
            return False

        def synchronize(self):
            waiting.set()
            assert allow.wait(10)

    buffers.h2d_done[0] = DelayedCopy()
    with ThreadPoolExecutor(max_workers=1) as executor:
        future = executor.submit(buffers.prepare_cpu, metadata(2), binding, block_ids=[[2]], slot=0)
        assert waiting.wait(10)
        assert torch.equal(buffers.host[0], saved)
        # The other dispatch has an independent pinned source.
        buffers.prepare_cpu(metadata(2), binding, block_ids=[[3]], slot=1)
        assert torch.equal(buffers.host[0], saved)
        allow.set()
        future.result(timeout=10)
    assert not torch.equal(buffers.host[0], saved)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_planned_state_mismatch_is_a_device_error_with_no_generated_successor(dtype):
    owner = runtime(dtype)
    owner.admit(dispatch(metadata()))
    owner.logits = torch.zeros((1, 6), device="cuda", dtype=dtype)
    first = owner.sample()
    owner.beam.state.num_decode_steps[0:1].fill_(1)  # Planned Decode is zero.
    execution = owner.admit(dispatch(metadata(1)))
    prepare_binding(owner, execution.entries[0])
    assert owner.beam.state.error_code[0].item() == ERROR_DISPATCH_STATE
    assert owner.input_ids.tolist() == [0] * 4
    assert owner.positions.tolist() == [0] * 4
    assert not owner.execution_mask.any().item()
    assert owner.beam.session.context.decode_step_buf.item() == -1
    assert owner.metadata.suffix_seqlens_kv_device.tolist() == [1] * 4
    owner.logits = torch.zeros((4, 6), device="cuda", dtype=dtype)
    second = owner.sample()
    assert not first._output  # Successor was submitted before predecessor consumption.
    first.get_output()
    result = getattr(second.get_output(), GR_WORKER_RESULT_ATTR)["session-0"]
    assert result.produced_token_count == 0
    assert result.finished and result.terminal_result.failure.code == "beam_device_error"


def test_retirement_waits_for_output_consumer_and_returns_release_proof(monkeypatch):
    freezes: list[str] = []
    monkeypatch.setattr(
        _gc_runtime,
        "schedule_warmup_gc_freeze",
        lambda: freezes.append("scheduled"),
    )
    owner = runtime()
    owner.admit(dispatch(metadata()))
    owner.logits = torch.zeros((1, 6), device="cuda", dtype=torch.float16)
    receipt = owner.sample()
    retirement = owner.request_release(GRRetireMetadata("session-0", 0, 1))
    assert owner.cancelled and not owner.closed
    started = Event()

    def consume():
        started.set()
        return retirement.get_output()

    with ThreadPoolExecutor(max_workers=1) as executor:
        future = executor.submit(consume)
        assert started.wait(10)
        assert not future.done()
        assert not owner.closed
        receipt.get_output()
        output = future.result(timeout=10)
    assert getattr(output, GR_RETIRE_RESULT_ATTR).released
    assert owner.closed
    assert owner.beam.session.context.registry.num_active_sessions == 0
    assert retirement.get_output() is output
    assert freezes == ["scheduled"]


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_legal_eos_is_an_ordinary_candidate_with_delayed_receipts(dtype):
    owner = runtime(dtype, stop_token_ids=(1,))
    receipts: list[Any] = []
    for step in range(3):
        if step == 2:
            receipts[0].get_output()
        m = metadata(step)
        m = replace(m, beam_params=msgspec.structs.replace(m.beam_params, stop_token_ids=(1,)))
        execution = owner.admit(dispatch(m))
        if step:
            prepare_binding(owner, execution.entries[0])
        owner.logits = torch.zeros((1 if step == 0 else 4, 6), device="cuda", dtype=dtype)
        receipts.append(owner.sample())
        if step == 0:
            assert owner.beam.state.active_mask[0].sum().item() == 2
            assert owner.beam.state.num_completed[0].item() == 0
    for step, receipt in enumerate(receipts):
        result = getattr(receipt.get_output(), GR_WORKER_RESULT_ATTR)["session-0"]
        assert result.produced_token_count == 1
        if step < len(receipts) - 1:
            assert not result.finished and result.terminal_result is None
        else:
            assert result.finished
            assert result.terminal_result is not None
            assert result.terminal_result.failure is None
            assert result.resources_released
    count = owner.beam.state.num_completed[0].item()
    lengths = owner.beam.state.completed_lengths[0, :count].tolist()
    assert lengths and all(length == 3 for length in lengths)
    assert 1 in owner.beam.state.history_token_ids[0, 0].tolist()
    assert owner.closed


@torch.inference_mode()
def test_startup_capture_is_reused_across_prompt_lengths_and_budgets(monkeypatch):
    from tests.kernels.beam_stage_test_utils import (
        admission_worker,
        install_decode_model,
        v2_prefill_state,
    )
    from vllm_gr.v1.worker.cuda.beam_decode_graph import BeamDecodeGraph
    from vllm_gr.v1.worker.cuda.gpu_beam_stage_runner import (
        GPUBeamStageRunner,
        get_stage_runner,
    )
    from vllm_gr.v1.worker.cuda.v2.gpu_model_runner_v2_resources import (
        capture_multibatch_forward,
    )

    captures: list[tuple[int, int, int]] = []
    original_capture = BeamDecodeGraph.capture

    def record_capture(self, *args, **kwargs):
        if not self.ready:
            signature = self.signature
            captures.append((signature.batch_size, signature.beam_width, signature.num_model_rows))
        return original_capture(self, *args, **kwargs)

    monkeypatch.setattr(BeamDecodeGraph, "capture", record_capture)
    worker = admission_worker()
    freezes: list[str] = []
    monkeypatch.setattr(
        _gc_runtime,
        "schedule_warmup_gc_freeze",
        lambda: freezes.append("scheduled"),
    )
    worker.prepare_inputs_event = None
    worker.model_config.enforce_eager = False
    worker.model_config.max_model_len = 64
    update_worker_config(worker, beam_graph_enabled=True)
    update_worker_config(worker, beam_worker_decision=True)

    worker.vllm_config.scheduler_config = SimpleNamespace(async_scheduling=True, max_num_seqs=1)
    install_decode_model(
        worker,
        lambda ids, positions: ids[:, None].to(torch.float16).expand(-1, 6) + positions[:, None],
    )
    assert capture_multibatch_forward(worker)
    assert freezes == []
    owner = worker._gr_gpu_stage_runner
    graph = owner.graph
    assert owner.closed and graph is not None
    assert [(batch, width) for batch, width, _ in captures] == [(1, 4)]
    fixed_inputs = (owner.input_ids, owner.positions, owner.slots, owner.execution_mask)
    input_buffers = owner.inputs
    previous_state = owner.beam.state

    def unexpected_forward(self):
        raise AssertionError(
            "requests must replay the startup graph without capturing or eager Forward"
        )

    monkeypatch.setattr(GPUBeamStageRunner, "_forward", unexpected_forward)
    for prompt, budget in [(7, 1), (13, 2), (21, 3), (11, 1)]:
        first = replace(
            metadata(n=budget),
            num_prompt_tokens=prompt,
            num_prompt_tokens_by_request=(prompt,),
        )
        assert get_stage_runner(worker, dispatch(first), hooks_type=CudaStageHooksV2) is owner
        assert owner.beam.state.max_new_tokens == budget
        if budget != previous_state.max_new_tokens:
            assert owner.beam.state is not previous_state
        previous_state = owner.beam.state
        assert owner.inputs is input_buffers
        assert all(
            current is fixed
            for current, fixed in zip(
                (owner.input_ids, owner.positions, owner.slots, owner.execution_mask),
                fixed_inputs,
            )
        )

        def prefill(worker, scheduled):
            worker.execute_model_state = v2_prefill_state(
                scheduled, torch.zeros((1, 6), device="cuda", dtype=torch.float16)
            )

        receipts: list[Any] = []
        for step in range(budget):
            if step == 2:
                receipts[0].get_output()
            m = replace(
                metadata(step, n=budget),
                num_prompt_tokens=prompt,
                num_prompt_tokens_by_request=(prompt,),
                kv_blocks=((1, 2),),
            )
            owner.execute(dispatch(m), prefill)
            assert worker._beam_decode_graph is graph
            assert captures == [(1, 4, 4)]
            if step == 0:
                final = owner.final_output
                assert final.layout.width == owner.beam.state.beam_width
                assert final.layout.steps == budget
                assert final.device.numel() == final.layout.size
                assert final.host.numel() == final.layout.size
                assert final._ranking_scores.shape == (
                    1,
                    owner.beam.state.completed_capacity,
                )
                assert final.prompt_lengths == (prompt,)
            receipts.append(owner.sample())
        terminal = None
        for receipt in receipts:
            result = getattr(receipt.get_output(), GR_WORKER_RESULT_ATTR)["session-0"]
            terminal = result.terminal_result or terminal
        assert terminal is not None and terminal.output is not None
        for sequence in terminal.output.items[0].sequences:
            assert len(sequence.token_ids) == budget
            assert sequence.cumulative_logprob is not None
        assert owner.closed
        assert worker._beam_decode_graph is graph


@pytest.mark.l2
def test_async_h2d_double_buffering_preserves_fixed_compute_address():
    buffers = GRInputBuffers(128, 128, 16, "cuda", max_batch=4)
    assert buffers.staging_device is not None
    assert buffers.staging_device.shape == (2, buffers.device.numel())
    assert buffers.h2d_stream is not None
    bindings = tuple(
        SimpleNamespace(
            session_id="session-0", native_request_id=f"session-0:{i}" if i else "session-0"
        )
        for i in range(4)
    )
    base_ptrs = None
    snapshots: list[tuple[torch.Tensor, torch.Tensor, list[int], list[int]]] = []
    # Delay the compute stream before slot 0's D2D copy and reuse slot 0 after slot 1
    # without draining to host. A missing _d2d_done wait lets h2d_stream overwrite
    # staging_device[0] with step-2 data before step 0 copies it to device.
    for step in range(4):
        prompt_lens = (17 + step, 19 + step, 21 + step, 23 + step)
        m = replace(
            metadata(step + 1, n=6),
            num_prompt_tokens=sum(prompt_lens),
            request_ids=tuple(b.native_request_id for b in bindings),
            num_prompt_tokens_by_request=prompt_lens,
            beam_params=msgspec.structs.replace(metadata(n=6).beam_params, beam_width=128),
        )
        blocks = tuple([[1 + step + i, 2 + step + i]] for i in range(4))
        prepared = buffers.prepare_cpu_batch(
            m, bindings, block_ids_by_request=blocks, slot=step % 2
        )
        if step == 0:
            torch.cuda._sleep(25_000_000)
        views = buffers.upload(prepared)
        ptrs = {name: tensor.data_ptr() for name, tensor in views.items()}
        if base_ptrs is None:
            base_ptrs = ptrs
        else:
            assert ptrs == base_ptrs
        expected_positions = [pos for p in prompt_lens for pos in [p + step] * 128]
        expected_blocks = prepared.layout["blocks"]
        snapshots.append(
            (
                views["positions"].clone(),
                views["blocks"].clone(),
                expected_positions,
                expected_blocks,
            )
        )
    for pos_snap, blk_snap, expected_positions, expected_blocks in snapshots:
        assert pos_snap.tolist() == expected_positions
        assert blk_snap.tolist() == expected_blocks


@pytest.mark.l2
def test_async_h2d_skipped_upload_failed_prepare_and_stage_control_ops():
    from vllm_gr.ops.cuda.gr_stage_ops import (
        MAX_FUSED_STAGE_BATCH_SIZE,
        prepare_prefill_stage_cuda,
        snapshot_admit_control_cuda,
        write_stage_control_cuda,
    )

    buffers = GRInputBuffers(4, 64, 16, "cuda", max_batch=1)
    binding = SimpleNamespace(session_id="session-0", native_request_id="session-0")

    # Skipped upload followed by a second prepare on the same slot must remain consistent.
    buffers.prepare_cpu(metadata(1, n=5), binding, block_ids=[[1]], slot=0)
    assert not buffers._d2d_pending[0]
    prepared = buffers.prepare_cpu(metadata(2, n=5), binding, block_ids=[[2]], slot=0)
    assert not buffers._d2d_pending[0]
    views = buffers.upload(prepared)
    assert buffers._d2d_pending[0]
    assert views["blocks"][:1].tolist() == [2]

    # Failed validation in prepare_cpu (both bad slot and bad block_ids on slot 0)
    # must not corrupt _d2d_pending or identities.
    with pytest.raises(ValueError, match="slot mismatch"):
        buffers.prepare_cpu(metadata(2, n=5), binding, block_ids=[[3]], slot=2)
    with pytest.raises(ValueError, match="Host block IDs"):
        buffers.prepare_cpu(metadata(2, n=5), binding, block_ids=[[-1]], slot=0)
    assert buffers._d2d_pending[0]
    assert buffers.identities[0] == prepared.identity

    # Post-upload prepare clears _d2d_pending once h2d_stream orders after _d2d_done;
    # if a downstream error then skips upload(), a subsequent prepare + upload stays exact.
    skipped_after_upload = buffers.prepare_cpu(metadata(3, n=5), binding, block_ids=[[3]], slot=0)
    assert not buffers._d2d_pending[0]
    assert buffers.identities[0] == skipped_after_upload.identity
    prepared2 = buffers.prepare_cpu(
        replace(metadata(3, n=5), dispatch_id=4), binding, block_ids=[[4]], slot=0
    )
    assert not buffers._d2d_pending[0]
    with pytest.raises(RuntimeError, match="identity changed"):
        buffers.upload(skipped_after_upload)
    assert not buffers._d2d_pending[0]
    views2 = buffers.upload(prepared2)
    assert buffers._d2d_pending[0]
    assert views2["blocks"][:1].tolist() == [4]

    # Verify fused stage control and Prefill stage init helpers across 1..MAX_FUSED_STAGE_BATCH_SIZE.
    for batch_size in (1, 4, 8, MAX_FUSED_STAGE_BATCH_SIZE):
        num_gen = torch.arange(2, 2 + batch_size, device="cuda", dtype=torch.int32)
        is_fin = torch.ones(batch_size, device="cuda", dtype=torch.bool)
        if batch_size > 1:
            is_fin[-1] = False
        err = torch.zeros(batch_size, device="cuda", dtype=torch.int32)
        if batch_size >= 4:
            err[2] = 6
        control = torch.full((3,), -99, device="cuda", dtype=torch.int32)
        assert snapshot_admit_control_cuda(num_gen, control, batch_size)
        assert control[0].item() == int(num_gen.amax().item())

        temperatures = torch.full((batch_size * 4,), -3.0, device="cuda", dtype=torch.float32)
        prefixes = torch.full((batch_size * 4, 3), 7, device="cuda", dtype=torch.int32)
        control_pf = torch.full((3,), -99, device="cuda", dtype=torch.int32)
        assert prepare_prefill_stage_cuda(
            num_generated=num_gen,
            control=control_pf,
            temperatures=temperatures,
            prefixes=prefixes,
            batch_size=batch_size,
            temperature=0.75,
        )
        assert control_pf[0].item() == int(num_gen.amax().item())
        assert torch.all(temperatures == 0.75).item()
        assert torch.all(prefixes == -1).item()

        control = torch.tensor([1, 0, 0], device="cuda", dtype=torch.int32)
        assert write_stage_control_cuda(num_gen, is_fin, err, control, batch_size)
        expected_fin = int(is_fin.all().item() or (err != 0).any().item())
        assert control.tolist() == [
            int(num_gen.amax().item()) - 1,
            expected_fin,
            int(err.amax().item()),
        ]
    # Large batches exceeding MAX_FUSED_STAGE_BATCH_SIZE return False for clean eager fallback.
    for over in (MAX_FUSED_STAGE_BATCH_SIZE + 1, 32, 64):
        ones_i32 = torch.ones(over, device="cuda", dtype=torch.int32)
        zeros_bool = torch.zeros(over, device="cuda", dtype=torch.bool)
        zeros_i32 = torch.zeros(over, device="cuda", dtype=torch.int32)
        ctrl = torch.zeros(3, device="cuda", dtype=torch.int32)
        assert not write_stage_control_cuda(ones_i32, zeros_bool, zeros_i32, ctrl, over)
        assert not snapshot_admit_control_cuda(ones_i32, ctrl, over)
        assert not prepare_prefill_stage_cuda(
            num_generated=ones_i32,
            control=ctrl,
            temperatures=torch.empty(over * 4, device="cuda", dtype=torch.float32),
            prefixes=torch.empty((over * 4, 3), device="cuda", dtype=torch.int32),
            batch_size=over,
            temperature=1.0,
        )


@pytest.mark.l2
@pytest.mark.gpu_test
def test_bind_reuses_one_kernel_across_decode_steps(monkeypatch: pytest.MonkeyPatch) -> None:
    from functools import partial

    from triton.runtime import JITFunction

    from vllm_gr.ops.cuda import gr_stage_ops

    # Isolate the cache but inherit the policy so removing either exemption fails this test.
    production = gr_stage_ops._bind_device_inputs_kernel
    fresh = JITFunction(
        production.fn,
        do_not_specialize=[p.name for p in production.params if p.do_not_specialize],
    )
    monkeypatch.setattr(gr_stage_ops, "_bind_device_inputs_kernel", fresh)
    kernel_cache = fresh.device_caches[torch.accelerator.current_device_index()][0]
    assert not kernel_cache

    with torch.device("cuda"):
        count = torch.empty(1, dtype=torch.int32)
        actual_step = torch.empty_like(count)
        error = torch.zeros_like(count)
        decode_step = torch.empty_like(count)
        prefixes = torch.empty((2, 2), dtype=torch.int32)
        bind = partial(
            gr_stage_ops.bind_device_inputs_cuda,
            initialized=torch.ones(1, dtype=torch.bool),
            finished=torch.zeros(1, dtype=torch.bool),
            error=error,
            count=count,
            actual_step=actual_step,
            active_view=torch.ones((1, 2), dtype=torch.bool),
            in_ids_view=torch.tensor([[11, 21]], dtype=torch.int32),
            seq_view=torch.tensor([[[11, 12], [21, 22]]], dtype=torch.int32),
            device_positions=torch.tensor([7, 7], dtype=torch.int32),
            execution_mask=torch.empty(2, dtype=torch.bool),
            input_ids=torch.empty(2, dtype=torch.int32),
            positions=torch.empty(2, dtype=torch.int32),
            decode_step_buf=decode_step,
            prefixes=prefixes,
            suffix_lens=torch.empty(2, dtype=torch.int32),
            suffix_cu=torch.empty(3, dtype=torch.int32),
            error_code=ERROR_DISPATCH_STATE,
        )

    for step, columns, expected in (
        (0, 1, [[11, -1], [21, -1]]),
        (1, 2, [[11, 12], [21, 22]]),
    ):
        count.fill_(step + 1)
        actual_step.fill_(step)
        assert bind(step=step, columns=columns)
        assert error.item() == 0
        assert decode_step.item() == step
        assert prefixes.tolist() == expected
        assert len(kernel_cache) == 1, f"Decode step {step} created another Bind specialization"


@pytest.mark.l2
@pytest.mark.gpu_test
def test_control_slots_keep_aligned_addresses_and_three_word_payloads():
    from vllm_gr.ops.cuda.gr_stage_ops import (
        snapshot_admit_control_cuda,
        write_stage_control_cuda,
    )

    owner = runtime()
    assert owner.device_control.shape == owner.host_control.shape == (2, 1, 3)
    counts = torch.tensor([1, 2], dtype=torch.int32, device="cuda")
    finished = torch.zeros_like(counts, dtype=torch.bool)
    errors = torch.zeros_like(counts)
    for slot in range(2):
        row = owner.device_control[slot, 0]
        assert row.is_contiguous() and row.data_ptr() % 16 == 0
        assert snapshot_admit_control_cuda(counts, row, 2)
        counts.add_(slot + 1)
        assert write_stage_control_cuda(counts, finished, errors, row, 2)
    # Both D2H copies read the original three fields after writing both slots.
    for slot in range(2):
        owner.host_control[slot].copy_(owner.device_control[slot], non_blocking=True)
    torch.accelerator.synchronize()
    assert owner.host_control.tolist() == [[[1, 0, 0]], [[2, 0, 0]]]


@pytest.mark.l2
def test_end_session_rejects_active_cuda_graph_capture():
    owner = runtime()
    batch_runner = owner.beam
    single_runner = batch_runner.runners[0]
    probe_in = torch.ones(16, device="cuda", dtype=torch.float32)
    probe_out = torch.empty_like(probe_in)
    capture_stream = torch.cuda.Stream()
    graph = torch.cuda.CUDAGraph()
    torch.accelerator.synchronize()
    with torch.cuda.graph(graph, stream=capture_stream):
        probe_out.copy_(probe_in + 1.0)
        with pytest.raises(RuntimeError, match="CUDA graph capture"):
            single_runner.end_session()
        with pytest.raises(RuntimeError, match="CUDA graph capture"):
            batch_runner.end_session()
        with pytest.raises(RuntimeError, match="CUDA graph capture"):
            owner.release(owner.binding, consumer_done=torch.Event())
        probe_out.add_(2.0)
    # Rejecting before any event/sync leaves the active capture valid and replayable.
    probe_in.fill_(3.0)
    graph.replay()
    torch.accelerator.synchronize()
    assert probe_out.tolist() == [6.0] * 16
    assert not single_runner._closed
    assert not batch_runner.closed
    assert not owner.closed
    owner.release(owner.binding, consumer_done=torch.Event())
    assert owner.closed and batch_runner.closed


@pytest.mark.l2
def test_terminal_release_if_drained_remains_retryable_after_capture_rejection(monkeypatch):
    owner = runtime(n=1)
    native_cleanups: list[set[str]] = []
    original_consume = owner.hooks.consume_native_state

    def record_consume(scheduled: Any) -> None:
        native_cleanups.append(set(scheduled.finished_req_ids))
        original_consume(scheduled)

    monkeypatch.setattr(owner.hooks, "consume_native_state", record_consume)
    owner.admit(dispatch(metadata(0, n=1)))
    owner.logits = torch.zeros((1, 6), device="cuda", dtype=torch.float16)
    receipt = owner.sample()

    # Drain the terminal receipt while deferring automatic release so we can
    # test capture rejection and subsequent retry explicitly.
    with monkeypatch.context() as patch:
        patch.setattr(owner, "release_terminal_if_drained", lambda: False)
        result = getattr(receipt.get_output(), GR_WORKER_RESULT_ATTR)["session-0"]
    assert result.finished and not result.resources_released
    assert owner.terminal_release_requested
    assert not owner.terminal_cleanup_pending
    assert not owner.closed
    assert owner.beam.workspace.execution_owner is owner

    probe_in = torch.ones(16, device="cuda", dtype=torch.float32)
    probe_out = torch.empty_like(probe_in)
    capture_stream = torch.cuda.Stream()
    graph = torch.cuda.CUDAGraph()
    torch.accelerator.synchronize()
    with torch.cuda.graph(graph, stream=capture_stream):
        probe_out.copy_(probe_in + 1.0)
        with pytest.raises(RuntimeError, match="CUDA graph capture"):
            owner.release_terminal_if_drained()
        probe_out.add_(2.0)

    probe_in.fill_(3.0)
    graph.replay()
    torch.accelerator.synchronize()
    assert probe_out.tolist() == [6.0] * 16

    pending_after_rejection = owner.terminal_cleanup_pending
    assert not owner.closed
    assert owner.beam.workspace.execution_owner is owner
    assert native_cleanups == []

    retry_result = owner.release_terminal_if_drained()
    assert (pending_after_rejection, retry_result, owner.closed) == (False, True, True)
    assert not owner.terminal_cleanup_pending
    assert owner.beam.workspace.execution_owner is None
    assert owner.beam.session.context._gr_execution_owner is None
    assert not owner.worker._beam_sessions
    assert native_cleanups == [{"session-0"}]
    assert not owner.release_terminal_if_drained()
    assert len(native_cleanups) == 1


@pytest.mark.l2
def test_batched_reset_for_session_parity():
    from vllm_gr.v1.attention.backends.cuda.context import (
        CudaBeamAttentionContext as BeamAttentionContext,
    )
    from vllm_gr.v1.beam.execution_batch import BeamBatchExecutionView
    from vllm_gr.v1.beam.session import BeamSearchSession
    from vllm_gr.v1.worker.cuda.beam_search_runner import (
        BeamBatchSearchRunner,
        BeamSearchRunner,
    )
    from vllm_gr.v1.worker.cuda.beam_state import BeamSearchState
    from vllm_gr.v1.worker.cuda.gpu_postprocess_workspace import (
        BeamPostprocessWorkspace,
    )

    def make_batch_runner(batch_size: int = 4) -> BeamBatchSearchRunner:
        device = torch.device("cuda")
        context = BeamAttentionContext(batch_size, 4, 1, 5, 8, 2, device, torch.float16)
        state = BeamSearchState(
            context.decision,
            beam_width=4,
            max_new_tokens=3,
            stop_token_ids=(),
            ignore_stop_tokens=True,
            candidate_width=4,
        )
        workspace = BeamPostprocessWorkspace.allocate(
            max_batch=batch_size,
            beam_width=4,
            top_k=4,
            max_decode_steps=5,
            device=device,
            logits_dtype=torch.float16,
        )
        req_ids = tuple(f"session-0:{i}" if i else "session-0" for i in range(batch_size))
        runners = []
        for idx, req_id in enumerate(req_ids):
            slot = context.registry.allocate(req_id, 4, 7)
            session = BeamSearchSession(req_id, slot, context)
            session.begin_session(4, 7, decision_index=idx)
            runners.append(
                BeamSearchRunner(session, state, workspace, state_index=idx, workspace_index=idx)
            )
        m = replace(
            metadata(n=3),
            num_prompt_tokens=7 * batch_size,
            request_ids=req_ids,
            num_prompt_tokens_by_request=(7,) * batch_size,
        )
        return BeamBatchSearchRunner(tuple(runners), BeamBatchExecutionView.from_stage_metadata(m))

    beam_batched = make_batch_runner(4)
    beam_per_runner = make_batch_runner(4)
    for beam in (beam_batched, beam_per_runner):
        state = beam.state
        for name, value in vars(state).items():
            if isinstance(value, torch.Tensor) and name not in {
                "max_new_tokens_tensor",
                "stop_token_ids",
                "num_stop_tokens",
                "ignore_stop_tokens",
            }:
                value[:4].fill_(True if value.dtype == torch.bool else 7)
        state.decision.sequence[:4].fill_(9)
        state.decision.beam_scores[:4].fill_(3.5)
        state.decision.group_token_num[:4].fill_(5)
        beam.end_session()

    beam_batched.reset_for_session()
    for runner in beam_per_runner.runners:
        runner.reset_for_session()

    s_b, s_p = beam_batched.state, beam_per_runner.state
    for name, val_b in vars(s_b).items():
        if isinstance(val_b, torch.Tensor):
            val_p = getattr(s_p, name)
            assert torch.equal(val_b, val_p), f"mismatch on state.{name}"
    assert torch.equal(s_b.decision.sequence, s_p.decision.sequence)
    assert torch.equal(s_b.decision.beam_scores, s_p.decision.beam_scores)
    assert torch.equal(s_b.decision.group_token_num, s_p.decision.group_token_num)
    # Re-binding with reset_decision=False must preserve already-zeroed decision rows.
    for idx, runner in enumerate(beam_batched.runners):
        slot = runner.session.context.registry.allocate(f"new-{idx}", 4, 7)
        sess = BeamSearchSession(f"new-{idx}", slot, runner.session.context)
        sess.begin_session(4, 7, decision_index=idx, reset_decision=False)
        runner.rebind_session(sess)
    assert torch.equal(s_b.decision.sequence[:4], torch.zeros_like(s_b.decision.sequence[:4]))
    assert torch.equal(s_b.decision.beam_scores[:4], torch.zeros_like(s_b.decision.beam_scores[:4]))
    assert torch.equal(
        s_b.decision.group_token_num[:4], torch.zeros_like(s_b.decision.group_token_num[:4])
    )
    beam_batched.end_session()
