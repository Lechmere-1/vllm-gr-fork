# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Run a hybrid stage under the same Beam owner as native paged execution."""

import torch


@torch.inference_mode()
def execute_hybrid_step(runner, frame, step, *, logits_projection=None):
    beam = runner.beam_execution
    assert beam is not None
    if beam.history is None:
        if step.decode_inputs is not None:
            raise RuntimeError("Decode requires a completed Prefill")
        beam.history = runner._new_history()
    with beam.history.prepare_stage(
        frame, step, model=runner.get_model(), upload=runner._upload_ints
    ) as plan:
        ids, positions = plan.ids, plan.positions
        logits = runner._forward(ids, positions, None, plan, logits_projection=logits_projection)
        if logits.shape[0] != step.view.num_execution_rows:
            raise RuntimeError("Beam rank-local logit shape mismatch")

    cache = runner.hybrid_user_cache
    if (
        step.view.stage_index == 0
        and cache is not None
        and cache.all_suffixes
        and cache.pending is not None
        and runner.graph_manager is not None
    ):
        cache.extend_pending(runner.graph_manager._prefill_groups, ids, positions)
    return logits
