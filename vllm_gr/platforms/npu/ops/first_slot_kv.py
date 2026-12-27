# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""In-place A2 Beam history selection after the first Decode."""

import torch
from vllm.triton_utils import tl, triton

from vllm_gr.platforms.npu.soc import get_vector_core_count


@triton.jit
def _expand_groups(PREFIX, PARENTS):
    # xLLM groups winners by physical parent, including invalid winners.
    # The parent of lane i is the number of cumulative counts <= i.
    task = tl.program_id(0)
    batch = task // 8
    ranks = (task % 8) * 16 + tl.arange(0, 16)
    ends = tl.load(PREFIX + batch * 128 + tl.arange(0, 128))
    owners = tl.sum((ends[None, :] <= ranks[:, None]).to(tl.int32), axis=1)
    tl.store(PARENTS + batch * 128 + ranks, tl.minimum(owners, 127))


@triton.jit
def _gather_first_slot(
    BANK, PARENTS, BATCH: tl.constexpr, PLANES: tl.constexpr, CORES: tl.constexpr
):
    # BANK is [K/V, layer, batch, 128 beams, 8 heads, 2 slots, 64 words].
    # Each word carries two raw BF16 values. One task owns all 128 beams
    # of a single head, so every source is local before any store.
    pid = tl.program_id(0)
    rows = tl.arange(0, 128)
    cols = tl.arange(0, 64)
    for request in tl.range(0, BATCH):
        parents = tl.load(PARENTS + request * 128 + rows)
        indices = (parents[:, None] * 64 + cols[None, :]).reshape(8192)
        for task in tl.range(pid, PLANES * 8, CORES):
            plane = task // 8
            head = task % 8
            start = (plane * BATCH + request) * 128 * 1024 + head * 128
            ptr = BANK + start + rows[:, None] * 1024 + cols[None, :]
            source = tl.load(ptr).reshape(8192)
            selected = tl.gather(source, indices, axis=0)
            tl.store(ptr, selected.reshape(128, 64))


def reorder_first_slot(storage: torch.Tensor, prefix: torch.Tensor) -> None:
    """Use the request-local cumulative counts from beam_search_group."""
    batch = storage.shape[2]
    planes = 2 * storage.shape[1]
    cores = min(get_vector_core_count(storage.get_device()), planes * 8)
    parents = torch.empty_like(prefix)
    _expand_groups[(batch * 8, 1, 1)](prefix, parents)
    _gather_first_slot[(cores, 1, 1)](storage.view(torch.int32), parents, batch, planes, cores)
