# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Length-independent Decode segments for cold Qwen3.5 Dense requests."""

from contextlib import ExitStack, contextmanager

import torch

from .beam_state import reference_decode
from .bucket_prefill import _same_reductions, _weights


def decode_routes(device) -> dict[int, int]:
    """Gate each candidate prefix on all Dense 0.8B BF16 projection shapes."""
    routes = {}
    # Tested row families on 910B4. Rounding up to a multiple of 32 changes
    # the order of K reductions, even for some adjacent widths (e.g. 63/64).
    # GQA is run at its true row count outside each segment.
    try:
        for n in range(1, 129):
            if n in (64, 80, 128):
                size = n
            elif n <= 48:
                size = 48
            elif n <= 79:
                size = 79
            elif n in (96, 112):
                size = 112
            else:
                size = 127
            if n == size or _same_reductions(device, n, size, n):
                routes[n] = size
    finally:
        _weights.cache_clear()
    return routes


class SharedDecodeState:
    """Stable D1 destinations consumed by every D2 graph of this serial worker."""

    def __init__(self, state, capacity):
        from vllm_ascend_native.ops.triton.qwen35_onela import Transition

        self.initial = {}
        self.gdn = {}
        self.suffix = {}
        self.pools = {step: torch.npu.graph_pool_handle() for step in (1, 2)}
        self.indices = torch.arange(capacity, device=state.full_pos.device, dtype=torch.long)
        for name, (window, matrix) in state.gdn.items():
            prompt = torch.empty_like(matrix)
            self.initial[name] = torch.empty_like(window), prompt
            rows = (capacity, state.layout.v_heads)
            record = Transition(
                prompt,
                window.new_empty((*rows, 128)),
                window.new_empty((*rows, 128), dtype=torch.float32),
                window.new_empty(rows, dtype=torch.float32),
            )
            self.gdn[name] = window.new_empty((capacity, *window.shape[1:])), record
        for name, (k, v) in state.prefix_kv.items():
            shape = (capacity, 1, *k.shape[1:])
            self.suffix[name] = k.new_empty(shape), v.new_empty(shape)

    def copy_parents(self, target, parents, active):
        # Use the same gather bounds as an exact-width D1 state. Narrow the
        # identity table once per stage, not the captured tensors at each layer.
        torch.index_select(self.indices[:active], 0, parents, out=target)


class SplitDecode:
    """One fixed-width Decode step. Only GQA reads the variable-length prefix."""

    def __init__(self):
        self.shared = self.pool = None
        self.initial = {}
        self.graphs = []
        self.attention = []

    def bind_shared(self, shared, step):
        self.shared = shared
        self.pool = shared.pools[step]
        self.initial = shared.initial

    def prepare(self, state):
        # D1 consumes a different eager Prefill each time. D2 always consumes
        # the same D1 output addresses and must not copy the expanded Beam state.
        if state.step == 1:
            if not self.initial:
                self.initial = {
                    name: (torch.empty_like(conv), torch.empty_like(matrix))
                    for name, (conv, matrix) in state.gdn.items()
                }
            for name, (conv, matrix) in self.initial.items():
                a, b = state.gdn[name]
                conv.copy_(a)
                matrix.copy_(b)
            state.gdn = dict(self.initial)

    @contextmanager
    def capture(self, state, stream):
        with ExitStack() as segment:

            def begin():
                graph = torch.npu.NPUGraph()
                self.graphs.append(graph)
                segment.enter_context(torch.npu.graph(graph, pool=self.pool, stream=stream))

            def split(name, query, keys, values, scale):
                # Keep both sides of each graph break alive. The GQA output
                # buffer is filled on every replay before the next segment.
                segment.close()
                output = torch.zeros_like(query, memory_format=torch.contiguous_format)
                self.attention.append((name, query, keys, values, scale, output))
                begin()
                return output

            begin()
            state.split_attention = split
            state.shared_output = self.shared if state.step == 1 else None
            try:
                yield
            finally:
                state.shared_output = None
                state.split_attention = None
        if len(self.attention) != state.expected_layers[2]:
            raise RuntimeError("Missing variable-length GQA boundaries")

    @staticmethod
    def snapshot(state):
        # Do not retain an eager request's prefix in the long-lived graph.
        return state.snapshot(include_prefix=False)

    def replay_into(self, state, history):
        # Execute the unchanged FP32 softmax and reductions at the true length.
        prefix = state.prefix_kv
        for graph, boundary in zip(self.graphs[:-1], self.attention, strict=True):
            graph.replay()
            name, query, keys, values, scale, output = boundary
            pk, pv = prefix[name]
            if self.shared is not None and state.total_rows < query.size(0):
                rows = state.total_rows
                # Padded rows are independent beams, never ancestors. Keep
                # the original FP32 BMM geometry for every live query.
                query, keys, values = query[:rows], keys[:rows], values[:rows]
                output = output[:rows]
            output.copy_(reference_decode(query, pk, pv, keys, values, scale))
        self.graphs[-1].replay()
        state.restore(history)
        state.prefix_kv = prefix

    def reset(self):
        with ExitStack() as reset:
            for graph in self.graphs:
                reset.callback(graph.reset)
