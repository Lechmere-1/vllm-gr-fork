# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Length-independent Decode segments for cold Qwen3.5 Dense requests."""

from contextlib import ExitStack, contextmanager

import torch

from .beam_state import reference_decode


class SplitDecode:
    """One fixed-width Decode step. Only GQA reads the variable-length prefix."""

    def __init__(self):
        self.initial = {}
        self.graphs = []
        self.attention = []

    def prepare(self, state):
        # D1 consumes a different eager Prefill each time. D2 always consumes
        # the same D1 output addresses and must not copy the expanded Beam state.
        if state.step == 1:
            bank = getattr(state, "bucket_outputs", None)
            if not self.initial and bank is not None:
                # Warmup owns the shared addresses. All startup buckets
                # overwrite them before D1. Eager inputs still require a copy.
                self.initial = dict(bank.gdn)
            if not self.initial:
                self.initial = {
                    name: (torch.empty_like(conv), torch.empty_like(matrix))
                    for name, (conv, matrix) in state.gdn.items()
                }
            for name, (conv, matrix) in self.initial.items():
                a, b = state.gdn[name]
                if a is not conv or b is not matrix:
                    conv.copy_(a)
                    matrix.copy_(b)
            state.gdn = dict(self.initial)

    @contextmanager
    def capture(self, state, stream):
        with ExitStack() as segment:

            def begin():
                graph = torch.npu.NPUGraph()
                self.graphs.append(graph)
                segment.enter_context(torch.npu.graph(graph, stream=stream))

            def split(name, query, keys, values, scale):
                # Keep both sides of each graph break alive. The GQA output
                # buffer is filled on every replay before the next segment.
                segment.close()
                output = torch.empty_like(query, memory_format=torch.contiguous_format)
                self.attention.append((name, query, keys, values, scale, output))
                begin()
                return output

            begin()
            state.split_attention = split
            try:
                yield
            finally:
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
            output.copy_(reference_decode(query, pk, pv, keys, values, scale))
        self.graphs[-1].replay()
        state.restore(history)
        state.prefix_kv = prefix

    def reset(self):
        with ExitStack() as reset:
            for graph in self.graphs:
                reset.callback(graph.reset)
