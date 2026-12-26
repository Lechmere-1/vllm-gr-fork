# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project


from __future__ import annotations

import pytest
import torch


def _cpu_reference(
    qkv: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    cache: torch.Tensor,
    positions: torch.Tensor,
    q_size: int,
    kv_size: int,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    q, k, v = qkv.cpu().split([q_size, kv_size, kv_size], dim=-1)
    cos, sin = cache.cpu().index_select(0, positions.cpu()).float().chunk(2, dim=-1)
    cos, sin = cos.unsqueeze(1), sin.unsqueeze(1)

    def transform(x: torch.Tensor, weight: torch.Tensor, width: int) -> torch.Tensor:
        heads = x.reshape(x.shape[0], width // 128, 128).float()
        normalized = (
            heads * (heads.square().mean(-1, keepdim=True) + eps).rsqrt() * weight.cpu().float()
        ).to(qkv.dtype)
        left, right = normalized.float().chunk(2, dim=-1)
        return (
            torch.cat((left * cos - right * sin, right * cos + left * sin), dim=-1)
            .to(qkv.dtype)
            .reshape(x.shape)
        )

    return transform(q, q_weight, q_size), transform(k, k_weight, kv_size), v


@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.cpu_test  # type: ignore[misc]
def test_fused_qkv_fake_contract() -> None:
    from torch._subclasses.fake_tensor import FakeTensorMode

    import vllm_gr.platforms.npu.qkv_fusion  # noqa: F401 - registers the fake implementation

    with FakeTensorMode():
        qkv = torch.empty((64, 4096), dtype=torch.bfloat16)
        q_weight = torch.empty((128,), dtype=qkv.dtype)
        k_weight = torch.empty_like(q_weight)
        cache = torch.empty((1024, 128), dtype=qkv.dtype)
        positions = torch.empty((64,), dtype=torch.long)
        q, k, v = torch.ops.vllm.gr_ascend_qkv_rmsnorm_rope(
            qkv, q_weight, k_weight, cache, positions, 2048, 1024, 1e-6
        )
        assert (q.shape, k.shape, v.shape) == (
            torch.Size([64, 2048]),
            torch.Size([64, 1024]),
            torch.Size([64, 1024]),
        )
        assert q.dtype == k.dtype == v.dtype == qkv.dtype
        assert q.device == k.device == v.device == qkv.device


@pytest.mark.l2  # type: ignore[misc]
@pytest.mark.npu_test  # type: ignore[misc]
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])  # type: ignore[misc]
@pytest.mark.parametrize("tokens", [1, 64, 514, 640])  # type: ignore[misc]
def test_fused_qkv_one_rec_geometry(dtype: torch.dtype, tokens: int) -> None:
    import torch_npu

    import vllm_gr.platforms.npu.qkv_fusion  # noqa: F401 - registers the real NPU operator
    from vllm_gr.platforms.npu.soc import ASCEND_950_SOC

    if not torch.npu.is_available():
        pytest.skip("NPU required")
    torch.manual_seed(0)
    device = torch.device("npu")
    q_size, kv_size, eps = 2048, 1024, 1e-6
    qkv = torch.randn((tokens, q_size + 2 * kv_size), dtype=dtype, device=device)
    q_weight = torch.randn((128,), dtype=dtype, device=device)
    k_weight = torch.randn_like(q_weight)
    # Actual RoPE-style cache, not random independent cos/sin values.
    phase = torch.randn((1024, 64), dtype=torch.float32)
    cache = torch.cat((phase.cos(), phase.sin()), dim=-1).to(device=device, dtype=dtype)
    positions = torch.randint(0, cache.shape[0], (tokens,), dtype=torch.long, device=device)
    fused = torch.ops.vllm.gr_ascend_qkv_rmsnorm_rope(
        qkv, q_weight, k_weight, cache, positions, q_size, kv_size, eps
    )
    q, k, v = qkv.split([q_size, kv_size, kv_size], dim=-1)
    q = torch_npu.npu_rms_norm(q.view(tokens, 16, 128), q_weight, eps)[0].view(q.shape)
    k = torch_npu.npu_rms_norm(k.view(tokens, 8, 128), k_weight, eps)[0].view(k.shape)
    q_ref, k_ref = torch_npu.npu_mrope(
        positions,
        q.contiguous(),
        k.contiguous(),
        cache,
        128,
        mrope_section=[0, 0, 0],
        rotary_mode="half",
        cache_mode="default",
    )
    torch.npu.synchronize()
    cpu = _cpu_reference(qkv, q_weight, k_weight, cache, positions, q_size, kv_size, eps)

    # Upstream A2 BF16 fused-kernel oracle uses atol=.05, rtol=.005.
    # FP16 has eight times smaller machine epsilon; tighten proportionally.
    tolerance_scale = torch.finfo(dtype).eps / torch.finfo(torch.bfloat16).eps
    tolerance = {"atol": 0.05 * tolerance_scale, "rtol": 0.005 * tolerance_scale}
    exact = dtype == torch.float16 or torch.npu.get_soc_version() == ASCEND_950_SOC
    for actual, native, reference in zip(fused[:2], (q_ref, k_ref), cpu[:2]):
        assert actual.dtype == dtype and actual.shape == native.shape
        if exact:
            torch.testing.assert_close(actual, native, atol=0, rtol=0)
        else:
            torch.testing.assert_close(actual.float(), native.float(), **tolerance)
        torch.testing.assert_close(actual.float().cpu(), reference.float(), **tolerance)
    torch.testing.assert_close(fused[2], v, atol=0, rtol=0)


@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.npu_test  # type: ignore[misc]
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])  # type: ignore[misc]
def test_qkv_pattern_matches_observed_npugraph_ex_chain(
    dtype: torch.dtype, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The actual vendor post-grad artifact uses npu_rms_norm getitem(0),
    # two reshapes per branch, npu_mrope default NeoX, and downstream
    # attention-head reshapes. These are the observed operator targets.
    import sys

    import torch_npu  # register actual meta schemas, no NPU allocation
    from torch._inductor.pattern_matcher import PatternMatcherPass
    from torch._subclasses.fake_tensor import FakeTensorMode

    from vllm_gr.platforms.npu.qkv_fusion import (
        QkNormRopeFusionPass,
        _trace_qkv_pattern,
        apply_qkv_patterns,
        register_qkv_pattern,
    )

    del torch_npu

    def emitted(
        qkv: torch.Tensor,
        q_weight: torch.Tensor,
        k_weight: torch.Tensor,
        cache: torch.Tensor,
        positions: torch.Tensor,
        *,
        neox: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        tokens = qkv.shape[0]
        q, k, v = qkv.split([2048, 1024, 1024], dim=-1)
        q_norm = torch.ops.npu.npu_rms_norm.default(q.view(tokens, -1, 128), q_weight.detach())[
            0
        ].reshape(tokens, 2048)
        k_norm = torch.ops.npu.npu_rms_norm.default(k.view(tokens, -1, 128), k_weight.detach())[
            0
        ].reshape(tokens, 1024)
        if neox:
            q_out, k_out = torch.ops.npu.npu_mrope.default(
                positions,
                q_norm.reshape(tokens, -1),
                k_norm.reshape(tokens, -1),
                cache,
                128,
                mrope_section=[0, 0, 0],
            )
        else:
            q_out, k_out = torch.ops.npu.npu_mrope.default(
                positions,
                q_norm.reshape(tokens, -1),
                k_norm.reshape(tokens, -1),
                cache,
                128,
                mrope_section=[0, 0, 0],
                rotary_mode="interleaved",
            )
        return q_out.reshape(-1, 16, 128), k_out.reshape(-1, 8, 128), v.reshape(-1, 8, 128)

    with FakeTensorMode():
        patterns = PatternMatcherPass(pass_name="test_gr_ascend_qk_norm_rope")
        register_qkv_pattern(patterns, 2048, 1024, 1e-6, dtype, torch.device("cpu"))
        inputs = [
            torch.empty((7, 4096), dtype=dtype),
            torch.empty((128,), dtype=dtype),
            torch.empty((128,), dtype=dtype),
            torch.empty((1024, 128), dtype=dtype),
            torch.empty((7,), dtype=torch.long),
        ]
        gm = _trace_qkv_pattern(lambda *args: emitted(*args), inputs)
        assert apply_qkv_patterns(patterns, gm.graph) == 1
        gm.graph.lint()
        targets = [node.target for node in gm.graph.nodes]
        assert targets.count(torch.ops.vllm.gr_ascend_qkv_rmsnorm_rope.default) == 1
        assert torch.ops.npu.npu_rms_norm.default not in targets
        assert torch.ops.npu.npu_mrope.default not in targets

        def interleaved(*args: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            return emitted(*args, neox=False)

        # Missing Ascend Triton is only fatal when the real FX graph matches.
        fusion = object.__new__(QkNormRopeFusionPass)
        fusion.patterns = patterns
        monkeypatch.setitem(sys.modules, "vllm_gr.platforms.npu.ops.qkv_kernel", None)

        other = _trace_qkv_pattern(interleaved, inputs)
        fusion(other.graph)
        assert fusion.matched_count == 0

        matched = _trace_qkv_pattern(lambda *args: emitted(*args), inputs)
        with pytest.raises(RuntimeError, match="Ascend QKV fusion requires Triton-Ascend"):
            fusion(matched.graph)
        assert fusion.matched_count == 1
