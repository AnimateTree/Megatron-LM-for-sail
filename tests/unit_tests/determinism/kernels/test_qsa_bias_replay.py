# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Replay the QSA bias adapter and check the cached plan against the dynamic path."""

from types import SimpleNamespace

import pytest
import torch

pytest.importorskip("triton")

from megatron.core.ops.attention.qsa.kernels import backward as bw
from megatron.core.ops.attention.qsa.kernels import forward as fw
from tests.unit_tests.determinism.kernels.harness import assert_replays_bit_exact, seeded

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires an accelerator")


@pytest.mark.parametrize("tokens,heads,kv_heads,k", [(1024, 4, 1, 8), (4096, 16, 2, 512)])
def test_qsa_bias_replay(tokens, heads, kv_heads, k):
    """Verify skipped tiles and bitwise replay of sparse outputs and gradients."""
    seeded()
    opts = dict(device="cuda", dtype=torch.bfloat16, requires_grad=True)
    q = torch.randn(1, tokens, heads, 256, **opts)
    key = torch.randn(1, tokens, kv_heads, 256, **opts)
    val = torch.randn_like(key, requires_grad=True)
    own = (torch.arange(tokens, device="cuda") + 1) // 4
    ids = torch.arange(k, device=q.device).expand(tokens, k)
    ids = torch.cat((own[:, None], ids), dim=1).unsqueeze(0)
    counts = (own.clamp_max(k) + 1).unsqueeze(0)
    bases = torch.arange(tokens // 4 + 1, device=q.device, dtype=torch.int32) * 4
    selection = SimpleNamespace(
        token_offsets=None,
        attn_block_offsets=torch.zeros_like(own),
        attn_block_bases=bases,
        attn_block_ends=(bases + 4).clamp_max(tokens),
    )

    def run(q, key, val):
        return fw.try_bias_attention(q, key, val, selection, ids, counts, 0.0625, 4)

    if tokens == 4096 and not torch.are_deterministic_algorithms_enabled():
        from megatron.core.ops.attention.qsa.layout_inputs import TeacherScores

        def with_scores(q, key, val):
            cache = TeacherScores()
            out = fw.try_bias_attention(
                q, key, val, selection, ids, counts, 0.0625, 4, teacher_cache=cache
            )
            scores = cache.take()
            assert scores is not None and not scores.requires_grad
            assert cache.take() is None
            return out, scores

        assert_replays_bit_exact(
            with_scores, (q, key, val), backward=False, what="QSA packed teacher scores"
        )
    inputs = q, key, val
    grad = torch.randn_like(q)
    selection.token_offsets = torch.zeros_like(own)
    baseline = run(*inputs)
    refs = torch.autograd.grad(baseline, inputs, grad)
    selection.token_offsets = None
    from unittest.mock import patch

    with patch.object(bw, "_causal_plan", wraps=bw._causal_plan) as plan:
        out = run(*inputs)
        grads = torch.autograd.grad(out, inputs, grad)
        if not torch.are_deterministic_algorithms_enabled():
            plan.assert_called_once()
    for got, ref in zip((out, *grads), (baseline, *refs)):
        assert torch.isfinite(got).all()
        torch.testing.assert_close(got, ref, rtol=0, atol=0)
    assert_replays_bit_exact(run, inputs, what="QSA bias causal")


def test_qsa_bias4_complete_storage():
    """Every saved element, including unused upper tiles, has a defined value."""
    seeded()
    # The adapter retains a sentinel column in the underlying bitmap stride.
    bitmap = torch.randint(2, (4096, 1026), device="cuda", dtype=torch.uint8)
    sel = bitmap[:, :-1]
    base = torch.arange(4096, device="cuda", dtype=torch.int32) % 2
    bias = fw._build_bias4(sel, base).view(64, 64, 64, 64)
    bias = bias.transpose(1, 2).reshape(4096, 4096)
    pos = torch.arange(4096, device="cuda")
    blocks = base[:, None] + pos[None, :] // 4
    visible = (sel[pos[:, None], blocks] != 0) & (pos[:, None] >= pos[None, :])
    assert torch.equal(bias == 0, visible)
    assert torch.equal(torch.isneginf(bias), ~visible)
