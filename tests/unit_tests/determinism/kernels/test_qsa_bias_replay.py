# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Replay the QSA bias adapter."""

from types import SimpleNamespace

import pytest
import torch

pytest.importorskip("triton")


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

    inputs = q, key, val
    assert_replays_bit_exact(run, inputs, what="QSA bias sparse attention")
