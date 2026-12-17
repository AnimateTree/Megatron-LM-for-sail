"""Replay the Triton SBHD path. Unordered sparse scatter is tested separately."""

from types import SimpleNamespace

import pytest
import torch

from megatron.core.ops.attention.csa import v900_sparse
from megatron.core.transformer.experimental_attention_variant import csa2
from megatron.core.transformer.experimental_attention_variant.csa_utils.csa2_indexer import (
    prepare_csa2_indexer_inputs,
)
from tests.unit_tests.determinism.kernels.harness import assert_replays_bit_exact, seeded

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU/Triton required")
SCALE = 512**-0.5


def random(*shape):
    return torch.randn(*shape, device="cuda", dtype=torch.bfloat16, requires_grad=True)


def close(left, right):
    assert torch.isfinite(left).all()
    error = (left.float() - right.float()).norm() / right.float().norm().clamp_min(1.0e-12)
    assert error < 0.003, float(error)


@pytest.mark.parametrize("split_backward", ["0", "1"])
def test_attention_disjoint_replay(monkeypatch, split_backward):
    monkeypatch.setenv("V41_ATTN_BWD", split_backward)
    seeded()
    rows = 13
    ids = torch.arange(rows * 17, device="cuda", dtype=torch.int32).reshape(1, rows, 17)
    ids[0, 0, :] = -1
    q, kv = random(rows, 1, 64, 512), random(rows * 17, 1, 512)
    sink = torch.randn(64, device="cuda", requires_grad=True)

    def run(q, kv, sink):
        return v900_sparse.sparse_attn(q, kv, sink, ids, SCALE)[0]

    assert_replays_bit_exact(run, (q, kv, sink), what="V900 sparse attention disjoint keys")


def test_sparse_loss_disjoint_replay():
    seeded()
    t = 9
    ids = torch.arange(t, device="cuda", dtype=torch.int32).view(1, t, 1)
    teacher = random(t, 1, 64, 512).detach()
    kv = random(t, 1, 512).detach()
    sink = torch.randn(64, device="cuda")
    window = torch.full_like(ids, -1)
    x = (random(t, 1, 32, 128), random(t, 1, 128), random(t, 1, 32))
    # One non-empty two-key row and no dK collisions across rows.
    ids = torch.full((1, t, 2), -1, dtype=torch.int32, device="cuda")
    ids[0, -1] = torch.tensor([0, 1], device="cuda")

    def run(iq, ik, w):
        inputs = prepare_csa2_indexer_inputs(iq, ik, w, 1)
        return v900_sparse.sparse_loss(
            inputs, teacher, kv, kv, sink, window, ids, SCALE, 0.01, False
        )

    assert_replays_bit_exact(run, x, what="V900 sparse KL disjoint keys")


@pytest.mark.parametrize("per_token", [False, True])
@pytest.mark.parametrize("extreme_sink", [False, True])
@pytest.mark.parametrize("split_backward", ["0", "1"])
def test_shared_keys_and_masked_rows(per_token, extreme_sink, monkeypatch, split_backward):
    monkeypatch.setenv("V41_ATTN_BWD", split_backward)
    seeded()
    t = 67
    ratio = 2
    q = random(t, 1, 64, 512)
    local, global_kv = random(t, 1, 512), random(t // ratio, 1, 512)
    sink = torch.randn(64, device="cuda")
    if extreme_sink:
        sink += 180.0
    sink.requires_grad_()
    row = torch.arange(t, device="cuda", dtype=torch.int32)[:, None]
    window = (row - torch.arange(9, device="cuda", dtype=torch.int32)).clamp_min(-1)[None, :, :]
    slots = torch.arange(31, device="cuda", dtype=torch.int32).expand(t, -1)
    topk = torch.where(slots < (row + 1) // ratio, slots, -1)[None, :, :].contiguous()
    # Both window and global slots are invalid for the first row. All its mass goes to sink.
    window[:, 0, :] = -1
    ids = torch.cat((window, torch.where(topk >= 0, topk + t, -1)), dim=2)
    kv = torch.cat((local, global_kv), dim=0)
    ref = csa2.unfused_compressed_sparse_attn(q, kv.float(), sink, ids, SCALE)
    out, lse = v900_sparse.sparse_attn(q, kv, sink, ids, SCALE)
    assert not lse.requires_grad and torch.count_nonzero(out[0]) == 0
    upstream = torch.randn_like(out)
    close(out, ref)
    leaves = (q, local, global_kv, sink)
    grad0 = torch.autograd.grad(ref, leaves, upstream, retain_graph=True)
    grad1 = torch.autograd.grad(out, leaves, upstream)
    for a, b in zip(grad1, grad0):
        close(a, b)
    iq, ik, w = random(t, 1, 32, 128), random(t // ratio, 1, 128), random(t, 1, 32)
    score = torch.einsum("sbhd,tbd->bsht", iq.float(), ik.float()).relu()
    score = (score * w.float().permute(1, 0, 2).unsqueeze(-1) / 64.0).sum(2)
    base = csa2._compute_unfused_csa_non_compressed_lse(q, local, sink, window, SCALE)
    pg = SimpleNamespace(tp=SimpleNamespace(size=lambda: 1))
    expected = csa2.compute_dsa_indexer_loss(
        score.clone(),
        topk,
        q.detach(),
        global_kv.detach().unsqueeze(2).expand(-1, -1, 64, -1),
        SCALE,
        0.01,
        True,
        pg,
        mask=torch.zeros_like(score),
        non_compressed_lse=base,
        calculate_per_token_loss=per_token,
    )
    gradients = torch.autograd.grad(3.125 * expected, (iq, ik, w))
    for denom in (None, lse):
        inputs = prepare_csa2_indexer_inputs(iq, ik, w, ratio)
        loss = v900_sparse.sparse_loss(
            inputs, q, local, global_kv, sink, window, topk, SCALE, 0.01, per_token, denom
        )
        torch.testing.assert_close(loss, expected, rtol=1.0e-4, atol=1.0e-7)
        grads = torch.autograd.grad(3.125 * loss, (iq, ik, w, *leaves), allow_unused=True)
        for a, b in zip(grads[:3], gradients):
            close(a, b)
        assert all(z is None for z in grads[3:])
