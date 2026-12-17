"""Reference checks for the packed CSA2 indexer and compact KV gradient."""

from types import SimpleNamespace

import pytest
import torch

from megatron.core.transformer.experimental_attention_variant.csa_utils.csa2_native import (
    ChunkedDenseLoss,
    ChunkedScores,
)
from megatron.core.transformer.experimental_attention_variant.dsa import compute_dsa_indexer_loss


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires accelerator")
def test_chunked_indexer_gradients():
    # Cross a 256-row tile boundary and use a non-power-of-two key count.
    torch.manual_seed(17)
    n, k = 259, 127
    q = torch.randn(n, 32, 128, device="cuda", requires_grad=True)
    key = torch.randn(k, 128, device="cuda", requires_grad=True)
    weights = torch.randn(n, 32, device="cuda", requires_grad=True)
    scores = ChunkedScores.apply(q, key, weights)
    expected = (torch.einsum("thd,kd->thk", q, key).relu() * weights[..., None]).sum(1)
    upstream = torch.randn_like(scores) * 1e-4
    torch.testing.assert_close(scores, expected, atol=1e-4, rtol=1e-4)
    params = q, key, weights
    actual_grads = torch.autograd.grad(scores, params, upstream)
    expected_grads = torch.autograd.grad(expected, params, upstream)
    for actual, ref in zip(actual_grads, expected_grads):
        torch.testing.assert_close(actual, ref, atol=1e-5, rtol=1e-4)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires accelerator")
def test_chunked_dense_loss_masked_rows():
    torch.manual_seed(19)
    n, k = 12, 128
    q = torch.randn(n, 1, 64, 512, dtype=torch.bfloat16, device="cuda")
    key = torch.randn(k, 1, 512, dtype=torch.bfloat16, device="cuda")
    scores = torch.randn(n, k, device="cuda")
    scores[0] = -torch.inf
    scores[:, ::7] = -torch.inf
    scores.requires_grad_()
    idx = scores.topk(8).indices.int()
    valid = torch.arange(n, device="cuda") != 1
    lse = torch.randn(1, 64, n, device="cuda")
    lse[:, :, 2] = 150.0
    pg = SimpleNamespace(tp=SimpleNamespace(size=lambda: 1))
    scale = 512**-0.5
    actual = ChunkedDenseLoss.apply(scores, idx, q, key, valid, lse, scale, 0.01, pg)
    ref = compute_dsa_indexer_loss(
        scores.clone()[None],
        idx[None],
        q,
        key.unsqueeze(2).expand(-1, -1, 64, -1),
        scale,
        0.01,
        False,
        pg,
        mask=torch.zeros_like(scores).masked_fill(scores.isneginf(), -torch.inf),
        query_valid_rows=valid,
        calculate_per_token_loss=True,
        non_compressed_lse=lse,
    )
    torch.testing.assert_close(actual, ref, atol=1e-5, rtol=1e-4)
    (grad,) = torch.autograd.grad(actual, scores)
    (expected,) = torch.autograd.grad(ref, scores)
    torch.testing.assert_close(grad, expected, atol=1e-5, rtol=1e-4)
    assert not torch.count_nonzero(grad[:2])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires accelerator")
def test_native_sparse_backward_repeated_keys():
    from megatron.core.ops.attention.csa.sparse_backward import fused_native_backward

    torch.manual_seed(41)
    q = torch.randn(8, 64, 512, device="cuda", dtype=torch.bfloat16)
    kv = torch.randn(10, 512, device="cuda", dtype=q.dtype)
    dout = torch.randn_like(q)
    sink = torch.randn(64, device="cuda")
    ids = torch.randint(0, 10, (8, 32), dtype=torch.int32, device="cuda")
    ids[:, ::5] = -1
    lengths = torch.arange(8, dtype=torch.int32, device="cuda") * 4
    scale = 512**-0.5
    outputs = fused_native_backward(q, kv, None, dout, None, sink, ids, scale, lengths)
    q_ref, kv_ref, sink_ref = (t.float().detach().requires_grad_() for t in (q, kv, sink))
    selected = kv_ref[ids.clamp_min(0).long()]
    dots = torch.bmm(q_ref, selected.transpose(1, 2)) * scale
    valid = (ids >= 0) & (torch.arange(32, device="cuda") < lengths[:, None])
    dots = dots.masked_fill(~valid[:, None, :], -torch.inf)
    logits = torch.cat([dots, sink_ref[None, :, None].expand(8, -1, 1)], -1)
    out = torch.bmm(logits.softmax(-1)[..., :-1], selected)
    expected = torch.autograd.grad(out, (q_ref, kv_ref, sink_ref), dout.float())
    for value, ref in zip(outputs, expected):
        target = ref.to(value.dtype).float()
        assert (value.float() - target).norm() < 0.002 * target.norm().clamp_min(1e-12)
