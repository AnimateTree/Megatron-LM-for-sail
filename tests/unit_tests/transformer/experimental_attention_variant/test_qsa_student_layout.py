# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""The layout student must score the same selected blocks, including ragged rows."""

import math
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from megatron.core.transformer.experimental_attention_variant import qsa


@pytest.mark.parametrize("batch,rows,count,k", [(2, 13, 16, 8), (1, 7, 5, 5), (2, 9, 73, 8)])
def test_student_scores(batch, rows, count, k):
    gen = torch.Generator().manual_seed(7)
    q = torch.randn(rows, batch, 4, 32, generator=gen).transpose(0, 1).requires_grad_()
    keys = torch.randn(count, batch, 32, generator=gen).transpose(0, 1).requires_grad_()
    blocks = torch.randint(count, (batch, rows, k), generator=gen)
    blocks[:, 0] = 0
    weights = torch.randn(batch, rows, k, generator=gen)
    weights[:, 0] = 0
    got = qsa._selected_student_scores(q, keys, blocks)
    selected = keys[torch.arange(batch)[:, None, None], blocks]
    expected = torch.einsum("bchd,bckd->bchk", q, selected).relu().sum(2) / math.sqrt(32)
    torch.testing.assert_close(got, expected)
    actual = torch.autograd.grad(got, (q, keys), weights)
    reference = torch.autograd.grad(expected, (q, keys), weights)
    for a, b in zip(actual, reference):
        torch.testing.assert_close(a, b)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires accelerator")
@pytest.mark.parametrize("deterministic", [False, True])
def test_layout_student_loss(monkeypatch, deterministic):
    """Exercise the real chunk loop, masked rows, a short tail and both dispatch paths."""
    monkeypatch.setenv("MCORE_QSA_SPARSE_BACKEND", "triton")
    gen = torch.Generator(device="cuda").manual_seed(1234)
    args = dict(device="cuda", generator=gen, dtype=torch.bfloat16, requires_grad=True)
    q = torch.randn(515, 1, 4, 128, **args)
    keys = torch.randn(128, 1, 128, **args)
    scores = torch.rand(1, 515, 128, device="cuda", generator=gen)
    positions = torch.arange(515, device="cuda") // 4
    visible = torch.arange(128, device="cuda") < positions[:, None]
    values, order = scores.masked_fill(~visible, -1).topk(96)
    picked = values >= 0
    order.masked_fill_(~picked, 0)
    targets = torch.nn.functional.normalize(values.relu(), p=1, dim=-1)
    selection = qsa.QSASelection(q, keys, order, picked, positions)
    attn = SimpleNamespace(
        config=SimpleNamespace(
            qsa_attn_backend=None, qsa_use_sparse_attention=True, qsa_indexer_loss_chunk=256
        ),
        indexer=SimpleNamespace(compress_ratio=4),
        _indexer_main_qk=None,
        _indexer_teacher_qk=lambda *args: (None, None),
        _indexer_targets=lambda *args: targets,
    )

    def run(impl):
        attn.config.qsa_indexer_loss_impl = impl
        loss = qsa.QSASelfAttention._compute_indexer_loss(attn, None, None, selection, 0.01)
        return loss, torch.autograd.grad(loss, (q, keys))

    # Mock only the dispatch predicate. The phase scatter itself uses atomics.
    with patch.object(torch, "are_deterministic_algorithms_enabled", return_value=deterministic):
        with patch.object(
            qsa, "_selected_student_scores", wraps=qsa._selected_student_scores
        ) as op:
            ref_loss, ref_grads = run("reference")
            assert op.call_count == 0
            loss, grads = run("layout")
            assert op.call_count == (0 if deterministic else 3)
    torch.testing.assert_close(loss, ref_loss, rtol=1e-6, atol=0)
    for got, expected in zip(grads, ref_grads):
        diff = (got.float() - expected.float()).norm()
        assert diff <= 1e-4 * expected.float().norm()
