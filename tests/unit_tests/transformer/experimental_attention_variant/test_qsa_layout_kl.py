# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Verify the opt-in BSHD loss, including empty rows and the backward dispatch."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from megatron.core.transformer.experimental_attention_variant import qsa


class _Attention:
    _compute_indexer_loss = qsa.QSASelfAttention._compute_indexer_loss
    _indexer_targets = qsa.QSASelfAttention._indexer_targets
    _indexer_targets_chunked = qsa.QSASelfAttention._indexer_targets_chunked
    _indexer_main_qk = None
    indexer = SimpleNamespace(compress_ratio=4)
    hidden_size_per_attention_head = 256

    def __init__(self) -> None:
        self.pg_collection = SimpleNamespace(tp=None)
        self.config = SimpleNamespace(
            qsa_attn_backend=None,
            qsa_use_sparse_attention=True,
            qsa_indexer_loss_chunk=256,
            qsa_indexer_loss_impl="layout",
        )


def test_teacher_scores_are_consumed_once():
    scores = torch.empty(4, dtype=torch.bfloat16)
    cache = qsa.TeacherScores(scores)
    assert cache.take() is scores
    assert cache.data is None
    assert cache.take() is None


def test_layout_student_gate():
    attn = _Attention()
    attn._layout_student = object()
    device = torch.device("meta")
    q = SimpleNamespace(is_cuda=True, device=device, dtype=torch.bfloat16, shape=(4096, 1, 4, 128))
    keys = torch.empty(1024, 1, 128, dtype=torch.bfloat16, device=device)
    order = torch.empty(1, 4096, 512, dtype=torch.long, device=device)
    sel = qsa.QSASelection(q, keys, order, order.bool(), None)
    with (
        patch.object(torch, "are_deterministic_algorithms_enabled", return_value=False),
        patch.object(torch.cuda, "is_current_stream_capturing", return_value=False) as capturing,
    ):
        assert qsa._layout_student_enabled(attn, sel, 256)
        assert not qsa._layout_student_enabled(attn, sel, 128)
        assert not qsa._layout_student_enabled(attn, sel._replace(block_keys=keys[:-1]), 256)
        assert not qsa._layout_student_enabled(attn, sel._replace(block_offsets=object()), 256)
        capturing.return_value = True
        assert not qsa._layout_student_enabled(attn, sel, 256)


def test_layout_teacher_gate(monkeypatch):
    attn = _Attention()
    attn._layout_teacher = object()
    q = SimpleNamespace(
        is_cuda=True, device=torch.device("meta"), dtype=torch.bfloat16, shape=(1, 4096, 16, 256)
    )
    k = SimpleNamespace(device=q.device, dtype=torch.bfloat16, shape=(1, 4096, 2, 256))
    order = torch.empty(1, 4096, 512, dtype=torch.long, device="meta")
    sel = qsa.QSASelection(None, None, order, order.bool(), None)

    def enabled(selection=sel, impl="layout"):
        return qsa._layout_teacher_enabled(attn, q, k, selection, impl)

    with patch.object(torch, "are_deterministic_algorithms_enabled", return_value=False):
        assert enabled()
        assert not enabled(impl="reference")
        assert not enabled(sel._replace(q_positions=object()))
        assert not enabled(sel._replace(token_offsets=object()))
        assert not enabled(sel._replace(order=order[:, :256]))
        assert not enabled(sel._replace(order=order[:, :, :64], picked=sel.picked[:, :, :64]))
        assert not enabled(sel._replace(picked=order))
        k.device = torch.device("cpu")
        assert not enabled()
        k.device = q.device
        attn.pg_collection.tp = SimpleNamespace(size=lambda: 2)
        assert not enabled()
        attn.pg_collection.tp = None
        monkeypatch.delenv("MCORE_QSA_SPARSE_BACKEND", raising=False)
        qsa._bind_layout_kl(attn)
        assert not enabled()
    with patch.object(torch, "are_deterministic_algorithms_enabled", return_value=True):
        attn._layout_teacher = object()
        assert not enabled()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires an accelerator")
def test_layout_kl_gradients(monkeypatch):
    """Compare the complete teacher and student against the current BF16 layout implementation."""
    from megatron.core.ops.attention.qsa import indexer_loss as qsa_layout_kl

    gen = torch.Generator(device="cuda").manual_seed(123)
    kwargs = dict(device="cuda", generator=gen, dtype=torch.bfloat16)
    q = torch.randn(4096, 1, 4, 128, **kwargs).requires_grad_()
    k = torch.randn(1024, 1, 128, **kwargs).requires_grad_()
    query = torch.randn(1, 4096, 16, 256, **kwargs)
    key = torch.randn(1, 4096, 2, 256, **kwargs)
    own = (torch.arange(4096, device="cuda") + 1) // 4
    attn = _Attention()
    order, picked = qsa.QSAIndexer._streaming_topk(attn.indexer, q, k, own, 1024, 512)
    picked[:, 91] = False
    sel = qsa.QSASelection(q, k, order, picked, own)
    with torch.no_grad():
        selected = qsa_layout_kl.student(q, k, order, picked)
        assert not selected.masked_select(~picked[0, :, :, None]).count_nonzero()

    def stash_main_qk():
        from megatron.core.ops.attention.qsa.kernels import forward as bias_forward

        monkeypatch.setenv("MCORE_QSA_SPARSE_BACKEND", "triton")
        attn.training = True
        attn.config.qsa_indexer_loss_coeff = 0.01
        attn.config.attention_output_gate = False
        attn.pg_collection.cp = None
        attn.indexer = SimpleNamespace(
            compress_ratio=4,
            select=lambda *a, **kw: sel._replace(attn_block_offsets=torch.zeros_like(own)),
        )
        attn._indexer_teacher_reuses_main_qk = lambda: False
        attn._rope_qk = lambda q, k, *args: (q, k)
        attn.linear_proj = lambda x: (x, None)
        attn.get_query_key_value_tensors = lambda *a, **kw: (
            query.transpose(0, 1).requires_grad_(),
            key.transpose(0, 1).requires_grad_(),
            key.transpose(0, 1),
        )
        with patch.object(bias_forward, "try_bias_attention", return_value=query):
            qsa.QSASelfAttention._sparse_forward(attn, None, None, None)
        for cached, original in zip(attn._indexer_main_qk, (query, key)):
            assert not cached.requires_grad
            assert cached.data_ptr() == original.data_ptr()

    def run(mode):
        monkeypatch.setenv("MCORE_QSA_SPARSE_BACKEND", "triton")
        qsa._bind_layout_kl(attn)
        if mode == "off":
            # Keep the same block-gather backward for the reference comparison.
            attn._layout_teacher = attn._layout_student = None
        target = attn._indexer_targets(query, key, sel, "layout")
        if mode == "both":
            stash_main_qk()
        loss = attn._compute_indexer_loss(None, None, sel, 0.01)
        assert attn._indexer_main_qk is None
        return target, loss, *torch.autograd.grad(loss, (q, k))

    attn._indexer_teacher_qk = lambda *args: (query, key)
    ref = run("off")
    with patch.object(qsa_layout_kl, "teacher", wraps=qsa_layout_kl.teacher) as teacher:
        with patch.object(qsa_layout_kl, "student", wraps=qsa_layout_kl.student) as student:
            with patch.object(attn, "_indexer_teacher_qk", side_effect=AssertionError):
                got = run("both")
            assert teacher.call_count == 2 and student.call_count == 1
            assert student.call_args.kwargs["causal"] is True
    assert all(torch.isfinite(x).all() for x in (*got, *ref))
    assert not got[0].masked_select(~picked).count_nonzero()
    assert not got[2][91].count_nonzero()
    torch.testing.assert_close(got[0], ref[0], rtol=0, atol=1e-6)
    torch.testing.assert_close(got[1], ref[1], rtol=1e-6, atol=0)
    for actual, expected in zip(got[2:], ref[2:]):
        err = (actual.float() - expected.float()).norm()
        assert err <= 1e-4 * expected.float().norm()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires an accelerator")
def test_layout_direct_calls_reject_invalid_inputs():
    """Reject undersized selection buffers and short queries before launching a kernel."""
    from megatron.core.ops.attention.qsa import indexer_loss as qsa_layout_kl

    opts = dict(device="cuda", dtype=torch.bfloat16)
    q = torch.empty(1, 4096, 16, 256, **opts)
    k = torch.empty(1, 4096, 2, 256, **opts)
    order = torch.empty(1, 4096, 512, device="cuda", dtype=torch.long)
    picked = torch.empty_like(order, dtype=torch.bool)
    with pytest.raises(ValueError, match="teacher"):
        qsa_layout_kl.teacher(q, k, order[..., :64], picked[..., :64])
    with pytest.raises(ValueError, match="teacher"):
        qsa_layout_kl.teacher(q, k, order, torch.empty_like(picked, device="cpu"))
    query = torch.empty(4096, 1, 4, 128, **opts)
    keys = torch.empty(1024, 1, 128, **opts)
    with pytest.raises(ValueError, match="student"):
        qsa_layout_kl.student(query[:-1], keys, order, picked)
    with pytest.raises(ValueError, match="student"):
        qsa_layout_kl.student(query, keys, order.int(), picked)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires an accelerator")
def test_layout_teacher_score_reuse(monkeypatch):
    """Run the bias producer, the loss and both backwards on the same sparse selection."""
    from megatron.core.ops.attention.qsa import indexer_loss as op
    from megatron.core.ops.attention.qsa.layout_inputs import TeacherScores

    if torch.are_deterministic_algorithms_enabled():
        pytest.skip("The causal plan is disabled in deterministic mode")
    monkeypatch.setenv("MCORE_QSA_SPARSE_BACKEND", "triton")
    gen = torch.Generator(device="cuda").manual_seed(41)

    def rand(*shape):
        return torch.randn(
            *shape, generator=gen, device="cuda", dtype=torch.bfloat16, requires_grad=True
        )

    query, key, value = rand(4096, 1, 16, 256), rand(4096, 1, 2, 256), rand(4096, 1, 2, 256)
    iq, ik = rand(4096, 1, 4, 128), rand(1024, 1, 128)
    own = (torch.arange(4096, device="cuda") + 1) // 4
    attn = _Attention()
    qsa._bind_layout_kl(attn)
    order, valid = qsa.QSAIndexer._streaming_topk(attn.indexer, iq, ik, own, 1024, 512)
    bases = torch.arange(1025, device="cuda", dtype=torch.int32) * 4
    selection = qsa.QSASelection(
        iq,
        ik,
        order,
        valid,
        own,
        attn_block_offsets=torch.zeros_like(own),
        attn_block_bases=bases,
        attn_block_ends=(bases + 4).clamp_max(4096),
    )
    attn.training = True
    attn.config.qsa_indexer_loss_coeff = 0.01
    attn.config.attention_output_gate = False
    attn.pg_collection.cp = None
    attn.indexer = SimpleNamespace(compress_ratio=4, select=lambda *a, **kw: selection)
    attn._indexer_teacher_reuses_main_qk = lambda: False
    attn._rope_qk = lambda q, k, *args: (q, k)
    attn.linear_proj = lambda x: (x, None)
    attn.get_query_key_value_tensors = lambda *a, **kw: (query, key, value)

    def run(cache):
        out, _, sel = qsa.QSASelfAttention._sparse_forward(
            attn, None, None, None, teacher_cache=cache
        )
        scores = cache.data if cache is not None else None
        if scores is not None:
            assert not scores.requires_grad
            original = op.teacher(
                query.detach().transpose(0, 1), key.detach().transpose(0, 1), order, valid
            )
            actual = op.teacher_from_scores(scores, order, valid)
            assert torch.equal(original.view(torch.int32), actual.view(torch.int32))
        loss = attn._compute_indexer_loss(None, None, sel, 0.01, teacher_cache=cache)
        assert attn._indexer_main_qk is None
        if cache is not None:
            assert cache.take() is None
        grads = torch.autograd.grad(
            (out, loss), (query, key, value, iq, ik), (torch.ones_like(out), None)
        )
        return scores is not None, (out, loss, *grads)

    _, ref = run(None)
    _, repeat = run(None)
    used, got = run(TeacherScores())
    assert used
    for a, b, c in zip(got, ref, repeat):
        assert torch.isfinite(a).all()
        assert torch.equal(
            b.contiguous().view(-1).view(torch.uint8), c.contiguous().view(-1).view(torch.uint8)
        )
        assert torch.equal(
            a.contiguous().view(-1).view(torch.uint8), b.contiguous().view(-1).view(torch.uint8)
        )
    with pytest.raises(ValueError, match="causal tiles"):
        op.teacher_from_scores(query, order, valid)
