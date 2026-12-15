# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Replay the optional QSA layout KL kernels on the complete BSHD shape."""

from functools import partial

import pytest
import torch

pytest.importorskip("triton")

from megatron.core.ops.attention.qsa import indexer_loss as qsa_layout_kl
from tests.unit_tests.determinism.kernels.harness import assert_replays_bit_exact, seeded


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires an accelerator")
def test_qsa_layout_kl_replay():
    """Invalid slots duplicate key zero. Valid ids must remain unique within each row."""
    seeded()
    opts = dict(device="cuda", dtype=torch.bfloat16)
    ids = torch.arange(512, device="cuda").expand(1, 4096, 512)
    picked = ids < ((torch.arange(4096, device="cuda") + 1) // 4)[None, :, None]
    order = ids.masked_fill(~picked, 0)
    query = torch.randn(1, 4096, 16, 256, **opts)
    key = torch.randn(1, 4096, 2, 256, **opts)
    assert_replays_bit_exact(
        qsa_layout_kl.teacher,
        (query, key, order, picked),
        backward=False,
        what="QSA layout teacher mass",
    )
    q = torch.randn(4096, 1, 4, 128, requires_grad=True, **opts)
    keys = torch.randn(1024, 1, 128, requires_grad=True, **opts)
    assert_replays_bit_exact(
        qsa_layout_kl.student, (q, keys, order, picked), what="QSA layout student dots"
    )
    assert_replays_bit_exact(
        partial(qsa_layout_kl.student, causal=True),
        (q, keys, order, picked),
        what="QSA causal student dKey",
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires an accelerator")
def test_causal_student_strided_backward(monkeypatch):
    """Include both boundary keys and repeated padding with nonzero upstream gradients."""
    seeded()
    opts = dict(device="cuda", dtype=torch.bfloat16)
    q = torch.randn(4096, 1, 4, 128, requires_grad=True, **opts)
    keys = torch.randn(1024, 1, 128, requires_grad=True, **opts)
    order = torch.zeros((1, 512, 4096), dtype=torch.long, device="cuda").transpose(1, 2)
    picked = torch.zeros_like(order, dtype=torch.bool)
    picked[:, 3:, 0] = True
    # Include the last live key of every query chunk.
    order[:, 255::256, 1] = torch.arange(63, 1024, 64, device="cuda")
    picked[:, 255::256, 1] = True
    grad = torch.randn(4096, 4, 512, **opts).transpose(1, 2).requires_grad_()
    launches = []
    grids = []

    class RecordLaunch:
        def __init__(self, name) -> None:
            self.name = name
            self.kernel = getattr(qsa_layout_kl, name)

        def __getitem__(self, grid):
            if self.name == "_chunk_dk_kernel":
                grids.append(grid)
            else:
                launches.append(self.name)
            return self.kernel[grid]

    kernels = ["_scatter_student_weights", "_fold_dk_chunks"]
    for name in [*kernels, "_chunk_dk_kernel"]:
        monkeypatch.setattr(qsa_layout_kl, name, RecordLaunch(name))

    dots = qsa_layout_kl.student(q, keys, order, picked, causal=True)
    reference = torch.autograd.grad(dots, (q, keys), grad, create_graph=True)
    assert not launches
    (dgrad,) = torch.autograd.grad(reference[0].sum(), grad)
    assert not dgrad.masked_select(~picked[0, :, :, None]).count_nonzero()
    assert dgrad[-1, 1].count_nonzero()
    result = torch.autograd.grad(dots, (q, keys), grad)
    assert launches == kernels
    assert grids == [(1024, 16, 2), (64, 136, 2)]
    for actual, expected in zip(result, reference):
        assert torch.equal(
            actual.contiguous().view(torch.uint8), expected.contiguous().view(torch.uint8)
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires an accelerator")
def test_teacher_block_pooling(monkeypatch):
    """Compare with the native reduction and verify both fast and fallback calls."""
    if torch.are_deterministic_algorithms_enabled():
        pytest.skip("the optional reduction is disabled in deterministic mode")
    seeded()
    opts = dict(device="cuda", dtype=torch.bfloat16)
    q = torch.randn(1, 4096, 16, 256, **opts)
    k = torch.randn(1, 4096, 2, 256, **opts)
    ids = torch.arange(512, device="cuda").expand(1, 4096, 512)
    own = (torch.arange(4096, device="cuda") + 1) // 4
    mask = ids < own[None, :, None]
    order = ids.masked_fill(~mask, 0)
    calls = []
    original = qsa_layout_kl._pool_teacher_kernel

    class Watch:
        def __getitem__(self, grid):
            calls.append(grid)
            return original[grid]

    monkeypatch.setattr(qsa_layout_kl, "_pool_teacher_kernel", Watch())
    with monkeypatch.context() as control:
        control.setattr(torch, "are_deterministic_algorithms_enabled", lambda: True)
        ref = qsa_layout_kl.teacher(q, k, order, mask)
    assert not calls
    result = qsa_layout_kl.teacher(q, k, order, mask)
    assert calls == [(1024, 4)] * 4
    assert torch.equal(result.view(torch.int32), ref.view(torch.int32))
    calls.clear()
    strided = order.transpose(1, 2).contiguous().transpose(1, 2)
    fallback = qsa_layout_kl.teacher(q, k, strided, mask)
    assert not calls
    assert torch.equal(fallback.contiguous().view(torch.int32), ref.view(torch.int32))
