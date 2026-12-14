# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Unit tests for the zero-atomic Triton+GEMM QSA layout indexer student loss."""

import math
import pytest
import torch

from megatron.core.transformer.experimental_attention_variant.dsa_masking import (
    masked_log_softmax,
)
from megatron.core.transformer.experimental_attention_variant.ops.ppu_qsa_indexer_loss import (
    ppu_qsa_indexer_student,
)


def _eager_student_reference(
    q_idx_all: torch.Tensor,
    bk_bt: torch.Tensor,
    order: torch.Tensor,
    picked: torch.Tensor,
    targets: torch.Tensor,
    loss_coeff: float,
    block_offsets=None,
    chunk: int = 256,
) -> torch.Tensor:
    b, s, k = order.shape
    d_idx = bk_bt.shape[-1]
    kl_sum = torch.zeros((), device=order.device, dtype=torch.float32)
    valid_rows = torch.zeros((), device=order.device, dtype=torch.float32)
    for c0 in range(0, s, chunk):
        c1 = min(c0 + chunk, s)
        order_c = order[:, c0:c1]
        picked_c = picked[:, c0:c1]
        c = c1 - c0
        blk = order_c
        if block_offsets is not None:
            blk = blk + block_offsets[c0:c1].view(1, c, 1)
        q_idx = q_idx_all[:, c0:c1]
        bk_sel = torch.gather(
            bk_bt, 1, blk.reshape(b, c * k)[..., None].expand(-1, -1, d_idx)
        ).view(b, c, k, d_idx)
        student = torch.einsum("bchd,bckd->bchk", q_idx, bk_sel).float()
        student = torch.relu(student).sum(dim=2) / math.sqrt(d_idx)
        log_probs = masked_log_softmax(student, picked_c)
        target = targets[:, c0:c1]
        terms = target * (torch.log(target.clamp_min(1e-10)) - log_probs)
        terms = terms.masked_fill(~picked_c, 0.0)
        kl_sum = kl_sum + terms.sum()
        valid_rows = valid_rows + picked_c.any(dim=-1).sum()
    return kl_sum / valid_rows.clamp_min(1.0) * loss_coeff


def _make_selection(b, s, n_blocks, k, r, device, causal_prefix=True, with_boff=False):
    order = torch.zeros((b, s, k), dtype=torch.int64, device=device)
    picked = torch.zeros((b, s, k), dtype=torch.bool, device=device)
    boff = None
    if with_boff:
        assert b == 1 and s % 2 == 0
        half_s = s // 2
        half_b = n_blocks // 2
        boff = torch.cat(
            [
                torch.zeros(half_s, dtype=torch.int64, device=device),
                torch.full((half_s,), half_b, dtype=torch.int64, device=device),
            ]
        )
        for row in range(s):
            local_row = row if row < half_s else row - half_s
            n_avail = min(half_b, local_row // r)
            if n_avail <= 0:
                continue
            n_pick = min(n_avail, k)
            perm = torch.randperm(n_avail, device=device)[:n_pick]
            order[0, row, :n_pick] = perm
            picked[0, row, :n_pick] = True
    else:
        for bi in range(b):
            for row in range(s):
                n_avail = min(n_blocks, (row // r) if causal_prefix else n_blocks)
                if n_avail <= 0:
                    continue
                n_pick = min(n_avail, k)
                perm = torch.randperm(n_avail, device=device)[:n_pick]
                order[bi, row, :n_pick] = perm
                picked[bi, row, :n_pick] = True
    raw_t = torch.rand((b, s, k), dtype=torch.float32, device=device) * picked.float()
    targets = raw_t / raw_t.sum(dim=-1, keepdim=True).clamp_min(1e-12)
    return order, picked, targets, boff


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA/PPU device")
@pytest.mark.parametrize(
    "case",
    [
        dict(b=1, s=512, nh=4, d_idx=128, r=4, k=64, causal_prefix=True, with_boff=False),
        dict(b=2, s=256, nh=4, d_idx=128, r=4, k=48, causal_prefix=True, with_boff=False),
        dict(b=1, s=512, nh=4, d_idx=128, r=4, k=64, causal_prefix=False, with_boff=False),
        dict(b=1, s=512, nh=4, d_idx=128, r=4, k=64, causal_prefix=True, with_boff=True),
        dict(b=1, s=16, nh=4, d_idx=128, r=4, k=32, causal_prefix=True, with_boff=False),
    ],
)
def test_ppu_qsa_indexer_student_parity(case):
    torch.manual_seed(1234)
    device = torch.device("cuda")
    b, s, nh, d_idx, r, k = (
        case["b"],
        case["s"],
        case["nh"],
        case["d_idx"],
        case["r"],
        case["k"],
    )
    n_blocks = s // r
    order, picked, targets, boff = _make_selection(
        b, s, n_blocks, k, r, device, case["causal_prefix"], case["with_boff"]
    )

    q_base = torch.randn((b, s, nh, d_idx), dtype=torch.bfloat16, device=device)
    bk_base = torch.randn((b, n_blocks, d_idx), dtype=torch.bfloat16, device=device)

    q_ref = q_base.clone().requires_grad_(True)
    bk_ref = bk_base.clone().requires_grad_(True)
    loss_ref = _eager_student_reference(
        q_ref, bk_ref, order, picked, targets, 0.01, block_offsets=boff
    )
    loss_ref.backward()

    q_fast = q_base.clone().requires_grad_(True)
    bk_fast = bk_base.clone().requires_grad_(True)
    loss_fast = ppu_qsa_indexer_student(
        q_fast,
        bk_fast,
        order,
        picked,
        targets,
        0.01,
        block_offsets=boff,
        causal_prefix=case["causal_prefix"],
        compress_ratio=r,
    )
    loss_fast.backward()

    torch.testing.assert_close(loss_fast, loss_ref, atol=2e-4, rtol=2e-3)
    dq_rel = (q_fast.grad.float() - q_ref.grad.float()).norm() / q_ref.grad.float().norm().clamp_min(1e-8)
    dbk_rel = (bk_fast.grad.float() - bk_ref.grad.float()).norm() / bk_ref.grad.float().norm().clamp_min(1e-8)
    assert dq_rel.item() < 2e-2, f"dq rel err too large: {dq_rel.item()}"
    assert dbk_rel.item() < 2e-2, f"dbk rel err too large: {dbk_rel.item()}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA/PPU device")
def test_ppu_qsa_indexer_student_all_unpicked_and_repeatable():
    torch.manual_seed(7)
    device = torch.device("cuda")
    b, s, nh, d_idx, r, k = 1, 128, 4, 128, 4, 32
    n_blocks = s // r
    q = torch.randn((b, s, nh, d_idx), dtype=torch.bfloat16, device=device, requires_grad=True)
    bk = torch.randn((b, n_blocks, d_idx), dtype=torch.bfloat16, device=device, requires_grad=True)
    order = torch.zeros((b, s, k), dtype=torch.int64, device=device)
    picked = torch.zeros((b, s, k), dtype=torch.bool, device=device)
    targets = torch.zeros((b, s, k), dtype=torch.float32, device=device)

    loss = ppu_qsa_indexer_student(q, bk, order, picked, targets, 0.01, compress_ratio=r)
    loss.backward()
    assert loss.item() == 0.0
    assert torch.isfinite(q.grad).all() and (q.grad == 0).all()
    assert torch.isfinite(bk.grad).all() and (bk.grad == 0).all()

    # Bitwise repeatability check (zero atomic race conditions)
    order2, picked2, targets2, _ = _make_selection(b, s, n_blocks, k, r, device)
    outs = []
    for _ in range(2):
        q2 = q.detach().clone().requires_grad_(True)
        bk2 = bk.detach().clone().requires_grad_(True)
        l2 = ppu_qsa_indexer_student(q2, bk2, order2, picked2, targets2, 0.01, compress_ratio=r)
        l2.backward()
        outs.append((l2.detach(), q2.grad.detach(), bk2.grad.detach()))
    assert torch.equal(outs[0][0], outs[1][0])
    assert torch.equal(outs[0][1], outs[1][1])
    assert torch.equal(outs[0][2], outs[1][2])
