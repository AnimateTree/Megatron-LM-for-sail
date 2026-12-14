# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Zero-atomic Triton + GEMM student loss for QSA ``layout`` indexer distillation.

In the eager ``layout`` path, Pass 2 (student KL + backward) gathers ``bk_bt[b, n_blocks, d_idx]``
into ``[b, c * k, d_idx]`` per query chunk. Its PyTorch ``GatherBackward0`` dispatches
``_scatter_gather_elementwise_kernel<..., BFloat16, ..., ReduceAdd>``, triggering severe
multi-way BF16 ``atomicAdd`` contention (e.g. 64-way average, up to 256-way on popular causal
blocks at ``n_blocks=2048, c=256, k=512``).

This module reformulates Pass 2 mathematically without atomic reductions:
  1. Compute dense block scores ``all_scores = q_idx @ bk[:nb_hi]^T`` via ``torch.bmm``.
  2. In a single Triton kernel, gather the ``k`` selected scalar scores per query, apply
     ReLU + head sum + masked log-softmax + KL loss + analytical backward, and scatter the
     scalar head gradients back to ``dense_grad[b, c, nh, nb_hi]`` with zero atomics (each
     picked slot in a row targets a unique block ID).
  3. Compute exact ``dq`` and ``dbk`` via two ``torch.bmm`` calls.

Besides eliminating BF16 atomic contention and intermediate ``[b, c, k, d_idx]`` activations,
the backward pass is bitwise repeatable.
"""

from __future__ import annotations

import math
from typing import Optional

import torch
from torch import Tensor
import triton
import triton.language as tl


@triton.jit
def _qsa_student_kl_scatter_kernel(
    all_scores_ptr,    # [B, C, NH, NB_HI] bf16 (contiguous)
    order_ptr,         # [B, C, K] int64 (or int32)
    picked_ptr,        # [B, C, K] uint8 (bool view)
    targets_ptr,       # [B, C, K] fp32
    boff_ptr,          # [C] int64 (unused when HAS_BOFF=False)
    dense_grad_ptr,    # [B, C, NH, NB_HI] bf16 (pre-zeroed)
    row_kl_ptr,        # [B * C] fp32
    w_ptr,             # [1] fp32 (= loss_coeff / max(valid_rows, 1))
    stride_as_b,
    stride_as_c,
    stride_as_h,
    stride_ord_b,
    stride_ord_c,
    stride_p_b,
    stride_p_c,
    stride_t_b,
    stride_t_c,
    stride_dg_b,
    stride_dg_c,
    stride_dg_h,
    C,
    NB_HI,
    K,
    INV_SQRT_D: tl.constexpr,
    NH: tl.constexpr,
    BLOCK_K: tl.constexpr,
    HAS_BOFF: tl.constexpr,
):
    pid = tl.program_id(0)
    b = pid // C
    row = pid % C

    offs_k = tl.arange(0, BLOCK_K)
    kmask = offs_k < K

    ord_base = b * stride_ord_b + row * stride_ord_c
    p_base = b * stride_p_b + row * stride_p_c
    t_base = b * stride_t_b + row * stride_t_c

    blk = tl.load(order_ptr + ord_base + offs_k, mask=kmask, other=0).to(tl.int64)
    if HAS_BOFF:
        boff = tl.load(boff_ptr + row).to(tl.int64)
        blk = blk + boff
    picked = (tl.load(picked_ptr + p_base + offs_k, mask=kmask, other=0) != 0) & kmask
    target = tl.load(targets_ptr + t_base + offs_k, mask=picked, other=0.0).to(tl.float32)

    # Clamp unpicked indices safely within [0, NB_HI - 1]
    blk_safe = tl.where(picked, blk, 0)
    blk_safe = tl.minimum(tl.maximum(blk_safe, 0), NB_HI - 1)

    as_row_base = b * stride_as_b + row * stride_as_c
    dg_row_base = b * stride_dg_b + row * stride_dg_c

    # Pass 1 over heads: student[k] = sum_h relu(all_scores[b, row, h, blk[k]]) * inv_sqrt_d
    student = tl.zeros((BLOCK_K,), dtype=tl.float32)
    for h in tl.static_range(NH):
        s_h = tl.load(
            all_scores_ptr + as_row_base + h * stride_as_h + blk_safe,
            mask=picked,
            other=0.0,
        ).to(tl.float32)
        student += tl.where(s_h > 0.0, s_h, 0.0)
    student = student * INV_SQRT_D

    # Exact masked_log_softmax + KL matching dsa_masking.masked_log_softmax
    valid_cnt = tl.sum(picked.to(tl.int32), axis=0)
    row_has_valid = valid_cnt > 0

    s_masked = tl.where(picked, student, -float("inf"))
    m_max = tl.max(s_masked, axis=0)
    m_max = tl.where(row_has_valid, m_max, 0.0)

    ex = tl.where(picked, tl.exp(s_masked - m_max), 0.0)
    sum_ex = tl.sum(ex, axis=0)
    lse = m_max + tl.log(tl.maximum(sum_ex, 1e-30))
    log_probs = tl.where(picked & row_has_valid, student - lse, 0.0)
    probs = tl.where(picked & row_has_valid, ex / tl.maximum(sum_ex, 1e-30), 0.0)

    t_clamped = tl.maximum(target, 1e-10)
    kl_terms = tl.where(picked & row_has_valid, target * (tl.log(t_clamped) - log_probs), 0.0)
    kl_row = tl.sum(kl_terms, axis=0)
    tl.store(row_kl_ptr + pid, kl_row)

    # Analytical gradient w.r.t. pre-relu head scores:
    # d KL / d student[k] = (sum(target) * probs[k] - target[k])
    # d loss / d s[h, k]  = w * (d KL / d student[k]) * inv_sqrt_d * (s[h, k] > 0)
    w = tl.load(w_ptr)
    sum_t = tl.sum(tl.where(picked, target, 0.0), axis=0)
    d_head_base = tl.where(
        picked & row_has_valid,
        (sum_t * probs - target) * (w * INV_SQRT_D),
        0.0,
    )

    # Zero-atomic scatter directly into dense_grad[b, row, h, blk]:
    # every picked slot in a row targets a distinct block ID.
    for h in tl.static_range(NH):
        s_h = tl.load(
            all_scores_ptr + as_row_base + h * stride_as_h + blk_safe,
            mask=picked,
            other=0.0,
        ).to(tl.float32)
        gh = tl.where(s_h > 0.0, d_head_base, 0.0).to(tl.bfloat16)
        tl.store(
            dense_grad_ptr + dg_row_base + h * stride_dg_h + blk_safe,
            gh,
            mask=picked,
        )


class _PPUQSAStudentKL(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        q_idx_all: Tensor,        # [b, s, nh, d_idx] bf16
        bk_bt: Tensor,            # [b, n_blocks_total, d_idx] bf16
        order: Tensor,            # [b, s, k] int64
        picked: Tensor,           # [b, s, k] bool
        targets: Tensor,          # [b, s, k] fp32
        loss_coeff: float,
        block_offsets: Optional[Tensor],
        causal_prefix: bool,
        compress_ratio: int,
    ) -> Tensor:
        b, s, nh, d_idx = q_idx_all.shape
        n_blocks_total = bk_bt.shape[1]
        k = order.shape[-1]
        device = q_idx_all.device
        dtype = q_idx_all.dtype

        q_idx_all = q_idx_all.contiguous()
        bk_bt = bk_bt.contiguous()
        order = order.contiguous()
        picked_u8 = picked.contiguous().view(torch.uint8)
        targets = targets.contiguous()
        has_boff = block_offsets is not None
        boff_all = (
            block_offsets.to(torch.int64).contiguous()
            if has_boff
            else torch.empty(1, dtype=torch.int64, device=device)
        )

        valid_rows = picked.any(dim=-1).sum().clamp_min(1).float()
        w_buf = (loss_coeff / valid_rows).reshape(1).contiguous()

        # Adapt chunk size so [b, c_step, nh, n_blocks_total] stays <= ~32 MB
        max_elems = 16 * 1024 * 1024  # 32 MB bf16
        c_step = min(s, max(16, min(1024, max_elems // max(1, b * nh * n_blocks_total))))

        dq = torch.empty_like(q_idx_all)
        dbk = torch.zeros((b, n_blocks_total, d_idx), dtype=torch.float32, device=device)
        dense_grad_buf = torch.empty(
            (b * c_step * nh * n_blocks_total,), dtype=dtype, device=device
        )
        row_kl_buf = torch.empty((b * c_step,), dtype=torch.float32, device=device)
        kl_sum = torch.zeros((), dtype=torch.float32, device=device)

        block_k = triton.next_power_of_2(max(16, k))
        inv_sqrt_d = 1.0 / math.sqrt(d_idx)
        num_warps = 4 if block_k <= 512 else 8

        for c0 in range(0, s, c_step):
            c1 = min(c0 + c_step, s)
            c = c1 - c0
            nb_hi = min(n_blocks_total, -(-c1 // compress_ratio)) if causal_prefix else n_blocks_total
            if nb_hi <= 0:
                dq[:, c0:c1].zero_()
                continue

            q_c = q_idx_all[:, c0:c1]  # [b, c, nh, d_idx]
            bk_c = bk_bt[:, :nb_hi]    # [b, nb_hi, d_idx]

            # Dense GEMM: [b, c*nh, d_idx] @ [b, d_idx, nb_hi] -> [b, c, nh, nb_hi] bf16
            all_scores = torch.bmm(
                q_c.reshape(b, c * nh, d_idx),
                bk_c.transpose(1, 2),
            ).view(b, c, nh, nb_hi)

            dense_grad = dense_grad_buf[: b * c * nh * nb_hi].view(b, c, nh, nb_hi)
            dense_grad.zero_()

            ord_c = order[:, c0:c1]
            p_c = picked_u8[:, c0:c1]
            t_c = targets[:, c0:c1]
            boff_c = boff_all[c0:c1] if has_boff else boff_all
            row_kl = row_kl_buf[: b * c]

            _qsa_student_kl_scatter_kernel[(b * c,)](
                all_scores,
                ord_c,
                p_c,
                t_c,
                boff_c,
                dense_grad,
                row_kl,
                w_buf,
                all_scores.stride(0),
                all_scores.stride(1),
                all_scores.stride(2),
                ord_c.stride(0),
                ord_c.stride(1),
                p_c.stride(0),
                p_c.stride(1),
                t_c.stride(0),
                t_c.stride(1),
                dense_grad.stride(0),
                dense_grad.stride(1),
                dense_grad.stride(2),
                c,
                nb_hi,
                k,
                INV_SQRT_D=inv_sqrt_d,
                NH=nh,
                BLOCK_K=block_k,
                HAS_BOFF=has_boff,
                num_warps=num_warps,
            )

            kl_sum = kl_sum + row_kl.sum()

            # Two dense GEMMs for exact dq and dbk (zero scatter_add_, zero atomics)
            dg_2d = dense_grad.view(b, c * nh, nb_hi)
            dq[:, c0:c1] = torch.bmm(dg_2d, bk_c).view(b, c, nh, d_idx)
            dbk[:, :nb_hi] += torch.bmm(
                dg_2d.transpose(1, 2),
                q_c.reshape(b, c * nh, d_idx),
            ).float()

        loss = kl_sum * w_buf[0]
        ctx.save_for_backward(dq, dbk)
        ctx.bk_dtype = bk_bt.dtype
        return loss

    @staticmethod
    def backward(ctx, grad_loss: Tensor):
        dq, dbk = ctx.saved_tensors
        # Usually grad_loss == 1.0 (scaled upstream by DSAIndexerLossAutoScaler)
        dq_out = (dq.float() * grad_loss).to(dq.dtype)
        dbk_out = (dbk * grad_loss).to(ctx.bk_dtype)
        return dq_out, dbk_out, None, None, None, None, None, None, None


def ppu_qsa_indexer_student(
    q_idx_all: Tensor,
    bk_bt: Tensor,
    order: Tensor,
    picked: Tensor,
    targets: Tensor,
    loss_coeff: float,
    block_offsets: Optional[Tensor] = None,
    causal_prefix: bool = True,
    compress_ratio: int = 4,
) -> Tensor:
    """Drop-in zero-atomic Triton+GEMM replacement for QSA Pass 2 student KL loss."""
    return _PPUQSAStudentKL.apply(
        q_idx_all,
        bk_bt,
        order,
        picked,
        targets,
        loss_coeff,
        block_offsets,
        causal_prefix,
        compress_ratio,
    )
