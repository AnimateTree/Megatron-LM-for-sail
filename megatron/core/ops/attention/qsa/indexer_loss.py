# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Bounded layout KL for high-density QSA selections."""

import torch
import triton
import triton.language as tl

from .layout_inputs import supports_student, supports_teacher


@triton.jit
def _mass_kernel(
    scores,
    order,
    valid,
    partial,
    ncols,
    nrows,
    N: tl.constexpr,
    GROUP: tl.constexpr,
    HEADS: tl.constexpr,
    FROM_ATTENTION: tl.constexpr = False,
):
    # Four adjacent heads share the same block IDs. A row includes
    # all selected tokens so the denominator is per head, not per tile.
    row = tl.program_id(0)
    part = tl.program_id(1)
    tok = tl.arange(0, N)
    slot = row * (N // 4) + tok // 4
    col = tl.load(order + slot).to(tl.int32) * 4 + tok % 4
    keep = tl.load(valid + slot).to(tl.int1) & (col >= 0) & (col < ncols)
    head = part * HEADS + tl.arange(0, HEADS)
    if FROM_ATTENTION:
        # The paired forward packs rows by query tile and then by head.
        tile = row // 64
        nkeys = (tile + 1) * 64
        line = (head * 64 + row % 64) * nkeys
        offset = tile * (tile + 1) // 2 * 65536
        dots = tl.load(
            scores + offset + line[:, None] + col[None, :],
            mask=(keep & (col < nkeys))[None, :],
            other=-float("inf"),
        )
    else:
        line = (head // GROUP * nrows + row) * GROUP + head % GROUP
        dots = tl.load(
            scores + line[:, None] * ncols + col[None, :], mask=keep[None, :], other=-float("inf")
        )
    x = dots.to(tl.float32) * 0.0625
    peak = tl.max(x, axis=1)
    # Rows with no valid slot must make a zero contribution.
    peak = tl.where(peak == -float("inf"), 0.0, peak)
    exps = tl.exp(x - peak[:, None])
    den = tl.maximum(tl.sum(exps, axis=1), 1.0)
    mass = tl.sum(exps / den[:, None], axis=0)
    tl.store(partial + (row * (16 // HEADS) + part) * N + tok, mass)


@triton.jit
def _pool_teacher_kernel(partial, out, WIDTH: tl.constexpr):
    # Four groups of four heads per query. Keep the measured FP32 summation
    # order before taking the maximum over each four-token block.
    row = tl.program_id(0)
    tile = tl.program_id(1)
    i = row * (4 * 2048) + tile * WIDTH + tl.arange(0, WIDTH)
    mass = tl.load(partial + i) + tl.load(partial + i + 2048)
    mass += tl.load(partial + i + 4096)
    mass += tl.load(partial + i + 6144)
    peak = tl.max(tl.reshape(mass, (WIDTH // 4, 4)), axis=1)
    slot = row * 512 + tile * (WIDTH // 4) + tl.arange(0, WIDTH // 4)
    tl.store(out + slot, peak)


def teacher_from_scores(scores, order, picked):
    """Pool only the selected blocks of this forward's detached causal QK tiles."""
    if not (
        scores.shape == (2080 * 16 * 64 * 64,)
        and scores.is_cuda
        and scores.device.index == torch.cuda.current_device()
        and scores.is_contiguous()
        and scores.dtype == torch.bfloat16
        and not scores.requires_grad
        and scores.device == order.device == picked.device
        and order.shape == picked.shape == (1, 4096, 512)
        and order.dtype == torch.long
        and picked.dtype == torch.bool
    ):
        raise ValueError("Expected detached BF16 causal tiles and matching QSA selection")
    partial = scores.new_empty((4096, 4, 2048), dtype=torch.float32)
    _mass_kernel[(4096, 4)](
        scores,
        order.contiguous(),
        picked.contiguous(),
        partial,
        4096,
        4096,
        N=2048,
        GROUP=8,
        HEADS=4,
        FROM_ATTENTION=True,
        num_warps=4,
    )
    out = scores.new_empty((1, 4096, 512), dtype=torch.float32)
    _pool_teacher_kernel[(4096, 4)](partial, out, WIDTH=512, num_warps=2)
    return out


def teacher(q, k, order, picked):
    """Compute the teacher mass, pooling only after the sum over heads."""
    if not supports_teacher(q, k, order, picked):
        raise ValueError("QSA layout teacher requires BF16 BSHD inputs and 512 slots on one GPU")
    rows = q.size(1)
    qg = q.reshape(rows, 2, 8, 256).transpose(0, 1).contiguous()
    kg = k[0].transpose(0, 1).contiguous()
    out = torch.empty_like(order, dtype=torch.float32)
    pool = (
        out.is_contiguous()
        and q.device.index == torch.cuda.current_device()
        and not torch.are_deterministic_algorithms_enabled()
        and not torch.cuda.is_current_stream_capturing()
    )
    block = 1024
    order = order.contiguous()
    picked = picked.contiguous()
    partial = q.new_empty((block, 4, 2048), dtype=torch.float32)
    for start in range(0, rows, block):
        end = start + block
        dots = torch.bmm(qg[:, start:end].reshape(2, block * 8, 256), kg[:, :end].transpose(1, 2))
        _mass_kernel[(block, 4)](
            dots,
            order[:, start:end],
            picked[:, start:end],
            partial,
            end,
            block,
            N=2048,
            GROUP=8,
            HEADS=4,
            num_warps=4,
        )
        if pool:
            _pool_teacher_kernel[(block, 4)](partial, out[:, start:end], WIDTH=512, num_warps=2)
        else:
            mass = partial.sum(dim=1).view(1, block, 512, 4)
            out[:, start:end] = mass.amax(dim=-1)
    return out


@triton.jit
def _chunk_dk_kernel(
    q, grad, out, WIDTH: tl.constexpr, CAUSAL: tl.constexpr = False, COMPACT: tl.constexpr = False
):
    # Match the sparse BMM's rounding *before* reducing query contributions.
    # Each CTA owns WIDTH dimensions of one key in one group of 256 queries.
    key = tl.program_id(0)
    chunk = tl.program_id(1)
    if COMPACT:
        # Chunk c has c + 1 groups of 64 causal keys. Invert the triangular
        # offset at group + 0.5, away from boundaries, as in the QSA bias kernel.
        group = chunk
        chunk = ((tl.sqrt(5.0 + 8.0 * group) - 1.0) * 0.5).to(tl.int32)
        key += (group - chunk * (chunk + 1) // 2) * 64
    cols = tl.program_id(2) * WIDTH + tl.arange(0, WIDTH)
    target = out + (chunk * 1024 + key) * 128 + cols
    if CAUSAL and not COMPACT:
        # With four tokens per block the last query in chunk i can select
        # only keys below (i + 1) * 64. The reduction still reads every slot.
        if key >= (chunk + 1) * 64:
            tl.store(target, tl.zeros((WIDTH,), tl.float32))
            return
    rows = chunk * 256 + tl.arange(0, 256)
    qptr = q + rows[:, None] * 512 + cols[None, :]
    gptr = grad + key * 16384 + rows
    acc = tl.zeros((256, WIDTH), tl.float32)
    for h in tl.static_range(4):
        values = tl.load(qptr + h * 128).to(tl.float32)
        weight = tl.load(gptr + h * 4096).to(tl.float32)
        acc += values * weight[:, None]
    partial = tl.sum(acc.to(tl.bfloat16).to(tl.float32), axis=0)
    tl.store(target, partial)


@triton.jit
def _scatter_student_weights(
    grad,
    order,
    picked,
    dense,
    transposed,
    grad_row,
    grad_slot,
    grad_head,
    order_row,
    order_slot,
    picked_row,
    picked_slot,
):
    # Each valid key occurs once per row. Padding may repeat key zero, so
    # suppress both writes for those slots even if the upstream gradient is nonzero.
    # Sliced inputs may have strides larger than the contiguous layouts.
    row = tl.program_id(0).to(tl.int64)
    slot = tl.arange(0, 512).to(tl.int64)
    key = tl.load(order + row * order_row + slot * order_slot).to(tl.int32)
    valid = tl.load(picked + row * picked_row + slot * picked_slot).to(tl.int1)
    for head in tl.static_range(4):
        weight = tl.load(grad + row * grad_row + slot * grad_slot + head * grad_head)
        tl.store(dense + (row * 4 + head) * 1024 + key, weight, mask=valid)
        tl.store(transposed + (key * 4 + head) * 4096 + row, weight, mask=valid)


@triton.jit
def _fold_dk_chunks(partial, dk, STRIDE: tl.constexpr, BLOCK: tl.constexpr):
    # Match 15 successive BF16 adds in reverse chunk order, including intermediate rounding.
    col = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    acc = tl.load(partial + 15 * STRIDE + col)
    for i in tl.static_range(15):
        value = tl.load(partial + (14 - i) * STRIDE + col)
        acc = (acc.to(tl.float32) + value.to(tl.float32)).to(tl.bfloat16)
    tl.store(dk + col, acc)


class _SelectedDots(torch.autograd.Function):
    """Batch the student GEMMs, preserving the original per-chunk dKey rounding."""

    @staticmethod
    def forward(ctx, q, keys, order, picked, causal):
        """Gather selected dots after a single BF16 matrix multiplication."""
        ctx.save_for_backward(q, keys, order, picked)
        ctx.causal = causal
        dots = torch.mm(q.reshape(-1, 128), keys.t()).view(-1, 4, keys.size(0))
        selected = dots.gather(2, order.unsqueeze(1).expand(-1, 4, -1))
        # The masked slots do not depend on either student input in backward.
        return selected.masked_fill_(~picked[:, None, :], 0.0).transpose(1, 2)

    @staticmethod
    def backward(ctx, grad):
        """Expand only scalar weights, retaining per-query and per-chunk dK rounding."""
        q, keys, order, picked = ctx.saved_tensors
        # Materialize both consumer layouts in one pass. Keep the differentiable
        # scatter for higher-order dQ gradients and the general noncausal path.
        fused = ctx.causal and not torch.is_grad_enabled()
        if fused:
            dense = q.new_zeros((4096, 4, 1024))
            transposed = q.new_zeros((1024, 4, 4096))
            _scatter_student_weights[(4096,)](
                grad,
                order,
                picked,
                dense,
                transposed,
                *grad.stride(),
                *order.stride(),
                *picked.stride(),
                num_warps=4,
            )
        else:
            weights = q.new_zeros((4096, 4, 1025))
            ids = torch.where(picked, order, 1024)
            weights.scatter_(2, ids[:, None, :].expand(-1, 4, -1), grad.transpose(1, 2))
            dense = weights[:, :, :1024].contiguous()
            transposed = dense.permute(2, 1, 0).contiguous()
        dq = torch.mm(dense.view(-1, 1024), keys).view_as(q)
        partial = q.new_empty((16, 1024, 128))
        width = 64 if ctx.causal else 32
        grid = (1024, 16, 128 // width)
        if fused:
            # The fold reads all 16 chunks, including keys outside the causal triangle.
            partial.zero_()
            grid = (64, 16 * 17 // 2, 128 // width)
        _chunk_dk_kernel[grid](
            q.contiguous(),
            transposed,
            partial,
            WIDTH=width,
            CAUSAL=ctx.causal,
            COMPACT=fused,
            num_warps=8 if fused else width // 4,
        )
        if fused:
            dk = torch.empty_like(partial[-1])
            _fold_dk_chunks[(dk.numel() // 256,)](partial, dk, STRIDE=dk.numel(), BLOCK=256)
            return dq, dk, None, None, None

        # Preserve the order of the original autograd reduction over chunks.
        dk = partial[-1]
        for part in reversed(partial[:-1].unbind()):
            dk.add_(part)
        return dq, dk, None, None, None


def student(q, keys, order, picked, *, causal=False):
    """Return the selected BF16 dot products in [S, top-k, heads] order."""
    if not supports_student(q, keys, order, picked):
        raise ValueError("QSA layout student requires 4096 BF16 queries and 1024 keys on one GPU")
    return _SelectedDots.apply(q[:, 0], keys[:, 0], order[0], picked[0], causal)
