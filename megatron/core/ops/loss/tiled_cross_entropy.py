# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""TP1 cross entropy with FP32 reductions and softmax recomputation from BF16 logits."""

import torch
import triton
import triton.language as tl

from megatron.core.ops.loss.fused_cross_entropy import fused_vocab_parallel_cross_entropy

_TILE_SIZE = 4096
# The 1D launch grid counts programs, not elements in the logits matrix.
_MAX_GRID_X = 2**31 - 1


@triton.jit
def _ce_partials(X, Peak, Mass, V: tl.constexpr, TILES: tl.constexpr, B: tl.constexpr):
    pid = tl.program_id(0)
    # Promote before multiplying by the vocabulary size, including in backward.
    row = (pid // TILES).to(tl.int64)
    j = (pid % TILES).to(tl.int64) * B + tl.arange(0, B)
    x = tl.load(X + row * V + j, mask=j < V, other=-float("inf")).to(tl.float32)
    peak = tl.max(x, 0)
    # A fully masked tile adds no mass when at least one other tile is finite.
    shift = tl.where(peak == -float("inf"), 0.0, peak)
    mass = tl.sum(tl.exp(x - shift), 0)
    tl.store(Peak + pid, peak)
    tl.store(Mass + pid, mass)


@triton.jit
def _ce_rows(
    X, Target, Peak, Mass, Max, Sum, Loss, V: tl.constexpr, TILES: tl.constexpr, B: tl.constexpr
):
    row = tl.program_id(0).to(tl.int64)
    if TILES == 1:
        # Small vocabularies do not need a partials buffer or a separate launch.
        j = tl.arange(0, B)
        x = tl.load(X + row * V + j, mask=j < V, other=-float("inf")).to(tl.float32)
        m = tl.max(x, 0)
        s = tl.sum(tl.exp(x - m), 0)
    else:
        # Bound the reduction width even when the number of tiles exceeds B.
        m = tl.full((), -float("inf"), tl.float32)
        for start in range(0, TILES, B):
            j = start + tl.arange(0, B)
            p = tl.load(Peak + row * TILES + j, mask=j < TILES, other=-float("inf"))
            m = tl.maximum(m, tl.max(p, 0))
        s = tl.full((), 0.0, tl.float32)
        for start in range(0, TILES, B):
            j = start + tl.arange(0, B)
            p = tl.load(Peak + row * TILES + j, mask=j < TILES, other=-float("inf"))
            z = tl.load(Mass + row * TILES + j, mask=j < TILES, other=0.0)
            s += tl.sum(z * tl.exp(p - m), 0)
    target = tl.load(Target + row)
    valid = (target >= 0) & (target < V)
    label_logit = tl.load(X + row * V + tl.where(valid, target, 0)).to(tl.float32)
    # Match native TP1 semantics for an out-of-range target (including -100).
    pred = tl.where(valid, label_logit - m, 0.0)
    tl.store(Max + row, m)
    tl.store(Sum + row, s)
    tl.store(Loss + row, tl.log(s) - pred)


@triton.jit
def _ce_dx(X, Target, Max, Sum, Grad, Out, V: tl.constexpr, TILES: tl.constexpr, B: tl.constexpr):
    pid = tl.program_id(0)
    row = (pid // TILES).to(tl.int64)
    j = (pid % TILES).to(tl.int64) * B + tl.arange(0, B)
    x = tl.load(X + row * V + j, mask=j < V, other=-float("inf")).to(tl.float32)
    target = tl.load(Target + row)
    scale = tl.load(Grad + row)
    m = tl.load(Max + row)
    s = tl.load(Sum + row)
    dx = (tl.exp(x - m) / s - (j == target).to(tl.float32)) * scale
    tl.store(Out + row * V + j, dx.to(tl.bfloat16), mask=j < V)


class TiledCrossEntropy(torch.autograd.Function):
    """Compute loss and recompute the softmax in backward, without a full FP32 buffer."""

    @staticmethod
    def forward(ctx, x, target):
        """Reduce row maxima and shifted sums over vocabulary tiles."""
        assert _supports_tiled_ce(x, target)
        rows, v = target.numel(), x.size(-1)
        n = triton.cdiv(v, _TILE_SIZE)
        tile = min(_TILE_SIZE, triton.next_power_of_2(v))
        m = torch.empty_like(target, dtype=torch.float32)
        s = torch.empty_like(m)
        loss = torch.empty_like(m)
        with torch.cuda.device(x.device):
            peak = mass = None
            if n > 1:
                buf = torch.empty((2, rows, n), device=x.device, dtype=torch.float32)
                peak, mass = buf.unbind()
                _ce_partials[(rows * n,)](x, peak, mass, v, n, tile, num_warps=4)
            width = tile if n == 1 else min(_TILE_SIZE, triton.next_power_of_2(n))
            _ce_rows[(rows,)](x, target, peak, mass, m, s, loss, v, n, width, num_warps=2)
        ctx.save_for_backward(x, target, m, s)
        return loss

    @staticmethod
    def backward(ctx, dy):
        """Apply the per-token upstream gradient and round once into BF16."""
        x, target, m, s = ctx.saved_tensors
        v = x.size(-1)
        n = triton.cdiv(v, _TILE_SIZE)
        tile = min(_TILE_SIZE, triton.next_power_of_2(v))
        dx = torch.empty_like(x)
        with torch.cuda.device(x.device):
            _ce_dx[(target.numel() * n,)](
                x, target, m, s, dy.contiguous(), dx, v, n, tile, num_warps=4
            )
        return dx, None


def _supports_tiled_ce(logits, target):
    """A row is one token with a contiguous, unsharded vocabulary."""
    return (
        logits.is_cuda
        and logits.dtype == torch.bfloat16
        and logits.ndim == 3
        and logits.size(-1) > 0
        and 0 < target.numel() * triton.cdiv(logits.size(-1), _TILE_SIZE) <= _MAX_GRID_X
        and logits.is_contiguous()
        and target.shape == logits.shape[:-1]
        and target.dtype == torch.long
        and target.device == logits.device
        and target.is_contiguous()
    )


def tiled_cross_entropy(vocab_parallel_logits, target, tp_group):
    """Preserve native collectives for TP > 1 and the native path for other layouts."""
    if tp_group.size() == 1 and _supports_tiled_ce(vocab_parallel_logits, target):
        return TiledCrossEntropy.apply(vocab_parallel_logits, target)
    return fused_vocab_parallel_cross_entropy(vocab_parallel_logits, target, tp_group)
