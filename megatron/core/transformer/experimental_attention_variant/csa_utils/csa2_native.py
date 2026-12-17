# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Query tiling for the native THD CSA2 scorer and dense auxiliary objective."""

import math
from collections.abc import Iterator

import torch
from torch import Tensor
from torch.autograd.function import once_differentiable

from megatron.core.env_flags import env_flag
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.transformer.experimental_attention_variant.dsa import compute_dsa_indexer_loss
from megatron.core.transformer.experimental_attention_variant.dsa_indexer_loss import (
    indexer_kl_per_row,
)

_FUSED_INDEXER = env_flag("MCORE_CSA2_FUSED_INDEXER", False)


def _tiles(rows: int, keys: int, heads: int) -> Iterator[slice]:
    """Target 512 MiB per FP32 per-head score tensor, with at least one query."""
    step = min(256, max(1, (512 << 20) // max(1, keys * heads * 4)))
    for start in range(0, rows, step):
        yield slice(start, min(start + step, rows))


def _score(q: Tensor, k: Tensor, weights: Tensor) -> Tensor:
    dots = torch.einsum("thd,cd->thc", q, k).relu()
    return (dots * weights.unsqueeze(-1)).sum(dim=1)


def _fused_loss_tile(scores, query, key, valid_rows, lse, scale, coefficient):
    """Compute the full dense teacher and dKL/dscores for one TP1 packed query tile."""
    from megatron.core.ops.attention.csa import indexer_reductions as kernels

    rows, _, heads, dim = query.shape
    masked = torch.isneginf(scores)
    has_keys = (~masked).any(-1, keepdim=True)
    # The same key is shared by all heads. Keep the native BF16 inputs and FP32 output.
    logits = torch.mm(query.reshape(-1, dim), key.T, out_dtype=torch.float32)
    logits = logits.view(rows, heads, key.shape[0])
    compressed_lse = kernels.logsumexp(logits, masked, scale)
    # Account for the sliding window and sink before combining compressed attention heads.
    log_mass = compressed_lse - torch.logaddexp(lse[0].T.float(), compressed_lse)
    log_mass.masked_fill_(~has_keys, -torch.inf)
    # A common row rescaling cancels in the final normalization. It avoids all heads
    # underflowing at once on rows where the sliding window dominates.
    high = log_mass.amax(1, keepdim=True)
    shift = torch.where(
        torch.isfinite(high) & (high < math.log(torch.finfo(torch.float32).tiny)), high, 0.0
    )
    mass = (log_mass - shift).exp()
    target = kernels.weighted_heads(logits, compressed_lse, mass, masked, scale)
    del logits
    normalizer = target.sum(-1, keepdim=True)
    target.div_(torch.where(normalizer > 0, normalizer, 1.0))
    log_probs = scores.masked_fill(~has_keys, 0.0).log_softmax(-1).masked_fill_(masked, 0.0)
    valid = valid_rows.reshape(-1, 1).float()
    loss = indexer_kl_per_row(target, log_probs).mul_(valid[:, 0]).sum().mul_(coefficient)
    # For fully masked rows target.sum() is zero, as is the derivative.
    grad = log_probs.exp_().masked_fill_(masked, 0.0).mul_(target.sum(-1, keepdim=True))
    return loss, grad.sub_(target).mul_(valid).mul_(coefficient)


class ChunkedScores(torch.autograd.Function):
    """Save the projections and recompute each tile's per-head ReLU in backward."""

    @staticmethod
    def forward(ctx, q: Tensor, k: Tensor, weights: Tensor) -> Tensor:
        ctx.save_for_backward(q, k, weights)
        scores = q.new_empty((q.size(0), k.size(0)), dtype=torch.float32)
        key = k.float()
        ctx.fused = (
            _FUSED_INDEXER
            and q.is_cuda
            and q.shape[1:] == (32, 128)
            and 0 < k.size(0) <= 32768
            and weights.shape == q.shape[:2]
        )
        if ctx.fused:
            from megatron.core.ops.attention.csa import indexer_reductions as kernels

            for tile in _tiles(q.size(0), k.size(0), q.size(1)):
                dots = torch.mm(q[tile].flatten(0, 1).float(), key.T).view(-1, q.size(1), k.size(0))
                kernels.weighted_relu(dots, weights[tile], scores[tile])
                del dots
            return scores
        for tile in _tiles(q.size(0), k.size(0), q.size(1)):
            scores[tile] = _score(q[tile].float(), key, weights[tile])
        return scores

    @staticmethod
    @once_differentiable
    def backward(ctx, grad: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        q, k, weights = ctx.saved_tensors
        dq = torch.empty_like(q)
        # Each tile contributes to the same keys. Round only after summing all tiles.
        dk = torch.zeros_like(k, dtype=torch.float32)
        if ctx.fused:
            from megatron.core.ops.attention.csa import indexer_reductions as kernels

            key = k.float()
            dw = torch.empty_like(weights, memory_format=torch.contiguous_format)
            for tile in _tiles(q.size(0), k.size(0), q.size(1)):
                query = q[tile].flatten(0, 1).float()
                dots = torch.mm(query, key.T)
                # Reuse the recomputed logits as d(dots) instead of retaining another tile.
                kernels.weighted_relu_backward_(
                    dots.view(-1, q.size(1), k.size(0)), weights[tile], grad[tile], dw[tile]
                )
                dq[tile] = (dots @ key).view_as(q[tile])
                dk.addmm_(dots.T, query)
                del dots
            return dq, dk.to(k.dtype), dw

        dw = torch.empty_like(weights)
        key = k.detach().float().requires_grad_()
        for tile in _tiles(q.size(0), k.size(0), q.size(1)):
            with torch.enable_grad():
                qt = q[tile].detach().float().requires_grad_()
                wt = weights[tile].detach().requires_grad_()
                score = _score(qt, key, wt)
                dqt, dkt, dwt = torch.autograd.grad(score, (qt, key, wt), grad[tile])
            dq[tile] = dqt
            dw[tile] = dwt
            dk.add_(dkt)
            del score, dqt, dkt, dwt
        return dq, dk.to(k.dtype), dw


class ChunkedDenseLoss(torch.autograd.Function):
    """Compute the KL sum and its score derivative without retaining teacher tiles."""

    @staticmethod
    def forward(
        ctx,
        scores: Tensor,
        indices: Tensor,
        query: Tensor,
        shared_key: Tensor,
        valid_rows: Tensor,
        non_compressed_lse: Tensor,
        scale: float,
        coefficient: float,
        pg_collection: ProcessGroupCollection,
    ) -> Tensor:
        if (
            _FUSED_INDEXER
            and query.is_cuda
            and query.shape[1:] == (1, 64, 512)
            and query.dtype == shared_key.dtype == torch.bfloat16
            and shared_key.shape[1:] == (1, 512)
            and 0 < shared_key.size(0) <= 32768
            and non_compressed_lse.shape == (1, 64, query.size(0))
            and pg_collection.tp.size() == 1
        ):
            grad = torch.empty_like(scores)
            total = scores.new_zeros(())
            for tile in _tiles(query.size(0), shared_key.size(0), query.size(2)):
                loss, grad[tile] = _fused_loss_tile(
                    scores[tile],
                    query[tile],
                    shared_key[:, 0],
                    valid_rows[tile],
                    non_compressed_lse[..., tile],
                    scale,
                    coefficient,
                )
                total.add_(loss)
            ctx.save_for_backward(grad)
            return total
        # Convert the shared [keys, 1, dim] projection before broadcasting over heads.
        key = shared_key.float().unsqueeze(2).expand(-1, -1, query.size(2), -1)
        grad = torch.empty_like(scores)
        total = scores.new_zeros(())
        for tile in _tiles(query.size(0), key.size(0), query.size(2)):
            with torch.enable_grad():
                inp = scores[tile].detach().requires_grad_()
                mask = torch.zeros_like(inp).masked_fill(torch.isneginf(inp), -torch.inf)
                # The DSA helper adds masks in place. Keep the selection scores intact.
                loss = compute_dsa_indexer_loss(
                    inp.clone().unsqueeze(0),
                    indices[tile].unsqueeze(0),
                    query[tile],
                    key,
                    scale,
                    coefficient,
                    False,
                    pg_collection,
                    mask=mask,
                    query_valid_rows=valid_rows[tile],
                    calculate_per_token_loss=True,
                    non_compressed_lse=non_compressed_lse[..., tile],
                )
                (derivative,) = torch.autograd.grad(loss, inp)
            grad[tile] = derivative
            total.add_(loss.detach())
            del loss, derivative, inp, mask
        ctx.save_for_backward(grad)
        return total

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_loss: Tensor) -> tuple[Tensor | None, ...]:
        (derivative,) = ctx.saved_tensors
        return grad_loss * derivative, *([None] * 8)
