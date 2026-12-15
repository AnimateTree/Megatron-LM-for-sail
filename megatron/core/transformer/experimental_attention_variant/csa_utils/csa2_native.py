# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Query tiling for the native THD CSA2 scorer and dense auxiliary objective."""

from collections.abc import Iterator

import torch
from torch import Tensor
from torch.autograd.function import once_differentiable

from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.transformer.experimental_attention_variant.dsa import compute_dsa_indexer_loss


def _tiles(rows: int, keys: int, heads: int) -> Iterator[slice]:
    """Target 512 MiB per FP32 per-head score tensor, with at least one query."""
    step = min(256, max(1, (512 << 20) // max(1, keys * heads * 4)))
    for start in range(0, rows, step):
        yield slice(start, min(start + step, rows))


def _score(q: Tensor, k: Tensor, weights: Tensor) -> Tensor:
    dots = torch.einsum("thd,cd->thc", q, k).relu()
    return (dots * weights.unsqueeze(-1)).sum(dim=1)


class ChunkedScores(torch.autograd.Function):
    """Save the projections and recompute each tile's per-head ReLU in backward."""

    @staticmethod
    def forward(ctx, q: Tensor, k: Tensor, weights: Tensor) -> Tensor:
        ctx.save_for_backward(q, k, weights)
        scores = q.new_empty((q.size(0), k.size(0)), dtype=torch.float32)
        key = k.float()
        for tile in _tiles(q.size(0), k.size(0), q.size(1)):
            scores[tile] = _score(q[tile].float(), key, weights[tile])
        return scores

    @staticmethod
    @once_differentiable
    def backward(ctx, grad: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        q, k, weights = ctx.saved_tensors
        dq = torch.empty_like(q)
        dw = torch.empty_like(weights)
        # Each tile contributes to the same keys. Round only after summing all tiles.
        dk = torch.zeros_like(k, dtype=torch.float32)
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
