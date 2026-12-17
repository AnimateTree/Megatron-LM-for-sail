# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""FP32 sparse-attention derivatives with fused two-branch KV accumulation."""

import os

import torch
import triton
import triton.language as tl

from megatron.core.env_flags import env_flag

_USE_FUSED_SOFTMAX = os.environ.get("MCORE_CSA_FUSED_SOFTMAX_BACKWARD") == "1"
_USE_COMPACT_KV = env_flag("MCORE_CSA_BF16_KV_BACKWARD", False)
if _USE_FUSED_SOFTMAX or _USE_COMPACT_KV:
    from .softmax_backward import fused_attention_gradients


@triton.jit
def _accumulate_kv(
    DK,
    DV,
    IDS,
    DKV,
    EDGES: tl.constexpr,
    DIM: tl.constexpr,
    ROWS: tl.constexpr,
    BLOCK_DIM: tl.constexpr,
):
    edges = tl.program_id(0).to(tl.int64) * ROWS + tl.arange(0, ROWS)
    columns = tl.arange(0, BLOCK_DIM)
    ids = tl.load(IDS + edges, mask=edges < EDGES, other=-1)
    mask = (edges[:, None] < EDGES) & (ids[:, None] >= 0) & (columns[None, :] < DIM)
    offsets = edges[:, None] * DIM + columns[None, :]
    dk = tl.load(DK + offsets, mask=mask, other=0)
    if DV is not None:
        dk += tl.load(DV + offsets, mask=mask, other=0)
    targets = ids[:, None].to(tl.int64) * DIM + columns[None, :]
    tl.atomic_add(DKV + targets, dk, mask=mask, sem="relaxed")


def attention_gradients(q, kv, d_out, sink, indices, scale, lengths):
    """Return per-edge gradients. With compact KV, the second contribution is None."""
    if (
        _USE_COMPACT_KV
        and q.is_cuda
        and q.shape[1:] == (64, 512)
        and q.dtype == kv.dtype == d_out.dtype == torch.bfloat16
        and q.shape[0] > 0
        and 0 < indices.shape[-1] <= 8192
    ):
        return fused_attention_gradients(q, kv, d_out, sink, indices, scale, lengths, compact=True)
    if _USE_FUSED_SOFTMAX and 0 < indices.shape[-1] <= 8192 and q.shape[0] > 0:
        return fused_attention_gradients(q, kv, d_out, sink, indices, scale, lengths)
    if lengths is not None:
        positions = torch.arange(indices.shape[-1], device=indices.device)
        indices = indices.masked_fill(positions[None, :] >= lengths[:, None], -1)
    selected = kv.float().index_select(0, indices.clamp_min(0).long().reshape(-1))
    selected = selected.view(q.shape[0], indices.shape[1], q.shape[-1])
    query = q.float()
    grad = d_out.float()
    scores = torch.bmm(query, selected.transpose(1, 2)) * scale
    scores.masked_fill_((indices < 0)[:, None, :], -torch.inf)
    maximum = torch.maximum(scores.max(-1, keepdim=True).values, sink[None, :, None])
    exponentials = torch.exp(scores - maximum)
    sink_exp = torch.exp(sink[None, :, None] - maximum)
    denominator = exponentials.sum(-1, keepdim=True) + sink_exp
    probabilities = exponentials / denominator
    sink_prob = sink_exp / denominator
    del scores, maximum, exponentials, sink_exp, denominator
    dv = torch.bmm(probabilities.transpose(1, 2), grad)
    d_probability = torch.bmm(grad, selected.transpose(1, 2))
    delta = (probabilities * d_probability).sum(-1, keepdim=True)
    d_scores = probabilities * (d_probability - delta)
    d_sink = (-sink_prob * delta).sum((0, 2))
    del probabilities, d_probability, delta, sink_prob
    d_scores.mul_(scale)
    dq = torch.bmm(d_scores, selected)
    del selected, grad
    dk = torch.bmm(d_scores.transpose(1, 2), query)
    return dq, dk, dv, d_sink, indices


def fused_native_backward(q, kv, out, d_out, lse, sink, indices, softmax_scale, topk_length):
    """Keep FP32 math and merge dK+dV with the repeated-index scatter."""
    with torch.cuda.nvtx.range("native_attention_backward_fused_kv"):
        dq, dk, dv, dsink, indices = attention_gradients(
            q, kv, d_out, sink, indices, softmax_scale, topk_length
        )
        dkv = torch.zeros(kv.shape, device=kv.device, dtype=torch.float32)
        edges = indices.numel()
        # PPU release-width measurements favor two edges with sixteen warps.
        # Keep the compact tile for the small dimensions used by numerical probes.
        rows, warps = (2, 16) if kv.shape[-1] == 512 else (8, 8)
        _accumulate_kv[(triton.cdiv(edges, rows),)](
            dk,
            dv,
            indices,
            dkv,
            edges,
            kv.shape[-1],
            rows,
            triton.next_power_of_2(kv.shape[-1]),
            num_warps=warps,
        )
        return dq.to(q.dtype), dkv.to(kv.dtype), dsink.to(sink.dtype)
