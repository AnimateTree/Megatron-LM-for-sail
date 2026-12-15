# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Block-sparse QSA with an additive mask bias and a transposed key matrix."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch import Tensor

from megatron.core.ops.attention.qsa.kernels.block_sparse_attention import (  # pylint: disable=line-too-long,protected-access
    _launch_configs,
    _QSABlockSparseAttn,
    build_tile_index,
)
from megatron.core.ops.attention.qsa.layout_inputs import TeacherScores

_SUPPORTED_DIMS = (256,)
# The bias is O(nqt * maxc * BQ * BK) per call (34 MB at T=4096); refuse to allocate past
# this instead of trading a fallback for an OOM.
_BIAS_BYTES_CAP = 1 << 30  # 1 GiB


@triton.jit
def _qsa_bias_kernel(
    SEL,
    LO,
    HI,
    BLKBASE,
    TOKBASE,
    KLIST,
    KCNT,
    BIAS,
    maxc,
    NB,
    T,
    stride_st,
    stride_kl,
    BLOCK: tl.constexpr,
    BQ: tl.constexpr,
    BK: tl.constexpr,
):
    """One program per (query tile, k-slot): bake SEL/lo/hi into a bf16 additive bias.

    ``0.0`` where the tile's tokens are visible to the query row, ``-inf`` otherwise.  The
    bias is head-independent (the selection is), so it is built once and read by all Hq
    programs of the forward.
    """
    pid_t = tl.program_id(0)
    slot = tl.program_id(1)
    offs_q = pid_t * BQ + tl.arange(0, BQ)
    cols = tl.arange(0, BK)
    qm = offs_q < T
    ncnt = tl.load(KCNT + pid_t)
    kt = tl.load(KLIST + pid_t * stride_kl + slot, mask=slot < ncnt, other=0)
    offs_k = kt * BK + cols
    k_in = offs_k < T
    lo = tl.load(LO + offs_q, mask=qm, other=0)
    hi = tl.load(HI + offs_q, mask=qm, other=-1)
    blk_base = tl.load(BLKBASE + offs_q, mask=qm, other=0)
    tok_base = tl.load(TOKBASE + offs_q, mask=qm, other=0)
    blk = blk_base[:, None] + (offs_k[None, :] - tok_base[:, None]) // BLOCK
    sel = tl.load(
        SEL + offs_q[:, None] * stride_st + blk,
        mask=qm[:, None] & k_in[None, :] & (blk >= 0) & (blk < NB),
        other=0,
    )
    ok = (
        (sel != 0)
        & (offs_k[None, :] <= hi[:, None])
        & (offs_k[None, :] >= lo[:, None])
        & k_in[None, :]
        & qm[:, None]
    )
    bias = tl.where(ok, 0.0, float("-inf")).to(tl.bfloat16)
    off = ((pid_t * maxc + slot) * BQ + tl.arange(0, BQ)[:, None]) * BK + cols[None, :]
    tl.store(BIAS + off, bias)


@triton.jit
def _qsa_bias4_kernel(SEL, BLKBASE, BIAS, NB, stride_st, N: tl.constexpr):
    """One 64x64 causal tile per program, sharing one selection bit per four keys."""
    pair = tl.program_id(0)
    # Invert the triangular offset at pair + 0.5, as in _prep_pds_triangle.
    qt = ((tl.sqrt(5.0 + 8.0 * pair) - 1.0) * 0.5).to(tl.int32)
    kt = pair - qt * (qt + 1) // 2
    rows = tl.arange(0, 64)
    cols = tl.arange(0, 64)
    qi = qt * 64 + rows
    kj = kt * 64 + cols
    base = tl.load(BLKBASE + qi)
    block = base[:, None] + kt * 16 + tl.arange(0, 16)[None, :]
    sel = tl.load(SEL + qi[:, None] * stride_st + block, mask=(block >= 0) & (block < NB), other=0)
    selected = tl.reshape(tl.broadcast_to(sel[:, :, None], (64, 16, 4)), (64, 64))
    ok = (selected != 0) & (kj[None, :] <= qi[:, None])
    bias = tl.where(ok, 0.0, float("-inf")).to(tl.bfloat16)
    offset = rows[:, None] * 64 + cols[None, :]
    tl.store(BIAS + (qt * N + kt) * 4096 + offset, bias)
    # Forward and both P/DS kernels only visit kt <= qt. Initialize the mirror
    # too so a saved-tensor hook can safely copy the entire allocation.
    if kt < qt:
        tl.store(BIAS + (kt * N + qt) * 4096 + offset, float("-inf"))


@triton.jit
def _qsa_bias_attention_kernel(
    Q,
    KT,
    V,
    BIAS,
    KLIST,
    KCNT,
    OUT,
    LSE,
    stride_qt,
    stride_qh,
    stride_ktt,
    stride_ktr,
    stride_vt,
    stride_vh,
    stride_kl,
    stride_ot,
    stride_oh,
    T,
    maxc,
    scale,
    GROUP: tl.constexpr,
    D: tl.constexpr,
    BQ: tl.constexpr,
    BK: tl.constexpr,
    NQT: tl.constexpr,
    OUT_BF16=None,
    SCORES=None,
):
    # heavy first: query tile i walks the first i+1 key tiles of the causal triangle, so
    # launching the tail tiles first keeps the last wave from being the longest one
    if OUT_BF16 is not None:
        # The BF16 grid schedules all heads of a long query tile together.
        pid_t = NQT - 1 - tl.program_id(1)
        pid_h = tl.program_id(0)
    else:
        pid_t = NQT - 1 - tl.program_id(0)
        pid_h = tl.program_id(1)
    kv_head = pid_h // GROUP

    offs_q = pid_t * BQ + tl.arange(0, BQ)
    offs_d = tl.arange(0, D)
    q_mask = offs_q < T

    q = tl.load(
        Q + offs_q[:, None] * stride_qt + pid_h * stride_qh + offs_d[None, :],
        mask=q_mask[:, None],
        other=0.0,
    )

    # log2 domain so the inner loop only needs ex2
    scale2 = scale * 1.4426950408889634
    m_i = tl.full((BQ,), float("-inf"), tl.float32)
    l_i = tl.zeros((BQ,), tl.float32)
    acc = tl.zeros((BQ, D), tl.float32)

    n_tiles = tl.load(KCNT + pid_t)
    bptr = BIAS + pid_t * maxc * BQ * BK
    rows = tl.arange(0, BQ)
    cols = tl.arange(0, BK)
    boff = rows[:, None] * BK + cols[None, :]

    for i in range(0, n_tiles):
        kt = tl.load(KLIST + pid_t * stride_kl + i)
        offs_k = kt * BK + cols
        k_in = offs_k < T

        # KT is [Hkv, D, T]: the B operand of dot(q, k_tile) is already in [D, BK] layout,
        # so no in-register transposition of K is needed
        k_tile = tl.load(
            KT + kv_head * stride_ktt + offs_d[:, None] * stride_ktr + offs_k[None, :],
            mask=k_in[None, :],
            other=0.0,
        )
        raw = tl.dot(q, k_tile)
        if SCORES is not None:
            # Query tile t has t+1 key tiles. Keep each head's keys contiguous
            # across tiles to match the layout teacher's FP32 reduction order.
            base = pid_t * (pid_t + 1) // 2 * 65536
            stride = (pid_t + 1) * 64
            row = pid_h * 64 + rows
            tl.store(SCORES + base + row[:, None] * stride + offs_k[None, :], raw.to(tl.bfloat16))
        s = raw * scale2 + tl.load(bptr + i * BQ * BK + boff)

        m_new = tl.maximum(m_i, tl.max(s, axis=1))
        m_use = tl.where(m_new == float("-inf"), 0.0, m_new)
        p = tl.exp2(s - m_use[:, None])
        alpha = tl.where(m_i == float("-inf"), 0.0, tl.exp2(m_i - m_use))
        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc = acc * alpha[:, None]
        m_i = m_new

        v_tile = tl.load(
            V + offs_k[:, None] * stride_vt + kv_head * stride_vh + offs_d[None, :],
            mask=k_in[:, None],
            other=0.0,
        )
        acc += tl.dot(p.to(v_tile.dtype), v_tile)

    l_safe = tl.where(l_i == 0.0, 1.0, l_i)
    out = acc / l_safe[:, None]
    tl.store(
        OUT + offs_q[:, None] * stride_ot + pid_h * stride_oh + offs_d[None, :],
        out,
        mask=q_mask[:, None],
    )
    if OUT_BF16 is not None:
        # Save the original FP32 output for backward and return a separate BF16 tensor.
        tl.store(
            OUT_BF16 + offs_q[:, None] * stride_ot + pid_h * stride_oh + offs_d[None, :],
            out,
            mask=q_mask[:, None],
        )
    # m_i is in the log2 domain; only the max term needs the ln(2) factor
    lse = tl.where(m_i == float("-inf"), float("-inf"), m_i * 0.6931471805599453 + tl.log(l_safe))
    tl.store(LSE + pid_h * T + offs_q, lse, mask=q_mask)


def _build_bias4(sel, blk_base):
    """Build the full bias storage for a static BSHD causal plan with 4-token blocks."""
    n = sel.shape[0] // 64
    bias = torch.empty(n * n * 64 * 64, device=sel.device, dtype=torch.bfloat16)
    _qsa_bias4_kernel[(n * (n + 1) // 2,)](
        sel, blk_base, bias, sel.shape[1], sel.stride(0), N=n, num_warps=4
    )
    return bias


def _build_bias(sel, lo, hi, blk_base, tok_base, klist, kcnt, block_size, bq, bk, t, nb):
    nqt, maxc = klist.shape
    bias = torch.empty(nqt * maxc * bq * bk, device=sel.device, dtype=torch.bfloat16)
    _qsa_bias_kernel[(nqt, maxc)](
        sel,
        lo,
        hi,
        blk_base,
        tok_base,
        klist,
        kcnt,
        bias,
        maxc,
        nb,
        t,
        sel.stride(0),
        klist.stride(0),
        BLOCK=block_size,
        BQ=bq,
        BK=bk,
        num_warps=4,
    )
    return bias


class _TreeBackwardCtx:
    """Minimal stand-in for the autograd context of ``_QSABlockSparseAttn``.

    The in-tree backward reads exactly ``saved_tensors``, ``scale``, ``group`` and
    ``block_size``; replaying it on our saved tensors keeps one implementation of dq/dk/dv
    for inputs that require the original backward.
    """

    def __init__(self, saved, scale, group, block_size):
        self.saved_tensors = saved
        self.scale = scale
        self.group = group
        self.block_size = block_size


def _forward_fp32(
    q,
    k,
    v,
    sel,
    lo,
    hi,
    blk_base,
    tok_base,
    block_first,
    block_last,
    scale,
    block_size,
    group,
    saved_bias=None,
    out_bf16=None,
    scores=None,
):
    """Return FP32 output and row log-sum-exp for the bias attention path."""
    t, hq, d = q.shape
    # same tile geometry as the in-tree forward, so the tile list (and therefore the
    # bias, which is indexed by its slot) matches what the tree kernels would walk
    cfg = _launch_configs(block_size)[0]
    if saved_bias is None:
        klist, kcnt = build_tile_index(sel, block_first, block_last, cfg.bq, cfg.bk, block_size)
    else:
        # The per-token bias still enforces sparse selection. Visit the causal
        # envelope in ascending order, including any all-masked tiles.
        n = t // cfg.bq
        ids = torch.arange(n, device=q.device, dtype=torch.int32)
        klist, kcnt = ids.expand(n, n).contiguous(), ids + 1
    # [T, Hkv, D] -> [Hkv, D, T]: one small transpose per call, reused by every head
    kt = k.permute(1, 2, 0).contiguous()
    nb = sel.shape[1]
    # Only the unpacked BSHD adapter supplies a saved causal plan. Its lower
    # bound and token base are zero, and each query's upper bound is its own row.
    if (
        saved_bias is not None
        and (t, hq, k.shape[1], d, block_size, cfg.bq, cfg.bk) == (4096, 16, 2, 256, 4, 64, 64)
        and sel.stride(1) == blk_base.stride(0) == 1
    ):
        bias = _build_bias4(sel, blk_base)
    else:
        bias = _build_bias(
            sel, lo, hi, blk_base, tok_base, klist, kcnt, block_size, cfg.bq, cfg.bk, t, nb
        )
    if saved_bias is not None:
        saved_bias.append(bias.view(klist.shape[0], klist.shape[1], -1))
    o = torch.empty(t, hq, d, device=q.device, dtype=torch.float32)
    lse = torch.empty(hq, t, device=q.device, dtype=torch.float32)
    nqt = klist.shape[0]
    grid = (hq, nqt) if out_bf16 is not None else (nqt, hq)
    _qsa_bias_attention_kernel[grid](
        q,
        kt,
        v,
        bias,
        klist,
        kcnt,
        o,
        lse,
        q.stride(0),
        q.stride(1),
        kt.stride(0),
        kt.stride(1),
        v.stride(0),
        v.stride(1),
        klist.stride(0),
        o.stride(0),
        o.stride(1),
        t,
        klist.shape[1],
        scale,
        GROUP=group,
        D=d,
        BQ=cfg.bq,
        BK=cfg.bk,
        NQT=nqt,
        OUT_BF16=out_bf16,
        SCORES=scores,
        num_warps=cfg.num_warps,
        num_stages=cfg.num_stages,
    )
    return o, lse


class _BiasAttention(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        q,
        k,
        v,
        sel,
        lo,
        hi,
        blk_base,
        tok_base,
        block_first,
        block_last,
        scale,
        block_size,
        causal=False,
        return_scores=False,
    ):
        hq, hkv = q.shape[1], k.shape[1]
        group = hq // hkv
        saved_bias = []
        out_bf16 = None
        if (
            causal
            and (q.shape[0], hq, hkv, q.shape[2], block_size) == (4096, 16, 2, 256, 4)
            and q.dtype == k.dtype == v.dtype == torch.bfloat16
        ):
            out_bf16 = torch.empty(q.shape, dtype=q.dtype, device=q.device)
        scores = q.new_empty(2080 * 16 * 64 * 64) if return_scores else None
        o, lse = _forward_fp32(
            q,
            k,
            v,
            sel,
            lo,
            hi,
            blk_base,
            tok_base,
            block_first,
            block_last,
            scale,
            block_size,
            group,
            saved_bias if causal else None,
            out_bf16=out_bf16,
            scores=scores,
        )
        ctx.save_for_backward(
            q, k, v, sel, lo, hi, blk_base, tok_base, block_first, block_last, o, lse, *saved_bias
        )
        ctx.scale = scale
        ctx.group = group
        ctx.block_size = block_size
        output = out_bf16 if out_bf16 is not None else o.to(q.dtype)
        if scores is not None:
            ctx.mark_non_differentiable(scores)
            ctx.set_materialize_grads(False)
            return output, scores
        return output

    @staticmethod
    def backward(ctx, grad_out, grad_scores=None):
        saved = ctx.saved_tensors
        extra = (None,) * (len(ctx.needs_input_grad) - 12)
        if len(ctx.needs_input_grad) > 12 and not torch.are_deterministic_algorithms_enabled():
            from .backward import maybe_backward

            ret = maybe_backward(
                *saved[:12],
                grad_out.contiguous().to(saved[0].dtype),
                ctx.scale,
                ctx.group,
                ctx.block_size,
                saved_bias=saved[12] if len(saved) > 12 else None,
            )
            if ret is not None:
                return ret + extra
        tree_ctx = _TreeBackwardCtx(saved[:12], ctx.scale, ctx.group, ctx.block_size)
        return _QSABlockSparseAttn.backward(tree_ctx, grad_out) + extra


def _unsupported(t, hq, hkv, d, bq, bk, maxc):
    """Reason string when the bias kernel must not run, else ``None``."""
    if d not in _SUPPORTED_DIMS:
        return f"head dim {d} not in {_SUPPORTED_DIMS}"
    if hq % hkv:
        return f"Hq {hq} is not a multiple of Hkv {hkv}"
    if t % bq or t % bk:
        return f"sequence {t} is not a multiple of the {bq}x{bk} tile"
    if (-(-t // bq)) * maxc * bq * bk * 2 > _BIAS_BYTES_CAP:
        return f"mask bias would exceed {_BIAS_BYTES_CAP >> 20} MiB"
    return None


def try_bias_attention(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    selection,
    block_indices: Tensor,
    block_counts: Tensor,
    scale: float,
    block_size: int,
    *,
    teacher_cache: TeacherScores | None = None,
) -> Tensor | None:
    """Return the bias attention result, or ``None`` to use the bitmap kernel.

    ``q``/``k``/``v`` are ``[b, s, h, d]`` with ``b == 1`` and ``d == 256``.
    The block indices, counts and offsets use the same layout as the bitmap kernel.
    """
    if teacher_cache is not None and teacher_cache.data is not None:
        raise ValueError("QSA teacher scores must be consumed before reuse")
    b, s, hq, d = q.shape
    hkv = k.shape[2]
    if (
        b != 1
        or s == 0
        or getattr(selection, "q_positions", None) is not None
        or k.shape != v.shape
        or k.shape[:2] != q.shape[:2]
        or k.shape[-1] != d
        or hkv == 0
        or not q.is_cuda
        or q.device != k.device
        or q.device != v.device
        or not q.dtype == k.dtype == v.dtype == torch.bfloat16
    ):
        return None
    t = s
    cfg = _launch_configs(block_size)[0]
    reason = _unsupported(t, hq, hkv, d, cfg.bq, cfg.bk, -(-t // cfg.bk))
    if reason is not None:
        return None

    q_f = q.reshape(t, hq, d).contiguous()
    k_f = k.reshape(t, hkv, d).contiguous()
    v_f = v.reshape(t, hkv, d).contiguous()

    # same bitmap the in-tree adapter builds: ids past block_counts are not selection
    ids = block_indices.reshape(t, -1).to(torch.long)
    counts = block_counts.reshape(t).to(torch.long)
    valid = torch.arange(ids.shape[1], device=ids.device)[None, :] < counts[:, None]
    num_blocks = selection.attn_block_bases.numel()
    causal = (
        selection.token_offsets is None
        and cfg.bq == cfg.bk == 64
        and t <= 4096
        and q.dtype == k.dtype == v.dtype == torch.bfloat16
        and not torch.are_deterministic_algorithms_enabled()
    )
    if causal:
        # Repeated invalid ids write the same constant to an unused column.
        bitmap = torch.zeros(t, num_blocks + 1, dtype=torch.uint8, device=ids.device)
        bitmap.scatter_(1, torch.where(valid, ids, num_blocks), 1)
        sel = bitmap[:, :num_blocks]
    else:
        rows = torch.arange(t, device=ids.device)[:, None].expand_as(ids)
        sel = torch.zeros(t, num_blocks, dtype=torch.uint8, device=ids.device)
        sel[rows[valid], ids[valid]] = 1

    # BSHD leaves the offsets unset; its single document starts at token 0
    if selection.token_offsets is None:
        tok_base = torch.zeros(t, dtype=torch.int32, device=ids.device)
    else:
        tok_base = selection.token_offsets.reshape(t).to(torch.int32)
    if selection.attn_block_offsets is None:
        attn_base = torch.zeros(t, dtype=torch.int32, device=ids.device)
    else:
        attn_base = selection.attn_block_offsets.reshape(t).to(torch.int32)
    hi = torch.arange(t, device=ids.device, dtype=torch.int32)
    block_first = selection.attn_block_bases.to(torch.int32)
    block_last = (selection.attn_block_ends.to(torch.int64) - 1).to(torch.int32)

    return_scores = (
        teacher_cache is not None
        and causal
        and (t, hq, hkv, d, block_size) == (4096, 16, 2, 256, 4)
        and q.is_cuda
        and q.device.index == torch.cuda.current_device()
        and not torch.cuda.is_current_stream_capturing()
    )
    out = _BiasAttention.apply(
        q_f,
        k_f,
        v_f,
        sel,
        tok_base,
        hi,
        attn_base,
        tok_base,
        block_first,
        block_last,
        scale,
        block_size,
        causal,
        return_scores,
    )
    if return_scores:
        out, teacher_cache.data = out
    return out.view(b, s, hq, d)
