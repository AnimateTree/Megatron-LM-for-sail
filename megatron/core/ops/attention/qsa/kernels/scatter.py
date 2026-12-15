# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Scatter block-key gradients using a histogram, prefix scan, placement and FP32 reduction."""

from __future__ import annotations

import torch

try:
    import triton
    import triton.language as tl

    HAVE_TRITON = True
except ImportError:  # pragma: no cover
    HAVE_TRITON = False

__all__ = ["gather_blocks", "grouped_scatter_add", "torch_scatter_add", "supported"]

_DEF = dict(chunk=64, block=256, slots=16, zr=8, w_hist=4, w_place=4, w_reduce=4)
_MAX_ROWS = 4096


if HAVE_TRITON:

    # ------------------------------------------------------------------ H: hist
    @triton.jit
    def _hist_kernel(
        idx_ptr,
        istride,
        hist_ptr,
        out_ptr,
        n,
        R: tl.constexpr,
        D: tl.constexpr,
        P: tl.constexpr,
        BLOCK: tl.constexpr,
        ZR: tl.constexpr,
    ):
        pid = tl.program_id(0)
        # zero the (ZR, D) slab of out owned by this program -> no torch.zeros
        zr = pid * ZR + tl.arange(0, ZR)
        cols = tl.arange(0, D)
        tl.store(
            out_ptr + zr[:, None] * D + cols[None, :],
            tl.zeros((ZR, D), tl.float32),
            mask=(zr < R)[:, None],
        )
        # histogram of destination ids into a per-program private slot
        slot = pid % P
        off = pid * BLOCK + tl.arange(0, BLOCK)
        m = off < n
        d = tl.load(idx_ptr + off * istride, mask=m, other=0).to(tl.int32)
        ok = m & (d >= 0) & (d < R)
        tl.atomic_add(hist_ptr + slot * R + d, 1, mask=ok, sem="relaxed")

    # ------------------------------------------------------------------ S: scan
    @triton.jit
    def _scan_kernel(
        hist_ptr,
        cnt_ptr,
        off_ptr,
        base_ptr,
        cur_ptr,
        cdest_ptr,
        R: tl.constexpr,
        P: tl.constexpr,
        CHUNK: tl.constexpr,
        NG: tl.constexpr,
    ):
        r = tl.arange(0, R)
        ps = tl.arange(0, P)
        h = tl.load(hist_ptr + ps[:, None] * R + r[None, :])  # (P, R)
        cnt = tl.sum(h, 0)
        per = ((cnt + (CHUNK - 1)) // CHUNK) * CHUNK  # padded counts
        off = tl.cumsum(per, 0) - per  # exclusive prefix
        incl = tl.cumsum(h, 0)
        base = off[None, :] + incl - h  # per-slot base
        tl.store(cnt_ptr + r, cnt)
        tl.store(off_ptr + r, off)
        zero = tl.zeros((P, R), tl.int32)
        tl.store(base_ptr + ps[:, None] * R + r[None, :], base)
        tl.store(cur_ptr + ps[:, None] * R + r[None, :], zero)
        tl.store(hist_ptr + ps[:, None] * R + r[None, :], zero)  # ready for next call
        q = tl.arange(0, 1024)
        for i in tl.static_range(NG // 1024):
            tl.store(cdest_ptr + i * 1024 + q, -1)

    # ---------------------------------------------------------------- P: place
    @triton.jit
    def _place_kernel(
        idx_ptr,
        istride,
        base_ptr,
        cur_ptr,
        order_ptr,
        cdest_ptr,
        n,
        R: tl.constexpr,
        P: tl.constexpr,
        CHUNK: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        pid = tl.program_id(0)
        slot = pid % P
        i = pid * BLOCK + tl.arange(0, BLOCK)
        m = i < n
        d = tl.load(idx_ptr + i * istride, mask=m, other=0).to(tl.int32)
        ok = m & (d >= 0) & (d < R)
        base = tl.load(base_ptr + slot * R + d, mask=ok, other=0)
        pos = base + tl.atomic_add(cur_ptr + slot * R + d, 1, mask=ok, sem="relaxed")
        tl.store(order_ptr + pos, i.to(tl.int32), mask=ok)
        # every position of one padded segment carries the same dest
        tl.store(cdest_ptr + (pos // CHUNK), d, mask=ok)

    # --------------------------------------------------------------- R: reduce
    @triton.jit
    def _reduce_kernel(
        order_ptr,
        cnt_ptr,
        off_ptr,
        cdest_ptr,
        src_ptr,
        out_ptr,
        D: tl.constexpr,
        CHUNK: tl.constexpr,
    ):
        p = tl.program_id(0)
        d = tl.load(cdest_ptr + p)
        if d >= 0:
            base = p * CHUNK
            start = tl.load(off_ptr + d)
            c = tl.load(cnt_ptr + d)
            j = base + tl.arange(0, CHUNK)
            m = j < start + c
            rows = tl.load(order_ptr + j, mask=m, other=0).to(tl.int64)
            cols = tl.arange(0, D)
            v = tl.load(src_ptr + rows[:, None] * D + cols[None, :], mask=m[:, None], other=0.0)
            acc = tl.sum(v.to(tl.float32), 0)
            tl.atomic_add(out_ptr + d.to(tl.int64) * D + cols, acc, sem="relaxed")


# --------------------------------------------------------------------- helpers
def supported(idx: torch.Tensor, src: torch.Tensor, rows: int) -> bool:
    """Check row, dtype, layout and capture restrictions for the phase kernels."""
    if not HAVE_TRITON:
        return False
    if not (src.is_cuda and idx.is_cuda and src.dim() == 2 and idx.dim() in (1, 2)):
        return False
    if src.dtype is not torch.bfloat16 or idx.dtype not in (torch.int32, torch.int64):
        return False
    if idx.device != src.device or idx.shape[0] != src.shape[0] or not src.is_contiguous():
        return False
    if idx.dim() == 2 and (idx.shape[1] == 0 or idx.stride(1) != 0):
        # Only a column-broadcast 2-D index is equivalent to the 1-D layout the
        # kernels read (they touch column 0 only).
        return False
    if src.shape[0] > 2**31 - 1 - rows * _DEF["chunk"]:
        return False
    if torch.cuda.is_current_stream_capturing():
        return False
    dim = int(src.shape[1])
    if rows <= 0 or rows > _MAX_ROWS or rows & (rows - 1) != 0:
        return False
    return 0 < dim <= 256 and (dim & (dim - 1)) == 0


def torch_scatter_add(idx: torch.Tensor, src: torch.Tensor, rows: int) -> torch.Tensor:
    """FP32 scatter reference. Ignore invalid rows, including NaN sources."""
    flat = idx.reshape(-1).long()
    if flat.numel() != src.shape[0]:
        raise ValueError("expected one destination index per source row")
    # A separate sink row avoids boolean indexing (and its data-dependent output shape).
    dst = torch.where((flat >= 0) & (flat < rows), flat, rows)
    acc = torch.zeros(rows + 1, src.shape[1], dtype=torch.float32, device=src.device)
    acc.index_add_(0, dst, src.float())
    return acc[:rows]


_WS = {}


def plan(rows: int, n: int, dim: int, device):
    """Allocate / fetch the reusable workspace for one (shape, device, cfg)."""
    cfg = dict(_DEF)
    chunk, block, slots = cfg["chunk"], cfg["block"], cfg["slots"]
    ng = (n + chunk - 1) // chunk + rows  # upper bound on chunks
    ng_alloc = ((ng + 1023) // 1024) * 1024  # scan clears 1024 at a time
    key = (
        rows,
        n,
        dim,
        device.index,
        chunk,
        block,
        slots,
        ng_alloc,
        torch.cuda.current_stream(device).cuda_stream,
    )
    ws = _WS.get(key)
    if ws is not None:
        return ws
    if len(_WS) >= 8:
        _WS.pop(next(iter(_WS)))
    dev = device
    ws = dict(
        cfg=cfg,
        rows=rows,
        n=n,
        dim=dim,
        chunk=chunk,
        ng=ng_alloc,
        hist=torch.zeros(slots, rows, dtype=torch.int32, device=dev),
        cnt=torch.empty(rows, dtype=torch.int32, device=dev),
        off=torch.empty(rows, dtype=torch.int32, device=dev),
        base=torch.empty(slots, rows, dtype=torch.int32, device=dev),
        cur=torch.zeros(slots, rows, dtype=torch.int32, device=dev),
        order=torch.empty(n + rows * chunk, dtype=torch.int32, device=dev),
        cdest=torch.full((ng_alloc,), -1, dtype=torch.int32, device=dev),
        grid_hist=(max((n + block - 1) // block, (rows + cfg["zr"] - 1) // cfg["zr"]),),
        grid_place=((n + block - 1) // block,),
        grid_reduce=(ng_alloc,),
    )
    _WS[key] = ws
    return ws


def grouped_scatter_add(
    idx: torch.Tensor, src: torch.Tensor, rows: int, out: torch.Tensor | None = None
):
    """Return fp32 ``out`` with ``out[idx[r]] += src[r]`` accumulated in fp32."""
    n, dim = src.shape
    if not supported(idx, src, rows):
        raise ValueError("shape/dtype not supported by qsa_grouped_scatter")
    if out is not None and (
        out.shape != (rows, dim)
        or out.dtype != torch.float32
        or out.device != src.device
        or not out.is_contiguous()
    ):
        raise ValueError("out must be a contiguous fp32 tensor of shape (rows, dim) on src.device")
    # The phase reduction uses unordered FP32 atomics. Let PyTorch select its
    # deterministic index_add_ implementation when reproducibility is required.
    if torch.are_deterministic_algorithms_enabled():
        flat = idx[:, 0] if idx.dim() == 2 else idx
        ref = torch_scatter_add(flat, src, rows)
        return ref if out is None else out.copy_(ref)
    if out is None:
        out = torch.empty(rows, dim, dtype=torch.float32, device=src.device)
    if n == 0:
        return out.zero_()

    istride = int(idx.stride(0))
    ws = plan(rows, n, dim, src.device)
    cfg = ws["cfg"]
    chunk, slots = ws["chunk"], cfg["slots"]
    _hist_kernel[ws["grid_hist"]](
        idx,
        istride,
        ws["hist"],
        out,
        n,
        R=rows,
        D=dim,
        P=slots,
        BLOCK=cfg["block"],
        ZR=cfg["zr"],
        num_warps=cfg["w_hist"],
    )
    _scan_kernel[(1,)](
        ws["hist"],
        ws["cnt"],
        ws["off"],
        ws["base"],
        ws["cur"],
        ws["cdest"],
        R=rows,
        P=slots,
        CHUNK=chunk,
        NG=ws["ng"],
        num_warps=8,
    )
    _place_kernel[ws["grid_place"]](
        idx,
        istride,
        ws["base"],
        ws["cur"],
        ws["order"],
        ws["cdest"],
        n,
        R=rows,
        P=slots,
        CHUNK=chunk,
        BLOCK=cfg["block"],
        num_warps=cfg["w_place"],
    )
    _reduce_kernel[ws["grid_reduce"]](
        ws["order"],
        ws["cnt"],
        ws["off"],
        ws["cdest"],
        src,
        out,
        D=dim,
        CHUNK=chunk,
        num_warps=cfg["w_reduce"],
    )
    return out


class _CoalescedBlockGather(torch.autograd.Function):
    """Flatten batches so one program can accumulate one contiguous block-key row."""

    @staticmethod
    def forward(ctx, keys, flat_idx, out_shape):
        ctx.save_for_backward(flat_idx)
        ctx.rows = keys.size(0)
        return keys.index_select(0, flat_idx).view(out_shape)

    @staticmethod
    def backward(ctx, grad_out):
        (idx,) = ctx.saved_tensors
        src = grad_out.reshape(-1, grad_out.size(-1))
        if supported(idx, src, ctx.rows):
            grad = grouped_scatter_add(idx, src, ctx.rows)
        else:
            grad = torch_scatter_add(idx, src, ctx.rows)
        return grad.to(src.dtype), None, None


def gather_blocks(keys, blocks):
    """Select a batch's block keys, accumulating duplicate indices in FP32."""
    batch, count, dim = keys.shape
    indices = blocks.reshape(batch, blocks.size(1) * blocks.size(2))
    if batch > 1:
        indices = indices + torch.arange(batch, device=blocks.device).view(batch, 1) * count
    return _CoalescedBlockGather.apply(
        keys.reshape(batch * count, dim), indices.flatten(), (*blocks.shape, dim)
    )
