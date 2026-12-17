"""FP32 residual mixing and contraction for four-stream single-pass mHC on V900."""

import torch
import triton
import triton.language as tl


@triton.jit
def _combine4(a, b, c, d, coeff, stride: tl.constexpr):
    z = a * tl.load(coeff).to(tl.float32)
    z += b * tl.load(coeff + stride).to(tl.float32)
    z += c * tl.load(coeff + 2 * stride).to(tl.float32)
    return z + d * tl.load(coeff + 3 * stride).to(tl.float32)


@triton.jit
def _mhc_mix_fwd(A, R, P, X, Y, D: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    col = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    off = row * 4 * D + col
    r0 = tl.load(R + off).to(tl.float32)
    r1 = tl.load(R + off + D).to(tl.float32)
    r2 = tl.load(R + off + 2 * D).to(tl.float32)
    r3 = tl.load(R + off + 3 * D).to(tl.float32)
    x = tl.load(X + row * D + col).to(tl.float32)
    for j in tl.static_range(4):
        mixed = _combine4(r0, r1, r2, r3, A + row * 16 + j, 4)
        y = mixed + x * tl.load(P + row * 4 + j).to(tl.float32)
        tl.store(Y + off + j * D, y)


@triton.jit
def _mhc_mix_bwd(A, R, P, X, DY, DR, DX, TMP, D: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    tile = tl.program_id(1)
    col = tile * BLOCK + tl.arange(0, BLOCK)
    off = row * 4 * D + col
    g0 = tl.load(DY + off).to(tl.float32)
    g1 = tl.load(DY + off + D).to(tl.float32)
    g2 = tl.load(DY + off + 2 * D).to(tl.float32)
    g3 = tl.load(DY + off + 3 * D).to(tl.float32)
    # dA = R @ dY.T and dP = X @ dY.T share the same four dY vectors.
    # Use a fixed two-stage reduction across the hidden dimension (no atomics).
    chunks: tl.constexpr = D // BLOCK
    for i in tl.static_range(5):
        if i < 4:
            src = tl.load(R + off + i * D).to(tl.float32)
            dr = _combine4(g0, g1, g2, g3, A + row * 16 + i * 4, 1)
            tl.store(DR + off + i * D, dr)
        else:
            src = tl.load(X + row * D + col).to(tl.float32)
            dx = _combine4(g0, g1, g2, g3, P + row * 4, 1)
            tl.store(DX + row * D + col, dx)
        part = TMP + (row * 20 + i * 4) * chunks + tile
        tl.store(part, tl.sum(src * g0, axis=0))
        tl.store(part + chunks, tl.sum(src * g1, axis=0))
        tl.store(part + 2 * chunks, tl.sum(src * g2, axis=0))
        tl.store(part + 3 * chunks, tl.sum(src * g3, axis=0))


@triton.jit
def _mhc_aggregate_fwd(R, PRE, Y, D: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    col = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    off = row * 4 * D + col
    r0 = tl.load(R + off).to(tl.float32)
    r1 = tl.load(R + off + D).to(tl.float32)
    r2 = tl.load(R + off + 2 * D).to(tl.float32)
    r3 = tl.load(R + off + 3 * D).to(tl.float32)
    tl.store(Y + row * D + col, _combine4(r0, r1, r2, r3, PRE + row * 4, 1))


@triton.jit
def _mhc_aggregate_bwd(R, PRE, DY, DR, TMP, D: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    tile = tl.program_id(1)
    col = tile * BLOCK + tl.arange(0, BLOCK)
    g = tl.load(DY + row * D + col).to(tl.float32)
    for i in tl.static_range(4):
        off = (row * 4 + i) * D + col
        r = tl.load(R + off).to(tl.float32)
        tl.store(DR + off, g * tl.load(PRE + row * 4 + i).to(tl.float32))
        tl.store(TMP + (row * 4 + i) * (D // BLOCK) + tile, tl.sum(g * r, axis=0))


@triton.jit
def _mhc_coeff_reduce(TMP, DA, DP, CHUNKS: tl.constexpr, W: tl.constexpr, MIX: tl.constexpr):
    row = tl.program_id(0)
    tile = tl.arange(0, W)
    if MIX:
        col = tl.arange(0, 16)
        ptr = TMP + (row * 20 + col[:, None]) * CHUNKS + tile[None, :]
        partials = tl.load(ptr, tile[None, :] < CHUNKS, 0.0)
        tl.store(DA + row * 16 + col, tl.sum(partials, axis=1))
        offset = row * 20 + 16
    else:
        offset = row * 4
    index = tl.arange(0, 4)
    pp = TMP + (offset + index[:, None]) * CHUNKS + tile[None, :]
    tail = tl.load(pp, tile[None, :] < CHUNKS, 0.0)
    tl.store(DP + row * 4 + index, tl.sum(tail, axis=1))


# Five tiles span 5120 channels, including the final tile. Keep each of the
# 20 dot reductions inside a single warp before the cross-tile reduction.
_MIX_TILE = 1024
_MIX_WARPS = 1
_PRE_TILE = 1024
_PRE_WARPS = 4


class _Mix(torch.autograd.Function):
    @staticmethod
    def forward(ctx, a, r, p, x):
        """Mix the residual streams and add the scaled branch output."""
        d = r.size(-1)
        n = x.numel() // d
        y = torch.empty_like(r, dtype=x.dtype)
        _mhc_mix_fwd[(n, d // _MIX_TILE)](a, r, p, x, y, d, _MIX_TILE, num_warps=_MIX_WARPS)
        ctx.save_for_backward(a, r, p, x)
        return y

    @staticmethod
    def backward(ctx, dy):
        """Reduce the 4 × 4 matrix and branch coefficient gradients across hidden tiles."""
        a, r, p, x = ctx.saved_tensors
        d = r.size(-1)
        n = x.numel() // d
        chunks = d // _MIX_TILE
        buf = torch.empty((n, 20, chunks), dtype=torch.float32, device=r.device)
        da, dr, dp, dx = (torch.empty_like(t) for t in (a, r, p, x))
        _mhc_mix_bwd[(n, chunks)](
            a, r, p, x, dy.contiguous(), dr, dx, buf, d, _MIX_TILE, num_warps=_MIX_WARPS
        )
        _mhc_coeff_reduce[(n,)](buf, da, dp, chunks, triton.next_power_of_2(chunks), True)
        return da, dr, dp, dx


class _Aggregate(torch.autograd.Function):
    @staticmethod
    def forward(ctx, r, pre):
        """Combine the four input streams using the per-token pre-mix coefficients."""
        s, b, _, d = r.shape
        y = torch.empty((s, b, d), dtype=r.dtype, device=r.device)
        _mhc_aggregate_fwd[(s * b, d // _PRE_TILE)](r, pre, y, d, _PRE_TILE, num_warps=_PRE_WARPS)
        ctx.save_for_backward(r, pre)
        return y

    @staticmethod
    def backward(ctx, dy):
        """Propagate stream gradients and reduce the four pre-mix gradients per token."""
        r, pre = ctx.saved_tensors
        s, b, _, d = r.shape
        chunks = d // _PRE_TILE
        buf = torch.empty((s * b, 4, chunks), dtype=torch.float32, device=r.device)
        dr, dp = torch.empty_like(r), torch.empty_like(pre)
        _mhc_aggregate_bwd[(s * b, chunks)](
            r, pre, dy.contiguous(), dr, buf, d, _PRE_TILE, num_warps=_PRE_WARPS
        )
        _mhc_coeff_reduce[(s * b,)](buf, None, dp, chunks, triton.next_power_of_2(chunks), False)
        return dr, dp


def _check_streams(streams, weights):
    if (
        streams.ndim != 4
        or streams.size(2) != 4
        or streams.size(-1) != 5120
        or weights.shape != streams.shape[:3]
        or not streams.numel()
    ):
        raise ValueError("V900 mHC requires non-empty [S,B,4,5120] streams and [S,B,4] weights")


def mhc_bda(h_res, streams, h_post, x):
    """Mix four residual streams and expand a bias-free branch with dropout disabled."""
    _check_streams(streams, h_post)
    if h_res.shape != (*h_post.shape, 4) or x.shape != (*h_post.shape[:2], streams.size(-1)):
        raise ValueError("Expected [S,B,4,4] mixing weights and [S,B,5120] branch")
    return _Mix.apply(h_res.contiguous(), streams.contiguous(), h_post.contiguous(), x.contiguous())


def mhc_aggregate(streams, pre_mix):
    """Apply the previous sublayer's pre-mix, including final stack contraction."""
    _check_streams(streams, pre_mix)
    return _Aggregate.apply(streams.contiguous(), pre_mix.contiguous())
