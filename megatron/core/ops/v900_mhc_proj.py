"""V900 mHC FP32 mapping and RMS with BF16 residual storage, four streams."""

import torch
import triton
import triton.language as tl


@triton.jit
def _split(a):
    hi = a.to(tl.bfloat16)
    return hi, (a - hi.to(tl.float32)).to(tl.bfloat16)


@triton.jit
def _mhc_proj_partial(
    X, W, TMP, N: tl.constexpr, D: tl.constexpr, B: tl.constexpr, K: tl.constexpr
):
    # Split the hidden dimension. Keep only 24 projection sums and a norm per tile.
    i = tl.program_id(0) * B + tl.arange(0, B)
    j = tl.arange(0, 32)
    k = tl.program_id(1) * K + tl.arange(0, K)
    x = tl.load(X + i[:, None] * D + k[None, :], i[:, None] < N, 0.0)
    w = tl.load(W + j[:, None] * D + k[None, :], j[:, None] < 24, 0.0)
    hi, lo = _split(w)
    p = tl.dot(x, tl.trans(lo))
    p = tl.dot(x, tl.trans(hi), p)
    xx = x.to(tl.float32)
    s = tl.sum(xx * xx, 1)
    offset = (tl.program_id(1) * N + i) * 25
    tl.store(TMP + offset[:, None] + j[None, :], p, (i[:, None] < N) & (j[None, :] < 24))
    tl.store(TMP + offset + 24, s, i < N)


@triton.jit
def _mhc_proj_finish(
    TMP,
    Y,
    R,
    N: tl.constexpr,
    D: tl.constexpr,
    K: tl.constexpr,
    NK: tl.constexpr,
    EPS: tl.constexpr,
):
    i = tl.program_id(0)
    k = tl.arange(0, NK)
    j = tl.arange(0, 32)
    pos = (k * N + i) * 25
    val = tl.load(TMP + pos[:, None] + j[None, :], (k[:, None] < (D // K)) & (j[None, :] < 25), 0.0)
    proj = tl.sum(val, 0)
    sq = tl.sum(tl.where(j == 24, proj, 0.0), 0)
    inv = tl.rsqrt(sq / D + EPS)
    tl.store(Y + i * 24 + j, proj * inv, j < 24)
    tl.store(R + i, inv)


@triton.jit
def _mhc_proj_grad(DY, Y, R, G, A, N: tl.constexpr, D: tl.constexpr):
    i = tl.program_id(0) * 16 + tl.arange(0, 16)
    j = tl.arange(0, 32)
    pos = i[:, None] * 24 + j[None, :]
    ok = (i[:, None] < N) & (j[None, :] < 24)
    dy = tl.load(DY + pos, ok, 0.0)
    y = tl.load(Y + pos, ok, 0.0)
    r = tl.load(R + i, i < N, 0.0)
    tl.store(G + pos, dy * r[:, None], ok)
    tl.store(A + i, -tl.sum(y * dy, 1) * (r * r / D), i < N)


@triton.jit
def _mhc_proj_dx(
    X, W, G, A, DX, N: tl.constexpr, D: tl.constexpr, B: tl.constexpr, K: tl.constexpr
):
    i = tl.program_id(0) * B + tl.arange(0, B)
    k = tl.program_id(1) * K + tl.arange(0, K)
    j = tl.arange(0, 32)
    g = tl.load(G + i[:, None] * 24 + j[None, :], (i[:, None] < N) & (j[None, :] < 24), 0.0)
    w = tl.load(W + j[:, None] * D + k[None, :], j[:, None] < 24, 0.0)
    gh, gl = _split(g)
    wh, wl = _split(w)
    # The two cross terms retain the FP32 residual of both factors.
    dx = tl.dot(gl, wh)
    dx = tl.dot(gh, wl, dx)
    dx = tl.dot(gh, wh, dx)
    pos = i[:, None] * D + k[None, :]
    x = tl.load(X + pos, i[:, None] < N, 0.0).to(tl.float32)
    a = tl.load(A + i, i < N, 0.0)
    tl.store(DX + pos, dx + x * a[:, None], i[:, None] < N)


@triton.jit
def _mhc_proj_dw(X, G, DW, N: tl.constexpr, D: tl.constexpr, K: tl.constexpr, BN: tl.constexpr):
    k = tl.program_id(0) * K + tl.arange(0, K)
    j = tl.arange(0, 32)
    acc = tl.full((32, K), 0.0, tl.float32)
    for b in tl.range(0, N, BN):
        i = b + tl.arange(0, BN)
        g = tl.load(G + i[:, None] * 24 + j[None, :], (i[:, None] < N) & (j[None, :] < 24), 0.0)
        x = tl.load(X + i[:, None] * D + k[None, :], i[:, None] < N, 0.0)
        h, l = _split(g)
        acc = tl.dot(tl.trans(l), x, acc)
        acc = tl.dot(tl.trans(h), x, acc)
    tl.store(DW + j[:, None] * D + k[None, :], acc, j[:, None] < 24)


class _Projection(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w, eps):
        """Compute the 24 projection values and inverse RMS from the same input tiles."""
        n, d = x.numel() // x.size(-1), x.size(-1)
        b, k = 32, 256
        parts = torch.empty((d // k, n, 25), device=x.device, dtype=torch.float32)
        y = torch.empty((*x.shape[:-1], 24), device=x.device, dtype=torch.float32)
        r = torch.empty(n, device=x.device, dtype=torch.float32)
        _mhc_proj_partial[(triton.cdiv(n, b), d // k)](x, w, parts, n, d, b, k, num_warps=4)
        _mhc_proj_finish[(n,)](
            parts, y, r, n, d, k, triton.next_power_of_2(d // k), eps, num_warps=4
        )
        ctx.save_for_backward(x, w, y, r)
        return y

    @staticmethod
    def backward(ctx, dy):
        """Use the saved normalization terms for the input and weight gradients."""
        x, w, y, r = ctx.saved_tensors
        n, d = len(r), x.size(-1)
        dx = torch.empty_like(x)
        dw = torch.empty_like(w)
        g = torch.empty_like(y)
        a = torch.empty_like(r)
        _mhc_proj_grad[(triton.cdiv(n, 16),)](dy.contiguous(), y, r, g, a, n, d)
        _mhc_proj_dx[(triton.cdiv(n, 64), d // 128)](x, w, g, a, dx, n, d, 64, 128, num_warps=4)
        _mhc_proj_dw[(d // 64,)](x, g, dw, n, d, 64, 64, num_warps=4, num_stages=2)
        return dx, dw, None


def mhc_project(x, w, eps):
    """Project four concatenated BF16 streams into 24 FP32 mHC logits per token."""
    if not (
        x.ndim == 3
        and x.shape[-1] == 20480
        and x.dtype == torch.bfloat16
        and w.shape == (24, 20480)
        and w.dtype == torch.float32
    ):
        raise ValueError(
            "V900 mHC projection requires BF16 residuals of width 20480 and FP32 [24,20480] weights"
        )
    return _Projection.apply(x.contiguous(), w.contiguous(), eps)
