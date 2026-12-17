"""Partial interleaved RoPE on V4.1 Q, shared KV and attention outputs."""

import torch
import triton
import triton.language as tl


@triton.jit
def _v41_rope(
    X,
    C,
    S,
    Y,
    H: tl.constexpr,
    R: tl.constexpr,
    BACKWARD: tl.constexpr,
    INVERSE: tl.constexpr,
    N: tl.constexpr,
):
    # One program owns entire D512 rows. Preserve the 448 content columns without
    # invoking CatArrayBatchedCopy or reassembling split gradients in autograd.
    row = tl.program_id(0) * R + tl.arange(0, R)
    ok = row[:, None] < N
    base = row[:, None] * 512
    for i in tl.static_range(3):
        ofs = base + i * 128 + tl.arange(0, 128)[None, :]
        data = tl.load(X + ofs, ok, other=0)
        tl.store(Y + ofs, data, ok)
    ofs = base + 384 + tl.arange(0, 64)[None, :]
    tl.store(Y + ofs, tl.load(X + ofs, ok, other=0), ok)
    rot = ofs + 64
    a, b = tl.split(tl.reshape(tl.load(X + rot, ok, other=0), (R, 32, 2)))
    ft = row[:, None] // H * 64 + tl.arange(0, 32)[None, :]
    c0 = tl.load(C + ft, ok, other=0)
    c1 = tl.load(C + ft + 32, ok, other=0)
    s0 = tl.load(S + ft, ok, other=0)
    s1 = tl.load(S + ft + 32, ok, other=0)
    if INVERSE:
        s0 = -s0
        s1 = -s1
    # Native BF16 RoPE rounds both products before addition. The transposed
    # transform exchanges the two sine slots (not the cosine slots).
    if BACKWARD:
        x = (a * c0).to(tl.bfloat16) + (b * s1).to(tl.bfloat16)
        y = (b * c1).to(tl.bfloat16) - (a * s0).to(tl.bfloat16)
    else:
        x = (a * c0).to(tl.bfloat16) - (b * s0).to(tl.bfloat16)
        y = (b * c1).to(tl.bfloat16) + (a * s1).to(tl.bfloat16)
    tl.store(Y + rot, tl.reshape(tl.join(x, y), (R, 64)), ok)


def _apply(x, cos, sin, inverse, backward):
    x = x.contiguous()
    n = x.numel() // 512
    out = torch.empty_like(x)
    with torch.cuda.device(x.device):
        _v41_rope[(triton.cdiv(n, 8),)](
            x,
            cos,
            sin,
            out,
            n // len(x),
            8,
            backward,
            inverse,
            n,
            num_warps=4,
            enable_fp_fusion=False,
        )
    return out


class _PartialRoPE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, cos, sin, inverse):
        """Rotate the suffix and copy the remaining channels in the same pass."""
        ctx.save_for_backward(cos, sin)
        ctx.inverse = inverse
        return _apply(x, cos, sin, inverse, False)

    @staticmethod
    def backward(ctx, dy):
        """Apply the transposed rotation to the incoming gradient."""
        return _apply(dy, *ctx.saved_tensors, ctx.inverse, True), None, None, None


def partial_rope(x, freqs, inverse=False):
    """Interleaved pairs, SBHD, one batch, mscale=1.0, non-learnable RoPE."""
    if not (
        x.ndim in (3, 4)
        and x.shape[1] == 1
        and x.size(-1) == 512
        and x.dtype == torch.bfloat16
        and x.is_cuda
        and x.device == freqs.device
        and x.numel()
        and not freqs.requires_grad
        and freqs.size(0) >= x.size(0)
        and freqs.shape[1:] == (1, 1, 64)
    ):
        raise ValueError(
            "V41 partial RoPE expects BF16 [S,1,(H,)512] and fixed [S,1,1,64] frequencies"
        )
    freqs = freqs[: len(x)]
    cos = freqs.cos().to(x.dtype).contiguous()
    sin = freqs.sin().to(x.dtype).contiguous()
    return _PartialRoPE.apply(x, cos, sin, inverse)
