"""Single-pass four-stream mHC coefficients and Sinkhorn on the V900."""

import torch
import triton
import triton.language as tl


@triton.jit
def _mhc_coeff_fwd(
    X,
    A,
    B,
    C,
    BIAS,
    PRE,
    POST,
    RES,
    STATES,
    T,
    H_EPS: tl.constexpr,
    ITERS: tl.constexpr,
    EPS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    t = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    lane = tl.arange(0, 4)
    x = t[:, None] * 24 + lane[None, :]
    valid = t < T
    a = tl.load(A)
    b = tl.load(B)
    c = tl.load(C)
    pre = tl.load(X + x, valid[:, None], 0.0) * a + tl.load(BIAS + lane)[None, :]
    post = tl.load(X + x + 4, valid[:, None], 0.0) * b + tl.load(BIAS + lane + 4)[None, :]
    out = t[:, None] * 4 + lane[None, :]
    tl.store(PRE + out, tl.sigmoid(pre) + H_EPS, valid[:, None])
    tl.store(POST + out, 2.0 * tl.sigmoid(post), valid[:, None])

    k = lane[:, None] * 4 + lane[None, :]
    m = tl.load(X + t[:, None, None] * 24 + 8 + k[None, :, :], valid[:, None, None], 0.0)
    m = m * c + tl.load(BIAS + 8 + k)[None, :, :]
    m = tl.exp(m - tl.max(m, 2)[:, :, None])
    m = m / tl.sum(m, 2)[:, :, None]
    offset = t[:, None, None] * 16 + k[None, :, :]
    # Save softmax before the additive epsilon and only the column-normalized
    # states. The last state is already available as the operator output.
    tl.store(STATES + offset, m, valid[:, None, None])
    m = m + EPS
    m = m / (tl.sum(m, 1)[:, None, :] + EPS)
    for step in tl.range(1, ITERS, num_stages=1):
        tl.store(STATES + step * T * 16 + offset, m, valid[:, None, None])
        m = m / (tl.sum(m, 2)[:, :, None] + EPS)
        m = m / (tl.sum(m, 1)[:, None, :] + EPS)
    tl.store(RES + offset, m, valid[:, None, None])


@triton.jit
def _mhc_coeff_bwd(
    X,
    A,
    B,
    C,
    PRE,
    POST,
    RES,
    STATES,
    DPRE,
    DPOST,
    DRES,
    DX,
    PARTIAL,
    T,
    H_EPS: tl.constexpr,
    ITERS: tl.constexpr,
    EPS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    t = pid * BLOCK + tl.arange(0, BLOCK)
    valid = t < T
    lane = tl.arange(0, 4)
    k = lane[:, None] * 4 + lane[None, :]
    offset = t[:, None, None] * 16 + k[None, :, :]
    dy = tl.load(DRES + offset, valid[:, None, None], 0.0)
    current = tl.load(RES + offset, valid[:, None, None], 0.0)
    # For y = x / (sum(x) + eps), dx = (dy - sum(dy * y)) / (sum(x) + eps).
    for back in tl.range(0, ITERS - 1, num_stages=1):
        previous = tl.load(STATES + (ITERS - 1 - back) * T * 16 + offset, valid[:, None, None], 0.0)
        row_sum = tl.sum(previous, 2)[:, :, None] + EPS
        row = previous / row_sum
        dy = (dy - tl.sum(dy * current, 1)[:, None, :]) / (tl.sum(row, 1)[:, None, :] + EPS)
        dy = (dy - tl.sum(dy * row, 2)[:, :, None]) / row_sum
        current = previous
    soft = tl.load(STATES + offset, valid[:, None, None], 0.0)
    dy = (dy - tl.sum(dy * current, 1)[:, None, :]) / (tl.sum(soft + EPS, 1)[:, None, :] + EPS)
    dy = soft * (dy - tl.sum(dy * soft, 2)[:, :, None])
    x = t[:, None, None] * 24 + 8 + k[None, :, :]
    dc = dy * tl.load(X + x, valid[:, None, None], 0.0)
    tl.store(DX + x, dy * tl.load(C), valid[:, None, None])
    tl.store(PARTIAL + pid * 27 + 8 + k, tl.sum(dy, 0))
    tl.store(PARTIAL + pid * 27 + 26, tl.sum(dc))

    out = t[:, None] * 4 + lane[None, :]
    pre = tl.load(PRE + out, valid[:, None], 0.0) - H_EPS
    post = tl.load(POST + out, valid[:, None], 0.0) * 0.5
    dp = tl.load(DPRE + out, valid[:, None], 0.0) * pre * (1.0 - pre)
    dq = tl.load(DPOST + out, valid[:, None], 0.0) * 2.0 * post * (1.0 - post)
    z = t[:, None] * 24 + lane[None, :]
    da = tl.load(X + z, valid[:, None], 0.0) * dp
    db = tl.load(X + z + 4, valid[:, None], 0.0) * dq
    tl.store(DX + z, dp * tl.load(A), valid[:, None])
    tl.store(DX + z + 4, dq * tl.load(B), valid[:, None])
    tl.store(PARTIAL + pid * 27 + lane, tl.sum(dp, 0))
    tl.store(PARTIAL + pid * 27 + 4 + lane, tl.sum(dq, 0))
    tl.store(PARTIAL + pid * 27 + 24, tl.sum(da))
    tl.store(PARTIAL + pid * 27 + 25, tl.sum(db))


class _MHCCoefficients(torch.autograd.Function):
    @staticmethod
    def forward(ctx, projected, alpha_pre, alpha_post, alpha_res, bias, h_eps, iterations, eps):
        """Generate the pre, post and residual coefficients for each token."""
        shape = projected.shape[:-1]
        t = projected.numel() // 24
        pre = projected.new_empty((*shape, 4))
        post = torch.empty_like(pre)
        residual = projected.new_empty((*shape, 4, 4))
        states = projected.new_empty((iterations, t, 16))
        block = 8
        _mhc_coeff_fwd[(triton.cdiv(t, block),)](
            projected,
            alpha_pre,
            alpha_post,
            alpha_res,
            bias,
            pre,
            post,
            residual,
            states,
            t,
            h_eps,
            iterations,
            eps,
            block,
            num_warps=1,
        )
        ctx.save_for_backward(
            projected, alpha_pre, alpha_post, alpha_res, pre, post, residual, states
        )
        ctx.args = t, h_eps, iterations, eps, block
        return pre, post, residual

    @staticmethod
    def backward(ctx, dpre, dpost, dres):
        """Differentiate the coefficient activations and Sinkhorn iterations."""
        x, a, b, c, pre, post, res, states = ctx.saved_tensors
        t, h_eps, iterations, eps, block = ctx.args
        dx = torch.empty_like(x)
        parts = x.new_empty((triton.cdiv(t, block), 27))
        _mhc_coeff_bwd[(parts.shape[0],)](
            x,
            a,
            b,
            c,
            pre,
            post,
            res,
            states,
            dpre.contiguous(),
            dpost.contiguous(),
            dres.contiguous(),
            dx,
            parts,
            t,
            h_eps,
            iterations,
            eps,
            block,
            num_warps=1,
        )
        grad = parts.sum(0)
        return dx, grad[24:25], grad[25:26], grad[26:27], grad[:24], None, None, None


def mhc_coefficients(projected, alpha_pre, alpha_post, alpha_res, bias, h_eps, iterations, eps):
    """Return pre-mix weights, post-mix weights and the normalized residual matrix."""
    params = (projected, alpha_pre, alpha_post, alpha_res, bias)
    if not (
        projected.is_cuda
        and projected.numel()
        and projected.shape[-1] == 24
        and all(p.shape == (1,) for p in params[1:4])
        and bias.shape == (24,)
        and iterations >= 1
        and all(p.dtype == torch.float32 and p.device == projected.device for p in params)
    ):
        raise ValueError("Expected four-stream FP32 coefficients and at least one Sinkhorn step")
    return _MHCCoefficients.apply(
        projected.contiguous(),
        alpha_pre,
        alpha_post,
        alpha_res,
        bias.contiguous(),
        h_eps,
        iterations,
        eps,
    )
