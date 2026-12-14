# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Experimental BF16 training seam for two successive single-pass mHC sublayers.

One program owns all four streams of a token. No inter-CTA synchronization.
The layout follows HyperConnectionModule (source, destination residual matrix).
The mixed activation is rounded to BF16 before the pre-norm, as in training.
"""

import torch
import triton
import triton.language as tl

from megatron.core.fusions.fused_mhc_kernels import _triton_h_post_bda_bwd, _triton_sinkhorn_bwd
from megatron.core.utils import ensure_params_ready


@triton.jit
def _update(token, col, branch, r0, r1, r2, r3, POST, RES, Z, J: tl.constexpr, D: tl.constexpr):
    v = branch * tl.load(POST + token * 4 + J)
    v = tl.fma(r0, tl.load(RES + token * 16 + J), v)
    v = tl.fma(r1, tl.load(RES + token * 16 + 4 + J), v)
    v = tl.fma(r2, tl.load(RES + token * 16 + 8 + J), v)
    v = tl.fma(r3, tl.load(RES + token * 16 + 12 + J), v)
    rounded = v.to(tl.bfloat16)
    tl.store(Z + (token * 4 + J) * D + col, rounded, col < D)
    return rounded.to(tl.float32)


@triton.jit
def _mega_forward(
    R,
    BRANCH,
    RES,
    POST,
    PREV,
    W,
    AP,
    AO,
    AR,
    BIAS,
    GAMMA,
    Z,
    Y,
    PRE,
    NEWPOST,
    NEWRES,
    PROJ,
    INV,
    MIX,
    NINV,
    INIT,
    D: tl.constexpr,
    B: tl.constexpr,
    EPS: tl.constexpr,
    MAP_EPS: tl.constexpr,
    NORM_EPS: tl.constexpr,
    ITERS: tl.constexpr,
):
    token = tl.program_id(0)
    col = tl.arange(0, B)
    valid = col < D
    offset = token * 4 * D + col
    r0 = tl.load(R + offset, valid, 0).to(tl.float32)
    r1 = tl.load(R + offset + D, valid, 0).to(tl.float32)
    r2 = tl.load(R + offset + 2 * D, valid, 0).to(tl.float32)
    r3 = tl.load(R + offset + 3 * D, valid, 0).to(tl.float32)
    branch = tl.load(BRANCH + token * D + col, valid, 0).to(tl.float32)
    z0 = _update(token, col, branch, r0, r1, r2, r3, POST, RES, Z, 0, D)
    z1 = _update(token, col, branch, r0, r1, r2, r3, POST, RES, Z, 1, D)
    z2 = _update(token, col, branch, r0, r1, r2, r3, POST, RES, Z, 2, D)
    z3 = _update(token, col, branch, r0, r1, r2, r3, POST, RES, Z, 3, D)
    pre = PREV + token * 4
    mixed = z0 * tl.load(pre)
    mixed = tl.fma(z1, tl.load(pre + 1), mixed)
    mixed = tl.fma(z2, tl.load(pre + 2), mixed)
    mixed = tl.fma(z3, tl.load(pre + 3), mixed).to(tl.bfloat16).to(tl.float32)
    norm_inv = tl.rsqrt(tl.sum(mixed * mixed, 0) / D + NORM_EPS)
    tl.store(MIX + token * D + col, mixed, valid)
    tl.store(NINV + token, norm_inv)
    gamma = tl.load(GAMMA + col, valid, 0).to(tl.float32)
    tl.store(Y + token * D + col, mixed * norm_inv * gamma, valid)
    inv = tl.rsqrt(tl.sum(z0 * z0 + z1 * z1 + z2 * z2 + z3 * z3, 0) / (4 * D) + MAP_EPS)
    tl.store(INV + token, inv)
    lane = tl.arange(0, 32)
    logits = tl.full((32,), 0, tl.float32)
    # Keep the 4 pre, 4 post and 16 residual logits on chip through Sinkhorn.
    for i in range(24):
        row = W + i * 4 * D + col
        value = z0 * tl.load(row, valid, 0)
        value = tl.fma(z1, tl.load(row + D, valid, 0), value)
        value = tl.fma(z2, tl.load(row + 2 * D, valid, 0), value)
        value = tl.fma(z3, tl.load(row + 3 * D, valid, 0), value)
        dot = tl.sum(value, 0)
        tl.store(PROJ + token * 24 + i, dot)
        scale = tl.where(i < 4, tl.load(AP), tl.where(i < 8, tl.load(AO), tl.load(AR)))
        logits = tl.where(lane == i, dot * inv * scale + tl.load(BIAS + i), logits)
    small = tl.arange(0, 4)
    tl.store(PRE + token * 4 + small, tl.sigmoid(tl.gather(logits, small, 0)) + EPS)
    tl.store(NEWPOST + token * 4 + small, 2 * tl.sigmoid(tl.gather(logits, small + 4, 0)))
    matrix = tl.reshape(tl.gather(logits, 8 + tl.arange(0, 16), 0), (4, 4))
    matrix = tl.exp2((matrix - tl.max(matrix, 1)[:, None]) * 1.4426950408889634)
    addr = token * 16 + small[:, None] * 4 + small[None, :]
    tl.store(INIT + addr, matrix)
    matrix = matrix / tl.sum(matrix, 1)[:, None] + EPS
    matrix = matrix / (tl.sum(matrix, 0)[None, :] + EPS)
    for _ in range(ITERS - 1):
        matrix = matrix / (tl.sum(matrix, 1)[:, None] + EPS)
        matrix = matrix / (tl.sum(matrix, 0)[None, :] + EPS)
    tl.store(NEWRES + addr, matrix)


@torch.compile
def _coeff_vjp(gpre, gpost, gres, pre, post, proj, inv, ap, ao, ar, eps):
    """Differentiate the gating nonlinearities, projection scaling and mapping RMS."""
    sig = pre.reshape(-1, 4) - eps
    twice = post.reshape(-1, 4)
    g = torch.cat(
        (
            gpre.reshape(-1, 4) * sig * (1 - sig),
            gpost.reshape(-1, 4) * twice * (1 - twice * 0.5),
            gres.reshape(-1, 16),
        ),
        1,
    )
    a = torch.cat((ap.expand(4), ao.expand(4), ar.expand(16)))
    normalized = proj * inv
    da = (g * normalized).sum(0)
    gn = g * a
    return (
        gn * inv,
        -(gn * proj).sum(1) * inv.flatten().pow(3),
        da[:4].sum().view_as(ap),
        da[4:8].sum().view_as(ao),
        da[8:].sum().view_as(ar),
        g.sum(0),
    )


@triton.jit
def _merge_vjp(
    Z, MIX, NINV, PREV, GAMMA, GY, GZ, GPROJ, GVAR, DZ, DPREV, DG, D: tl.constexpr, B: tl.constexpr
):
    token = tl.program_id(0)
    col = tl.arange(0, B)
    valid = col < D
    base = token * D + col
    m = tl.load(MIX + base, valid, 0).to(tl.float32)
    v = tl.load(NINV + token)
    gy = tl.load(GY + base, valid, 0).to(tl.float32)
    tl.store(DG + base, gy * m * v, valid)
    gm = gy * tl.load(GAMMA + col, valid, 0).to(tl.float32)
    gm = ((gm - (m * v) * tl.sum(gm * (m * v), 0) / D) * v).to(tl.bfloat16).to(tl.float32)
    for j in tl.static_range(4):
        idx = (token * 4 + j) * D + col
        z = tl.load(Z + idx, valid, 0).to(tl.float32)
        tl.store(
            DPREV + token * 4 + j,
            tl.sum((z * gm).to(tl.bfloat16).to(tl.float32), 0).to(tl.bfloat16),
        )
        # Match BF16 rounding of the direct + aggregate + mapping gradient chain.
        gx1 = (tl.load(GPROJ + idx, valid, 0) + z * tl.load(GVAR + token) / (4 * D)).to(tl.bfloat16)
        gx2 = (gm * tl.load(PREV + token * 4 + j)).to(tl.bfloat16)
        gx0 = tl.load(GZ + idx, valid, 0)
        tl.store(
            DZ + idx,
            (gx0.to(tl.float32) + gx2.to(tl.float32)).to(tl.bfloat16).to(tl.float32)
            + gx1.to(tl.float32),
            valid,
        )


class _MegaBoundary(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        residual,
        branch,
        res_mix,
        post_mix,
        shifted_mix,
        mapping_weight,
        alpha_pre,
        alpha_post,
        alpha_res,
        bias,
        gamma,
        eps,
        map_eps,
        norm_eps,
        iters,
    ):
        tokens, width = branch.numel() // branch.size(-1), branch.size(-1)
        updated, normalized, pre, next_post, next_res = map(
            torch.empty_like, (residual, branch, shifted_mix, post_mix, res_mix)
        )

        def fp(*shape):
            return torch.empty(shape, device=residual.device, dtype=torch.float32)

        projection, mapping_inv_rms, mixed, norm_inv_rms, sinkhorn_init = (
            fp(tokens, 24),
            fp(tokens, 1),
            torch.empty_like(branch),
            fp(tokens),
            torch.empty_like(res_mix),
        )
        _mega_forward[(tokens,)](
            residual,
            branch,
            res_mix,
            post_mix,
            shifted_mix,
            mapping_weight,
            alpha_pre,
            alpha_post,
            alpha_res,
            bias,
            gamma,
            updated,
            normalized,
            pre,
            next_post,
            next_res,
            projection,
            mapping_inv_rms,
            mixed,
            norm_inv_rms,
            sinkhorn_init,
            width,
            triton.next_power_of_2(width),
            eps,
            map_eps,
            norm_eps,
            iters,
            num_warps=8,
        )
        ctx.save_for_backward(
            residual,
            branch,
            res_mix,
            post_mix,
            shifted_mix,
            mapping_weight,
            alpha_pre,
            alpha_post,
            alpha_res,
            gamma,
            updated,
            pre,
            next_post,
            projection,
            mapping_inv_rms,
            mixed,
            norm_inv_rms,
            sinkhorn_init,
        )
        ctx.constants = (eps, iters)
        return updated, normalized, pre, next_post, next_res

    @staticmethod
    def backward(ctx, grad_updated, grad_normalized, grad_pre, grad_post, grad_res):
        (
            residual,
            branch,
            res_mix,
            post_mix,
            shifted_mix,
            mapping_weight,
            alpha_pre,
            alpha_post,
            alpha_res,
            gamma,
            updated,
            pre,
            next_post,
            projection,
            mapping_inv_rms,
            mixed,
            norm_inv_rms,
            sinkhorn_init,
        ) = ctx.saved_tensors
        eps, iters = ctx.constants
        tokens, width = projection.size(0), branch.size(-1)
        grad_res_logits = _triton_sinkhorn_bwd(grad_res, sinkhorn_init, iters, eps)
        grad_projection, grad_variance, dap, dao, dar, dbias = _coeff_vjp(
            grad_pre,
            grad_post,
            grad_res_logits,
            pre,
            next_post,
            projection,
            mapping_inv_rms,
            alpha_pre,
            alpha_post,
            alpha_res,
            eps,
        )
        with torch.autocast(device_type=residual.device.type, enabled=False):
            grad_weight = grad_projection.T @ updated.reshape(tokens, 4 * width).float()
            grad_projection_input = grad_projection @ mapping_weight
        grad_streams, grad_shifted = torch.empty_like(updated), torch.empty_like(shifted_mix)
        grad_gamma_rows = torch.empty((tokens, width), device=residual.device, dtype=torch.float32)
        _merge_vjp[(tokens,)](
            updated,
            mixed,
            norm_inv_rms,
            shifted_mix,
            gamma,
            grad_normalized.contiguous(),
            grad_updated.contiguous(),
            grad_projection_input,
            grad_variance,
            grad_streams,
            grad_shifted,
            grad_gamma_rows,
            width,
            triton.next_power_of_2(width),
            num_warps=8,
        )
        grad_res_mix, grad_residual, grad_post_mix, grad_branch, _ = _triton_h_post_bda_bwd(
            grad_streams, res_mix, residual.unflatten(-1, (4, width)), post_mix, branch, None
        )
        return (
            grad_residual.view_as(residual),
            grad_branch,
            grad_res_mix,
            grad_post_mix,
            grad_shifted,
            grad_weight,
            dap,
            dao,
            dar,
            dbias,
            grad_gamma_rows.sum(0).to(gamma.dtype),
            None,
            None,
            None,
            None,
        )


def mega_mhc_boundary(
    residual, branch, res_mix, post_mix, shifted_mix, next_mhc, norm_weight, norm_eps
):
    """Fuse the boundary between two single-pass mHC sublayers for BF16 training.

    Pass the previous raw branch output after any bias/dropout, its residual
    and mixing coefficients, and the carried pre-mix. The next sublayer
    supplies its mapping parameters and the effective RMSNorm scale (gamma).
    Returns updated residual, normalized branch input, next pre, post and
    residual coefficients. Carry the returned pre to the subsequent sublayer.
    Call this only for a local pair whose branch starts with weighted RMSNorm.
    This operator implements first-order gradients.
    """
    ensure_params_ready(
        (
            next_mhc.mapping_proj.weight,
            next_mhc.alpha_pre,
            next_mhc.alpha_post,
            next_mhc.alpha_res,
            next_mhc.bias,
            norm_weight,
        )
    )
    seq, batch, d = branch.shape
    if not next_mhc.single_pass or next_mhc.n != 4 or next_mhc.hidden_size != d:
        raise ValueError("Expected a single-pass mHC module with four matching streams")
    if min(seq, batch, d, next_mhc.sinkhorn_iterations) < 1 or residual.numel() >= 2**31:
        raise ValueError("Empty or oversized Mega-mHC input")
    if (
        residual.shape != (seq, batch, 4 * d)
        or res_mix.shape != (seq, batch, 4, 4)
        or post_mix.shape != (seq, batch, 4)
        or shifted_mix.shape != post_mix.shape
        or norm_weight.shape != (d,)
    ):
        raise ValueError("Incompatible activation, mixing coefficient or RMSNorm shape")
    coefficients = (
        res_mix,
        post_mix,
        shifted_mix,
        next_mhc.mapping_proj.weight,
        next_mhc.alpha_pre,
        next_mhc.alpha_post,
        next_mhc.alpha_res,
        next_mhc.bias,
    )
    if any(x.dtype != torch.float32 for x in coefficients):
        raise ValueError("Mega-mHC requires FP32 mixing coefficients and mapping parameters")
    if any(x.dtype != torch.bfloat16 for x in (residual, branch, norm_weight)):
        raise ValueError("Mega-mHC requires BF16 activations and RMSNorm scale")
    args = (residual, branch, *coefficients, norm_weight)
    if not residual.is_cuda or any(
        x.device != residual.device or not x.is_contiguous() for x in args
    ):
        raise ValueError("Mega-mHC inputs must be contiguous on the same accelerator")
    return _MegaBoundary.apply(
        *args, next_mhc.compute_h_eps, next_mhc.norm_eps, norm_eps, next_mhc.sinkhorn_iterations
    )
