# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Experimental BF16 training seam for two successive single-pass mHC sublayers.

The residual update and RMSNorm share a program per token. A separate matrix
multiplication reuses mapping weights across tokens before Sinkhorn.
The layout follows HyperConnectionModule (source, destination residual matrix).
The mixed activation is rounded to BF16 before the pre-norm, as in training.
"""

import torch
import triton
import triton.language as tl

from megatron.core.fusions.fused_mhc_kernels import _triton_sinkhorn_bwd
from megatron.core.utils import ensure_params_ready


@triton.jit
def _update(token, col, branch, r0, r1, r2, r3, POST, RES, Z, J: tl.constexpr, D: tl.constexpr):
    v = branch * tl.load(POST + token * 4 + J)
    v = v + r0 * tl.load(RES + token * 16 + J)
    v = v + r1 * tl.load(RES + token * 16 + 4 + J)
    v = v + r2 * tl.load(RES + token * 16 + 8 + J)
    v = v + r3 * tl.load(RES + token * 16 + 12 + J)
    rounded = v.to(tl.bfloat16)
    tl.store(Z + (token * 4 + J) * D + col, rounded, col < D)
    return rounded.to(tl.float32)


@triton.jit
def _update_and_normalize(
    R,
    BRANCH,
    RES,
    POST,
    PREV,
    GAMMA,
    Z,
    Y,
    INV,
    MIX,
    NINV,
    D: tl.constexpr,
    B: tl.constexpr,
    MAP_EPS: tl.constexpr,
    NORM_EPS: tl.constexpr,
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
    mixed = mixed + z1 * tl.load(pre + 1)
    mixed = mixed + z2 * tl.load(pre + 2)
    mixed = (mixed + z3 * tl.load(pre + 3)).to(tl.bfloat16).to(tl.float32)
    norm_inv = tl.rsqrt(tl.sum(mixed * mixed, 0) / D + NORM_EPS)
    tl.store(MIX + token * D + col, mixed, valid)
    tl.store(NINV + token, norm_inv)
    gamma = tl.load(GAMMA + col, valid, 0).to(tl.float32)
    tl.store(Y + token * D + col, mixed * norm_inv * gamma, valid)
    inv = tl.rsqrt(tl.sum(z0 * z0 + z1 * z1 + z2 * z2 + z3 * z3, 0) / (4 * D) + MAP_EPS)
    tl.store(INV + token, inv)


@triton.jit
def _finish_coefficients(
    PROJ, INV, AP, AO, AR, BIAS, PRE, NEWPOST, NEWRES, INIT, EPS: tl.constexpr, ITERS: tl.constexpr
):
    token = tl.program_id(0)
    lane = tl.arange(0, 32)
    dot = tl.load(PROJ + token * 24 + lane, lane < 24, 0)
    scale = tl.where(lane < 4, tl.load(AP), tl.where(lane < 8, tl.load(AO), tl.load(AR)))
    if INV is not None:
        dot *= tl.load(INV + token)
    logits = dot * scale + tl.load(BIAS + lane, lane < 24, 0)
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


@triton.jit
def _coefficient_partials(
    GPRE,
    GPOST,
    GRES,
    PRE,
    POST,
    PROJ,
    INV,
    AP,
    AO,
    AR,
    DPROJ,
    DVAR,
    PART,
    T: tl.constexpr,
    EPS: tl.constexpr,
    BT: tl.constexpr,
):
    # Reduce scaled-logit adjoints for each token and parameter partials per token tile.
    block = tl.program_id(0)
    t = block * BT + tl.arange(0, BT)
    c = tl.arange(0, 32)
    valid = t[:, None] < T
    idx = t[:, None] * 4 + c[None, :] % 4
    p = tl.load(PRE + idx, valid, 0) - EPS
    q = tl.load(POST + idx, valid, 0)
    pre_vjp = tl.load(GPRE + idx, valid, 0) * p * (1 - p)
    post_vjp = tl.load(GPOST + idx, valid, 0) * q * (1 - q * 0.5)
    rs = tl.load(
        GRES + t[:, None] * 16 + tl.maximum(c[None, :] - 8, 0), valid & (c[None, :] < 24), 0
    )
    g = tl.where(c[None, :] < 4, pre_vjp, tl.where(c[None, :] < 8, post_vjp, rs))
    idx = t[:, None] * 24 + c[None, :]
    proj = tl.load(PROJ + idx, valid & (c[None, :] < 24), 0)
    alpha = tl.where(c < 4, tl.load(AP), tl.where(c < 8, tl.load(AO), tl.load(AR)))
    scaled = g * alpha[None, :]
    grad_projection = scaled
    if INV is not None:
        inv = tl.load(INV + t, t < T, 0)
        grad_projection *= inv[:, None]
        tl.store(DVAR + t, -tl.sum(scaled * proj, 1) * inv * inv * inv, t < T)
        proj *= inv[:, None]
    tl.store(DPROJ + idx, grad_projection, valid & (c[None, :] < 24))
    tl.store(PART + block * 48 + c, tl.sum(g, 0), c < 24)
    tl.store(PART + block * 48 + 24 + c, tl.sum(g * proj, 0), c < 24)


@triton.jit
def _reduce_coefficients(PART, DBIAS, DAP, DAO, DAR, N: tl.constexpr, B: tl.constexpr):
    block = tl.arange(0, B)
    c = tl.arange(0, 32)
    idx = block[:, None] * 48 + c[None, :]
    valid = (block[:, None] < N) & (c[None, :] < 24)
    bias = tl.sum(tl.load(PART + idx, valid, 0), 0)
    scale = tl.sum(tl.load(PART + idx + 24, valid, 0), 0)
    tl.store(DBIAS + c, bias, c < 24)
    tl.store(DAP, tl.sum(tl.where(c < 4, scale, 0), 0))
    tl.store(DAO, tl.sum(tl.where((c >= 4) & (c < 8), scale, 0), 0))
    tl.store(DAR, tl.sum(tl.where(c >= 8, scale, 0), 0))


def _coeff_vjp(gpre, gpost, gres, pre, post, proj, inv, ap, ao, ar, eps):
    t = proj.size(0)
    blocks = triton.cdiv(t, 32)
    part = proj.new_empty(blocks, 48)
    gp = torch.empty_like(proj)
    gv = None if inv is None else proj.new_empty(t)
    dap, dao, dar = map(torch.empty_like, (ap, ao, ar))
    bias = proj.new_empty(24)
    _coefficient_partials[(blocks,)](
        gpre.contiguous(),
        gpost.contiguous(),
        gres,
        pre,
        post,
        proj,
        inv,
        ap,
        ao,
        ar,
        gp,
        gv,
        part,
        t,
        eps,
        32,
    )
    # Limit the size of a single Triton reduction program on very long local sequences.
    if blocks > 1024:
        bias, scales = part.view(blocks, 2, 24).sum(0).unbind()
        return (
            gp,
            gv,
            scales[:4].sum().reshape_as(ap),
            scales[4:8].sum().reshape_as(ao),
            scales[8:].sum().reshape_as(ar),
            bias,
        )
    _reduce_coefficients[(1,)](part, bias, dap, dao, dar, blocks, triton.next_power_of_2(blocks))
    return gp, gv, dap, dao, dar, bias


class FourStreamCoefficients(torch.autograd.Function):
    """Build four-stream mixing coefficients from the normalized FP32 projection."""

    @staticmethod
    def forward(ctx, projected, alpha_pre, alpha_post, alpha_res, bias, eps, iterations):
        flat = projected.reshape(-1, 24).contiguous()
        prefix = projected.shape[:-1]
        pre = projected.new_empty((*prefix, 4))
        post = torch.empty_like(pre)
        res = projected.new_empty((*prefix, 4, 4))
        init = torch.empty_like(res)
        _finish_coefficients[(flat.size(0),)](
            flat,
            None,
            alpha_pre,
            alpha_post,
            alpha_res,
            bias,
            pre,
            post,
            res,
            init,
            eps,
            iterations,
        )
        ctx.save_for_backward(flat, alpha_pre, alpha_post, alpha_res, pre, post, init)
        ctx.constants = eps, iterations
        return pre, post, res

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad_pre, grad_post, grad_res):
        flat, ap, ao, ar, pre, post, init = ctx.saved_tensors
        eps, iterations = ctx.constants
        logits_grad = _triton_sinkhorn_bwd(grad_res, init, iterations, eps)
        gp, _, dap, dao, dar, dbias = _coeff_vjp(
            grad_pre, grad_post, logits_grad, pre, post, flat, None, ap, ao, ar, eps
        )
        return gp.view(*pre.shape[:-1], 24), dap, dao, dar, dbias, None, None


@triton.jit
def _stream_grad(
    token,
    col,
    valid,
    gm,
    Z,
    PREV,
    GZ,
    GPROJ,
    GVAR,
    PART,
    part_base,
    j: tl.constexpr,
    D: tl.constexpr,
):
    # BF16 rounding follows the residual, aggregate, then mapping gradient additions.
    idx = (token * 4 + j) * D + col
    z = tl.load(Z + idx, valid, 0).to(tl.float32)
    dpre = tl.sum((z * gm).to(tl.bfloat16).to(tl.float32), 0)
    tl.store(PART + part_base + j, dpre)
    map_grad = (tl.load(GPROJ + idx, valid, 0) + z * tl.load(GVAR + token) / (4 * D)).to(
        tl.bfloat16
    )
    mix_grad = (gm * tl.load(PREV + token * 4 + j)).to(tl.bfloat16)
    direct = tl.load(GZ + idx, valid, 0).to(tl.float32)
    return (
        (
            (direct + mix_grad.to(tl.float32)).to(tl.bfloat16).to(tl.float32)
            + map_grad.to(tl.float32)
        )
        .to(tl.bfloat16)
        .to(tl.float32)
    )


@triton.jit
def _norm_factors(MIX, NINV, GAMMA, GY, CORR, DG, D: tl.constexpr, B: tl.constexpr):
    # Compute the row-wide RMSNorm correction once before tiling the residual adjoints.
    token = tl.program_id(0)
    c = tl.arange(0, B)
    mask = c < D
    idx = token * D + c
    m = tl.load(MIX + idx, mask, 0).to(tl.float32)
    gy = tl.load(GY + idx, mask, 0).to(tl.float32)
    inv = tl.load(NINV + token)
    gm = gy * tl.load(GAMMA + c, mask, 0).to(tl.float32)
    tl.store(CORR + token, tl.sum(gm * (m * inv), 0) / D)
    tl.store(DG + idx, gy * m * inv, mask)


@triton.jit
def _combine_parts(PART, DPREV, DPOST, DRES, TILES: tl.constexpr, B: tl.constexpr):
    token = tl.program_id(0)
    tiles = tl.arange(0, B)
    c = tl.arange(0, 32)
    idx = (token * TILES + tiles[:, None]) * 24 + c[None, :]
    value = tl.sum(tl.load(PART + idx, (tiles[:, None] < TILES) & (c[None, :] < 24), 0), 0)
    # The aggregate's reduction returns a BF16 activation gradient before casting to FP32.
    tl.store(DPREV + token * 4 + c, value.to(tl.bfloat16).to(tl.float32), c < 4)
    tl.store(DPOST + token * 4 + c - 4, value, (c >= 4) & (c < 8))
    tl.store(DRES + token * 16 + c - 8, value, (c >= 8) & (c < 24))


@triton.jit
def _merge_vjp(
    Z,
    MIX,
    NINV,
    PREV,
    GAMMA,
    GY,
    GZ,
    GPROJ,
    GVAR,
    PART,
    CORR,
    R,
    BRANCH,
    RES,
    POST,
    DR,
    DBRANCH,
    TILES: tl.constexpr,
    D: tl.constexpr,
    B: tl.constexpr,
):
    token = tl.program_id(0)
    tile = tl.program_id(1)
    col = tile * B + tl.arange(0, B)
    part_base = (token * TILES + tile) * 24
    valid = col < D
    base = token * D + col
    m = tl.load(MIX + base, valid, 0).to(tl.float32)
    v = tl.load(NINV + token)
    gy = tl.load(GY + base, valid, 0).to(tl.float32)
    gm = gy * tl.load(GAMMA + col, valid, 0).to(tl.float32)
    gm = ((gm - (m * v) * tl.load(CORR + token)) * v).to(tl.bfloat16).to(tl.float32)
    # Reuse the four rounded gradients while their hidden slice is on chip.
    stream_grads = ()
    for j in tl.static_range(4):
        stream_grads += (
            _stream_grad(token, col, valid, gm, Z, PREV, GZ, GPROJ, GVAR, PART, part_base, j, D),
        )
    x = tl.load(BRANCH + base, valid, 0).to(tl.float32)
    grad_branch = tl.full((B,), 0, tl.float32)
    for j in tl.static_range(4):
        grad = stream_grads[j]
        tl.store(PART + part_base + 4 + j, tl.sum(grad * x, 0))
        grad_branch += tl.load(POST + token * 4 + j) * grad
    tl.store(DBRANCH + base, grad_branch, valid)
    for i in tl.static_range(4):
        idx = (token * 4 + i) * D + col
        residual = tl.load(R + idx, valid, 0).to(tl.float32)
        grad_residual = tl.full((B,), 0, tl.float32)
        for j in tl.static_range(4):
            grad = stream_grads[j]
            weight_idx = token * 16 + i * 4 + j
            tl.store(PART + part_base + 8 + i * 4 + j, tl.sum(grad * residual, 0))
            grad_residual += tl.load(RES + weight_idx) * grad
        tl.store(DR + idx, grad_residual, valid)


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
        _update_and_normalize[(tokens,)](
            residual,
            branch,
            res_mix,
            post_mix,
            shifted_mix,
            gamma,
            updated,
            normalized,
            mapping_inv_rms,
            mixed,
            norm_inv_rms,
            width,
            triton.next_power_of_2(width),
            map_eps,
            norm_eps,
            num_warps=8,
        )
        with torch.autocast(device_type=residual.device.type, enabled=False):
            torch.mm(updated.view(tokens, 4 * width).float(), mapping_weight.T, out=projection)
        _finish_coefficients[(tokens,)](
            projection,
            mapping_inv_rms,
            alpha_pre,
            alpha_post,
            alpha_res,
            bias,
            pre,
            next_post,
            next_res,
            sinkhorn_init,
            eps,
            iters,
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
        grad_residual, grad_branch, grad_res_mix, grad_post_mix, grad_shifted = map(
            torch.empty_like, (residual, branch, res_mix, post_mix, shifted_mix)
        )
        grad_gamma_rows = torch.empty((tokens, width), device=residual.device, dtype=torch.float32)
        block = min(1024, triton.next_power_of_2(width))
        # Each tile emits 4 shifted, 4 post and 16 residual FP32 partial sums.
        tiles = triton.cdiv(width, block)
        corr = projection.new_empty(tokens)
        parts = projection.new_empty(tokens, tiles, 24)
        grad_normalized = grad_normalized.contiguous()
        _norm_factors[(tokens,)](
            mixed,
            norm_inv_rms,
            gamma,
            grad_normalized,
            corr,
            grad_gamma_rows,
            width,
            triton.next_power_of_2(width),
            num_warps=8,
        )
        _merge_vjp[(tokens, tiles)](
            updated,
            mixed,
            norm_inv_rms,
            shifted_mix,
            gamma,
            grad_normalized,
            grad_updated.contiguous(),
            grad_projection_input,
            grad_variance,
            parts,
            corr,
            residual,
            branch,
            res_mix,
            post_mix,
            grad_residual,
            grad_branch,
            tiles,
            width,
            block,
            num_warps=4,
        )
        _combine_parts[(tokens,)](
            parts, grad_shifted, grad_post_mix, grad_res_mix, tiles, triton.next_power_of_2(tiles)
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
