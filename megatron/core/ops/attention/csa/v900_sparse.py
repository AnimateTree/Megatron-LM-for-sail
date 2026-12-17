"""V900 training kernels for SBHD CSA2. Top-k comes from the existing MXFP8 path.

The attention softmax includes the learnable sink. Padded indices are -1 and
contribute neither values nor gradients. K and V alias the same MQA tensor.
"""

import os

import torch
import triton
import triton.language as tl


@triton.jit
def _mul(a, b, acc, PRECISE: tl.constexpr):
    # Split a softmax weight (or score derivative) into two BF16 operands.
    # This avoids rounding it to a single BF16 before the long reduction.
    hi = a.to(tl.bfloat16)
    if PRECISE:
        lo = (a - hi.to(tl.float32)).to(tl.bfloat16)
        acc = tl.dot(lo, b, acc)
    return tl.dot(hi, b, acc)


@triton.jit
def _attn_fwd(
    Q,
    KV,
    SINK,
    IDS,
    OUT,
    LSE,
    SCALE: tl.constexpr,
    N: tl.constexpr,
    H: tl.constexpr,
    D: tl.constexpr,
    K: tl.constexpr,
    BH: tl.constexpr,
    BK: tl.constexpr,
    PRECISE: tl.constexpr,
):
    row = tl.program_id(0)
    heads = tl.program_id(1) * BH + tl.arange(0, BH)
    d = tl.arange(0, D)
    off = (row * H + heads[:, None]) * D + d[None, :]
    q = tl.load(Q + off)
    m = tl.load(SINK + heads).to(tl.float32)
    norm = tl.full((BH,), 1.0, tl.float32)
    acc = tl.full((BH, D), 0.0, tl.float32)
    for start in tl.range(0, K, BK, num_stages=1):
        j = start + tl.arange(0, BK)
        index = tl.load(IDS + row * K + j, j < K, other=-1)
        valid = (index >= 0) & (index < N)
        v = tl.load(KV + index[:, None] * D + d[None, :], valid[:, None], other=0.0)
        logits = tl.dot(q, tl.trans(v)) * SCALE
        logits = tl.where(valid[None, :], logits, -float("inf"))
        high = tl.maximum(m, tl.max(logits, axis=1))
        p = tl.exp(logits - high[:, None])
        z = tl.exp(m - high)
        norm = norm * z + tl.sum(p, axis=1)
        acc = _mul(p, v, acc * z[:, None], PRECISE)
        m = high
    tl.store(OUT + off, acc / norm[:, None])
    tl.store(LSE + row * H + heads, m + tl.log(norm))


@triton.jit
def _attn_dq(
    Q,
    KV,
    SINK,
    IDS,
    OUT,
    LSE,
    DO,
    DQ,
    DSINK,
    PROB,
    DSCORE,
    SCALE: tl.constexpr,
    N: tl.constexpr,
    H: tl.constexpr,
    D: tl.constexpr,
    K: tl.constexpr,
    BH: tl.constexpr,
    BK: tl.constexpr,
    PRECISE: tl.constexpr,
):
    row = tl.program_id(0)
    heads = tl.program_id(1) * BH + tl.arange(0, BH)
    d = tl.arange(0, D)
    off = (row * H + heads[:, None]) * D + d[None, :]
    q = tl.load(Q + off)
    do = tl.load(DO + off)
    delta = tl.sum(tl.load(OUT + off) * do.to(tl.float32), axis=1)
    lse = tl.load(LSE + row * H + heads)
    sink = tl.load(SINK + heads).to(tl.float32)
    tl.store(DSINK + row * H + heads, -delta * tl.exp(sink - lse))
    dq = tl.full((BH, D), 0.0, tl.float32)
    for start in tl.range(0, K, BK, num_stages=1):
        j = start + tl.arange(0, BK)
        index = tl.load(IDS + row * K + j, j < K, other=-1)
        valid = (index >= 0) & (index < N)
        v = tl.load(KV + index[:, None] * D + d[None, :], valid[:, None], other=0.0)
        s = tl.dot(q, tl.trans(v)) * SCALE
        p = tl.where(valid[None, :], tl.exp(s - lse[:, None]), 0.0)
        ds = p * (tl.dot(do, tl.trans(v)) - delta[:, None]) * SCALE
        po = (row * H + heads[:, None]) * K + j[None, :]
        tl.store(PROB + po, p, j[None, :] < K)
        tl.store(DSCORE + po, ds, j[None, :] < K)
        dq = _mul(ds, v, dq, PRECISE)
    tl.store(DQ + off, dq)


@triton.jit
def _attn_delta(
    OUT, DO, LSE, SINK, DSINK, DELTA, H: tl.constexpr, D: tl.constexpr, BH: tl.constexpr
):
    # Keep the FP32 dot of dO and O out of the 512-wide dQ kernel.
    head = tl.program_id(0) * BH + tl.arange(0, BH)
    off = head[:, None] * D + tl.arange(0, D)[None, :]
    delta = tl.sum(tl.load(OUT + off) * tl.load(DO + off).to(tl.float32), axis=1)
    tl.store(DELTA + head, delta)
    lse = tl.load(LSE + head)
    sink = tl.load(SINK + head % H).to(tl.float32)
    tl.store(DSINK + head, -delta * tl.exp(sink - lse))


@triton.jit
def _attn_scores(
    Q,
    KV,
    IDS,
    LSE,
    DO,
    DELTA,
    PROB,
    DSCORE,
    SCALE: tl.constexpr,
    N: tl.constexpr,
    H: tl.constexpr,
    D: tl.constexpr,
    K: tl.constexpr,
    BH: tl.constexpr,
    BK: tl.constexpr,
    BD: tl.constexpr,
):
    row = tl.program_id(0)
    j = tl.program_id(1) * BK + tl.arange(0, BK)
    h = tl.program_id(2) * BH + tl.arange(0, BH)
    head = row * H + h
    index = tl.load(IDS + row * K + j, j < K, other=-1)
    valid = (index >= 0) & (index < N)
    # Tile in the feature dimension so all 64 heads share the same KV load.
    score = tl.full((BH, BK), 0.0, tl.float32)
    dp = tl.full((BH, BK), 0.0, tl.float32)
    for start in tl.range(0, D, BD, num_stages=1):
        d = start + tl.arange(0, BD)
        off = head[:, None] * D + d[None, :]
        q = tl.load(Q + off)
        do = tl.load(DO + off)
        v = tl.load(KV + index[:, None] * D + d[None, :], valid[:, None], other=0.0)
        score = tl.dot(q, tl.trans(v), score)
        dp = tl.dot(do, tl.trans(v), dp)
    lse = tl.load(LSE + head)
    delta = tl.load(DELTA + head)
    p = tl.where(valid[None, :], tl.exp(score * SCALE - lse[:, None]), 0.0)
    ds = p * (dp - delta[:, None]) * SCALE
    po = head[:, None] * K + j[None, :]
    tl.store(PROB + po, p, j[None, :] < K)
    tl.store(DSCORE + po, ds, j[None, :] < K)


@triton.jit
def _attn_grad_q(
    KV,
    IDS,
    DSCORE,
    DQ,
    N: tl.constexpr,
    H: tl.constexpr,
    D: tl.constexpr,
    K: tl.constexpr,
    BH: tl.constexpr,
    BK: tl.constexpr,
    BD: tl.constexpr,
):
    row = tl.program_id(0)
    d = tl.program_id(1) * BD + tl.arange(0, BD)
    head = row * H + tl.program_id(2) * BH + tl.arange(0, BH)
    # Streaming over keys in the original order preserves the two-term
    # BF16 dot product without retaining a full-width accumulator.
    dq = tl.full((BH, BD), 0.0, tl.float32)
    for start in tl.range(0, K, BK, num_stages=1):
        j = start + tl.arange(0, BK)
        index = tl.load(IDS + row * K + j, j < K, other=-1)
        valid = (index >= 0) & (index < N)
        v = tl.load(KV + index[:, None] * D + d[None, :], valid[:, None], other=0.0)
        ds = tl.load(DSCORE + head[:, None] * K + j[None, :], j[None, :] < K, other=0.0)
        dq = _mul(ds, v, dq, True)
    tl.store(DQ + head[:, None] * D + d[None, :], dq)


@triton.jit
def _attn_dkv(
    Q,
    DO,
    IDS,
    PROB,
    DSCORE,
    DKV,
    N: tl.constexpr,
    H: tl.constexpr,
    D: tl.constexpr,
    K: tl.constexpr,
    BK: tl.constexpr,
    BD: tl.constexpr,
    PRECISE: tl.constexpr,
):
    row = tl.program_id(0)
    j = tl.program_id(1) * BK + tl.arange(0, BK)
    h = tl.arange(0, H)
    d = tl.program_id(2) * BD + tl.arange(0, BD)
    index = tl.load(IDS + row * K + j, j < K, other=-1)
    po = (row * H + h[:, None]) * K + j[None, :]
    p = tl.load(PROB + po, j[None, :] < K, other=0.0)
    ds = tl.load(DSCORE + po, j[None, :] < K, other=0.0)
    off = (row * H + h[:, None]) * D + d[None, :]
    q = tl.load(Q + off)
    do = tl.load(DO + off)
    g = _mul(tl.trans(ds), q, tl.full((BK, BD), 0.0, tl.float32), PRECISE)
    g = _mul(tl.trans(p), do, g, PRECISE)
    # Each KV row can be shared by many queries. Sum all heads before scattering.
    tl.atomic_add(
        DKV + index[:, None] * D + d[None, :],
        g,
        ((index >= 0) & (index < N))[:, None],
        sem="relaxed",
    )


@triton.jit
def _twofold(x, y, z):
    high = x.to(tl.bfloat16)
    z = tl.dot(high, y, z)
    return tl.dot((x - high.to(tl.float32)).to(tl.bfloat16), y, z)


@triton.jit
def _qsa_gather_bwd(
    Q,
    DO,
    KV,
    IDS,
    LSE,
    DELTA,
    DS,
    DKV,
    S: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    B: tl.constexpr,
    D: tl.constexpr,
    F: tl.constexpr,
):
    # V4.1 has one KV head and 64 query heads per token. A single token
    # already fills the whole QSA M64 tile, without the cross-token union.
    tile = tl.program_id(0)
    row = tl.program_id(1)
    j = tile * B + tl.arange(0, B)
    ix = tl.load(IDS + row * K + j)
    valid = (ix >= 0) & (ix < N)
    h = row * 64 + tl.arange(0, 64)
    logits = tl.full((B, 64), 0.0, tl.float32)
    dp = tl.full((B, 64), 0.0, tl.float32)
    for a in tl.range(0, 512, D, num_stages=1):
        d = a + tl.arange(0, D)
        kv = tl.load(KV + ix[:, None] * 512 + d[None, :], valid[:, None], 0.0)
        q = tl.load(Q + h[:, None] * 512 + d[None, :])
        do = tl.load(DO + h[:, None] * 512 + d[None, :])
        logits = tl.dot(kv, tl.trans(q), logits)
        dp = tl.dot(kv, tl.trans(do), dp)
    lse = tl.load(LSE + h)
    delta = tl.load(DELTA + h)
    p = tl.where(valid[:, None], tl.exp2((logits * S - lse[None, :]) * 1.4426950408889634), 0.0)
    ds = p * (dp - delta[None, :]) * S
    tl.store(DS + h[None, :] * K + j[:, None], ds)
    # Combine both gradient contributions before the shared KV scatter.
    for a in tl.range(0, 512, F, num_stages=1):
        d = a + tl.arange(0, F)
        q = tl.load(Q + h[:, None] * 512 + d[None, :])
        do = tl.load(DO + h[:, None] * 512 + d[None, :])
        v = _twofold(ds, q, tl.full((B, F), 0.0, tl.float32))
        v = _twofold(p, do, v)
        tl.atomic_add(DKV + (ix[:, None]) * 512 + d[None, :], v, valid[:, None], sem="relaxed")


def _flashmla_forward(q, kv, sink, ids, scale):
    try:
        from v41_flashmla import flash_mla_sparse_fwd
    except ModuleNotFoundError as exc:
        if exc.name != "v41_flashmla":
            raise
        # The full V900 build exports the same API as the standalone D512 binding.
        from flash_mla import flash_mla_sparse_fwd

    if ids.shape[1] % 128:
        raise ValueError("FlashMLA training expects aligned K (multiple of 128)")
    output, _, raw = flash_mla_sparse_fwd(
        q, kv.unsqueeze(1), ids.unsqueeze(1), scale, 512, sink.float()
    )
    if output.dtype != torch.float32:
        raise RuntimeError("FlashMLA requires the V900 FP32 training epilogue")
    # FlashMLA's prefill normalizer excludes sink, and uses +inf for empty rows.
    # The sparse loss and gradient require the natural logarithm including sink.
    raw = raw.masked_fill(raw.isposinf(), -torch.inf)
    return output, torch.logaddexp(raw, sink.float())


class _SparseAttention(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, kv, sink, ids, scale):
        """Compute shared-KV attention and save the log normalizer for backward."""
        t, h, d = q.shape
        k = ids.size(1)
        ctx.qsa = os.getenv('V41_QSA_BWD', '0') == '1'
        if ctx.qsa and k % 64:
            raise ValueError("V41_QSA_BWD requires 64-slot aligned rows")
        if os.getenv('V41_FLASHMLA', '0') == '1':
            out, lse = _flashmla_forward(q, kv, sink, ids, scale)
        else:
            out = torch.empty_like(q, dtype=torch.float32)
            lse = torch.empty((t, h), device=q.device, dtype=torch.float32)
            _attn_fwd[(t, h // 16)](
                q,
                kv,
                sink,
                ids,
                out,
                lse,
                scale,
                len(kv),
                h,
                d,
                k,
                16,
                64,
                True,
                num_stages=1,
                num_warps=8,
            )
        ctx.save_for_backward(q, kv, sink, ids, out, lse)
        ctx.scale = scale
        ctx.split_backward = os.environ.get("V41_ATTN_BWD", "0") == "1"
        ctx.mark_non_differentiable(lse)
        return out.to(q.dtype), lse

    @staticmethod
    def backward(ctx, do, _dlse):
        """Accumulate query, shared-KV and sink gradients over the selected entries."""
        q, kv, sink, ids, out, lse = ctx.saved_tensors
        do = do.contiguous()
        t, h, d = q.shape
        k = ids.size(1)
        dq = torch.empty_like(q)
        dkv = torch.zeros_like(kv, dtype=torch.float32)
        dsink = torch.empty_like(lse)
        if ctx.qsa:
            # QSA gather for H64 MQA. Fuse dP, QK replay and both contributions
            # to shared dKV, avoiding the full [T,H,K] probability workspace.
            delta = torch.empty_like(lse)
            ds = torch.empty((t, h, k), device=q.device, dtype=torch.float32)
            _attn_delta[(t * h // 8,)](out, do, lse, sink, dsink, delta, h, d, 8, num_warps=4)
            _qsa_gather_bwd[(k // 64, t)](
                q,
                do,
                kv,
                ids,
                lse,
                delta,
                ds,
                dkv,
                ctx.scale,
                len(kv),
                k,
                64,
                128,
                128,
                num_stages=1,
                num_warps=4,
            )
            _attn_grad_q[(t, d // 256, 1)](
                kv, ids, ds, dq, len(kv), h, d, k, 64, 64, 256, num_stages=1, num_warps=4
            )
        else:
            p = torch.empty((t, h, k), device=q.device, dtype=torch.float32)
            ds = torch.empty_like(p)
            if ctx.split_backward:
                # Limit live fragments at D=512. Probability and dScore buffers
                # are also consumed by dKV, so only a [T,H] delta is additional.
                delta = torch.empty_like(lse)
                _attn_delta[(t * h // 8,)](out, do, lse, sink, dsink, delta, h, d, 8, num_warps=4)
                _attn_scores[(t, triton.cdiv(k, 128), 1)](
                    q,
                    kv,
                    ids,
                    lse,
                    do,
                    delta,
                    p,
                    ds,
                    ctx.scale,
                    len(kv),
                    h,
                    d,
                    k,
                    64,
                    128,
                    64,
                    num_stages=1,
                    num_warps=4,
                )
                _attn_grad_q[(t, d // 128, 1)](
                    kv, ids, ds, dq, len(kv), h, d, k, 64, 32, 128, num_stages=1, num_warps=4
                )
            else:
                _attn_dq[(t, h // 16)](
                    q,
                    kv,
                    sink,
                    ids,
                    out,
                    lse,
                    do,
                    dq,
                    dsink,
                    p,
                    ds,
                    ctx.scale,
                    len(kv),
                    h,
                    d,
                    k,
                    16,
                    32,
                    True,
                    num_stages=1,
                    num_warps=4,
                )
            _attn_dkv[(t, triton.cdiv(k, 64), d // 128)](
                q, do, ids, p, ds, dkv, len(kv), h, d, k, 64, 128, True, num_stages=1, num_warps=4
            )
        return dq, dkv.to(kv.dtype), dsink.sum(0).to(sink.dtype), None, None


def sparse_attn(q, kv, sink, indices, scale):
    """Return SBHD flattened attention and detached, sink-inclusive natural log LSE."""
    if not (
        q.ndim == 4
        and q.shape[1:] == (1, 64, 512)
        and q.dtype == torch.bfloat16
        and kv.ndim == 3
        and kv.shape[1:] == (1, 512)
        and kv.dtype == q.dtype
        and indices.shape[:2] == (1, q.shape[0])
        and sink.shape == (64,)
    ):
        raise ValueError('V900 P0 requires BF16 SBHD [S,1,64,512], MQA KV and [1,S,K] ids')
    if not len(q) or not indices.size(2):
        raise ValueError('V900 sparse attention requires nonempty query and slot dimensions')
    y, lse = _SparseAttention.apply(
        q[:, 0].contiguous(),
        kv[:, 0].contiguous(),
        sink.contiguous(),
        indices[0].int().contiguous(),
        float(scale),
    )
    return y.reshape(len(q), 1, -1), lse


# Only the indexer projections partition the supervised KL graph. The detached
# teacher uses the actual, sink-inclusive normalizer from the attention forward.
@triton.jit
def _sparse_pair(
    IQ,
    IK,
    W,
    Q,
    KV,
    LSE,
    IDS,
    VISIBLE,
    SCORES,
    TARGET,
    WIDTH: tl.constexpr,
    SCALE: tl.constexpr,
    BK: tl.constexpr,
):
    row = tl.program_id(0)
    j = tl.program_id(1) * BK + tl.arange(0, BK)
    idx = tl.load(IDS + row * WIDTH + j, j < WIDTH, other=-1)
    valid = (idx >= 0) & (idx < tl.load(VISIBLE + row))
    ih = tl.arange(0, 32)
    d = tl.arange(0, 128)
    iq = tl.load(IQ + (row * 32 + ih[:, None]) * 128 + d[None, :])
    ik = tl.load(IK + idx[:, None] * 128 + d[None, :], valid[:, None], other=0.0)
    w = tl.load(W + row * 32 + ih).to(tl.float32) * (1.0 / 64.0)
    student = tl.sum(tl.maximum(tl.dot(iq, tl.trans(ik)), 0.0) * w[:, None], axis=0)
    tl.store(SCORES + row * WIDTH + j, tl.where(valid, student, -float("inf")), j < WIDTH)
    # Log-domain sum over heads keeps the conditional teacher distribution
    # meaningful even if an extreme sink drives the total global mass to zero.
    h = tl.arange(0, 64)
    a = tl.full((64, BK), 0.0, tl.float32)
    for start in tl.range(0, 512, 128, num_stages=1):
        tq = tl.load(Q + (row * 64 + h[:, None]) * 512 + start + d[None, :])
        tk = tl.load(KV + idx[:, None] * 512 + start + d[None, :], valid[:, None], other=0.0)
        a = tl.dot(tq, tl.trans(tk), a)
    logp = a * SCALE - tl.load(LSE + row * 64 + h)[:, None]
    m = tl.max(logp, axis=0)
    target = m + tl.log(tl.sum(tl.exp(logp - m[None, :]), axis=0))
    tl.store(TARGET + row * WIDTH + j, tl.where(valid, target, -float("inf")), j < WIDTH)


@triton.jit
def _kl_and_grad(
    SCORES, TARGET, LOSSES, COEFF: tl.constexpr, WIDTH: tl.constexpr, TILE: tl.constexpr
):
    row = tl.program_id(0)
    c = tl.arange(0, TILE)
    off = row * WIDTH + c
    s = tl.load(SCORES + off, c < WIDTH, other=-float("inf"))
    t = tl.load(TARGET + off, c < WIDTH, other=-float("inf"))
    valid = s > -float("inf")
    mx = tl.max(s, axis=0)
    has = mx > -float("inf")
    tm = tl.max(t, axis=0)
    s = s - tl.where(has, mx, 0.0)
    logp = s - tl.log(tl.where(has, tl.sum(tl.exp(s), axis=0), 1.0))
    target = tl.exp(t - tl.where(has, tm, 0.0))
    target = target / tl.where(has, tl.sum(target, axis=0), 1.0)
    kl = target * (tl.log(tl.maximum(target, 1.0e-10)) - tl.where(valid, logp, 0.0))
    tl.store(LOSSES + row, tl.sum(kl, axis=0) * COEFF)
    tl.store(SCORES + off, (tl.exp(logp) - target) * COEFF, c < WIDTH)


class _SparseLoss(torch.autograd.Function):
    @staticmethod
    def forward(ctx, iq, ik, w, q, kv, lse, ids, starts, visible, scale, coeff):
        """Compute the sparse KL loss and save its derivative with respect to scores."""
        t, width = ids.shape
        scores = torch.empty_like(ids, dtype=torch.float32)
        target = torch.empty_like(scores)
        loss = torch.empty(t, dtype=torch.float32, device=iq.device)
        _sparse_pair[(t, triton.cdiv(width, 32))](
            iq,
            ik,
            w,
            q,
            kv,
            lse,
            ids,
            visible,
            scores,
            target,
            width,
            scale,
            32,
            num_stages=1,
            num_warps=4,
        )
        _kl_and_grad[(t,)](scores, target, loss, coeff, width, triton.next_power_of_2(width))
        ctx.save_for_backward(iq, ik, w, ids, starts, visible, scores)
        return loss.sum()

    @staticmethod
    def backward(ctx, dy):
        """Route score gradients to the indexer query, key and head weights."""
        from ....transformer.experimental_attention_variant.csa_utils.csa2_indexer import (
            _score_backward_kernel,
        )

        iq, ik, w, ids, starts, visible, ds = ctx.saved_tensors
        t, width = ids.shape
        dq = torch.zeros_like(iq, dtype=torch.float32)
        dk = torch.zeros_like(ik, dtype=torch.float32)
        dw = torch.zeros_like(w, dtype=torch.float32)
        # The reference PR's indexed backward (mode 3 = SBHD, batch-relative
        # ids) retains FP32 dScore, dot products and repeated dK contributions.
        _score_backward_kernel[(t, triton.cdiv(width, 64))](
            iq,
            ik,
            w,
            ids,
            visible,
            starts,
            visible,
            ds * dy,
            dq,
            dk,
            dw,
            32,
            128,
            width,
            width,
            width,
            3,
            1,
            1.0 / 64.0,
            64,
        )
        return dq.to(iq.dtype), dk.to(ik.dtype), dw.to(w.dtype), *([None] * 8)


def sparse_loss(inputs, q, local, global_kv, sink, window, topk, scale, coeff, per_token, lse=None):
    """SBHD sparse supervision on selected keys only. No gradient enters the teacher."""
    from megatron.core.transformer.experimental_attention_variant.csa_utils.csa2_indexer import (
        _teacher_lse_kernel,
        fused_csa_window_lse,
    )

    iq, ik, w = inputs.q, inputs.k, inputs.weights
    t = len(q)
    if not (
        q.shape[1:] == (1, 64, 512)
        and iq.shape == (t, 32, 128)
        and ik.shape == (len(global_kv), 128)
        and w.shape == (t, 32)
        and topk.shape[:2] == (1, t)
        and iq.dtype == ik.dtype == w.dtype == q.dtype == global_kv.dtype == torch.bfloat16
    ):
        raise ValueError('V900 sparse loss needs B=1, H64/D512 teacher and BF16 H32/D128 indexer')
    if not t or not ik.numel() or not topk.numel():
        return (iq.float().sum() + ik.float().sum() + w.float().sum()) * 0.0
    ids = topk[0].int().contiguous()
    starts, visible = inputs.starts, inputs.visible
    tq = q.detach()[:, 0].contiguous()
    tk = global_kv.detach()[:, 0].contiguous()
    width = ids.shape[1]
    if lse is not None and lse.shape != (t, 64):
        raise ValueError('Expected the full, sink-inclusive [S,64] log-normalizer')
    if lse is None:
        # Ablation with native attention. The joint path reuses its own full LSE.
        base = fused_csa_window_lse(
            tq,
            local.detach()[:, 0].contiguous(),
            sink.detach(),
            window[0].int().contiguous(),
            scale,
        )
        lse = torch.empty_like(base)
        _teacher_lse_kernel[(t, 4)](
            tq,
            tk,
            base,
            ids,
            visible,
            starts,
            visible,
            lse,
            64,
            512,
            width,
            width,
            3,
            1,
            scale,
            16,
            64,
            num_stages=1,
        )
    return _SparseLoss.apply(
        iq,
        ik,
        w,
        tq,
        tk,
        lse.detach(),
        ids,
        starts,
        visible,
        float(scale),
        float(coeff) if per_token else float(coeff) / t,
    )
