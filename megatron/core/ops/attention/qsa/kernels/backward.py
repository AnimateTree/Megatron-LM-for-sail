# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Compute QSA gradients from per-tile probabilities and softmax derivatives.

The dynamic plan derives tile membership from selected blocks and token bounds.
An unpacked causal sequence can reuse its forward bias. Per-stream scratch buffers
hold BF16 probabilities and derivatives while the gradient GEMMs reduce in FP32.
"""

from __future__ import annotations

import collections

import torch
import triton
import triton.language as tl

__all__ = ["maybe_backward", "supported", "clear_scratch"]

BQ = 64
BK = 64
KC = 64
NW_K1, NS_K1 = 8, 2
NW_K2, NS_K2 = 8, 3
NW_K3, NS_K3 = 8, 2
BD2_PREF = 128  # dq   split-D
BD3_PREF = 256  # dkdv split-D
MASK_WARPS = 4
_MAX_SCRATCH = 2  # geometries kept alive (one per distinct T in practice)

_SCRATCH: "collections.OrderedDict[tuple, dict]" = collections.OrderedDict()


# --------------------------------------------------------------------------- K1
@triton.jit
def _prep_pds_triangle(
    Q,
    DO,
    K,
    V,
    BIAS,
    KLIST,
    KCNT,
    POFF,
    LSE,
    DELTA,
    P,
    DS,
    stride_qt,
    stride_qh,
    stride_kt,
    stride_kh,
    stride_vt,
    stride_vh,
    stride_ot,
    stride_oh,
    stride_kl,
    stride_mq,
    stride_mk,
    stride_p,
    T,
    scale,
    GROUP: tl.constexpr,
    D: tl.constexpr,
    BQ: tl.constexpr,
    BK: tl.constexpr,
    KC: tl.constexpr,
    USE_BIAS: tl.constexpr = False,
):
    """Share a K/V tile across two adjacent query heads of the same group."""
    tl.static_assert(USE_BIAS and BQ == BK and GROUP % 2 == 0)
    B: tl.constexpr = BQ
    # Group neighboring head pairs by their shared K/V head on grid axis 2.
    first = 2 * tl.program_id(0) + GROUP * tl.program_id(2)
    pair = tl.program_id(1)
    # Invert the triangular offset at pair + 0.5, away from integer boundaries.
    qt = ((tl.sqrt(5.0 + 8.0 * pair) - 1.0) * 0.5).to(tl.int32)
    kt = pair - qt * (qt + 1) // 2
    kvh = first // GROUP
    # Stack the heads on the row axis, preserving each head's 64x64 slot.
    row = tl.arange(0, 2 * B)
    i = row % B
    h = first + row // B
    j = tl.arange(0, B)
    qi = qt * B + i
    kj = kt * B + j
    offset = i[:, None] * B + j[None, :]
    lse = tl.load(LSE + h * T + qi)
    delta = tl.load(DELTA + h * T + qi)
    bias = tl.load(BIAS + qt * stride_mq + kt * stride_mk + offset)
    alive = lse != -float("inf")
    lse2 = tl.where(alive, lse, 0.0) * 1.4426950408889634
    s = tl.zeros((2 * B, B), tl.float32)
    dp = tl.zeros((2 * B, B), tl.float32)
    for c in tl.static_range(D // KC):
        dc = c * KC + tl.arange(0, KC)
        q = tl.load(Q + qi[:, None] * stride_qt + h[:, None] * stride_qh + dc[None, :])
        k = tl.load(K + kj[None, :] * stride_kt + kvh * stride_kh + dc[:, None])
        s += tl.dot(q, k)
        do = tl.load(DO + qi[:, None] * stride_ot + h[:, None] * stride_oh + dc[None, :])
        v = tl.load(V + kj[None, :] * stride_vt + kvh * stride_vh + dc[:, None])
        dp += tl.dot(do, v)
    ok = (bias == 0) & alive[:, None]
    p = tl.where(ok, tl.exp2(s * (scale * 1.4426950408889634) - lse2[:, None]), 0.0)
    ds = p * (dp - delta[:, None]) * scale
    pos = pair * stride_p + first * B * B + row[:, None] * B + j[None, :]
    tl.store(P + pos, p.to(tl.bfloat16))
    tl.store(DS + pos, ds.to(tl.bfloat16))


@triton.jit
def _prep_pds_kc(
    Q,
    DO,
    K,
    V,
    MASK,
    KLIST,
    KCNT,
    POFF,
    LSE,
    DELTA,
    P,
    DS,
    stride_qt,
    stride_qh,
    stride_kt,
    stride_kh,
    stride_vt,
    stride_vh,
    stride_ot,
    stride_oh,
    stride_kl,
    stride_mq,
    stride_mk,
    stride_p,
    T,
    scale,
    GROUP: tl.constexpr,
    D: tl.constexpr,
    BQ: tl.constexpr,
    BK: tl.constexpr,
    KC: tl.constexpr,
    USE_BIAS: tl.constexpr = False,
):
    """grid = (nqt, Hq).  s and dp are split along K into ``D // KC`` chunks, so no
    ``[BQ, D]`` operand is loop-invariant and every dot has K == KC; the loop-invariant
    variant is what pinned the in-tree prep at 1 CTA/CU and 33 TF."""
    qt = tl.program_id(0)
    h = tl.program_id(1)
    kvh = h // GROUP

    offs_q = qt * BQ + tl.arange(0, BQ)
    offs_k0 = tl.arange(0, BK)
    offs_c = tl.arange(0, KC)
    q_mask = offs_q < T
    scale2 = scale * 1.4426950408889634

    lse = tl.load(LSE + h * T + offs_q, mask=q_mask, other=0.0)
    delta = tl.load(DELTA + h * T + offs_q, mask=q_mask, other=0.0)
    alive = lse != float("-inf")
    lse2 = tl.where(alive, lse, 0.0) * 1.4426950408889634

    poff = tl.load(POFF + qt)
    n_tiles = tl.load(KCNT + qt)
    q_base = Q + offs_q[:, None] * stride_qt + h * stride_qh
    do_base = DO + offs_q[:, None] * stride_ot + h * stride_oh
    for i in range(0, n_tiles):
        kt = tl.load(KLIST + qt * stride_kl + i)
        offs_k = kt * BK + offs_k0
        k_in = offs_k < T
        m = tl.load(
            MASK
            + qt * stride_mq
            + kt * stride_mk
            + tl.arange(0, BQ)[:, None] * BK
            + offs_k0[None, :]
        )
        if USE_BIAS:
            ok = (m == 0) & alive[:, None]
        else:
            ok = (m != 0) & q_mask[:, None] & alive[:, None]
        s = tl.zeros((BQ, BK), tl.float32)
        dp = tl.zeros((BQ, BK), tl.float32)
        for c in tl.static_range(D // KC):
            offs_dc = c * KC + offs_c
            qc = tl.load(q_base + offs_dc[None, :], mask=q_mask[:, None], other=0.0)
            kc = tl.load(
                K + offs_k[None, :] * stride_kt + kvh * stride_kh + offs_dc[:, None],
                mask=k_in[None, :],
                other=0.0,
            )
            s += tl.dot(qc, kc)
            doc = tl.load(do_base + offs_dc[None, :], mask=q_mask[:, None], other=0.0)
            vc = tl.load(
                V + offs_k[None, :] * stride_vt + kvh * stride_vh + offs_dc[:, None],
                mask=k_in[None, :],
                other=0.0,
            )
            dp += tl.dot(doc, vc)
        p = tl.where(ok, tl.exp2(s * scale2 - lse2[:, None]), 0.0)
        ds = p * (dp - delta[:, None]) * scale
        base = (poff + i) * stride_p + h * BQ * BK
        offs_o = tl.arange(0, BQ)[:, None] * BK + offs_k0[None, :]
        tl.store(P + base + offs_o, p.to(tl.bfloat16))
        tl.store(DS + base + offs_o, ds.to(tl.bfloat16))


# --------------------------------------------------------------------------- K2
@triton.jit
def _dq_gemm(
    DS,
    K,
    KLIST,
    KCNT,
    POFF,
    DQ,
    stride_kt,
    stride_kh,
    stride_qt,
    stride_qh,
    stride_kl,
    stride_p,
    T,
    GROUP: tl.constexpr,
    D: tl.constexpr,
    BQ: tl.constexpr,
    BK: tl.constexpr,
    BD: tl.constexpr,
    TRIANGLE: tl.constexpr = False,
):
    """Accumulate dQ in fp32, starting with the longest rows of the causal triangle."""
    if TRIANGLE:
        # Adjacent programs read the same DS tile for different output columns.
        splits: tl.constexpr = D // BD
        qt = tl.num_programs(1) - 1 - tl.program_id(1)
        h = tl.program_id(0) // splits
        ds_i = tl.program_id(0) % splits
    else:
        qt = tl.program_id(0)
        h = tl.program_id(1)
        ds_i = tl.program_id(2)
    kvh = h // GROUP

    offs_q = qt * BQ + tl.arange(0, BQ)
    offs_k0 = tl.arange(0, BK)
    offs_d = ds_i * BD + tl.arange(0, BD)
    q_mask = offs_q < T

    poff = qt * (qt + 1) // 2 if TRIANGLE else tl.load(POFF + qt)
    n_tiles = qt + 1 if TRIANGLE else tl.load(KCNT + qt)
    acc = tl.zeros((BQ, BD), tl.float32)
    for i in range(0, n_tiles):
        kt = i if TRIANGLE else tl.load(KLIST + qt * stride_kl + i)
        offs_k = kt * BK + offs_k0
        k_in = offs_k < T
        ds_tile = tl.load(
            DS
            + (poff + i) * stride_p
            + h * BQ * BK
            + tl.arange(0, BQ)[:, None] * BK
            + offs_k0[None, :]
        )
        k_sl = tl.load(
            K + offs_k[:, None] * stride_kt + kvh * stride_kh + offs_d[None, :],
            mask=k_in[:, None],
            other=0.0,
        )
        acc += tl.dot(ds_tile, k_sl)

    tl.store(
        DQ + offs_q[:, None] * stride_qt + h * stride_qh + offs_d[None, :],
        acc,
        mask=q_mask[:, None],
    )


# --------------------------------------------------------------------------- K3
@triton.jit
def _dkdv_triangle_split(
    P,
    DS,
    Q,
    DO,
    DK,
    DV,
    stride_qt,
    stride_qh,
    stride_ot,
    stride_oh,
    GROUP: tl.constexpr,
    D: tl.constexpr,
    B: tl.constexpr,
    HKV: tl.constexpr,
    ORDER: tl.constexpr,
):
    """One full key tile and one FP32 accumulator per program, with no atomics."""
    # Each successive key tile has one fewer query tile to visit. Schedule both
    # gradients for a small group of long tiles before proceeding to shorter ones.
    pid = tl.program_id(0) + tl.program_id(1) * tl.num_programs(0)
    kt = (pid // (2 * HKV * ORDER)) * ORDER + pid % ORDER
    which = (pid // ORDER) % (2 * HKV)
    head = which % HKV
    if which < HKV:
        left_ptr, right_ptr, result = DS, Q, DK
        stride_t, stride_h = stride_qt, stride_qh
    else:
        left_ptr, right_ptr, result = P, DO, DV
        stride_t, stride_h = stride_ot, stride_oh

    row = tl.arange(0, B)
    col = tl.arange(0, D)
    acc = tl.zeros((B, D), tl.float32)
    # Match the original query-tile then grouped-head accumulation order.
    for i in range((tl.num_programs(0) - kt) * GROUP):
        qt = kt + i // GROUP
        h = head * GROUP + i % GROUP
        pair = qt * (qt + 1) // 2 + kt
        base = (pair * HKV * GROUP + h) * B * B
        left = tl.load(left_ptr + base + row[:, None] * B + row[None, :])
        offset = (qt * B + row[:, None]) * stride_t + h * stride_h + col[None, :]
        right = tl.load(right_ptr + offset)
        acc += tl.dot(tl.trans(left), right)
    out = (kt * B + row[:, None]) * HKV * D + head * D + col[None, :]
    tl.store(result + out, acc)


@triton.jit
def _dkdv_gemm(
    P,
    DS,
    Q,
    DO,
    QLIST,
    QCNT,
    QSLOT,
    POFF,
    DK,
    DV,
    stride_qt,
    stride_qh,
    stride_ot,
    stride_oh,
    stride_ql,
    stride_p,
    stride_k,
    T,
    GROUP: tl.constexpr,
    D: tl.constexpr,
    BQ: tl.constexpr,
    BK: tl.constexpr,
    BD: tl.constexpr,
    TRIANGLE: tl.constexpr = False,
):
    """grid = (nkt, Hkv, D // BD).  acc dK, dV [BK, BD] fp32 -- no atomics, no shards."""
    kt = tl.program_id(0)
    kvh = tl.program_id(1)
    ds_i = tl.program_id(2)

    offs_k = kt * BK + tl.arange(0, BK)
    offs_k0 = tl.arange(0, BK)
    offs_bq = tl.arange(0, BQ)
    offs_d = ds_i * BD + tl.arange(0, BD)
    k_in = offs_k < T

    acc_dk = tl.zeros((BK, BD), tl.float32)
    acc_dv = tl.zeros((BK, BD), tl.float32)
    # Flatten the query-tile and grouped-head loops in exactly the original order.
    n_q = (tl.num_programs(0) - kt) * GROUP if TRIANGLE else tl.load(QCNT + kt)
    for i in range(0, n_q):
        qt = kt + i // GROUP if TRIANGLE else tl.load(QLIST + kt * stride_ql + i)
        slot = kt if TRIANGLE else tl.load(QSLOT + kt * stride_ql + i)
        offs_q = qt * BQ + offs_bq
        q_mask = offs_q < T
        poff = qt * (qt + 1) // 2 if TRIANGLE else tl.load(POFF + qt)
        base = (poff + slot) * stride_p + kvh * GROUP * BQ * BK
        offs_o = offs_bq[:, None] * BK + offs_k0[None, :]
        for j in range(0, 1 if TRIANGLE else GROUP):
            gh = i % GROUP if TRIANGLE else j
            ds_tile = tl.load(DS + base + gh * BQ * BK + offs_o)
            q_sl = tl.load(
                Q + offs_q[:, None] * stride_qt + (kvh * GROUP + gh) * stride_qh + offs_d[None, :],
                mask=q_mask[:, None],
                other=0.0,
            )
            acc_dk += tl.dot(tl.trans(ds_tile), q_sl)

            p_tile = tl.load(P + base + gh * BQ * BK + offs_o)
            do_sl = tl.load(
                DO + offs_q[:, None] * stride_ot + (kvh * GROUP + gh) * stride_oh + offs_d[None, :],
                mask=q_mask[:, None],
                other=0.0,
            )
            acc_dv += tl.dot(tl.trans(p_tile), do_sl)

    tl.store(
        DK + offs_k[:, None] * stride_k + kvh * D + offs_d[None, :], acc_dk, mask=k_in[:, None]
    )
    tl.store(
        DV + offs_k[:, None] * stride_k + kvh * D + offs_d[None, :], acc_dv, mask=k_in[:, None]
    )


# --------------------------------------------------------------------------- plan
@triton.jit
def _build_mask(
    SEL,
    LO,
    HI,
    BLKBASE,
    TOKBASE,
    MASK,
    TM,
    stride_st,
    stride_mq,
    stride_mk,
    stride_tm,
    T,
    NB,
    BLK: tl.constexpr,
    BQ: tl.constexpr,
    BK: tl.constexpr,
):
    """Materialise the exact per-(query tile, key tile) membership once, for all heads.

    Same predicate the in-tree dq/dkdv kernels evaluate per (tile pair, head) in their hot
    loops, including the packed ``blk_base``/``tok_base`` offset -- but paid once over
    16 MB instead of once per head and per GEMM pass.  ``TM`` gets the tile-level ``any``,
    so the host never re-reads the 16 MB mask to decide which tiles to visit.
    """
    qt = tl.program_id(0)
    kt = tl.program_id(1)
    offs_q = qt * BQ + tl.arange(0, BQ)
    offs_k = kt * BK + tl.arange(0, BK)
    qm = offs_q < T
    ki = offs_k < T
    lo = tl.load(LO + offs_q, mask=qm, other=0)
    hi = tl.load(HI + offs_q, mask=qm, other=-1)
    bb = tl.load(BLKBASE + offs_q, mask=qm, other=0)
    tb = tl.load(TOKBASE + offs_q, mask=qm, other=0)
    blk = bb[:, None] + (offs_k[None, :] - tb[:, None]) // BLK
    valid = qm[:, None] & ki[None, :] & (blk >= 0) & (blk < NB)
    s = tl.load(SEL + offs_q[:, None] * stride_st + blk, mask=valid, other=0)
    ok = (s != 0) & (offs_k[None, :] <= hi[:, None]) & (offs_k[None, :] >= lo[:, None]) & valid
    tl.store(
        MASK
        + qt * stride_mq
        + kt * stride_mk
        + tl.arange(0, BQ)[:, None] * BK
        + tl.arange(0, BK)[None, :],
        ok.to(tl.uint8),
    )
    tl.store(TM + qt * stride_tm + kt, (tl.sum(ok.to(tl.int32)) > 0).to(tl.uint8))


def _cdiv(a: int, b: int) -> int:
    return -(-a // b)


def _plan(q, sel, lo, hi, blk_base, tok_base, block_size, mask, tm):
    """Tile index + exact mask.  One device->host read (``npair``); the index tensors have
    static ``[nqt, nkt]`` shapes, so no launch shape depends on host data."""
    T = q.shape[0]
    nqt, nkt = _cdiv(T, BQ), _cdiv(T, BK)
    _build_mask[(nqt, nkt)](
        sel,
        lo,
        hi,
        blk_base,
        tok_base,
        mask,
        tm,
        sel.stride(0),
        mask.stride(0),
        mask.stride(1),
        tm.stride(0),
        T,
        sel.shape[1],
        BLK=block_size,
        BQ=BQ,
        BK=BK,
        num_warps=MASK_WARPS,
    )
    tmb = tm.bool()  # [nqt, nkt]
    kcnt = tmb.sum(1).to(torch.int32)
    klist = torch.argsort((~tmb).to(torch.int8), dim=1, stable=True).to(torch.int32)
    nxt = torch.arange(nkt, device=tmb.device, dtype=torch.int32)
    slot_of = torch.empty((nqt, nkt), dtype=torch.int32, device=tmb.device)
    slot_of.scatter_(1, klist.long(), nxt[None, :].expand(nqt, nkt))

    tmt = tmb.t().contiguous()
    qcnt = tmt.sum(1).to(torch.int32)
    qlist = torch.argsort((~tmt).to(torch.int8), dim=1, stable=True).to(torch.int32)
    qslot = slot_of.t().gather(1, qlist.long()).to(torch.int32)

    poff = torch.zeros(nqt, dtype=torch.int32, device=tmb.device)
    poff[1:] = torch.cumsum(kcnt, 0)[:-1]
    npair = int(kcnt.sum().item())
    return dict(
        klist=klist,
        kcnt=kcnt,
        poff=poff,
        qlist=qlist,
        qcnt=qcnt,
        qslot=qslot,
        npair=npair,
        nqt=nqt,
        nkt=nkt,
    )


def _causal_plan(q, bias):
    """Rebuild canonical tile indices so callers cannot supply unsafe offsets."""
    length = q.shape[0]
    if BQ != BK or not 0 < length <= 4096 or length % BQ:
        raise ValueError("QSA causal plan requires complete square tiles up to length 4096")
    n = length // BQ
    if (
        bias.shape != (n, n, BQ * BK)
        or bias.dtype != torch.bfloat16
        or bias.device != q.device
        or not bias.is_contiguous()
    ):
        raise ValueError("Invalid QSA causal bias")
    pos = torch.arange(n, dtype=torch.int32, device=q.device)
    klist = pos.expand(n, n).contiguous()
    kcnt = pos + 1
    return dict(
        klist=klist,
        kcnt=kcnt,
        poff=pos * kcnt // 2,
        qlist=pos[:, None] + pos[None, :],
        qcnt=n - pos,
        qslot=klist.t().contiguous(),
        npair=n * (n + 1) // 2,
        nqt=n,
        nkt=n,
    )


def _acquire(key, npair, HQ, dev, mask, tm):
    """Keep one P/DS slot per visited tile and reuse capacity for sparser masks."""
    ent = _SCRATCH.get(key)
    if ent is None:
        while len(_SCRATCH) >= _MAX_SCRATCH:
            _SCRATCH.popitem(last=False)
    else:
        _SCRATCH.move_to_end(key)
        if npair <= ent["P"].shape[0]:
            # A dynamic call can reuse buffers first created with a saved causal plan.
            ent["mask"], ent["tm"] = mask, tm
            return ent
        # Drop the old buffers before growing. Cache only a complete P/DS pair.
        del _SCRATCH[key]
    ent = dict(mask=mask, tm=tm)
    ent["P"] = torch.empty(npair, HQ, BQ * BK, device=dev, dtype=torch.bfloat16)
    ent["DS"] = torch.empty_like(ent["P"])
    _SCRATCH[key] = ent
    return ent


def clear_scratch():
    """Release the cached probability and softmax-gradient workspaces."""
    _SCRATCH.clear()


# --------------------------------------------------------------------------- entry
def supported(q, k, v, do, lse, group, block_size):
    """(ok, reason) -- everything that could make the three kernels' assumptions fail."""
    if q.dim() != 3 or k.dim() != 3 or v.dim() != 3:
        return False, "not_3d"
    T, HQ, D = q.shape
    if k.shape[0] != T or v.shape[0] != T:
        return False, "S_ne_T"
    HKV = k.shape[1]
    if HQ % HKV:
        return False, "hq_mod_hkv"
    if group != HQ // HKV:
        return False, "group_mismatch"
    if D % KC or D < KC:
        return False, f"D_not_mult_{KC}"
    if q.dtype != torch.bfloat16:
        return False, f"dtype_{str(q.dtype).replace('torch.', '')}"
    if q.dtype != k.dtype or q.dtype != v.dtype or q.dtype != do.dtype:
        return False, "dtype_mix"
    if lse.shape != (HQ, T) or lse.dtype != torch.float32:
        return False, "lse_shape"
    if not block_size or int(block_size) < 1:
        return False, "block_size"
    if q.stride(-1) != 1 or do.stride(-1) != 1:
        return False, "not_contig"
    d = q.device
    if not (k.device == d and v.device == d and do.device == d and lse.device == d):
        return False, "device_mismatch"
    return True, "ok"


def _pick_split(D: int):
    def pick(pref):
        for bd in (pref, 128, 64):
            if bd <= D and D % bd == 0:
                return bd
        return 64

    return pick(BD2_PREF), pick(BD3_PREF)


def backward(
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
    o,
    lse,
    do,
    scale,
    group,
    block_size,
    saved_bias=None,
):
    """Same signature and return tuple as ``_QSABlockSparseAttn.backward`` (minus ``ctx``).

    ``block_first``/``block_last`` are accepted and unused: this path derives the tile
    membership from ``sel``/``lo``/``hi``/``blk_base``/``tok_base`` directly, which is
    exactly what the in-tree kernels do per element.
    """
    T, HQ, D = q.shape
    HKV = k.shape[1]
    dev = q.device
    block_size = int(block_size)

    triangle = (
        saved_bias is not None
        and q.stride(-1) == k.stride(-1) == v.stride(-1) == do.stride(-1) == 1
        and (T, HQ, HKV, D, block_size, BQ, BK, KC) == (4096, 16, 2, 256, 4, 64, 64, 64)
    )
    direct_bf16 = (
        triangle
        and q.dtype == k.dtype == v.dtype == do.dtype == torch.bfloat16
        and o.dtype == torch.float32
        and group == 8
        and not torch.are_deterministic_algorithms_enabled()
    )
    # Multiplication with the saved FP32 output promotes dO without a full FP32 copy.
    if direct_bf16:
        delta = (do * o).sum(-1).transpose(0, 1).contiguous()
    else:
        delta = (do.float() * o.float()).sum(-1).transpose(0, 1).contiguous()

    # Kernels on another stream can still be consuming P, DS and the masks.
    stream = torch.cuda.current_stream(dev).cuda_stream
    key = (dev.index, stream, T, HQ, HKV, D, BQ, BK, block_size)
    ent = _SCRATCH.get(key)
    if ent is None and saved_bias is not None:
        mask = tm = None
    elif ent is None or (ent["mask"] is None and saved_bias is None):
        nqt, nkt = _cdiv(T, BQ), _cdiv(T, BK)
        mask = torch.empty(nqt, nkt, BQ * BK, dtype=torch.uint8, device=dev)
        tm = torch.empty(nqt, nkt, dtype=torch.uint8, device=dev)
    else:
        mask, tm = ent["mask"], ent["tm"]
    del ent  # Allow _acquire to release both old buffers on regrowth.
    if saved_bias is None:
        pl = _plan(q, sel, lo, hi, blk_base, tok_base, block_size, mask, tm)
        visibility = mask
    else:
        visibility = saved_bias
        pl = _causal_plan(q, saved_bias)
    ent = _acquire(key, pl["npair"], HQ, dev, mask, tm)

    P, DS = ent["P"], ent["DS"]
    bd2, bd3 = _pick_split(D)
    # Each output element has one writer. Keep FP32 accumulators and cast at the final store.
    grad_dtype = torch.bfloat16 if direct_bf16 else torch.float32
    dq = torch.empty(T, HQ, D, device=dev, dtype=grad_dtype)
    dk = torch.empty(T, HKV, D, device=dev, dtype=grad_dtype)
    dv = torch.empty(T, HKV, D, device=dev, dtype=grad_dtype)

    prep_grid = (group // 2, pl["npair"], HKV) if triangle else (pl["nqt"], HQ)
    prep = _prep_pds_triangle if triangle else _prep_pds_kc
    prep[prep_grid](
        q,
        do,
        k,
        v,
        visibility,
        pl["klist"],
        pl["kcnt"],
        pl["poff"],
        lse,
        delta,
        P,
        DS,
        q.stride(0),
        q.stride(1),
        k.stride(0),
        k.stride(1),
        v.stride(0),
        v.stride(1),
        do.stride(0),
        do.stride(1),
        pl["klist"].stride(0),
        visibility.stride(0),
        visibility.stride(1),
        HQ * BQ * BK,
        T,
        scale,
        GROUP=group,
        D=D,
        BQ=BQ,
        BK=BK,
        KC=KC,
        USE_BIAS=saved_bias is not None,
        num_warps=16 if triangle else NW_K1,
        num_stages=NS_K1,
    )
    dq_grid = (HQ * (D // bd2), pl["nqt"], 1) if triangle else (pl["nqt"], HQ, D // bd2)
    _dq_gemm[dq_grid](
        DS,
        k,
        pl["klist"],
        pl["kcnt"],
        pl["poff"],
        dq,
        k.stride(0),
        k.stride(1),
        dq.stride(0),
        dq.stride(1),
        pl["klist"].stride(0),
        HQ * BQ * BK,
        T,
        GROUP=group,
        D=D,
        BQ=BQ,
        BK=BK,
        BD=bd2,
        TRIANGLE=triangle,
        num_warps=NW_K2,
        num_stages=NS_K2,
    )
    # The triangle gate above guarantees 64 complete 64-token key tiles.
    if triangle and q.dtype == do.dtype == torch.bfloat16 and group == 8 and bd3 == D:
        _dkdv_triangle_split[(pl["nkt"], 2 * HKV)](
            P,
            DS,
            q,
            do,
            dk,
            dv,
            q.stride(0),
            q.stride(1),
            do.stride(0),
            do.stride(1),
            GROUP=group,
            D=D,
            B=BK,
            HKV=HKV,
            ORDER=4,
            num_warps=NW_K3,
            num_stages=3,
        )
    else:
        _dkdv_gemm[(pl["nkt"], HKV, D // bd3)](
            P,
            DS,
            q,
            do,
            pl["qlist"],
            pl["qcnt"],
            pl["qslot"],
            pl["poff"],
            dk,
            dv,
            q.stride(0),
            q.stride(1),
            do.stride(0),
            do.stride(1),
            pl["qlist"].stride(0),
            HQ * BQ * BK,
            HKV * D,
            T,
            GROUP=group,
            D=D,
            BQ=BQ,
            BK=BK,
            BD=bd3,
            TRIANGLE=triangle,
            num_warps=NW_K3,
            num_stages=3 if triangle else NS_K3,
        )

    return (
        dq.to(q.dtype),
        dk.to(k.dtype),
        dv.to(v.dtype),
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
    )


def maybe_backward(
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
    o,
    lse,
    do,
    scale,
    group,
    block_size,
    saved_bias=None,
):
    """Gate used by the wired-in call site.  ``None`` means "run the in-tree path"."""
    ok, _ = supported(q, k, v, do, lse, group, block_size)
    if not ok:
        return None
    ret = backward(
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
        o,
        lse,
        do,
        scale,
        group,
        block_size,
        saved_bias=saved_bias,
    )
    return ret
