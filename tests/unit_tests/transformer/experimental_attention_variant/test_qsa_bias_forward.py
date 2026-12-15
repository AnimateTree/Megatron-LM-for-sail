# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""QSA forward bias (``triton``) equivalence with the in-tree kernel.

Production geometry T=4096 / Hq16 / Hkv=2 / D256 / block4 / top-512 blocks, plus a packed
two-document buffer.  The dense comparison uses the fp32 ``(o, lse)`` that both kernels write
(the public autograd entry casts ``o`` to bf16, which would hide everything under the bf16
rounding floor), and an fp32 oracle supplies that floor.

The ragged tail and batch > 1 are *not* approximated by bias: they must be declined so the
in-tree dispatch stays in charge.
"""

import pytest
import torch

pytest.importorskip("triton")

import megatron.core.ops.attention.qsa.kernels.forward as bias_forward  # noqa: E402
from megatron.core.ops.attention.qsa.kernels import block_sparse_attention as M  # noqa: E402

T, HQ, HKV, D, BLOCK = 4096, 16, 2, 256, 4
GROUP = HQ // HKV
SCALE = D**-0.5
TOPK = 512
DEV = "cuda"

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")


# ---------------------------------------------------------------- inputs
def _select(own, doc, nb, topk, seed):
    """``[T, nb]`` uint8: deterministic top-``topk`` of each query's causal prefix."""
    t = own.numel()
    gen = torch.Generator(device=DEV).manual_seed(seed)
    rand = torch.rand(t, nb, device=DEV, generator=gen)
    cols = torch.arange(nb, device=DEV)[None, :]
    last = (doc + own)[:, None]
    rand[cols > last] = float("inf")
    rand[torch.arange(t, device=DEV), last.reshape(-1)] = -float("inf")
    order = torch.argsort(rand, dim=1, stable=True)
    rank = torch.empty_like(order)
    rank.scatter_(1, order, cols.expand(t, nb))
    keep = torch.clamp(own + 1, max=topk)[:, None]
    return (rank < keep).to(torch.uint8)


def _bounds(case, t, block=BLOCK):
    nb = t // block + 1
    case["bf"] = (torch.arange(nb, device=DEV) * block).to(torch.int32)
    case["bl"] = (case["bf"].to(torch.int64) + block - 1).clamp_max(t - 1).to(torch.int32)
    return case


def _case(t=T, hq=HQ, hkv=HKV, d=D, block=BLOCK, topk=TOPK, seed=0):
    """One document, causal selection with at most ``topk`` blocks, own block always kept."""
    gen = torch.Generator(device=DEV).manual_seed(seed)
    nb = t // block + 1
    q = torch.randn(t, hq, d, device=DEV, dtype=torch.bfloat16, generator=gen)
    k = torch.randn(t, hkv, d, device=DEV, dtype=torch.bfloat16, generator=gen)
    v = torch.randn(t, hkv, d, device=DEV, dtype=torch.bfloat16, generator=gen)
    own = torch.arange(t, device=DEV) // block
    zero = torch.zeros(t, dtype=torch.long, device=DEV)
    case = dict(
        q=q,
        k=k,
        v=v,
        sel=_select(own, zero, nb, topk, seed),
        lo=torch.zeros(t, dtype=torch.int32, device=DEV),
        hi=torch.arange(t, device=DEV, dtype=torch.int32),
        blk_base=torch.zeros(t, dtype=torch.int32, device=DEV),
        tok_base=torch.zeros(t, dtype=torch.int32, device=DEV),
    )
    return _bounds(case, t, block)


def _case_packed(t=T, split=None, hq=HQ, hkv=HKV, d=D, block=BLOCK, topk=TOPK, seed=0):
    """Two block-aligned documents packed into one buffer; per-document causal bounds."""
    split = (t // 2 // block) * block if split is None else split
    case = _case(t, hq, hkv, d, block, topk, seed)
    nb = t // block + 1
    own = torch.zeros(t, dtype=torch.long, device=DEV)
    doc = torch.zeros(t, dtype=torch.long, device=DEV)
    for s0, s1 in ((0, split), (split, t)):
        n = torch.arange(s0, s1, device=DEV)
        own[s0:s1] = (n - s0) // block
        doc[s0:s1] = s0 // block
    case["sel"] = _select(own, doc, nb, topk, seed + 7)
    case["lo"] = torch.zeros(t, dtype=torch.int32, device=DEV)
    case["hi"] = torch.arange(t, device=DEV, dtype=torch.int32)
    case["tok_base"] = torch.zeros(t, dtype=torch.int32, device=DEV)
    case["lo"][split:] = split
    case["tok_base"][split:] = split
    case["blk_base"] = doc.to(torch.int32)
    return case


# ---------------------------------------------------------------- kernels
def _tree_fp32(case, hq=HQ, hkv=HKV, d=D, t=T, block=BLOCK):
    """fp32 ``(o, lse)`` from the in-tree forward kernel, same tile geometry."""
    cfg = M._launch_configs(block)[0]
    klist, kcnt = M.build_tile_index(case["sel"], case["bf"], case["bl"], cfg.bq, cfg.bk, block)
    q, k, v = case["q"], case["k"], case["v"]
    o = torch.empty(t, hq, d, device=DEV, dtype=torch.float32)
    lse = torch.empty(hq, t, device=DEV, dtype=torch.float32)
    grid = ((t + cfg.bq - 1) // cfg.bq, hq)
    M._qsa_bs_fwd_kernel[grid](
        q,
        k,
        v,
        case["sel"],
        case["lo"],
        case["hi"],
        case["blk_base"],
        case["tok_base"],
        klist,
        kcnt,
        o,
        lse,
        q.stride(0),
        q.stride(1),
        k.stride(0),
        k.stride(1),
        v.stride(0),
        v.stride(1),
        case["sel"].stride(0),
        klist.stride(0),
        o.stride(0),
        o.stride(1),
        t,
        case["sel"].shape[1],
        SCALE,
        GROUP=hq // hkv,
        D=d,
        BQ=cfg.bq,
        BK=cfg.bk,
        BLK=block,
        num_warps=cfg.num_warps,
        num_stages=cfg.num_stages,
    )
    return o, lse


def _bias_fp32(case, hq=HQ, hkv=HKV, d=D, block=BLOCK):
    return bias_forward._forward_fp32(
        case["q"],
        case["k"],
        case["v"],
        case["sel"],
        case["lo"],
        case["hi"],
        case["blk_base"],
        case["tok_base"],
        case["bf"],
        case["bl"],
        SCALE,
        block,
        hq // hkv,
    )


def _oracle_fp32(case, hq=HQ, hkv=HKV, d=D, t=T, block=BLOCK, chunk=512):
    """Exact fp32 attention over the selected tokens, chunked over query rows."""
    sel = case["sel"].bool()
    nb = sel.shape[1]
    tok = torch.arange(t, device=DEV)
    qf, kf, vf = case["q"].float(), case["k"].float(), case["v"].float()
    o = torch.empty(t, hq, d, device=DEV, dtype=torch.float32)
    lse = torch.empty(hq, t, device=DEV, dtype=torch.float32)
    for h in range(hq):
        kv = h // (hq // hkv)
        for c0 in range(0, t, chunk):
            c1 = min(c0 + chunk, t)
            ptr = (
                case["blk_base"][c0:c1, None]
                + (tok[None, :] - case["tok_base"][c0:c1, None]) // block
            )
            ok = sel[c0:c1].gather(1, ptr.clamp(0, nb - 1))
            ok = ok & (tok[None, :] <= case["hi"][c0:c1, None])
            ok = ok & (tok[None, :] >= case["lo"][c0:c1, None])
            s = (qf[c0:c1, h] @ kf[:, kv].T) * SCALE
            s = torch.where(ok, s, torch.full_like(s, float("-inf")))
            m = s.max(dim=1).values
            m_safe = torch.where(torch.isfinite(m), m, torch.zeros_like(m))
            p = torch.where(ok, torch.exp(s - m_safe[:, None]), torch.zeros_like(s))
            l = p.sum(dim=1)
            o[c0:c1, h] = (p @ vf[:, kv]) / torch.where(l == 0, torch.ones_like(l), l)[:, None]
            lse[h, c0:c1] = torch.where(
                torch.isfinite(m), m_safe + l.log(), torch.full_like(m, -float("inf"))
            )
    return o, lse


def _rel(a, b):
    return ((a.float() - b.float()).norm() / b.float().norm()).item()


# ---------------------------------------------------------------- forward equivalence
@pytest.mark.internal
def test_production_shape_matches_in_tree_kernel():
    case = _case()
    o_bias, lse_bias = _bias_fp32(case)
    o_tr, lse_tr = _tree_fp32(case)
    torch.cuda.synchronize()
    o_rel, lse_rel = _rel(o_bias, o_tr), _rel(lse_bias, lse_tr)
    print(f"[prod] bias vs in-tree: o {o_rel:.3e} lse {lse_rel:.3e}")
    # the bias is 0.0 / -inf only, so the two kernels must agree up to fp32 add order
    assert o_rel < 1e-5 and lse_rel < 1e-5

    o_ref, lse_ref = _oracle_fp32(case)
    o_floor, lse_floor = _rel(o_bias, o_ref), _rel(lse_bias, lse_ref)
    print(f"[prod] bias vs fp32 oracle: o {o_floor:.3e} lse {lse_floor:.3e}")
    assert o_floor < 3e-3 and lse_floor < 3e-3


@pytest.mark.internal
def test_packed_two_documents_matches_in_tree_kernel():
    case = _case_packed()
    o_bias, lse_bias = _bias_fp32(case)
    o_tr, lse_tr = _tree_fp32(case)
    torch.cuda.synchronize()
    o_rel, lse_rel = _rel(o_bias, o_tr), _rel(lse_bias, lse_tr)
    print(f"[packed] bias vs in-tree: o {o_rel:.3e} lse {lse_rel:.3e}")
    assert o_rel < 1e-5 and lse_rel < 1e-5
    o_ref, _ = _oracle_fp32(case)
    assert _rel(o_bias, o_ref) < 3e-3


def test_public_entry_matches_in_tree_entry():
    """The two bf16 autograd entries agree to the bf16 rounding floor on ``o``."""
    t = 1024
    case = _case(t=t)
    args = (
        case["q"],
        case["k"],
        case["v"],
        case["sel"],
        case["lo"],
        case["hi"],
        case["blk_base"],
        case["tok_base"],
        case["bf"],
        case["bl"],
        SCALE,
        BLOCK,
    )
    tree = M.qsa_block_sparse_attention(*args)
    bias = bias_forward._BiasAttention.apply(*args)
    torch.cuda.synchronize()
    rel = _rel(bias, tree)
    print(f"[entry] bias vs in-tree at T={t} (bf16 out): {rel:.3e}")
    assert bias.shape == tree.shape == (t, HQ, D)
    assert rel < 5e-3


@pytest.mark.internal
def test_backward_delegation_matches_in_tree():
    t = 1024
    case = _case(t=t)
    gen = torch.Generator(device=DEV).manual_seed(11)
    grad = torch.randn(t, HQ, D, device=DEV, dtype=torch.bfloat16, generator=gen)

    def _run(fn):
        q, k, v = (case[n].detach().requires_grad_(True) for n in ("q", "k", "v"))
        out = fn(q, k, v)
        return torch.autograd.grad(out, (q, k, v), grad)

    tree = _run(
        lambda q, k, v: M.qsa_block_sparse_attention(
            q,
            k,
            v,
            case["sel"],
            case["lo"],
            case["hi"],
            case["blk_base"],
            case["tok_base"],
            case["bf"],
            case["bl"],
            SCALE,
            BLOCK,
        )
    )
    bias = _run(
        lambda q, k, v: bias_forward._BiasAttention.apply(
            q,
            k,
            v,
            case["sel"],
            case["lo"],
            case["hi"],
            case["blk_base"],
            case["tok_base"],
            case["bf"],
            case["bl"],
            SCALE,
            BLOCK,
        )
    )
    torch.cuda.synchronize()
    rels = [_rel(a, b) for a, b in zip(bias, tree)]
    print(f"[bwd] bias vs in-tree grads: dq {rels[0]:.3e} dk {rels[1]:.3e} dv {rels[2]:.3e}")
    for got, want in zip(bias, tree):
        assert got.shape == want.shape
        assert torch.isfinite(got.float()).all()
    assert max(rels) < 1e-3


# ---------------------------------------------------------------- explicit fallback
def _fake_selection(t, nb):
    """Offsets only: enough for the shape gate, which runs before any selection read."""
    from megatron.core.transformer.experimental_attention_variant.qsa import QSASelection

    bases = (torch.arange(nb, device=DEV) * BLOCK).to(torch.int32)
    ends = (bases.to(torch.int64) + BLOCK).clamp_max(t).to(torch.int32)
    return QSASelection(
        q=None,
        block_keys=None,
        order=None,
        picked=None,
        own_block=None,
        token_offsets=None,
        attn_block_offsets=torch.zeros(t, dtype=torch.int32, device=DEV),
        attn_block_bases=bases,
        attn_block_ends=ends,
    )


def test_ragged_tail_is_declined():
    """T not a multiple of the tile must fall back, not approximate the tail."""
    t = 1000
    gen = torch.Generator(device=DEV).manual_seed(3)
    q = torch.randn(1, t, HQ, D, device=DEV, dtype=torch.bfloat16, generator=gen)
    k = torch.randn(1, t, HKV, D, device=DEV, dtype=torch.bfloat16, generator=gen)
    v = torch.randn(1, t, HKV, D, device=DEV, dtype=torch.bfloat16, generator=gen)
    ids = torch.zeros(1, t, 1, device=DEV, dtype=torch.long)
    counts = torch.ones(1, t, device=DEV, dtype=torch.long)
    selection = _fake_selection(t, t // BLOCK + 1)
    out = bias_forward.try_bias_attention(q, k, v, selection, ids, counts, SCALE, BLOCK)
    assert out is None


def test_batch_gt_one_is_declined():
    t = 512
    gen = torch.Generator(device=DEV).manual_seed(4)
    q = torch.randn(2, t, HQ, D, device=DEV, dtype=torch.bfloat16, generator=gen)
    k = torch.randn(2, t, HKV, D, device=DEV, dtype=torch.bfloat16, generator=gen)
    v = torch.randn(2, t, HKV, D, device=DEV, dtype=torch.bfloat16, generator=gen)
    ids = torch.zeros(2, t, 1, device=DEV, dtype=torch.long)
    counts = torch.ones(2, t, device=DEV, dtype=torch.long)
    selection = _fake_selection(t, t // BLOCK + 1)
    out = bias_forward.try_bias_attention(q, k, v, selection, ids, counts, SCALE, BLOCK)
    assert out is None


# ---------------------------------------------------------------- qsa.py wiring
def _selection_from_bitmap(sel, t, block=BLOCK):
    """``QSASelection`` whose (own_block, order, picked) reproduce ``sel`` exactly."""
    from megatron.core.transformer.experimental_attention_variant.qsa import QSASelection

    nb = sel.shape[1]
    picked_ids = torch.argsort(sel.int(), dim=1, descending=True, stable=True)
    n_sel = sel.sum(dim=1).to(torch.long)
    topk = int(n_sel.max().item()) - 1
    order = picked_ids[:, :topk].clone()
    picked = torch.arange(topk, device=DEV)[None, :] < (n_sel - 1)[:, None]
    own_block = torch.gather(picked_ids, 1, (n_sel - 1)[:, None]).reshape(-1)
    bases = (torch.arange(nb, device=DEV) * block).to(torch.int32)
    ends = (bases.to(torch.int64) + block).clamp_max(t).to(torch.int32)
    return QSASelection(
        q=None,
        block_keys=None,
        order=order.reshape(1, t, topk),
        picked=picked.reshape(1, t, topk),
        own_block=own_block,
        block_offsets=None,
        token_offsets=None,
        attn_block_offsets=torch.zeros(t, dtype=torch.int32, device=DEV),
        attn_block_bases=bases,
        attn_block_ends=ends,
    )


def _drive_sparse_forward(monkeypatch, case):
    """Run both Triton implementations through the same layer dispatch."""
    from types import SimpleNamespace

    from megatron.core.transformer.experimental_attention_variant.qsa import QSASelfAttention

    t = case["sel"].shape[0]
    q_bt, k_bt, v_bt = case["q"], case["k"], case["v"]
    selection = _selection_from_bitmap(case["sel"], t)

    self = SimpleNamespace(
        training=False,
        indexer=SimpleNamespace(
            select=lambda *a, **kw: selection, compress_ratio=BLOCK, static_shapes=False
        ),
        config=SimpleNamespace(
            attention_output_gate=False, qsa_attn_backend=None, qsa_use_sparse_attention=True
        ),
        pg_collection=SimpleNamespace(cp=None),
        hidden_size_per_attention_head=D,
        get_query_key_value_tensors=lambda *a, **kw: (
            q_bt.unsqueeze(1),
            k_bt.unsqueeze(1),
            v_bt.unsqueeze(1),
        ),
        _rope_qk=lambda query, key, freqs, cu_seqlens: (query, key),
        _indexer_teacher_reuses_main_qk=lambda: False,
        linear_proj=lambda x: (x.reshape(1, t, -1), None),
    )
    monkeypatch.setenv("MCORE_QSA_SPARSE_BACKEND", "triton")
    hidden = torch.zeros(1, t, 4 * D, device=DEV, dtype=torch.bfloat16)
    out, bias, _ = QSASelfAttention._sparse_forward(self, hidden, None, None)
    return out.reshape(1, t, -1), bias


def test_sparse_forward_dispatch_and_fallback(monkeypatch):
    """Compare automatic bias dispatch with the bitmap fallback on identical inputs."""
    case = _case(t=1024)
    with monkeypatch.context() as fallback:
        fallback.setattr(bias_forward, "try_bias_attention", lambda *args, **kwargs: None)
        ref, ref_bias = _drive_sparse_forward(fallback, case)
    real = bias_forward.try_bias_attention
    calls = []

    def checked(*args, **kwargs):
        out = real(*args, **kwargs)
        assert out is not None
        calls.append(out.shape)
        return out

    monkeypatch.setattr(bias_forward, "try_bias_attention", checked)
    actual, bias = _drive_sparse_forward(monkeypatch, case)
    assert len(calls) == 1
    assert actual.shape == ref.shape
    assert bias is None and ref_bias is None
    assert _rel(actual, ref) < 5e-3
