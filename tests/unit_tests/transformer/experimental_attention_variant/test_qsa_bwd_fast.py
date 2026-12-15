# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Check QSA backward against FP32 and verify scratch reuse."""

import pytest
import torch

pytest.importorskip("triton")

import megatron.core.ops.attention.qsa.kernels.backward as QF  # noqa: E402

DEV = "cuda"
BLOCK = 4
requires_device = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a device")


@pytest.fixture(autouse=True)
def reset_scratch():
    """Keep scratch independent between cases."""
    QF.clear_scratch()
    yield
    QF.clear_scratch()


def make_inputs(lengths, HQ, HKV, D, topk_blocks, seed):
    """Construct a deterministic causal selection with globally indexed packed blocks."""
    T = sum(lengths)
    g = torch.Generator(device=DEV).manual_seed(seed)
    q = torch.randn(T, HQ, D, device=DEV, dtype=torch.bfloat16, generator=g)
    k = torch.randn(T, HKV, D, device=DEV, dtype=torch.bfloat16, generator=g)
    v = torch.randn(T, HKV, D, device=DEV, dtype=torch.bfloat16, generator=g)
    nb = sum(-(-length // BLOCK) for length in lengths)
    sel = torch.zeros(T, nb, dtype=torch.uint8, device=DEV)
    tok = torch.arange(T, dtype=torch.int32, device=DEV)
    tok_base = torch.empty_like(tok)
    blk_base = torch.empty_like(tok)
    first, last = [], []
    start = 0
    for length in lengths:
        end = start + length
        offset = len(first)
        tok_base[start:end] = start
        blk_base[start:end] = offset
        for pos in range(start, end, BLOCK):
            first.append(pos)
            last.append(min(pos + BLOCK, end) - 1)
        count = len(first) - offset
        own = torch.arange(length, device=DEV) // BLOCK
        causal = torch.arange(count, device=DEV)[None, :] <= own[:, None]
        scores = torch.rand(length, count, device=DEV, generator=g).masked_fill_(~causal, -1)
        scores.scatter_(1, own[:, None], 1.0)
        picks = scores.topk(min(count, topk_blocks)).indices
        rows = sel[start:end, offset : offset + count]
        rows.scatter_(1, picks, causal.gather(1, picks).to(torch.uint8))
        start = end

    return dict(
        q=q,
        k=k,
        v=v,
        sel=sel,
        lo=tok_base,
        hi=tok,
        blk_base=blk_base,
        tok_base=tok_base,
        bf=torch.tensor(first, dtype=torch.int32, device=DEV),
        bl=torch.tensor(last, dtype=torch.int32, device=DEV),
    )


def make_grads(inp):
    T, HQ, D = inp["q"].shape
    g = torch.Generator(device=DEV).manual_seed(1)
    do = torch.randn(T, HQ, D, device=DEV, dtype=torch.bfloat16, generator=g) * 0.05
    o = torch.randn(T, HQ, D, device=DEV, dtype=torch.bfloat16, generator=g) * 0.3
    lse = torch.randn(HQ, T, device=DEV, dtype=torch.float32, generator=g) * 2.0 + 6.0
    return do, o, lse


def fp32_ref(inp, do, lse, delta, block=BLOCK):
    """fp32 torch reference of the exact kernel semantics (same lse/delta fed in)."""
    q, k, v, sel = inp["q"], inp["k"], inp["v"], inp["sel"]
    T, HQ, D = q.shape
    HKV = k.shape[1]
    tok = torch.arange(T, device=DEV)
    blk = inp["blk_base"][:, None] + (tok[None, :] - inp["tok_base"][:, None]) // block
    nb = sel.shape[1]
    valid = (blk >= 0) & (blk < nb)
    ok = (sel.gather(1, blk.clamp(0, nb - 1)) != 0) & valid
    ok = (
        ok
        & (tok[None, :] <= inp["hi"].long()[:, None])
        & (tok[None, :] >= inp["lo"].long()[:, None])
    )

    group = HQ // HKV
    scale = D**-0.5
    qf = q.float().transpose(0, 1)
    kf = k.float().transpose(0, 1)
    vf = v.float().transpose(0, 1)
    dof = do.float().transpose(0, 1)
    lse_t = lse.transpose(0, 1)
    delta_t = delta.transpose(0, 1)
    dq = torch.zeros(HQ, T, D, device=DEV, dtype=torch.float32)
    dk = torch.zeros(HKV, T, D, device=DEV, dtype=torch.float64)
    dv = torch.zeros(HKV, T, D, device=DEV, dtype=torch.float64)
    for h in range(HQ):
        kv = h // group
        s = qf[h] @ kf[kv].T * scale
        p = torch.where(ok, torch.exp(s - lse_t[:, h : h + 1]), torch.zeros_like(s))
        dp = dof[h] @ vf[kv].T
        ds = p * (dp - delta_t[:, h : h + 1]) * scale
        dq[h] = ds @ kf[kv]
        dk[kv] += (ds.T @ qf[h]).double()
        dv[kv] += (p.T @ dof[h]).double()
        del s, p, dp, ds
    return (
        dq.transpose(0, 1).contiguous(),
        dk.transpose(0, 1).float().contiguous(),
        dv.transpose(0, 1).float().contiguous(),
    )


def run_backward(inp, do, o, lse):
    """Exercise the same dispatcher as the block-sparse training path."""
    q = inp["q"]
    out = QF.maybe_backward(
        q,
        inp["k"],
        inp["v"],
        inp["sel"],
        inp["lo"],
        inp["hi"],
        inp["blk_base"],
        inp["tok_base"],
        inp["bf"],
        inp["bl"],
        o,
        lse,
        do,
        q.shape[2] ** -0.5,
        q.shape[1] // inp["k"].shape[1],
        BLOCK,
    )
    assert out is not None and out[3:] == (None,) * 9
    return out[:3]


@requires_device
@pytest.mark.parametrize(
    "lengths,hq,hkv,d,topk,seed",
    [
        ([256], 4, 2, 128, 32, 5),
        ([1029], 4, 1, 128, 32, 6),
        ([1029], 4, 2, 256, 32, 9),
        ([777, 1234, 512], 4, 2, 128, 32, 7),
        ([4096, 1, 63], 4, 2, 128, 64, 10),
        ([4096], 16, 2, 256, 512, 0),
    ],
)
def test_fast_backward_vs_fp32(lengths, hq, hkv, d, topk, seed):
    inp = make_inputs(lengths, hq, hkv, d, topk, seed)
    do, o, lse = make_grads(inp)
    actual = run_backward(inp, do, o, lse)
    delta = (do.float() * o.float()).sum(-1).transpose(0, 1).contiguous()
    reference = fp32_ref(inp, do, lse, delta)
    for grad, expected in zip(actual, reference):
        assert torch.isfinite(grad).all() and torch.isfinite(expected).all()
        relative = (grad.float() - expected).norm() / expected.norm().clamp_min(1e-30)
        assert relative < 5e-3, relative


@requires_device
def test_reuses_scratch():
    inp = make_inputs([256], 4, 2, 128, 32, 8)
    do, o, lse = make_grads(inp)
    lse[0, ::7] = float("-inf")
    ref = run_backward(inp, do, o, lse)
    assert (ref[0][::7, 0] == 0).all()
    scratch = next(iter(QF._SCRATCH.values()))
    buffers = [scratch[name] for name in ("P", "DS")]
    assert all(buf.size(0) > 0 for buf in buffers)
    expected = [buf.clone() for buf in buffers]
    for buf in buffers:
        buf.fill_(float("nan"))
    actual = run_backward(inp, do, o, lse)
    assert len(QF._SCRATCH) == 1
    for old, new in zip(expected + list(ref), buffers + list(actual)):
        assert torch.equal(old, new)


@requires_device
def test_empty_selection_and_scratch_regrowth():
    inp = make_inputs([256], 4, 2, 128, 32, 12)
    do, o, lse = make_grads(inp)
    inp["sel"].zero_()
    for grad in run_backward(inp, do, o, lse):
        assert (grad == 0).all()
    assert next(iter(QF._SCRATCH.values()))["P"].shape[0] == 0
    inp["sel"].fill_(1)
    for grad in run_backward(inp, do, o, lse):
        assert torch.isfinite(grad).all() and (grad != 0).any()
    assert next(iter(QF._SCRATCH.values()))["P"].shape[0] > 0
    inp["sel"].zero_()
    for grad in run_backward(inp, do, o, lse):
        assert (grad == 0).all()


def test_fast_path_unsupported_dtype():
    q = torch.empty(2, 1, 128, dtype=torch.float32)
    assert QF.maybe_backward(q, q, q, *([None] * 10), 128**-0.5, 1, BLOCK) is None
    assert not QF._SCRATCH


def test_saved_plan_layout():
    """Validate metadata without allocating a production-size attention matrix."""
    q = torch.empty(128, 4, 128, device="meta")
    bias = torch.empty(2, 2, 4096, device="meta", dtype=torch.bfloat16)
    assert QF._causal_plan(q, bias)["npair"] == 3
    with pytest.raises(ValueError, match="square tiles"):
        QF._causal_plan(q[:-1], bias)
    for invalid in (
        bias[..., :-1],
        bias.transpose(0, 1),
        bias.float(),
        torch.empty_like(bias, device="cpu"),
    ):
        with pytest.raises(ValueError, match="Invalid QSA"):
            QF._causal_plan(q, invalid)


@requires_device
def test_scratch_isolated_by_stream():
    """Two same-shape calls on independent streams must not write the same buffers."""
    inp = make_inputs([256], 4, 2, 128, 32, 8)
    do, o, lse = make_grads(inp)
    current = torch.cuda.current_stream()
    other = torch.cuda.Stream()
    other.wait_stream(current)
    ref = run_backward(inp, do, o, lse)
    with torch.cuda.stream(other):
        got = run_backward(inp, do, o, lse)
    current.wait_stream(other)
    first, second = QF._SCRATCH.values()
    for name in ("P", "DS", "mask", "tm"):
        assert first[name].data_ptr() != second[name].data_ptr()
    for actual, expected in zip(got, ref):
        assert torch.equal(actual, expected)
