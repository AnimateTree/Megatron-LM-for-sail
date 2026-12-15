# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Check grouped scatter and the block-key gather backward."""

import pytest
import torch

from megatron.core.ops.attention.qsa.kernels import scatter as S

requires_phase = pytest.mark.skipif(
    not (torch.cuda.is_available() and S.HAVE_TRITON), reason="requires CUDA and Triton"
)


def _check(idx, src, rows):
    out = S.grouped_scatter_add(idx, src, rows).double()
    flat = (idx[:, 0] if idx.dim() == 2 else idx).reshape(-1).to(torch.int64)
    ref = torch.zeros(rows, src.shape[1], dtype=torch.float64, device=src.device)
    ref.index_add_(0, flat, src.reshape(-1, src.shape[1]).double())
    rel = (out - ref).norm() / ref.norm().clamp_min(1e-12)
    assert rel <= 1e-6, rel


@requires_phase
@pytest.mark.parametrize("dist", ["uniform", "skew16", "all_same"])
def test_matches_fp64(dist):
    rows, n, dim = 1024, 131072, 128
    g = torch.Generator(device="cuda").manual_seed(0)
    if dist == "uniform":
        idx = torch.randint(0, rows, (n,), device="cuda", dtype=torch.int64, generator=g)
    elif dist == "skew16":
        idx = torch.randint(0, 16, (n,), device="cuda", dtype=torch.int64, generator=g)
    else:
        idx = torch.zeros(n, device="cuda", dtype=torch.int64)
    src = torch.randn(n, dim, device="cuda", dtype=torch.bfloat16, generator=g)
    _check(idx, src, rows)


@requires_phase
def test_broadcast_view_layout():
    rows, n, dim = 1024, 8192, 128
    base = torch.randint(0, rows, (n,), device="cuda", dtype=torch.int64)
    idx2d = base.unsqueeze(1).expand(n, dim)
    assert idx2d.stride(1) == 0
    src = torch.randn(n, dim, device="cuda", dtype=torch.bfloat16)
    assert S.supported(idx2d, src, rows)
    _check(idx2d, src, rows)


@requires_phase
def test_rejects_unsupported_shapes():
    src = torch.randn(8192, 128, device="cuda", dtype=torch.bfloat16)
    idx = torch.zeros(8192, device="cuda", dtype=torch.int64)
    assert not S.supported(idx, src, 1000)  # rows not a power of two
    assert not S.supported(idx, src, 8192)  # rows above cap
    assert not S.supported(idx, src, 0)
    dense2d = torch.zeros(8192, 128, device="cuda", dtype=torch.int64)
    assert not S.supported(dense2d, src, 1024)  # stride(1) != 0


@requires_phase
def test_empty_first_call_clears_out(monkeypatch):
    monkeypatch.setattr(S, "_WS", {})
    idx = torch.empty(0, dtype=torch.int64, device="cuda")
    src = torch.empty(0, 128, dtype=torch.bfloat16, device="cuda")
    out = torch.full((1024, 128), torch.nan, device="cuda", dtype=torch.float32)
    assert S.grouped_scatter_add(idx, src, 1024, out=out) is out
    assert torch.count_nonzero(out) == 0
    assert not S._WS


@requires_phase
def test_phase_ignores_invalid_rows():
    idx = torch.tensor([5, 5, -1, 1024, 0], device="cuda", dtype=torch.int32)
    idx = idx[:, None].expand(-1, 128)
    src = torch.ones(5, 128, dtype=torch.bfloat16, device="cuda")
    src[2:4] = torch.nan
    expected = torch.zeros(1024, 128, device="cuda", dtype=torch.float32)
    expected[0] = 1
    expected[5] = 2
    out = torch.empty_like(expected)
    assert S.grouped_scatter_add(idx, src, 1024, out=out) is out
    assert torch.equal(out, expected)


@requires_phase
@pytest.mark.parametrize("rows", [1024, 1000])
def test_gather_backward_dispatch(monkeypatch, rows):
    dispatch = []
    original = S.grouped_scatter_add

    def record_phase(*args, **kwargs):
        dispatch.append("phase")
        return original(*args, **kwargs)

    monkeypatch.setattr(S, "grouped_scatter_add", record_phase)
    bk = torch.zeros(rows, 128, dtype=torch.bfloat16, device="cuda", requires_grad=True)
    idx = torch.tensor([4, 5, 4], device="cuda", dtype=torch.int32)
    out = S.gather_blocks(bk.unsqueeze(0), idx.view(1, 1, 3))
    grad = torch.ones_like(out)
    out.backward(grad)
    expected = torch.zeros_like(bk)
    expected[4] = 2
    expected[5] = 1
    assert torch.equal(bk.grad, expected)
    assert dispatch == (["phase"] if rows == 1024 else [])


@pytest.mark.parametrize("batch, rows, selected", [(2, 3, 2), (1, 0, 4), (1, 4, 0)])
def test_block_gather_reference(batch, rows, selected):
    keys = torch.randn(batch, 4, 16, requires_grad=True)
    indices = torch.zeros(batch, rows, selected, dtype=torch.long)
    actual = S.gather_blocks(keys, indices)
    expected = keys[torch.arange(batch)[:, None, None], indices]
    torch.testing.assert_close(actual, expected)
    grad = torch.randn_like(actual)
    torch.testing.assert_close(
        torch.autograd.grad(actual, keys, grad), torch.autograd.grad(expected, keys, grad)
    )
