# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

import pytest
import torch

from megatron.core.ops.loss.backends import select_cross_entropy
from megatron.core.ops.loss.fused_cross_entropy import fused_vocab_parallel_cross_entropy


class _FakeTPGroup:
    """Single-rank stand-in for a tensor-parallel group so no distributed init is needed."""

    def rank(self):
        return 0

    def size(self):
        return 1


@pytest.fixture
def single_rank_all_reduce(monkeypatch):
    """With one rank, all-reduce is the identity; skip torch.distributed entirely."""

    def fake_all_reduce(tensor, op=None, group=None):
        return tensor

    monkeypatch.setattr(torch.distributed, "all_reduce", fake_all_reduce)


@pytest.fixture(autouse=True)
def _restore_rng_state():
    """Restore the global RNG after each test.

    The tests below seed the global generators. The CI bucket runs many test files in one
    process, so without this the fixed seed would leak into later, unseeded tests.
    """
    devices = [torch.cuda.current_device()] if torch.cuda.is_available() else []
    with torch.random.fork_rng(devices=devices):
        yield


@pytest.mark.parametrize("logits_dtype", [torch.float32, torch.bfloat16, torch.float16])
def test_fused_cross_entropy_grad_matches_logits_dtype(single_rank_all_reduce, logits_dtype):
    """The backward must emit the gradient in the dtype the logits arrived in.

    A gradient of a different dtype makes autograd insert a full-size cast of the [s, b, v]
    gradient before the output layer's backward. This pins the dtype for fp32, bf16 and fp16
    logits so a regression to a hardcoded dtype fails for the two it would get wrong.
    """
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(0)
    logits = torch.randn(4, 2, 8, dtype=logits_dtype, device=device, requires_grad=True)
    target = torch.randint(0, 8, (4, 2), device=device)

    loss = fused_vocab_parallel_cross_entropy(logits, target, _FakeTPGroup())
    loss.sum().backward()

    assert logits.grad is not None
    assert logits.grad.dtype == logits_dtype
    assert logits.grad.shape == logits.shape


@pytest.mark.parametrize("logits_dtype", [torch.float32, torch.bfloat16])
def test_fused_cross_entropy_matches_torch_reference(single_rank_all_reduce, logits_dtype):
    """Loss and gradient agree with torch.nn.functional.cross_entropy on a single rank."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(0)
    logits = torch.randn(4, 2, 8, dtype=logits_dtype, device=device, requires_grad=True)
    target = torch.randint(0, 8, (4, 2), device=device)
    # Snapshot before the fused call: for fp32 logits the fused path's `.float()` is a no-op,
    # and its in-place subtract-max / exp would otherwise corrupt the reference input.
    ref_logits = logits.detach().clone().float().requires_grad_(True)

    loss = fused_vocab_parallel_cross_entropy(logits, target, _FakeTPGroup())
    loss.sum().backward()

    ref_loss = torch.nn.functional.cross_entropy(
        ref_logits.reshape(-1, 8), target.reshape(-1), reduction="none"
    ).reshape(4, 2)
    ref_loss.sum().backward()

    tols = (
        dict(rtol=1e-5, atol=1e-5) if logits_dtype == torch.float32 else dict(rtol=2e-2, atol=1e-2)
    )
    torch.testing.assert_close(loss.float(), ref_loss, **tols)
    torch.testing.assert_close(logits.grad.float(), ref_logits.grad, **tols)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Tiled CE requires a device")
@pytest.mark.parametrize("nonfinite", [False, True])
@pytest.mark.parametrize("batch,v", [(1, 248320), (2, 16384), (3, 16385)])
def test_tiled_ce_matches_native(single_rank_all_reduce, nonfinite, batch, v):
    """Cover partial tiles, masked rows, extreme logits, and strided upstream gradients."""
    torch.manual_seed(761)
    n = 12 // batch
    x = torch.randn(n, batch, v, device="cuda", dtype=torch.bfloat16)
    target = torch.tensor(
        [0, v - 1, 4095, 4096, v - 2, -100, v, 2**36, 10000, 1, 10, 99], device="cuda"
    ).view(n, batch)
    rows = x.view(-1, v)
    rows[0] = 0
    rows[1, -1] = 100
    rows[2, 8192:12288] = -torch.inf
    if nonfinite:
        rows[8] = -torch.inf
        rows[9, 12] = torch.nan
        rows[10, 13] = torch.inf
    x.requires_grad_()
    dy = torch.randn(n, batch * 2, device="cuda")[:, ::2]
    dy[0, 0] = 0

    def run(backend):
        loss = backend(x, target, _FakeTPGroup())
        return loss, torch.autograd.grad(loss, x, dy)[0]

    ref, dx = run(select_cross_entropy(True, "native"))
    backend = select_cross_entropy(True, "tiled")
    loss, grad = run(backend)
    assert type(loss.grad_fn).__name__ == "TiledCrossEntropyBackward"
    torch.testing.assert_close(loss, ref, rtol=1e-6, atol=1e-5, equal_nan=True)
    torch.testing.assert_close(grad, dx, rtol=0.008, atol=1e-9, equal_nan=True)
    assert grad.dtype == torch.bfloat16 and loss.dtype == torch.float32
    assert torch.equal(grad[0, 0], dx[0, 0])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Tiled CE requires a device")
@pytest.mark.parametrize("rows,v", [(3, 1), (65537, 17), (3, 4095), (3, 4096), (3, 4097), (3, 65)])
def test_tiled_ce_boundaries(single_rank_all_reduce, monkeypatch, rows, v):
    """Exercise single tiles, ragged tails, large row counts and multi-pass reduction."""
    from megatron.core.ops.loss import tiled_cross_entropy as tiled

    if v == 65:
        # Nine tiles of eight force the row reduction to span two blocks.
        monkeypatch.setattr(tiled, "_TILE_SIZE", 8)
    torch.manual_seed(133)
    x = torch.randn(rows, 1, v, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    y = torch.arange(rows, device="cuda").view(-1, 1) % v
    y[-1] = v - 1
    dy = torch.randn(rows, 1, device="cuda")
    loss = tiled.tiled_cross_entropy(x, y, _FakeTPGroup())
    assert type(loss.grad_fn).__name__ == "TiledCrossEntropyBackward"
    ref = fused_vocab_parallel_cross_entropy(x, y, _FakeTPGroup())
    torch.testing.assert_close(loss, ref, atol=1e-5, rtol=1e-6)
    dx = torch.autograd.grad(loss, x, dy)[0]
    expected = torch.autograd.grad(ref, x, dy)[0]
    torch.testing.assert_close(dx, expected, atol=1e-8, rtol=0.008)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Tiled CE requires a device")
def test_tiled_ce_fallback(single_rank_all_reduce, monkeypatch):
    """The optimization must not replace TP reductions or handle a different format."""
    group = _FakeTPGroup()
    backend = select_cross_entropy(True, "tiled")
    for tp, v, dtype in ((2, 248320, torch.bfloat16), (1, 248320, torch.float32)):
        monkeypatch.setattr(group, "size", lambda size=tp: size)
        x = torch.randn(2, 1, v, device="cuda", dtype=dtype, requires_grad=True)
        target = torch.zeros(2, 1, device="cuda", dtype=torch.long)
        loss = backend(x, target, group)
        assert type(loss.grad_fn).__name__ == "_VocabParallelCrossEntropyBackward"


def test_tiled_ce_is_opt_in(monkeypatch):
    """Only an explicit tiled selection may require Triton."""

    def missing_triton(module, *, needed_by):
        assert module == "triton"
        raise ImportError(needed_by)

    monkeypatch.setattr("megatron.core.ops.loss.backends.require", missing_triton)
    assert select_cross_entropy(True) is fused_vocab_parallel_cross_entropy
    assert select_cross_entropy(False, "tiled") is select_cross_entropy(False)
    assert select_cross_entropy(True, "linear") is select_cross_entropy(False)
    with pytest.raises(ImportError, match="tiled cross entropy"):
        select_cross_entropy(True, "tiled")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Tiled CE requires a device")
def test_tiled_ce_layout_guards(monkeypatch):
    """Check rejected shapes without allocating or reducing a full vocabulary matrix."""
    from megatron.core.ops.loss import tiled_cross_entropy as tiled

    marker = object()
    monkeypatch.setattr(tiled, "fused_vocab_parallel_cross_entropy", lambda *args: marker)
    group = _FakeTPGroup()
    x = torch.empty(3, 1, 248320, device="cuda", dtype=torch.bfloat16)
    y = torch.zeros(3, 1, device=x.device, dtype=torch.long)
    for logits, labels in [
        (x[:0], y[:0]),
        (x[..., :0], y),
        (x.squeeze(1), y.squeeze(1)),
        (x.expand(3, 2, -1), y.expand(3, 2).contiguous()),
        (x[::2], y[::2].contiguous()),
        (x[:2], y[::2]),
        (x, y.int()),
        (x, y.cpu()),
    ]:
        assert tiled.tiled_cross_entropy(logits, labels, group) is marker
    monkeypatch.setattr(tiled, "_MAX_GRID_X", 1)
    assert tiled.tiled_cross_entropy(x, y, group) is marker
