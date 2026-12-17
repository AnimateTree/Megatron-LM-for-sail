"""Numerical and bit-exact replay tests for the four-stream mapping projection."""

import pytest
import torch

from megatron.core.ops.v900_mhc_proj import mhc_project
from tests.unit_tests.determinism.kernels.harness import assert_replays_bit_exact, seeded

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU/Triton required")


def _data():
    seeded()
    x = torch.randn(137, 1, 20480, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    w = torch.randn(24, 20480, device="cuda", dtype=torch.float32, requires_grad=True)
    return x, w


def test_mhc_projection_replay():
    assert_replays_bit_exact(
        lambda x, w: mhc_project(x, w, 1e-6), _data(), what="V900 mHC projection and RMS"
    )


@pytest.mark.parametrize("zero", [False, True])
def test_mhc_projection(zero):
    x, w = _data()
    if zero:
        with torch.no_grad():
            x.zero_()
    y = mhc_project(x, w, 1e-6)
    a = x.float()
    ref = torch.nn.functional.linear(a, w) * torch.rsqrt(a.square().mean(-1, keepdim=True) + 1e-6)
    dy = torch.randn(24, len(x), device=x.device).t().unsqueeze(1)
    g = torch.autograd.grad(y, (x, w), dy)
    gr = torch.autograd.grad(ref, (x, w), dy)
    for test, expected in zip((y, *g), (ref, *gr)):
        assert (test.float() - expected.float()).norm() <= 0.001 * expected.float().norm()
