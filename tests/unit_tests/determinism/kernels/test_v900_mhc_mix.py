"""Check the four-stream mHC kernels and deterministic tile reductions."""

import pytest
import torch

from megatron.core.ops.v900_mhc_mix import mhc_aggregate, mhc_bda
from tests.unit_tests.determinism.kernels.harness import assert_replays_bit_exact, seeded

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU/Triton required")


def _case(mix):
    r = torch.randn(19, 2, 4, 5120, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    # Coefficients and branch may be views of a wider projection.
    p = torch.randn(19, 2, 24, device="cuda")[..., :4].requires_grad_()
    if mix:
        m = torch.randn(19, 2, 4, 4, device="cuda").transpose(-1, -2).requires_grad_()
        x = torch.randn_like(r)[..., 0, :].requires_grad_()
        return mhc_bda, (m, r, p, x)
    return mhc_aggregate, (r, p)


@pytest.mark.parametrize("mix", [True, False])
def test_v900_mhc_mix_replay(mix):
    seeded()
    op, inputs = _case(mix)
    assert_replays_bit_exact(op, inputs, what="V900 single-pass mHC " + op.__name__)


@pytest.mark.parametrize("mix", [True, False])
def test_v900_mhc_mix_gradients(mix):
    seeded()
    op, inputs = _case(mix)
    if mix:
        m, r, p, x = inputs
        mixed = torch.einsum("sbij,sbic->sbjc", m, r.float())
        ref = (mixed + p.unsqueeze(-1) * x.float().unsqueeze(-2)).to(x.dtype)
    else:
        r, p = inputs
        ref = (p.unsqueeze(-1) * r.float()).sum(-2).to(r.dtype)
    actual = op(*inputs)
    grad = torch.randn((*ref.shape, 2), dtype=ref.dtype, device=ref.device)[..., 0]
    grads = torch.autograd.grad(actual, inputs, grad)
    expected = torch.autograd.grad(ref, inputs, grad)
    for value, target in zip((actual, *grads), (ref, *expected)):
        assert value.dtype == target.dtype and value.shape == target.shape
        error = (value.float() - target.float()).norm() / target.float().norm().clamp_min(1e-12)
        assert error < 1e-3, error.item()
