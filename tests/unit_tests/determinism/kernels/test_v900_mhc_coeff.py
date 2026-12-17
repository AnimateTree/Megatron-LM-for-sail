"""Exercise FP32 coefficient, Sinkhorn and parameter gradients on four streams."""

import pytest
import torch

from megatron.core.ops.v900_mhc_coeff import mhc_coefficients
from tests.unit_tests.determinism.kernels.harness import assert_replays_bit_exact, seeded

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU/Triton required")


def _inputs(tokens):
    seeded()
    return tuple(
        torch.randn(size, device="cuda", dtype=torch.float32, requires_grad=True)
        for size in [(tokens, 1, 24), (1,), (1,), (1,), (24,)]
    )


def _reference(x, a, b, c, bias, h_eps, iters, eps):
    pre = (x[..., :4] * a + bias[:4]).sigmoid() + h_eps
    post = 2 * (x[..., 4:8] * b + bias[4:8]).sigmoid()
    res = (x[..., 8:] * c + bias[8:]).unflatten(-1, (4, 4)).softmax(-1) + eps
    res = res / (res.sum(-2, keepdim=True) + eps)
    for _ in range(iters - 1):
        res = res / (res.sum(-1, keepdim=True) + eps)
        res = res / (res.sum(-2, keepdim=True) + eps)
    return pre, post, res


def test_v900_mhc_coeff_replay():
    inputs = _inputs(4096)

    def run(*args):
        return mhc_coefficients(*args, 1e-6, 20, 1e-6)

    grad = {f"out[{i}]": torch.randn_like(y) for i, y in enumerate(run(*inputs))}
    assert_replays_bit_exact(run, inputs, grad_outputs=grad, what="V900 mHC coefficients")


@pytest.mark.parametrize("tokens, iterations", [(4096, 20), (35, 20), (35, 1)])
def test_v900_mhc_coeff_gradients(tokens, iterations):
    inputs = _inputs(tokens)
    args = (*inputs, 2e-6, iterations, 1e-6)
    expected = _reference(*args)
    actual = mhc_coefficients(*args)
    grad = [torch.randn_like(y) for y in expected]
    grad[-1] = grad[-1].transpose(-2, -1)
    grad_ref = torch.autograd.grad(expected, inputs, grad)
    grad_actual = torch.autograd.grad(actual, inputs, grad)
    for a, b in zip((*actual, *grad_actual), (*expected, *grad_ref)):
        torch.testing.assert_close(a, b, rtol=1.0e-4, atol=5.0e-6)
