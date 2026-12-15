# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Check deterministic QSA scatter dispatch under heavy contention."""

from functools import partial
from unittest.mock import patch

import pytest
import torch

from megatron.core.ops.attention.qsa.kernels import scatter
from tests.unit_tests.determinism.kernels.harness import (
    assert_replays_bit_exact,
    deterministic_algorithms,
    seeded,
)


@pytest.mark.skipif(not torch.cuda.is_available() or not scatter.HAVE_TRITON, reason="needs Triton")
def test_deterministic_scatter_replays():
    """Exercise repeated and padded indices without running the atomic phase kernel."""
    seeded()
    idx = torch.arange(8192, device="cuda") % 8
    idx[::7] = -1
    idx[1::7] = 128
    src = torch.randn(8192, 128, device="cuda", dtype=torch.bfloat16)
    with deterministic_algorithms(True), patch.object(scatter, "plan", side_effect=AssertionError):
        fn = partial(scatter.grouped_scatter_add, rows=128)
        assert_replays_bit_exact(fn, (idx, src), backward=False, what="QSA scatter fallback")
        assert torch.equal(fn(idx, src), scatter.torch_scatter_add(idx, src, 128))
