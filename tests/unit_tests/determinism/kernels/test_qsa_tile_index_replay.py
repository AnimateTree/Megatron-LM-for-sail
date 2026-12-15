# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Check deterministic QSA tile selection."""

import pytest
import torch

pytest.importorskip("triton")

from megatron.core.ops.attention.qsa.kernels.block_sparse_attention import build_tile_index
from tests.unit_tests.determinism.kernels.harness import assert_replays_bit_exact


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires an accelerator")
def test_qsa_single_tile_replay():
    starts = torch.arange(0, 32, 4, device="cuda", dtype=torch.int32)
    sel = (torch.arange(32, device="cuda")[:, None] >= starts).byte()

    def tile_map(flags, first):
        return build_tile_index(flags, first, first + 3, 64, 64, 4)

    ids, counts = tile_map(sel, starts)
    assert counts.tolist() == [1]
    assert ids.tolist() == [[0]]
    assert_replays_bit_exact(tile_map, (sel, starts), backward=False)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires an accelerator")
def test_qsa_tile_index_replay():
    # A packed document begins at token 61. Its first block spans tiles 0 and 1.
    # An unselected empty tail block starts outside the grid.
    first = torch.tensor([61, 125, 192], device="cuda", dtype=torch.int32)
    last = torch.tensor([64, 128, 191], device="cuda", dtype=torch.int32)
    sel = torch.zeros((192, 3), device="cuda", dtype=torch.uint8)
    sel[64, 0] = 1
    sel[128, 1] = 1

    def tile_map(flags, starts, ends):
        return build_tile_index(flags, starts, ends, 64, 64, 4)

    ids, counts = tile_map(sel, first, last)
    assert counts.tolist() == [0, 2, 2]
    assert ids[1:].tolist() == [[0, 1], [1, 2]]
    assert_replays_bit_exact(tile_map, (sel, first, last), backward=False)
