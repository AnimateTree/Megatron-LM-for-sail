# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Check deterministic Miles tile selection."""

import pytest
import torch

pytest.importorskip("triton")

from megatron.core.ops.attention.qsa.kernels.block_sparse_attention import build_tile_index
from tests.unit_tests.determinism.kernels.harness import assert_replays_bit_exact


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires an accelerator")
def test_miles_single_tile_replay():
    starts = torch.arange(0, 32, 4, device="cuda", dtype=torch.int32)
    sel = (torch.arange(32, device="cuda")[:, None] >= starts).byte()

    def tile_map(flags, first):
        return build_tile_index(flags, first, first + 3, 64, 64, 4)

    ids, counts = tile_map(sel, starts)
    assert counts.tolist() == [1]
    assert ids.tolist() == [[0]]
    assert_replays_bit_exact(tile_map, (sel, starts), backward=False)
