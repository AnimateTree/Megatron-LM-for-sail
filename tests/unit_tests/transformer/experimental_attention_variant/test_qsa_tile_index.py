# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Check the key tiles visited by block-sparse QSA."""

import pytest
import torch

pytest.importorskip("triton")

from megatron.core.ops.attention.qsa.kernels.block_sparse_attention import build_tile_index


@pytest.mark.parametrize("length", [40, 300, 512])
def test_causal_tile_ids(length):
    """Every query tile visits its entire causal prefix, including a partial last tile."""
    starts = torch.arange(0, length, 4, dtype=torch.int32)
    ends = (starts + 4).clamp_max(length) - 1
    selected = (torch.arange(length)[:, None] >= starts).byte()

    ids, counts = build_tile_index(selected, starts, ends, 64, 64, 4)

    num_tiles = (length + 63) // 64
    assert counts.tolist() == list(range(1, num_tiles + 1))
    for row in range(num_tiles):
        assert ids[row, : row + 1].tolist() == list(range(row + 1))


def test_packed_tile_ids_with_empty_tail():
    """An off-grid block spans two tiles and an empty sentinel stays in bounds."""
    starts = torch.tensor([61, 125, 192], dtype=torch.int32)
    ends = torch.tensor([64, 128, 191], dtype=torch.int32)
    selected = torch.zeros((192, 3), dtype=torch.uint8)
    selected[64, 0] = 1
    selected[128, 1] = 1

    ids, counts = build_tile_index(selected, starts, ends, 64, 64, 4)

    assert counts.tolist() == [0, 2, 2]
    assert ids[1:].tolist() == [[0, 1], [1, 2]]
