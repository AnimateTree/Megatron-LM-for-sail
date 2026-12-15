# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Extract expert indices without changing the boolean router's backward pass."""

import torch
import triton
import triton.language as tl

from megatron.core.ops.moe.reference import torch_mask_indices


@triton.jit
def _mask_indices_kernel(mask, indices, EXPERTS: tl.constexpr, K: tl.constexpr):
    row = tl.program_id(0)
    expert = tl.arange(0, EXPERTS)
    selected = tl.load(mask + row * EXPERTS + expert).to(tl.int32)
    # Inclusive scan orders each token's routes by increasing expert number.
    slot = tl.cumsum(selected, axis=0) - 1
    tl.store(indices + row * K + slot, expert, (selected != 0) & (slot < K))


def mask_indices(mask: torch.Tensor) -> torch.Tensor:
    """Compact a 256-expert mask, falling back for unsupported devices or layouts."""
    if mask.ndim != 2 or mask.size(1) != 256 or mask.dtype != torch.bool:
        raise ValueError("Expected a boolean [tokens, 256] routing mask")
    # The kernel uses signed 32-bit offsets into the contiguous input.
    if not mask.is_cuda or not mask.is_contiguous() or not 0 < mask.size(0) < 2**23:
        return torch_mask_indices(mask, topk=8)
    indices = torch.full((mask.size(0), 8), 256, device=mask.device, dtype=torch.int64)
    with torch.cuda.device(mask.device):
        _mask_indices_kernel[(mask.size(0),)](mask, indices, EXPERTS=256, K=8, num_warps=1)
    return indices
