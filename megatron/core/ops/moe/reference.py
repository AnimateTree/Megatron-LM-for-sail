# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""PyTorch implementations of local MoE operations."""

import torch


def torch_mask_indices(mask: torch.Tensor, topk: int) -> torch.Tensor:
    """Select the lowest expert IDs in each row, padding with the expert count."""
    num_experts = mask.size(1)
    expert_ids = torch.arange(num_experts, device=mask.device)
    routed_ids = torch.where(mask, expert_ids, num_experts)
    return routed_ids.topk(topk, largest=False).values
