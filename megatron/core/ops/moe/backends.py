# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Bind local MoE operations at module construction."""

from collections.abc import Callable
from functools import partial

import torch

from megatron.core.ops._backends import is_available, require
from megatron.core.ops.moe.reference import torch_mask_indices


def select_mask_indices(num_experts: int, topk: int) -> Callable[[torch.Tensor], torch.Tensor]:
    """Use the fixed-width scan only for the layout it implements."""
    if num_experts == 256 and topk == 8 and is_available("triton"):
        return require(
            "megatron.core.ops.moe.mask_indices_kernels",
            "mask_indices",
            needed_by="MegaMoE boolean routing map",
        ).mask_indices
    return partial(torch_mask_indices, topk=topk)
