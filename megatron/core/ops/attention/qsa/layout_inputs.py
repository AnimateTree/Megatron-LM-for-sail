# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Shape contracts shared by QSA layout dispatch and direct kernel callers."""

from dataclasses import dataclass
from typing import Optional

import torch


@dataclass
class TeacherScores:
    """One forward's unscaled BF16 QK scores. Never keep these on the attention module."""

    data: Optional[torch.Tensor] = None

    def take(self) -> Optional[torch.Tensor]:
        """Release the 260 MiB scratch buffer as soon as the teacher consumes it."""
        scores, self.data = self.data, None
        return scores


def _supports_selection(q, k, order, picked) -> bool:
    return (
        q.is_cuda
        and q.device == k.device == order.device == picked.device
        and q.dtype == k.dtype == torch.bfloat16
        and order.shape == picked.shape == (1, 4096, 512)
        and order.dtype == torch.long
        and picked.dtype == torch.bool
    )


def supports_teacher(q, k, order, picked) -> bool:
    """The teacher processes 1024 rows per tile and 2048 tokens per row."""
    return (
        q.shape == (1, 4096, 16, 256)
        and k.shape == (1, 4096, 2, 256)
        and _supports_selection(q, k, order, picked)
    )


def supports_student(q, keys, order, picked) -> bool:
    """The student dK reduction has 16 chunks of 256 queries and 1024 keys."""
    return (
        q.shape == (4096, 1, 4, 128)
        and keys.shape == (1024, 1, 128)
        and _supports_selection(q, keys, order, picked)
    )
