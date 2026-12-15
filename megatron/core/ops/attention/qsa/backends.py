# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Resolve the sparse attention backend from the existing QSA settings."""

import os


def select_sparse_backend(config):
    """Validate the environment override before capability checks and dispatch."""
    backend = os.environ.get("MCORE_QSA_SPARSE_BACKEND", "")
    if backend not in ("", "triton", "ppu_fa3", "fa3"):
        raise ValueError(
            f"Invalid MCORE_QSA_SPARSE_BACKEND={backend!r}. "
            "Use triton, ppu_fa3 or fa3, or unset the variable."
        )
    if backend == "triton" and config is not None:
        if not config.qsa_use_sparse_attention or config.qsa_attn_backend is not None:
            return ""
    return backend
