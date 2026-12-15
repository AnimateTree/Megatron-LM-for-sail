# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Resolve the sparse attention backend from the existing QSA settings."""

import os


def select_sparse_backend(config):
    """Normalize legacy aliases before capability checks and dispatch."""
    backend = os.environ.get("MCORE_QSA_SPARSE_BACKEND", "")
    if backend in ("miles", "miles_triton"):
        return "triton"
    return backend
