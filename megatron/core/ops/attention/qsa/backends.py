# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Resolve the sparse attention backend from the existing QSA settings."""

import os


def select_sparse_backend(config):
    """Keep the legacy environment selection for existing backends."""
    return os.environ.get("MCORE_QSA_SPARSE_BACKEND", "")
