# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Gate tests for the Triton bias attention path."""

from types import SimpleNamespace

import pytest
import torch

pytest.importorskip("triton")

from megatron.core.ops.attention.qsa.kernels.forward import _unsupported, try_bias_attention


def _call(q, k, v, selection):
    block_indices = torch.zeros(1, 1, 1, dtype=torch.long)
    block_counts = torch.ones(1, 1, dtype=torch.long)
    return try_bias_attention(q, k, v, selection, block_indices, block_counts, 1.0, 4)


def test_gate_rejects_cp_more_than_one():
    """CP>1 exposes q_positions; bias must fall back instead of mis-indexing k/v."""
    q = torch.zeros(1, 256, 16, 256)
    k = torch.zeros(1, 256, 2, 256)
    sel = SimpleNamespace(q_positions=torch.arange(256))
    assert _call(q, k, k, sel) is None


def test_gate_rejects_unsupported_head_dim():
    """Only D=256 is validated; other dims must fall back."""
    q = torch.zeros(1, 256, 16, 128)
    k = torch.zeros(1, 256, 2, 128)
    sel = SimpleNamespace(q_positions=None)
    assert _call(q, k, k, sel) is None


def test_gate_rejects_batch_more_than_one():
    """The bias entry declines batches greater than one."""
    q = torch.zeros(2, 256, 16, 256)
    k = torch.zeros(2, 256, 2, 256)
    sel = SimpleNamespace(q_positions=None)
    assert _call(q, q, q, sel) is None


def test_backend_respects_explicit_attention_and_dense_mode(monkeypatch):
    from megatron.core.ops.attention.qsa.backends import select_sparse_backend

    monkeypatch.setenv("MCORE_QSA_SPARSE_BACKEND", "triton")
    config = SimpleNamespace(qsa_use_sparse_attention=True, qsa_attn_backend=None)
    assert select_sparse_backend(config) == "triton"
    for explicit in ("cute", "cudnn", "dense"):
        config.qsa_attn_backend = explicit
        assert select_sparse_backend(config) == ""
    config.qsa_attn_backend = None
    config.qsa_use_sparse_attention = False
    assert select_sparse_backend(config) == ""


def test_bias_geometry_and_allocation_limit():
    assert _unsupported(4096, 16, 2, 256, 64, 64, 64) is None
    assert _unsupported(4097, 16, 2, 256, 64, 64, 65)
    assert _unsupported(4096, 15, 2, 256, 64, 64, 64)
    assert _unsupported(4096, 16, 2, 128, 64, 64, 64)
    assert "exceed" in _unsupported(32768, 16, 2, 256, 64, 64, 512)
