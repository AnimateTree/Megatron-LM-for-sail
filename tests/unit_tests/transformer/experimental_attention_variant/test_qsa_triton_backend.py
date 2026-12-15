# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Check QSA backend selection and the deprecated Python import."""

import pytest

from megatron.core.ops.attention.qsa.backends import select_sparse_backend


@pytest.mark.parametrize("backend", ["triton", "ppu_fa3", "fa3", ""])
def test_backend_override(monkeypatch, backend):
    monkeypatch.setenv("MCORE_QSA_SPARSE_BACKEND", backend)
    assert select_sparse_backend(None) == backend


def test_default_backend(monkeypatch):
    monkeypatch.delenv("MCORE_QSA_SPARSE_BACKEND", raising=False)
    assert select_sparse_backend(None) == ""


def test_unknown_backend_fails_before_dispatch(monkeypatch):
    monkeypatch.setenv("MCORE_QSA_SPARSE_BACKEND", "unsupported")
    with pytest.raises(ValueError, match="MCORE_QSA_SPARSE_BACKEND=.*triton"):
        select_sparse_backend(None)


def test_legacy_adapter_import():
    pytest.importorskip("triton")
    from megatron.core.ops.attention.qsa.kernels.adapter import triton_qsa_sparse_attention
    from megatron.core.transformer.experimental_attention_variant.ops.miles_qsa_attn import (
        miles_qsa_sparse_attention,
    )

    assert miles_qsa_sparse_attention is triton_qsa_sparse_attention
