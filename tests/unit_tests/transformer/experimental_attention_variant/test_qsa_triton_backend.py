# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Check QSA Triton dispatch and compatibility with existing launchers."""

import pytest

from megatron.core.ops.attention.qsa.backends import select_sparse_backend


@pytest.mark.parametrize("backend", ["triton", "miles_triton", "miles"])
def test_triton_backend(monkeypatch, backend):
    monkeypatch.setenv("MCORE_QSA_SPARSE_BACKEND", backend)
    assert select_sparse_backend(None) == "triton"


def test_legacy_adapter_import():
    pytest.importorskip("triton")
    from megatron.core.ops.attention.qsa.kernels.adapter import triton_qsa_sparse_attention
    from megatron.core.transformer.experimental_attention_variant.ops.miles_qsa_attn import (
        miles_qsa_sparse_attention,
    )

    assert miles_qsa_sparse_attention is triton_qsa_sparse_attention
