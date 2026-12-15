# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Qwen sparse attention over a per-query selection of key blocks.

The Triton adapter consumes [batch, sequence, heads, channels] tensors with
batch size one. Packed documents supply per-token offsets and inclusive
causal bounds. Callers own selection metadata and all distributed state.
"""
