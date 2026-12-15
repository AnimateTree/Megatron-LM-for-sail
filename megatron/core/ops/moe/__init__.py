# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Local MoE operations.

Route compaction maps a boolean [tokens, experts] mask to ascending int64 expert
IDs of shape [tokens, topk] on the same device. Keep the first topk matches and
pad missing IDs with the expert count. No weights, state or process groups are used.
"""
