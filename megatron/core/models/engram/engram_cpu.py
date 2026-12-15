# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# Portions adapted from ModelScope mcore-bridge:
#   Source: https://github.com/modelscope/mcore-bridge
#   Path: src/mcore_bridge/model/modules/engram_cpu.py
#   Revision: 8ec8d115951c10f130dfd02cfea94766ae295ebb
#   License: Apache License 2.0 (https://github.com/modelscope/mcore-bridge/blob/main/LICENSE)
# Copyright (c) ModelScope Contributors. All rights reserved.

"""Host-resident (CPU-offloaded) Engram n-gram tables.

The EP row shards stay in ordinary host memory for the whole run; only the row IDs of the
current lookup and the selected rows cross the host/device boundary. EP request routing and
all-to-all stay on the accelerator, so the collective schedule is unchanged.

The tables must stay frozen: the lookup has no gradient path back to host memory, so the
optimizer never sees them. ``--engram-cpu-offload`` forces ``freeze_embedding`` for that
reason.

Mechanism follows the Megatron-Bridge ``engram_cpu`` implementation.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor

from .distributed_embedding import EPShardedEmbeddingTable, EPShardedMultiTableEmbedding


class CPUEmbeddingTable(EPShardedEmbeddingTable):
    """One host-resident EP row shard."""

    def forward(self, local_row_ids: Tensor) -> Tensor:
        """Gather rows from the host-resident shard and return them on the request device.

        The frozen lookup records no gradient, so deterministic mode shares this ordinary
        embedding path; the host gather is itself deterministic.
        """
        if self.weight.requires_grad:
            raise RuntimeError(
                "Engram tables marked for CPU offload must remain frozen; "
                "do not unset requires_grad on self.weight."
            )
        rows = F.embedding(local_row_ids.to("cpu"), self.weight)
        return rows.to(local_row_ids.device)

    def _apply(self, fn, recurse: bool = True):
        # ``weight`` is a plain host tensor (not a parameter/buffer), so the parent
        # implementation neither moves nor converts it. Probe the requested dtype on an
        # empty tensor to keep inline dtype casts (e.g. ``embedding.bfloat16()``) consistent
        # with the device half without materializing a device-sized copy of the shard.
        super()._apply(fn, recurse=recurse)
        with torch.no_grad():
            dtype = fn(self.weight.new_empty(0)).dtype
            if dtype != self.weight.dtype:
                self.weight = self.weight.to(dtype=dtype, device="cpu")
        return self

    def _save_to_state_dict(self, destination, prefix, keep_vars):
        super()._save_to_state_dict(destination, prefix, keep_vars)
        destination[prefix + "weight"] = self.weight if keep_vars else self.weight.detach()

    def _load_from_state_dict(
        self, state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
    ):
        key = prefix + "weight"
        if key in state_dict:
            source = state_dict[key]
            if source.shape != self.weight.shape:
                error_msgs.append(
                    f"{key}: expected shape {tuple(self.weight.shape)}, "
                    f"got {tuple(source.shape)}"
                )
            else:
                with torch.no_grad():
                    self.weight.copy_(source.to(device="cpu", dtype=self.weight.dtype))
        elif strict:
            missing_keys.append(key)
        remaining = {k: v for k, v in state_dict.items() if k != key}
        super()._load_from_state_dict(
            remaining, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
        )


class CPUShardedEmbedding(EPShardedMultiTableEmbedding):
    """Multi-table container whose tables live in host memory."""

    def _lookup_received_requests(self, requests: Tensor, table_counts: list[int]) -> Tensor:
        # ``requests`` arrive after the device-side all-to-all; sort/lookup on the host and
        # hand the owner rows back on the device so the reverse all-to-all is unchanged.
        rows = super()._lookup_received_requests(requests.to("cpu"), table_counts)
        return rows.to(requests.device)


def retain_tables_on_cpu(embedding: EPShardedMultiTableEmbedding) -> None:
    """Adopt already CPU-constructed EP-sharded tables without copying their storage.

    Requires ``config.use_cpu_initialization`` at construction time. The tables are turned
    into plain host tensors (not parameters/buffers) so DDP, the optimizer and generic
    ``Module._apply`` moves never touch them; the sharded checkpoint metadata still exposes
    each shard through :meth:`EPShardedEmbeddingTable.sharded_state_dict`.

    The conversion is idempotent: already-converted tables are validated and skipped.
    """
    if not isinstance(embedding, EPShardedMultiTableEmbedding):
        raise TypeError(
            "retain_tables_on_cpu expects an EPShardedMultiTableEmbedding, "
            f"got {type(embedding).__name__}."
        )
    if any(table.weight.device.type != "cpu" for table in embedding.tables):
        raise RuntimeError(
            "Construct the Engram tables on CPU (use_cpu_initialization=True) before "
            "enabling host residency."
        )
    for table in embedding.tables:
        if isinstance(table, CPUEmbeddingTable):
            continue
        weight = table._parameters.pop("weight")
        table.__class__ = CPUEmbeddingTable
        table.weight = weight.detach()
        table.weight.requires_grad_(False)
    embedding.__class__ = CPUShardedEmbedding
