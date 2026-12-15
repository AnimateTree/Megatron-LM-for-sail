# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Host-resident Engram tables: numerics, freezing and state-dict round trip."""

import copy

import pytest
import torch

from megatron.core.models.engram.config import EngramConfig, resolve_cpu_offload
from megatron.core.models.engram.distributed_embedding import (
    EPShardedEmbeddingTable,
    EPShardedMultiTableEmbedding,
)
from megatron.core.models.engram.engram import Engram
from megatron.core.models.engram.engram_cpu import (
    CPUEmbeddingTable,
    CPUShardedEmbedding,
    retain_tables_on_cpu,
)

from ._test_utils import make_module_config, make_pg_collection

_TABLE_SIZES = (17, 19)
_EMBED_DIM = 8


def _make_embedding(*, cpu: bool) -> EPShardedMultiTableEmbedding:
    cfg = copy.copy(make_module_config())
    cfg.use_cpu_initialization = cpu
    return EPShardedMultiTableEmbedding(
        config=cfg, table_sizes=_TABLE_SIZES, embedding_dim=_EMBED_DIM, init_method=cfg.init_method
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Engram lookup runs on the device")
def test_cpu_offload_lookup_matches_device():
    torch.manual_seed(0)
    reference = _make_embedding(cpu=False).cuda()

    torch.manual_seed(0)
    offloaded = _make_embedding(cpu=True)
    retain_tables_on_cpu(offloaded)
    offloaded.to("cuda")

    assert isinstance(offloaded, CPUShardedEmbedding)
    for table in offloaded.tables:
        assert isinstance(table, CPUEmbeddingTable)
        assert table.weight.device.type == "cpu"
        assert table.weight.requires_grad is False

    # Same weights on both sides.
    for ref_table, cpu_table in zip(reference.tables, offloaded.tables):
        cpu_table.weight.copy_(ref_table.weight.detach().cpu())

    ids = torch.tensor([[0, 1], [5, 7], [16, 18]], device="cuda")
    with torch.no_grad():
        expected = reference(ids)
        actual = offloaded(ids)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    # Host tables are not parameters: no gradients, no optimizer state.
    assert list(offloaded.parameters()) == []


def test_cpu_offload_state_dict_round_trip():
    torch.manual_seed(1)
    source = _make_embedding(cpu=True)
    retain_tables_on_cpu(source)

    state = source.state_dict()
    assert "tables.0.weight" in state
    assert state["tables.0.weight"].device.type == "cpu"

    target = _make_embedding(cpu=True)
    retain_tables_on_cpu(target)
    target.load_state_dict(state)
    for ref_table, loaded in zip(source.tables, target.tables):
        torch.testing.assert_close(loaded.weight, ref_table.weight, rtol=0, atol=0)

    # The distributed-checkpoint metadata still exposes the host shard.
    sharded = target.sharded_state_dict()
    assert set(sharded) == {"tables.0.weight", "tables.1.weight"}
    for key, sharded_tensor in sharded.items():
        assert sharded_tensor.data.device.type == "cpu"
        assert key in state

    # Loading through the sharded metadata views reproduces the host shards bit for bit.
    reloaded = _make_embedding(cpu=True)
    retain_tables_on_cpu(reloaded)
    reloaded.load_state_dict({key: value.data for key, value in sharded.items()})
    for source_table, loaded_table in zip(source.tables, reloaded.tables):
        torch.testing.assert_close(loaded_table.weight, source_table.weight, rtol=0, atol=0)

    # Weights round-trip across offloaded and device-resident table modes.
    normal = _make_embedding(cpu=True)
    normal.load_state_dict(state)
    for normal_table, source_table in zip(normal.tables, source.tables):
        assert isinstance(normal_table, EPShardedEmbeddingTable)
        assert not isinstance(normal_table, CPUEmbeddingTable)
        torch.testing.assert_close(normal_table.weight, source_table.weight, rtol=0, atol=0)

    from_normal = _make_embedding(cpu=True)
    retain_tables_on_cpu(from_normal)
    from_normal.load_state_dict(normal.state_dict())
    for host_table, normal_table in zip(from_normal.tables, normal.tables):
        torch.testing.assert_close(host_table.weight, normal_table.weight, rtol=0, atol=0)


def test_retain_tables_on_cpu_is_idempotent():
    embedding = _make_embedding(cpu=True)
    retain_tables_on_cpu(embedding)
    expected = [table.weight.detach().clone() for table in embedding.tables]
    retain_tables_on_cpu(embedding)
    assert isinstance(embedding, CPUShardedEmbedding)
    for table, before in zip(embedding.tables, expected):
        assert isinstance(table, CPUEmbeddingTable)
        assert table.weight.device.type == "cpu"
        assert table.weight.requires_grad is False
        torch.testing.assert_close(table.weight, before, rtol=0, atol=0)


def test_cpu_offload_parameters_and_optimizer_state():
    embedding = _make_embedding(cpu=True)
    retain_tables_on_cpu(embedding)
    assert list(embedding.parameters()) == []
    assert list(embedding.named_parameters()) == []
    assert embedding.local_parameter_count == sum(size * _EMBED_DIM for size in _TABLE_SIZES)
    assert embedding.global_parameter_count == sum(_TABLE_SIZES) * _EMBED_DIM

    module = _build_engram(cpu_offload=True)
    names = [name for name, _ in module.named_parameters()]
    assert names and not any("embedding.tables" in name for name in names)
    dense_parameters = list(module.parameters())
    optimizer = torch.optim.Adam(dense_parameters, lr=1.0e-3)
    assert list(optimizer.param_groups[0]["params"]) == dense_parameters
    host_before = [table.weight.detach().clone() for table in module.embedding.tables]
    for parameter in dense_parameters:
        parameter.grad = torch.ones_like(parameter)
    optimizer.step()
    for table, before in zip(module.embedding.tables, host_before):
        assert table.weight.grad is None
        torch.testing.assert_close(table.weight, before, rtol=0, atol=0)
    assert len(optimizer.state) == len(dense_parameters)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Engram lookup runs on the device")
def test_cpu_offload_table_dtype_apply_matches_device():
    torch.manual_seed(3)
    reference = _make_embedding(cpu=False).cuda()
    torch.manual_seed(3)
    offloaded = _make_embedding(cpu=True)
    retain_tables_on_cpu(offloaded)
    offloaded = offloaded.to("cuda")
    for ref_table, cpu_table in zip(reference.tables, offloaded.tables):
        cpu_table.weight.copy_(ref_table.weight.detach().cpu())

    reference = reference.bfloat16()
    offloaded = offloaded.bfloat16()
    for table in offloaded.tables:
        assert isinstance(table, CPUEmbeddingTable)
        assert table.weight.dtype == torch.bfloat16
        assert table.weight.device.type == "cpu"

    ids = torch.tensor([[0, 1], [5, 7], [16, 18]], device="cuda")
    with torch.no_grad():
        expected = reference(ids)
        actual = offloaded(ids)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs device-resident tables")
def test_retain_tables_requires_host_tables():
    embedding = _make_embedding(cpu=False)
    with pytest.raises(RuntimeError, match="Construct the Engram tables on CPU"):
        retain_tables_on_cpu(embedding)


def _qwen_config(*, cpu_offload: bool) -> EngramConfig:
    return EngramConfig(
        global_vocab_sizes=(17, 17),
        layer_ids=(1,),
        max_ngram_order=3,
        num_hash_heads=2,
        memory_dim=8,
        kernel_size=4,
        hash_seed=1234,
        boundary_token_id=7,
        variant="qwen",
        unigram_vocab_size=32,
        cpu_offload=cpu_offload,
    )


def _build_engram(
    *, cpu_offload: bool, use_cpu_initialization: bool = True, deterministic_mode: bool = False
) -> Engram:
    torch.manual_seed(99)
    config = make_module_config(num_streams=1, deterministic_mode=deterministic_mode)
    config.use_cpu_initialization = use_cpu_initialization
    return Engram(
        config=config,
        engram_config=_qwen_config(cpu_offload=cpu_offload),
        layer_number=1,
        pg_collection=make_pg_collection(),
    )


def test_cpu_offload_switch_resolution(monkeypatch):
    from types import SimpleNamespace

    assert resolve_cpu_offload(SimpleNamespace(engram_cpu_offload=True)) is True
    assert resolve_cpu_offload(SimpleNamespace(engram_cpu_offload=False)) is False
    monkeypatch.setenv("NGRAM_EMBEDDING_CPU_OFFLOAD", "1")
    assert resolve_cpu_offload(SimpleNamespace(engram_cpu_offload=None)) is True
    # The explicit CLI value wins over the environment.
    assert resolve_cpu_offload(SimpleNamespace(engram_cpu_offload=False)) is False
    monkeypatch.delenv("NGRAM_EMBEDDING_CPU_OFFLOAD")
    monkeypatch.setenv("PLE_CPU_OFFLOAD", "true")
    assert resolve_cpu_offload(SimpleNamespace(engram_cpu_offload=None)) is True
    # NGRAM_EMBEDDING_CPU_OFFLOAD takes precedence when present, matching the Bridge alias.
    monkeypatch.setenv("NGRAM_EMBEDDING_CPU_OFFLOAD", "0")
    assert resolve_cpu_offload(SimpleNamespace(engram_cpu_offload=None)) is False


def test_validate_args_resolves_env_cpu_offload_for_verify_guard(monkeypatch):
    import sys
    from unittest import mock

    from megatron.training.arguments import parse_args, validate_args

    monkeypatch.setenv("NGRAM_EMBEDDING_CPU_OFFLOAD", "1")
    monkeypatch.setattr(sys, "argv", ["test_engram_cpu_offload.py"])
    args = parse_args()
    args.num_layers = 2
    args.vocab_size = 256
    args.hidden_size = 64
    args.num_attention_heads = 4
    args.max_position_embeddings = 128
    args.seq_length = 128
    args.micro_batch_size = 1
    args.train_iters = 1
    args.lr = 1e-4
    args.tokenizer_type = "NullTokenizer"
    args.engram_enabled = True
    args.engram_verify_training = True
    args.use_distributed_optimizer = False
    args.engram_cpu_offload = None
    with mock.patch("megatron.training.arguments.warn_rank_0"):
        with pytest.raises(AssertionError, match="host-resident"):
            validate_args(args)


def test_cli_flag_registered(monkeypatch):
    import argparse

    from megatron.training.arguments import _add_engram_args

    parser = argparse.ArgumentParser()
    _add_engram_args(parser)
    assert parser.parse_args(["--engram-cpu-offload"]).engram_cpu_offload is True
    assert parser.parse_args(["--no-engram-cpu-offload"]).engram_cpu_offload is False
    assert parser.parse_args([]).engram_cpu_offload is None

    # --no-engram-cpu-offload also wins over an environment alias.
    monkeypatch.setenv("NGRAM_EMBEDDING_CPU_OFFLOAD", "1")
    assert resolve_cpu_offload(parser.parse_args(["--no-engram-cpu-offload"])) is False
    assert resolve_cpu_offload(parser.parse_args([])) is True


def test_cpu_offload_rejects_full_iteration_cuda_graph():
    from types import SimpleNamespace

    transformer_config = SimpleNamespace(
        num_layers=1,
        expert_tensor_parallel_size=1,
        tensor_model_parallel_size=1,
        sequence_parallel=False,
        fp16=False,
        fp4=None,
        transformer_impl="transformer_engine",
        overlap_moe_expert_parallel_comm=False,
        cuda_graph_impl="full_iteration",
        deterministic_mode=False,
        cuda_graph_modules=None,
    )
    with pytest.raises(ValueError, match="CPU offload does not support cuda_graph_impl"):
        _qwen_config(cpu_offload=True).validate_startup(transformer_config)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="device placement needs an accelerator")
@pytest.mark.parametrize(
    "use_cpu_initialization", [False, True], ids=["direct_device", "cpu_init_then_cuda"]
)
def test_engram_cpu_offload_moves_routing_buffers_to_device(use_cpu_initialization):
    # CPU construction must stay on the host until the caller moves the module; routing
    # buffers follow the module to the execution device while the adopted table shards
    # stay in host memory.
    offloaded = _build_engram(cpu_offload=True, use_cpu_initialization=use_cpu_initialization)
    for table in offloaded.embedding.tables:
        assert table.weight.device.type == "cpu"
    if use_cpu_initialization:
        assert offloaded.embedding.table_row_base.device.type == "cpu"
        assert offloaded.embedding.table_row_remainder.device.type == "cpu"
        offloaded = offloaded.cuda()
    assert offloaded.embedding.table_row_base.device.type == "cuda"
    assert offloaded.embedding.table_row_remainder.device.type == "cuda"
    assert offloaded.value_projection.weight.device.type == "cuda"
    for table in offloaded.embedding.tables:
        assert table.weight.device.type == "cpu"

    tokens = torch.tensor([[3, 9, 7, 4, 2, 6, 1, 5, 8, 2, 11, 4]], dtype=torch.int64, device="cuda")
    hidden = torch.randn(tokens.shape[1], 1, 8, dtype=torch.float64, device="cuda")
    with torch.no_grad():
        offloaded(hidden, tokens)


@pytest.mark.parametrize("deterministic_mode", [False, True], ids=["default", "deterministic"])
def test_engram_module_cpu_offload_matches_reference(deterministic_mode):
    reference = _build_engram(cpu_offload=False, deterministic_mode=deterministic_mode)
    offloaded = _build_engram(cpu_offload=True, deterministic_mode=deterministic_mode)

    assert offloaded.engram_config.freeze_embedding is True
    for table in offloaded.embedding.tables:
        assert isinstance(table, CPUEmbeddingTable)
        assert table.weight.device.type == "cpu"
        assert table.weight.requires_grad is False
    assert list(offloaded.embedding.parameters()) == []

    device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    reference = reference.to(device)
    offloaded = offloaded.to(device)
    for table in offloaded.embedding.tables:
        assert table.weight.device.type == "cpu"
    tokens = torch.tensor([[3, 9, 7, 4, 2, 6, 1, 5, 8, 2, 11, 4]], dtype=torch.int64, device=device)
    sequence = tokens.shape[1]
    hidden = torch.randn(sequence, 1, 8, dtype=torch.float64, device=device)
    with torch.no_grad():
        expected = reference(hidden, tokens)
        actual = offloaded(hidden, tokens)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="device placement needs an accelerator")
def test_engram_cpu_init_without_offload_moves_all_tensors_to_device():
    # --use-cpu-initialization builds everything on the host (preserving CPU-only usage);
    # the training loop's model.cuda() must then move even the nested routing buffers.
    module = _build_engram(cpu_offload=False)
    assert module.hash_multipliers.device.type == "cpu"
    assert module.table_sizes.device.type == "cpu"
    assert module.embedding.table_row_base.device.type == "cpu"
    assert module.embedding.table_row_remainder.device.type == "cpu"
    assert module.value_projection.weight.device.type == "cpu"
    assert module.embedding.tables[0].weight.device.type == "cpu"

    module = module.cuda()
    assert module.hash_multipliers.device.type == "cuda"
    assert module.table_sizes.device.type == "cuda"
    assert module.embedding.table_row_base.device.type == "cuda"
    assert module.embedding.table_row_remainder.device.type == "cuda"
    assert module.value_projection.weight.device.type == "cuda"
    assert module.embedding.tables[0].weight.device.type == "cuda"

    tokens = torch.tensor([[3, 9, 7, 4, 2, 6, 1, 5, 8, 2, 11, 4]], dtype=torch.int64, device="cuda")
    hidden = torch.randn(tokens.shape[1], 1, 8, dtype=torch.float64, device="cuda")
    with torch.no_grad():
        module(hidden, tokens)
