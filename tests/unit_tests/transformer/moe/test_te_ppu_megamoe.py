# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Run MoELayer's BF16 PPU training interface with a stubbed expert projection."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
import torch.nn.functional as F

from megatron.core.ops.moe import backends
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.transformer.moe import moe_utils
from megatron.core.transformer.moe.megakernel.te_ppu import TEPPUMegaMoE
from megatron.core.transformer.moe.moe_layer import MoELayer, MoESubmodules
from megatron.core.transformer.transformer_config import TransformerConfig


def _expert_parameters(num_local_experts, config, **kwargs):
    """Mirror the per-expert TE parameter layout without initializing device libraries."""
    experts = torch.nn.Module()
    hidden, intermediate = config.hidden_size, config.moe_ffn_hidden_size
    shapes = {"linear_fc1": (2 * intermediate, hidden), "linear_fc2": (hidden, intermediate)}
    for name, shape in shapes.items():
        linear = torch.nn.Module()
        for i in range(num_local_experts):
            weight = torch.empty(shape, device="meta", dtype=torch.bfloat16)
            linear.register_parameter(f"weight{i}", torch.nn.Parameter(weight))
        experts.add_module(name, linear)
    return experts


@pytest.mark.parametrize(
    "shared,mode", [(False, None), (True, None), (True, "auto"), (True, "native")]
)
def test_meta_training_call(monkeypatch, shared, mode):
    pytest.importorskip("transformer_engine.pytorch.mega_moe")
    # Use the router's PyTorch GEMM fallback; TE cuBLAS requires a live device.
    monkeypatch.setattr(moe_utils, "te_general_gemm", None)
    group = Mock(spec=torch.distributed.ProcessGroup)
    group.group_name = "shape-demo"
    group.size.return_value = 1
    pg = ProcessGroupCollection(
        tp=group, ep=group, expt_tp=group, cp=group, tp_cp=group, tp_dp_cp=group
    )
    config = TransformerConfig(
        num_layers=1,
        hidden_size=16,
        num_attention_heads=2,
        num_moe_experts=3,
        moe_router_topk=2,
        moe_ffn_hidden_size=8,
        moe_grouped_gemm=True,
        gated_linear_unit=True,
        activation_func=F.silu,
        bf16=True,
        params_dtype=torch.bfloat16,
        add_bias_linear=False,
        use_cpu_initialization=True,
        perform_initialization=False,
        moe_router_load_balancing_type="none",
        moe_megakernel_backend="te_ppu_rtc",
        moe_megakernel_backend_config={"shared_expert_mode": mode} if mode else None,
        moe_shared_expert_intermediate_size=8 if shared else None,
    )
    submodules = MoESubmodules(
        experts=_expert_parameters,
        shared_experts=lambda **kwargs: torch.nn.Linear(16, 16, bias=False, dtype=torch.bfloat16),
    )
    model = MoELayer(config, submodules, pg_collection=pg).to(device="meta")
    if shared:
        shared_forward = Mock(wraps=model.shared_experts.forward)
        monkeypatch.setattr(model.shared_experts, "forward", shared_forward)
    assert model.token_dispatcher is None
    assert not model.megakernel_fuses_shared_expert
    assert not list(model.megakernel_experts.parameters())
    x = torch.empty(4, 2, 16, device="meta", dtype=torch.bfloat16, requires_grad=True)
    y, bias = model(x)
    assert bias is None and y.shape == x.shape and y.dtype == x.dtype
    y.sum().backward()
    if shared:
        shared_forward.assert_called_once_with(x)
    for tensor in (x, *model.parameters()):
        assert tensor.grad is not None
        assert tensor.grad.shape == tensor.shape and tensor.grad.dtype == tensor.dtype


def test_route_weights_follow_selected_ids(monkeypatch):
    """A selected expert with zero weight still receives a router gradient."""
    te = pytest.importorskip("transformer_engine.pytorch.mega_moe")
    config = SimpleNamespace(
        hidden_size=4, moe_ffn_hidden_size=2, moe_router_topk=2, num_moe_experts=3
    )
    experts = _expert_parameters(3, config)
    x = torch.ones(2, 4, dtype=torch.bfloat16)
    probs = torch.tensor([[0.9, 0.1, 0.0], [0.2, 0.6, 0.3]], requires_grad=True)
    mask = torch.tensor([[False, False, True], [False, True, True]])

    def inspect_call(x, ids, weights, fc1, fc2, *, ep_group):
        torch.testing.assert_close(ids, torch.tensor([[2, -1], [1, 2]], dtype=torch.int32))
        torch.testing.assert_close(weights, torch.tensor([[0.0, 0.0], [0.6, 0.3]]))
        assert fc1[0] is experts.linear_fc1.weight0 and fc2[0] is experts.linear_fc2.weight0
        return x * weights.sum(dim=1, keepdim=True).bfloat16()

    monkeypatch.setattr(te, "bf16_mega_moe", inspect_call)
    backend = TEPPUMegaMoE(config, None, experts, 3)
    backend(x, probs, mask).sum().backward()
    torch.testing.assert_close(probs.grad, mask.float() * 4)


@pytest.mark.parametrize("experts,topk", [(128, 8), (256, 4), (256, 8)])
def test_mask_indices_without_kernel(monkeypatch, experts, topk):
    """Non-target shapes and missing Triton must never import the optional kernel."""
    monkeypatch.setattr(backends, "is_available", lambda _: (experts, topk) != (256, 8))
    monkeypatch.setattr(backends, "require", Mock(side_effect=AssertionError("unexpected import")))
    compact = backends.select_mask_indices(experts, topk)
    mask = torch.zeros(3, experts, dtype=torch.bool)
    mask[0, [1, experts - 1]] = True
    mask[2] = True
    expected = torch.full((3, topk), experts, dtype=torch.int64)
    expected[0, :2] = torch.tensor([1, experts - 1])
    expected[2] = torch.arange(topk)
    assert torch.equal(compact(mask), expected)
    assert compact(mask[:0]).shape == (0, topk)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires an accelerator")
@pytest.mark.parametrize("layout", ["contiguous", "strided"])
def test_ppu_mask_indices(monkeypatch, layout):
    """Keep selected zero weights and pad missing slots without leaking gradients."""
    pytest.importorskip("triton")
    te = pytest.importorskip("transformer_engine.pytorch.mega_moe")
    from megatron.core.ops.moe import mask_indices_kernels

    config = SimpleNamespace(
        hidden_size=4, moe_ffn_hidden_size=2, moe_router_topk=8, num_moe_experts=256
    )
    experts = _expert_parameters(32, config)
    x = torch.ones(5, 4, device="cuda", dtype=torch.bfloat16)
    probs = torch.arange(256, device="cuda", dtype=torch.float32).repeat(5, 1).requires_grad_()
    mask = torch.zeros_like(probs, dtype=torch.bool)
    mask[1, 255] = True
    mask[2, [2, 27, 30, 33, 64, 111, 127, 254]] = True
    mask[3, :] = True
    mask[4, [0, 32, 127]] = True
    if layout == "strided":
        mask = mask.t().contiguous().t()
        assert not mask.is_contiguous()
    expected = torch.where(mask, torch.arange(256, device=x.device), 256)
    selected = expected.topk(8, largest=False).values
    padded = selected.masked_fill(selected == 256, -1).int()
    expected_grad = mask & (mask.int().cumsum(dim=1) <= 8)
    expected_weights = probs.detach().gather(1, selected.clamp_max(255)).masked_fill(padded < 0, 0)

    def inspect_call(x, ids, weights, fc1, fc2, *, ep_group):
        assert torch.equal(ids, padded)
        assert torch.equal(weights, expected_weights)
        return x * weights.sum(dim=1, keepdim=True).bfloat16()

    fallback = Mock(wraps=mask_indices_kernels.torch_mask_indices)
    monkeypatch.setattr(mask_indices_kernels, "torch_mask_indices", fallback)
    monkeypatch.setattr(te, "bf16_mega_moe", inspect_call)
    backend = TEPPUMegaMoE(config, None, experts, 32)
    assert backend._mask_indices is mask_indices_kernels.mask_indices
    backend(x, probs, mask).sum().backward()
    assert fallback.call_count == int(layout == "strided")
    assert torch.equal(probs.grad, expected_grad.float() * 4)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires an accelerator")
def test_ppu_mask_indices_input_contract():
    """Reject unsupported storage before launching a fixed-width scan."""
    pytest.importorskip("triton")
    from megatron.core.ops.moe.mask_indices_kernels import mask_indices

    valid = torch.zeros((4, 256), dtype=torch.bool, device="cuda")
    assert mask_indices(valid[:0]).shape == (0, 8)
    assert torch.equal(mask_indices(valid.cpu()), torch.full((4, 8), 256))
    for invalid in (valid.float(), valid[0], valid[:, :255], valid.t()):
        with pytest.raises(ValueError):
            mask_indices(invalid)
