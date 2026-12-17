"""Bridge MCore dropless top-k routing to the V900 TE MegaMoE training op."""

import weakref

import torch
from torch.nn import functional as F

from megatron.core.enums import Fp8Recipe

from .backend import MegakernelBackend


class TEMXFP8MegaMoE(MegakernelBackend):
    """Keep the original router, shared expert and per-expert Parameter objects."""

    def __init__(self, config, ep_group, routed_experts, num_local_experts):
        super().__init__()
        if not (
            config.fp8 == "e4m3"
            and config.fp8_recipe == Fp8Recipe.mxfp8
            and config.params_dtype == torch.bfloat16
            and config.moe_grouped_gemm
            and config.gated_linear_unit
            and config.activation_func is F.silu
            and config.tensor_model_parallel_size == 1
            and ep_group.size() in (1, 8)
            and config.moe_expert_capacity_factor is None
            and not config.add_bias_linear
            and not config.moe_apply_probs_on_input
            and not config.moe_single_grouped_weight
            and not config.moe_router_padding_for_fp8
            and not config.moe_shared_expert_overlap
            and config.glu_linear_offset == 0
            and config.activation_func_tanh_clamp_scale is None
            and not config.moe_megakernel_backend_config
            and config.cuda_graph_impl == "none"
            and not config.fp8_param
        ):
            raise ValueError(
                "te_mxfp8 requires eager TP1/EP1 or EP8 dropless bias-free SwiGLU, "
                "MXFP8 E4M3 and split BF16 expert weights"
            )
        self._experts = weakref.ref(routed_experts)
        self.count = num_local_experts
        self.ep_group = ep_group if ep_group.size() > 1 else None
        self.global_experts = num_local_experts * ep_group.size()
        self.topk = config.moe_router_topk
        self.clamp = config.activation_func_clamp_value

    def forward(self, hidden_states, probs, routing_map, padding_mask=None):
        from transformer_engine.pytorch import mxfp8_mega_moe

        experts = self._experts()
        x = hidden_states.reshape(-1, hidden_states.size(-1))
        routes = routing_map.reshape(x.size(0), self.global_experts)
        if routes.dtype != torch.bool:
            raise TypeError("Expected MCore's boolean routing map")
        # Preserve selected zero probabilities. Routing IDs come from the mask.
        live, ids = routes.int().topk(self.topk, dim=-1, sorted=False)
        if padding_mask is not None:
            live = live * (~padding_mask.T.reshape(-1, 1))
        weights = probs.reshape_as(routes).gather(1, ids).float() * live
        fc1 = [getattr(experts.linear_fc1, f"weight{i}") for i in range(self.count)]
        fc2 = [getattr(experts.linear_fc2, f"weight{i}") for i in range(self.count)]
        result = mxfp8_mega_moe(
            x, ids.int(), weights, fc1, fc2, ep_group=self.ep_group, clamp_value=self.clamp
        )
        return result.view_as(hidden_states)
