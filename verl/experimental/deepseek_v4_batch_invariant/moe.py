# Copyright 2026 The verl contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
import torch
import torch_npu
from fsdp_turbo.ops.npu.grouped_matmul import GroupedMatmul
from transformers.models.deepseek_v4 import modeling_deepseek_v4 as hf
from vllm_ascend.utils import enable_custom_op


class RoutingWeights(torch.autograd.Function):
    @staticmethod
    def forward(ctx, logits, table, input_ids, bias, top_k, scale):
        enable_custom_op()
        weights, indices, _ = torch.ops._C_ascend.moe_gating_top_k_hash(
            x=logits,
            k=top_k,
            bias=bias,
            input_ids=input_ids.long() if table is not None else None,
            tid2eid=table.int() if table is not None else None,
            k_group=1,
            group_count=1,
            routed_scaling_factor=scale,
            eps=1e-20,
            group_select_mode=1,
            renorm=0,
            norm_type=2,
            out_flag=False,
            bias_vl=None,
            image_sentinel_lo=129257,
            image_sentinel_count=5,
        )
        ctx.save_for_backward(logits, indices)
        ctx.scale = scale
        ctx.mark_non_differentiable(indices)
        return weights, indices

    @staticmethod
    def backward(ctx, grad_weights, grad_indices):
        logits, indices = ctx.saved_tensors
        with torch.enable_grad():
            x = logits.detach().requires_grad_()
            scores = torch.nn.functional.softplus(x).sqrt().gather(1, indices.long())
            weights = scores / (scores.sum(-1, keepdim=True) + 1e-20) * ctx.scale
            grad = torch.autograd.grad(weights, x, grad_weights)[0]
        return grad, None, None, None, None, None


class SharedHashRouter(hf.DeepseekV4HashRouter):
    def forward(self, hidden_states, input_ids):
        flat = hidden_states.reshape(-1, self.hidden_dim)
        logits = torch.nn.functional.linear(flat.float(), self.weight.float())
        weights, indices = RoutingWeights.apply(
            logits, self.tid2eid, input_ids.reshape(-1), None, self.top_k, self.routed_scaling_factor
        )
        return logits, weights, indices


class SharedTopKRouter(hf.DeepseekV4TopKRouter):
    def forward(self, hidden_states):
        flat = hidden_states.reshape(-1, self.hidden_dim)
        logits = torch.nn.functional.linear(flat.float(), self.weight.float())
        weights, indices = RoutingWeights.apply(
            logits, None, None, self.e_score_correction_bias, self.top_k, self.routed_scaling_factor
        )
        return logits, weights, indices


class SharedExperts(hf.DeepseekV4Experts):
    def forward(self, x, indices, weights):
        top_k = indices.shape[-1]
        _, expanded, counts, _ = torch_npu.npu_moe_init_routing_v2(
            x.detach(),
            indices,
            scale=None,
            active_num=x.shape[0] * top_k,
            expert_num=self.num_experts,
            expert_tokens_num_type=1,
            expert_tokens_num_flag=True,
            active_expert_range=[0, self.num_experts],
            quant_mode=-1,
        )
        # expanded maps token-major expert choices to sorted rows. Gather from
        # the live tensor so dispatch remains differentiable.
        permutation = torch.argsort(expanded.long())
        dispatched = x[permutation // top_k]
        gate_up = GroupedMatmul.apply(dispatched, self.gate_up_proj, None, counts.long(), 1, "linear")
        gate, up = gate_up.chunk(2, -1)
        activated = torch_npu.npu_swiglu(torch.cat([gate.clamp(max=self.limit), up.clamp(-self.limit, self.limit)], -1))
        down = GroupedMatmul.apply(activated, self.down_proj, None, counts.long(), 1, "linear")
        restored = down[expanded.long()].reshape(x.shape[0], top_k, x.shape[-1])
        return (restored.float() * weights.to(x.dtype).float()[:, :, None]).sum(1).to(x.dtype)


class SharedMLP(hf.DeepseekV4MLP):
    def forward(self, x):
        gate = self.gate_proj(x).clamp(max=self.limit)
        up = self.up_proj(x).clamp(-self.limit, self.limit)
        return self.down_proj(gate * gate.sigmoid() * up)


class SharedSparseMoe(hf.DeepseekV4SparseMoeBlock):
    def __init__(self, config, layer_idx):
        from .expert_config import layer_expert_config

        super().__init__(layer_expert_config(config, layer_idx), layer_idx)

    def forward(self, hidden_states, input_ids=None, hidden_states_fp32=None):
        shape = hidden_states.shape
        flat = hidden_states.reshape(-1, shape[-1])
        routing = hidden_states.float() if hidden_states_fp32 is None else hidden_states_fp32
        _, weights, indices = self.gate(routing, input_ids) if self.is_hash else self.gate(routing)
        routed = self.experts(flat, indices, weights).reshape(shape)
        return routed + self.shared_experts(hidden_states)


def install():
    hf.DeepseekV4HashRouter = SharedHashRouter
    hf.DeepseekV4TopKRouter = SharedTopKRouter
    hf.DeepseekV4Experts = SharedExperts
    hf.DeepseekV4MLP = SharedMLP
    hf.DeepseekV4SparseMoeBlock = SharedSparseMoe
