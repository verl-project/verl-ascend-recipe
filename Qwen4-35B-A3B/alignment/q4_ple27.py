import math

import torch
import torch.nn.functional as F
from q4_grad27 import Recompute, conv_sum, rms


def ple(k, v, x, nk, nq, nc, w, dilation, eps):
    d = v.shape[-1]
    t = x.size(0)

    def fused(k, v, x, nk, nq, nc, w):
        from vllm.models.qwen4_exp.common.ops.ple import ple_gate
        from vllm_ascend.ops.triton_ple import ple_conv_prefill

        y, n = ple_gate(k, v, x, nk, nq, nc, eps)
        buf = x.new_zeros((2, (w.size(1) - 1) * dilation, x.size(1)))
        from q4_actor_geometry import sequence
        from q4_ple_state_flag import initial_flag

        _, _, cu, _, ones = sequence(x.device, t)
        idx = ones[:1]
        init = initial_flag(x.device, torch.npu.current_stream(x.device).npu_stream)
        ple_conv_prefill(n, y, buf, w, idx, x, dilation=dilation, query_start_loc=cu, has_initial_states=init)
        return y

    def decompose(k, v, x, nk, nq, nc, w):
        def norm(x, weight):
            return (rms(x.reshape(t, -1, d), eps) * (1 + weight.float().reshape(1, -1, d))).to(x.dtype)

        dot = (norm(k, nk) * norm(x, nq)).sum(-1, keepdim=True)
        a = (dot.float() / math.sqrt(d)).to(x.dtype)
        g = (a.float().abs().clamp_min(1e-6).sqrt().to(x.dtype) * a.sign()).float().sigmoid().to(x.dtype)
        r = (g * v[:, None]).reshape_as(x)
        z = norm(r, nc).reshape_as(x)
        conv = conv_sum(z, w.t(), dilation)
        return x + (r + F.silu(conv.float()).to(x.dtype))

    return Recompute.apply(fused, decompose, k, v, x, nk, nq, nc, w)


def project(qkv, qw, kw, rot, pos, eps):
    def fused(x, w, u, rot):
        from vllm_ascend.ops.triton.linearnorm.split_qkv_rmsnorm_mrope import triton_split_qkv_rmsnorm_mrope

        return triton_split_qkv_rmsnorm_mrope(
            x,
            w,
            u,
            rot,
            4,
            1,
            256,
            eps,
            [11, 11, 10],
            True,
            rope_dim=64,
            has_gate=True,
            positions=pos,
            weight_offset=1.0,
        )

    def decompose(x, w, u, rot):
        qg, k, v = x.split([2048, 256, 256], -1)
        q, g = qg.view(-1, 4, 512).chunk(2, -1)
        c, s = rot.float().unsqueeze(1).chunk(2, -1)

        def rotate(y, weight):
            z = rms(y.reshape(len(x), -1, 256), eps) * (1 + weight.float()).to(weight.dtype).float()
            left, r, tail = z.split([32, 32, 192], -1)
            return torch.cat([left * c - r * s, r * c + left * s, tail], -1).reshape(len(x), -1).to(x.dtype)

        return rotate(q, w), rotate(k, u), v, g.reshape(len(x), -1)

    return Recompute.apply(fused, decompose, qkv, qw, kw, rot)
