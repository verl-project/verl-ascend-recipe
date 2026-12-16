import torch
import torch.nn.functional as F
from q4_grad27 import Recompute, rms


def gdn(raw, w, a, b, z, alog, dt, scale, eps, kh, vh, depth, cut=0):
    t = len(raw)
    d = 128

    def fused(x, k, a, b, z, al, dt, s):
        from fla_npu.ops.ascendc import causal_conv1d_fn, recurrent_gated_delta_rule
        from q4_actor_geometry import sequence
        from vllm_ascend.ops.triton.layernorm_gated import layer_norm_fwd_npu

        _, _, cu, _, ix_ssm = sequence(x.device, t)
        ix_conv = ix_ssm[:1]
        scratch = x.new_zeros((2, len(k) - 1, k.size(1)))
        y = causal_conv1d_fn(
            x,
            k,
            None,
            conv_states=scratch,
            query_start_loc=cu,
            cache_indices=ix_conv,
            has_initial_state=None,
            activation="silu",
            pad_slot_id=-1,
            null_block_id=0,
            head_num=2 * kh + vh,
        )
        q, key, val = [v.contiguous() for v in y.transpose(0, 1).split([kh, kh, vh], 1)]
        h = torch.zeros((2, vh, d, d), device=x.device, dtype=torch.float32)
        par = dict(
            use_qk_l2norm_in_kernel=True,
            use_gate_in_kernel=True,
            use_beta_sigmoid_in_kernel=True,
            A_log=al.float().contiguous(),
            dt_bias=dt.float().contiguous(),
        )
        if cut:
            from q4_phase_gdn import prefix_forward

            prefix, state = prefix_forward(
                q[:cut], key[:cut], val[:cut], a[0, :cut], b[0, :cut], al, dt, h[1:2], (cut,)
            )
            h[1:2].copy_(state)
            _, _, cu, _, ix_ssm = sequence(x.device, t - cut)
            q, key, val = q[cut:], key[cut:], val[cut:]
        out = recurrent_gated_delta_rule(
            q,
            key,
            val,
            h,
            g=a[0, cut:].contiguous(),
            beta=b[0, cut:].contiguous(),
            scale=d**-0.5,
            actual_seq_lengths=cu,
            ssm_state_indices=ix_ssm,
            **par,
        )
        if cut:
            out = torch.cat((prefix, out), dim=0)
        norm = torch.empty_like(out)
        layer_norm_fwd_npu(
            out.reshape(-1, d),
            s.contiguous(),
            None,
            eps,
            z=z[0],
            group_size=None,
            norm_before_gate=True,
            is_rms_norm=True,
            activation="sigmoid",
            out=norm.reshape(-1, d),
        )
        return norm.reshape(1, t, -1)

    def decompose(x, k, a, b, z, al, dt, s):
        from fsdp_turbo.ops.chunk_gated_delta_rule.chunk_gated_delta_rule_ascendc import (
            chunk_gated_delta_rule_ascendc as chunk_gdn,
        )

        c_in = F.pad(x.t().unsqueeze(0), (len(k) - 1, 0))
        conv = F.conv1d(c_in, k.t().unsqueeze(1), groups=x.size(1)).squeeze(0).t()
        y = F.silu(conv.float()).to(x.dtype).view(1, t, -1, d)
        q, key, v = [u.contiguous() for u in y.split([kh, kh, vh], 2)]
        g = -al.float().exp() * F.softplus(a.float() + dt.float())
        beta = b.float().sigmoid().to(b.dtype)
        cu = torch.tensor([0, t], device="cpu", dtype=torch.int32)
        out, _ = chunk_gdn(q, key, v, g.contiguous(), beta.contiguous(), use_qk_l2norm_in_kernel=True, cu_seqlens=cu)
        return (rms(out, eps) * s.float() * torch.sigmoid(z.float())).to(x.dtype).reshape(1, t, -1)

    return Recompute.apply(fused, decompose, raw, w, a, b, z, alog, dt, scale)
