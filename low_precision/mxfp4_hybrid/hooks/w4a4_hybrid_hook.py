"""Runtime hook for H2/H3 Hybrid MXFP4/W4A8/MXFP8 RL on Ascend 950DT (CANN 9.2.1).

Provides zero-PTQ mixed-precision MoE training, offline-rotated weight sync, and
ACLGraph-safe vLLM-Ascend rollout without modifying upstream framework packages:

  1. Per-layer MoE policy (H2 Accuracy-First & H3 Performance-First):
     - gate_up_proj : W4A4 (MXFP4) + RHT-32 + CX (scale_alg=2)
     - down_proj    : MXFP8 (H2) or W4A8 FRACTAL_NZ_C0_16 + RHT-32 + CX (H3),
                      with sensitive layers in BF16 (W4A4_HYBRID_DOWN_BF16_LAYERS)
     - dgrad/wgrad  : MXFP8 (no K-axis RHT); BF16 on BF16-protected layers
  2. Actor TE-NPU GroupedLinear:
     - Native TE-NPU MXFP8 pass-through for MXFP8 projections.
     - Custom MXFP4 / W4A8 / BF16 forward + MXFP8/BF16 backward compatible with
       Megatron fuse_wgrad_accumulation, main_grad, delay_wgrad, and recompute.
  3. Trainer -> Rollout batched export:
     - 16-expert batched offline RHT + MXFP4/MXFP8 export (AI Vector, zero AICPU)
       supporting both 3D packed (Qwen3.5) and 2D per-expert (Qwen3) weight layouts.
  4. Rollout vLLM-Ascend inference & zero-copy ACLGraph-safe reload:
     - Per-layer create_weights matching exact packed uint8 / float8_e4m3fn / bf16 shapes.
     - Pre-Permute RHT-32 on [B, H] before top-k routing (8x fewer rows, ACLGraph safe).
     - Unfused bit-exact SwiGLU + quant path and in-place .data_ptr()-preserving reload.
"""

import functools
import importlib.abc
import importlib.machinery
import math
import os
import re
import sys
import threading
import weakref
from collections import defaultdict
from dataclasses import dataclass

ENABLED = os.environ.get("W4A4_HYBRID_ENABLED", "0") == "1"
RHT_BLOCK = int(os.environ.get("W4A4_HYBRID_RHT", "32"))
DOWN_RHT_ENV = os.environ.get("W4A4_HYBRID_DOWN_RHT", "").strip()
GATE_UP_PREC = os.environ.get("W4A4_HYBRID_GATE_UP_PREC", "mxfp4").strip().lower()
DOWN_PREC = os.environ.get("W4A4_HYBRID_DOWN_PREC", "mxfp8").strip().lower()
DGRAD_PREC = os.environ.get("W4A4_HYBRID_DGRAD_PREC", "mxfp8").strip().lower()
WGRAD_PREC = os.environ.get("W4A4_HYBRID_WGRAD_PREC", "mxfp8").strip().lower()
W4A8_CACHE_NZ = os.environ.get("W4A8_CACHE_NZ", "1") == "1"
W4A4_CACHE_MXFP4 = os.environ.get("W4A4_CACHE_MXFP4", "1") == "1"
MX_SCALE_ALG = int(os.environ.get("W4A4_MX_SCALE_ALG", "2"))
MX_DST_TYPE_MAX = float(os.environ.get("W4A4_MX_DST_TYPE_MAX", "6.0")) if MX_SCALE_ALG == 2 else 0.0
_FP4_MX_KWARGS = {"scale_alg": MX_SCALE_ALG, "dst_type_max": MX_DST_TYPE_MAX} if MX_SCALE_ALG != 0 else {}

_W4A8_NZ_CACHE: dict[tuple[int, str], tuple[int, int, object, object]] = {}
_MXFP4_W_CACHE: dict[tuple[int, str], tuple[int, int, object, object]] = {}


def _parse_int_set(val: str) -> frozenset[int]:
    return frozenset(int(tok.strip()) for tok in val.split(",") if tok.strip())


DOWN_BF16_LAYERS = _parse_int_set(os.environ.get("W4A4_HYBRID_DOWN_BF16_LAYERS", "0,1,3"))
FULL_FP8_LAYERS = _parse_int_set(os.environ.get("W4A4_HYBRID_FULL_FP8_LAYERS", ""))

_INSTALLED = False
_TLS = threading.local()
_H_CACHE: dict[tuple[str, object, object], object] = {}
_C105_CACHE: dict[str, object] = {}

_EXPERT_WEIGHT_RE = re.compile(r"^(.*)\.layers\.(\d+)\.mlp\.experts\.(\d+)\.(gate_proj|up_proj|down_proj)\.weight$")
_PACKED_EXPERTS_RE = re.compile(
    r"^(?P<prefix>(?!mtp\.).*\.layers\.(?P<lid>\d+)\.mlp\.experts)\.(?P<proj>gate_up_proj|down_proj)(?:\.weight)?$"
)
_LAYER_ID_RE = re.compile(r"layers\.(\d+)\.")


@dataclass(frozen=True)
class LayerPolicy:
    layer_id: int
    gate_up_prec: str  # "mxfp4" | "mxfp8"
    gate_up_rht: int  # 0 | 32 | 64
    down_prec: str  # "bf16" | "mxfp8" | "w4a8" | "mxfp4"
    down_rht: int  # 0 | 32 | 64
    dgrad_prec: str  # "mxfp8" | "bf16"


def get_layer_policy(layer_id: int) -> LayerPolicy:
    if layer_id in FULL_FP8_LAYERS:
        return LayerPolicy(layer_id, "mxfp8", 0, "mxfp8", 0, "mxfp8")
    eff_gate_up = GATE_UP_PREC
    eff_gate_up_rht = RHT_BLOCK if eff_gate_up == "mxfp4" else 0
    eff_down = "bf16" if layer_id in DOWN_BF16_LAYERS else DOWN_PREC
    if DOWN_RHT_ENV != "":
        eff_down_rht = int(DOWN_RHT_ENV) if eff_down in ("mxfp4", "w4a8") else 0
    else:
        eff_down_rht = RHT_BLOCK if eff_down in ("mxfp4", "w4a8") else 0
    return LayerPolicy(
        layer_id=layer_id,
        gate_up_prec=eff_gate_up,
        gate_up_rht=eff_gate_up_rht,
        down_prec=eff_down,
        down_rht=eff_down_rht,
        dgrad_prec=DGRAD_PREC,
    )


def parse_layer_id(name: str) -> int | None:
    if not name:
        return None
    m = _LAYER_ID_RE.search(name)
    return int(m.group(1)) if m else None


# ---------------------------------------------------------------------------
# RHT, MX Quantization & Grouped Matmul Helpers
# ---------------------------------------------------------------------------
def get_hadamard(block: int, device, dtype):
    import torch

    key = (str(device), block, dtype)
    h = _H_CACHE.get(key)
    if h is None:
        m = torch.tensor([[1.0]], device=device, dtype=torch.float32)
        while m.shape[0] < block:
            m = torch.cat([torch.cat([m, m], dim=1), torch.cat([m, -m], dim=1)], dim=0)
        h = (m / math.sqrt(block)).to(dtype).contiguous()
        _H_CACHE[key] = h
    return h


def get_hadamard_bd32_64(device, dtype):
    import torch

    key = (str(device), "bd32_64", dtype)
    h = _H_CACHE.get(key)
    if h is None:
        h32 = get_hadamard(32, device, dtype)
        h64 = torch.zeros((64, 64), device=device, dtype=dtype)
        h64[:32, :32] = h32
        h64[32:, 32:] = h32
        h = h64.contiguous()
        _H_CACHE[key] = h
    return h


def apply_rht(t, block: int):
    import torch

    if block <= 0 or t.numel() == 0:
        return t
    if block == 32 and t.shape[-1] % 64 == 0:
        return torch.mm(t.reshape(-1, 64), get_hadamard_bd32_64(t.device, t.dtype)).reshape_as(t)
    return torch.mm(t.reshape(-1, block), get_hadamard(block, t.device, t.dtype)).reshape_as(t)


def _get_c105(device):
    import torch

    key = str(device)
    t = _C105_CACHE.get(key)
    if t is None:
        t = torch.tensor(105, dtype=torch.uint8, device=device)
        _C105_CACHE[key] = t
    return t


def _mx_quant_act(x, prec: str):
    import torch
    import torch_npu

    if prec == "mxfp4":
        q, s = torch_npu.npu_dynamic_mx_quant(
            x.contiguous(),
            axis=-1,
            dst_type=torch_npu.float4_e2m1fn_x2,
            round_mode="rint",
            block_size=32,
            **_FP4_MX_KWARGS,
        )
    else:
        q, s = torch_npu.npu_dynamic_mx_quant(
            x.contiguous(),
            axis=-1,
            dst_type=torch.float8_e4m3fn,
            round_mode="rint",
            block_size=32,
        )
    if s.ndim == 2:
        s = s.view(s.shape[0], -1, 2)
    return q, s


def _pack_w4a8_nz(wq):
    import torch
    import torch_npu

    return torch_npu.npu_format_cast(
        wq, 29, customize_dtype=torch.float8_e4m3fn, input_dtype=torch_npu.float4_e2m1fn_x2
    )


def _gmm(x, weight, group_list, *, prec: str, weight_scale=None, act_scale=None, group_list_type=1, output_dtype=None):
    import torch
    import torch_npu

    out_dt = output_dtype if output_dtype is not None else torch.bfloat16
    if prec == "bf16":
        return torch_npu.npu_grouped_matmul(
            x=[x],
            weight=[weight],
            split_item=2,
            group_type=0,
            group_list=group_list,
            group_list_type=group_list_type,
            output_dtype=out_dt,
        )[0]
    if prec == "w4a8":
        return torch_npu.npu_grouped_matmul(
            x=[x],
            weight=[weight],
            scale=None,
            antiquant_scale=[weight_scale],
            per_token_scale=[act_scale],
            split_item=2,
            group_type=0,
            group_list=group_list,
            group_list_type=group_list_type,
            output_dtype=out_dt,
            x_dtype=torch.float8_e4m3fn,
            weight_dtype=torch_npu.float4_e2m1fn_x2,
            scale_dtype=torch_npu.float8_e8m0fnu,
            per_token_scale_dtype=torch_npu.float8_e8m0fnu,
        )[0]
    extra = (
        {"x_dtype": torch_npu.float4_e2m1fn_x2, "weight_dtype": torch_npu.float4_e2m1fn_x2} if prec == "mxfp4" else {}
    )
    return torch_npu.npu_grouped_matmul(
        x=[x],
        weight=[weight],
        scale=[weight_scale],
        per_token_scale=[act_scale],
        split_item=2,
        group_type=0,
        group_list=group_list,
        group_list_type=group_list_type,
        output_dtype=out_dt,
        scale_dtype=torch_npu.float8_e8m0fnu,
        per_token_scale_dtype=torch_npu.float8_e8m0fnu,
        **extra,
    )[0]


def quant_mxfp4_row(weight):
    import torch
    import torch_npu

    width = weight.shape[-1]
    gc = (width + 31) // 32
    flat = weight.reshape(-1, width).contiguous()
    q, s = torch_npu.npu_dynamic_mx_quant(
        flat, axis=-1, dst_type=torch_npu.float4_e2m1fn_x2, round_mode="rint", block_size=32, **_FP4_MX_KWARGS
    )
    return (
        q.view(torch.uint8).reshape(*weight.shape[:-1], width // 2).contiguous(),
        s.view(torch.uint8).reshape(flat.shape[0], -1)[:, :gc].reshape(*weight.shape[:-1], gc).contiguous(),
    )


def quant_mxfp8_row_actor(weight):
    """Actor MXFP8 quantization matching TE-NPU native MXFP8."""
    import torch
    import torch_npu

    width = weight.shape[-1]
    gc = (width + 31) // 32
    flat = weight.reshape(-1, width).contiguous()
    q, s = torch_npu.npu_dynamic_mx_quant(flat, axis=-1, dst_type=torch.float8_e4m3fn, round_mode="rint", block_size=32)
    return (
        q.reshape(*weight.shape).contiguous(),
        s.view(torch.uint8).reshape(flat.shape[0], -1)[:, :gc].reshape(*weight.shape[:-1], gc).contiguous(),
    )


def quant_mxfp8_row_sync(weight):
    """Bitwise-identical AI Vector MXFP8 export matching sync_opt_hook (zero AICPU)."""
    import torch
    import torch_npu

    width = weight.shape[-1]
    gc = (width + 31) // 32
    flat = weight.reshape(-1, width).contiguous()
    q, s = torch_npu.npu_dynamic_mx_quant(
        flat,
        axis=-1,
        dst_type=torch.float8_e4m3fn,
        round_mode="rint",
        block_size=32,
        scale_alg=1,
        max_low_bound=1e-4,
    )
    s = s.view(torch.uint8).reshape(flat.shape[0], -1)[:, :gc]
    s = torch.maximum(s, _get_c105(s.device)).reshape(*weight.shape[:-1], gc).contiguous()
    return q.reshape_as(weight).contiguous(), s


# ---------------------------------------------------------------------------
# 1. Megatron MoELayer tagging (layer_number 1..L -> layer_id 0..L-1)
# ---------------------------------------------------------------------------
def _patch_megatron_moe_layer(mod):
    cls = getattr(mod, "MoELayer", None)
    if cls is None or getattr(cls, "_hybrid_patched", False):
        return
    orig_fwd = cls.forward

    @functools.wraps(orig_fwd)
    def tagged_forward(self, *args, **kwargs):
        if not getattr(self, "_hybrid_tagged", False):
            lnum = getattr(self, "layer_number", None)
            if lnum is not None:
                pol = get_layer_policy(int(lnum) - 1)
                self._hybrid_policy = pol
                ex = getattr(self, "experts", None)
                if ex is not None:
                    fc1 = getattr(ex, "linear_fc1", None)
                    fc2 = getattr(ex, "linear_fc2", None)
                    if fc1 is not None:
                        fc1._hybrid_policy = pol
                        fc1._hybrid_role = "gate_up"
                    if fc2 is not None:
                        fc2._hybrid_policy = pol
                        fc2._hybrid_role = "down"
                self._hybrid_tagged = True
        return orig_fwd(self, *args, **kwargs)

    cls.forward = tagged_forward
    cls._hybrid_patched = True


# ---------------------------------------------------------------------------
# 2. Actor TE-NPU GroupedLinear Hybrid Forward/Backward (Megatron DDP Safe)
# ---------------------------------------------------------------------------
def _patch_te_grouped_linear(mod):
    fn_cls = getattr(mod, "_GroupedLinear", None)
    gl_cls = getattr(mod, "GroupedLinear", None)
    if fn_cls is None or gl_cls is None or getattr(fn_cls, "_hybrid_patched", False):
        return

    from transformer_engine.pytorch.ops.gemm import _align_group_list_device, general_grouped_gemm

    orig_fwd = fn_cls.forward
    orig_bwd = fn_cls.backward
    orig_gl_fwd = gl_cls.forward
    disable_cache = os.environ.get("TE_DISABLE_FP8_WEIGHT_CACHE") == "1"

    @staticmethod
    def hybrid_gl_forward(ctx, inp, args, *weights_and_biases):
        import torch

        hctx = getattr(_TLS, "hybrid_ctx", None)
        if hctx is None:
            return orig_fwd(ctx, inp, args, *weights_and_biases)
        _TLS.hybrid_ctx = None

        pol, role = hctx
        prec = pol.gate_up_prec if role == "gate_up" else pol.down_prec
        rht = pol.gate_up_rht if role == "gate_up" else pol.down_rht

        # Native TE-NPU MXFP8 pass-through (zero overhead on MXFP8 projections).
        if prec == "mxfp8":
            return orig_fwd(ctx, inp, args, *weights_and_biases)

        num_gemms = len(args.m_splits)
        weights = list(weights_and_biases[:num_gemms])
        biases = list(weights_and_biases[num_gemms:])
        out_features, in_features = weights[0].shape
        dev = weights[0].device
        act_dtype = args.activation_dtype
        group_split_dev = _align_group_list_device(args.group_split, dev).to(torch.int64)

        w_stacked = torch.stack(weights, dim=0)
        if w_stacked.dtype != act_dtype:
            w_stacked = w_stacked.to(act_dtype)

        N_recv = inp.numel() // in_features
        eff_dgrad_prec = "bf16" if prec == "bf16" else pol.dgrad_prec

        if N_recv == 0:
            out = torch.empty((0, out_features), dtype=act_dtype, device=dev)
        elif prec == "bf16":
            inp_view = mod.cast_if_needed(inp.reshape(-1, in_features), act_dtype)
            out = _gmm(inp_view, w_stacked.transpose(1, 2), group_split_dev, prec="bf16", output_dtype=act_dtype)
        elif prec == "w4a8":
            ckey = (id(weights[0]), f"fwd_{role}")
            wver = getattr(weights[0], "_version", -1)
            wptr = weights[0].data_ptr()
            cached = _W4A8_NZ_CACHE.get(ckey) if W4A8_CACHE_NZ else None
            if cached is not None and cached[0] == wver and cached[1] == wptr:
                w_nz_t, ws_t = cached[2], cached[3]
            else:
                with torch.no_grad():
                    w_rot = apply_rht(w_stacked.detach(), rht) if rht > 0 else w_stacked.detach()
                    wq, ws = quant_mxfp4_row(w_rot)
                    ws_t = ws.view(num_gemms, out_features, in_features // 64, 2).transpose(1, 2)
                    w_nz_t = _pack_w4a8_nz(wq).transpose(1, 2)
                if W4A8_CACHE_NZ:
                    _W4A8_NZ_CACHE[ckey] = (wver, wptr, w_nz_t, ws_t)
            inp_view = mod.cast_if_needed(inp.reshape(-1, in_features), act_dtype)
            x_rot = apply_rht(inp_view, rht) if rht > 0 else inp_view
            xq, xs = _mx_quant_act(x_rot, "mxfp8")
            out = _gmm(
                xq, w_nz_t, group_split_dev, prec="w4a8", weight_scale=ws_t, act_scale=xs, output_dtype=act_dtype
            )
        else:  # mxfp4
            ckey = (id(weights[0]), f"mxfp4_{role}_{MX_SCALE_ALG}")
            wver = getattr(weights[0], "_version", -1)
            wptr = weights[0].data_ptr()
            cached = _MXFP4_W_CACHE.get(ckey) if W4A4_CACHE_MXFP4 else None
            if cached is not None and cached[0] == wver and cached[1] == wptr:
                wq, ws = cached[2], cached[3]
            else:
                with torch.no_grad():
                    w_rot = apply_rht(w_stacked.detach(), rht) if rht > 0 else w_stacked.detach()
                    wq, ws = quant_mxfp4_row(w_rot)
                    ws = ws.view(num_gemms, out_features, in_features // 64, 2)
                if W4A4_CACHE_MXFP4:
                    _MXFP4_W_CACHE[ckey] = (wver, wptr, wq, ws)
            inp_view = mod.cast_if_needed(inp.reshape(-1, in_features), act_dtype)
            x_rot = apply_rht(inp_view, rht) if rht > 0 else inp_view
            xq, xs = _mx_quant_act(x_rot, "mxfp4")
            out = _gmm(
                xq,
                wq.transpose(1, 2),
                group_split_dev,
                prec="mxfp4",
                weight_scale=ws.transpose(1, 2),
                act_scale=xs,
                output_dtype=act_dtype,
            )

        if args.use_bias and N_recv > 0:
            splits = args.get_host_splits()
            chunks = torch.split(out, splits, dim=0)
            out = torch.cat(
                [c + mod.cast_if_needed(b, act_dtype) for c, b in zip(chunks, biases, strict=False)],
                dim=0,
            )

        if args.is_grad_enabled and ctx is not None:
            ctx._hybrid_custom = True
            ctx._hybrid_prec = prec
            ctx._hybrid_dgrad_prec = eff_dgrad_prec
            ctx.args = args
            ctx.num_gemms = num_gemms
            ctx.inp_shape = inp.shape
            ctx.requires_dgrad = inp.requires_grad
            ctx.requires_wgrad = weights[0].requires_grad
            ctx.biases = biases
            ctx.saved_bf16_weights = weights
            ctx.reduce_and_update_bwd_fp8_tensors = False

            if ctx.requires_wgrad:
                if N_recv > 0:
                    ctx.save_for_backward(mod.cast_if_needed(inp.reshape(-1, in_features), act_dtype))
                else:
                    ctx.save_for_backward(torch.empty((0, in_features), dtype=act_dtype, device=dev))
            else:
                ctx.save_for_backward()

            if args.fuse_wgrad_accumulation and ctx.requires_wgrad:
                ctx.origin_weight_refs = [weakref.ref(w) for w in weights]
                ctx.origin_weights_overwrite_main_grad = getattr(weights[0], "overwrite_main_grad", False)
                if hasattr(weights[0], "__fsdp_param__"):
                    ctx.main_grad_funcs = [weights[i].get_main_grad for i in range(num_gemms)]
                else:
                    ctx.main_grad_funcs = [lambda j=i: weights[j].main_grad for i in range(num_gemms)]

        return out.view(-1, *inp.shape[1:-1], out_features), None

    @staticmethod
    def hybrid_gl_backward(ctx, grad_output, _grad_workspaces):
        import torch
        import torch_npu

        if not getattr(ctx, "_hybrid_custom", False):
            return orig_bwd(ctx, grad_output, _grad_workspaces)

        args = ctx.args
        N = ctx.num_gemms
        prec = ctx._hybrid_prec
        dgrad_prec = ctx._hybrid_dgrad_prec
        act_dtype = args.activation_dtype

        main_grads = [None] * N
        origin_weights = [None] * N
        if args.fuse_wgrad_accumulation and ctx.requires_wgrad:
            origin_weight_refs = getattr(ctx, "origin_weight_refs", None)
            if origin_weight_refs is not None:
                ctx.origin_weight_refs = None
                origin_weights = [ref() if ref is not None else None for ref in origin_weight_refs]
                assert all(w is not None for w in origin_weights), (
                    "weight was removed while fuse_wgrad_accumulation=True"
                )
                main_grads = [fn() for fn in ctx.main_grad_funcs]
                for ow, mg in zip(origin_weights, main_grads, strict=False):
                    if mg is not None:
                        ow.main_grad = mg

        grad_output_view = mod.cast_if_needed(grad_output.view(-1, grad_output.shape[-1]), act_dtype).contiguous()
        M = grad_output_view.shape[0]
        if args.use_bias:
            if M > 0:
                grad_output_split = torch.split(grad_output_view, args.get_host_splits())
                grad_biases = [grad_output_split[i].sum(dim=0) for i in range(N)]
            else:
                grad_biases = [torch.zeros_like(b) for b in ctx.biases]
        else:
            grad_biases = [None] * N

        weights = ctx.saved_bf16_weights
        ctx.saved_bf16_weights = None
        out_features, in_features = weights[0].shape
        dev = weights[0].device
        group_split_dev = _align_group_list_device(args.group_split, dev).to(torch.int64)

        dgrad = None
        if ctx.requires_dgrad:
            if M == 0:
                dgrad = torch.empty((0, in_features), dtype=act_dtype, device=dev)
            else:
                w_stacked = torch.stack(weights, dim=0)
                if w_stacked.dtype != act_dtype:
                    w_stacked = w_stacked.to(act_dtype)
                if dgrad_prec == "bf16":
                    dgrad = _gmm(grad_output_view, w_stacked, group_split_dev, prec="bf16", output_dtype=act_dtype)
                elif dgrad_prec == "mxfp8":
                    nb = out_features // 32
                    dq, ds = _mx_quant_act(grad_output_view, "mxfp8")
                    wtq, wts = quant_mxfp8_row_actor(w_stacked.transpose(1, 2).contiguous())
                    dgrad = _gmm(
                        dq,
                        wtq.transpose(1, 2),
                        group_split_dev,
                        prec="mxfp8",
                        weight_scale=wts.view(N, in_features, nb // 2, 2).transpose(1, 2),
                        act_scale=ds,
                        output_dtype=act_dtype,
                    )
                else:
                    raise ValueError(f"Unsupported W4A4_HYBRID_DGRAD_PREC={dgrad_prec!r}; expected 'mxfp8' or 'bf16'.")

        def handle_custom_ddp(weight, _main_grad, _wgrad):
            if not ctx.requires_wgrad:
                return None
            if args.fuse_wgrad_accumulation and hasattr(weight, "grad_added_to_main_grad"):
                return mod.setup_dummy_wgrad(weight, _main_grad)
            if args.fuse_wgrad_accumulation:
                return None
            return _wgrad

        def finalize_wgrad(_wgrad_list):
            return [
                handle_custom_ddp(w, mg, wg) for w, mg, wg in zip(origin_weights, main_grads, _wgrad_list, strict=False)
            ], None

        wgrad_list = [None] * N
        if ctx.requires_wgrad:
            (x_bf16,) = ctx.saved_tensors
            delay_wgrad = args.wgrad_store is not None and args.wgrad_store.delay_wgrad_compute()

            def grouped_wgrad(x, dy):
                eff_wg = "bf16" if prec == "bf16" else WGRAD_PREC
                if x.shape[0] == 0:
                    wgrad = torch.zeros((N, out_features, in_features), dtype=act_dtype, device=dev)
                    _wgrad_list = [wgrad[i] for i in range(N)]
                    if args.fuse_wgrad_accumulation:
                        for i in range(N):
                            if main_grads[i] is not None and getattr(origin_weights[i], "overwrite_main_grad", False):
                                main_grads[i].zero_()
                        _wgrad_list = [None] * N
                    return finalize_wgrad(_wgrad_list)

                if eff_wg == "mxfp8":
                    gl_cum32 = torch.cumsum(group_split_dev.to(torch.int32), dim=0)
                    qx, qxs = torch_npu.npu_grouped_dynamic_mx_quant(
                        x.contiguous(), gl_cum32, round_mode="rint", dst_type=torch.float8_e4m3fn, blocksize=32
                    )
                    qdy, qdys = torch_npu.npu_grouped_dynamic_mx_quant(
                        dy.contiguous(), gl_cum32, round_mode="rint", dst_type=torch.float8_e4m3fn, blocksize=32
                    )
                    wgrad = torch_npu.npu_grouped_matmul(
                        [qdy.transpose(-1, -2)],
                        [qx],
                        scale=[qxs],
                        per_token_scale=[qdys.transpose(-2, -3)],
                        group_list=group_split_dev,
                        split_item=3,
                        group_type=2,
                        group_list_type=1,
                        scale_dtype=torch_npu.float8_e8m0fnu,
                        per_token_scale_dtype=torch_npu.float8_e8m0fnu,
                        output_dtype=act_dtype,
                    )[0]
                else:
                    wgrad = general_grouped_gemm(
                        x,
                        dy,
                        group_split_dev,
                        out=None,
                        layout="NT",
                        use_bias=None,
                        biases=ctx.biases,
                        group_type=2,
                        out_dtype=act_dtype,
                        quantization_params=None,
                    )

                _wgrad_list = [wgrad[i] for i in range(N)]
                if args.fuse_wgrad_accumulation:
                    for i in range(N):
                        if main_grads[i] is not None:
                            if getattr(origin_weights[i], "overwrite_main_grad", False):
                                main_grads[i].copy_(wgrad[i])
                            else:
                                main_grads[i].add_(wgrad[i])
                    _wgrad_list = [None] * N
                return finalize_wgrad(_wgrad_list)

            if delay_wgrad:
                args.wgrad_store.put([x_bf16, grad_output_view], grouped_wgrad)
            else:
                wgrad_list, _ = grouped_wgrad(x_bf16, grad_output_view)

        return (
            dgrad.view(ctx.inp_shape) if ctx.requires_dgrad else None,
            None,
            *wgrad_list,
            *grad_biases,
        )

    @functools.wraps(orig_gl_fwd)
    def hybrid_module_gl_fwd(self, inp, *args, **kwargs):
        if disable_cache:
            if "is_first_microbatch" in kwargs:
                kwargs["is_first_microbatch"] = None
            if len(args) > 1:
                args = list(args)
                args[1] = None
                args = tuple(args)

        pol = getattr(self, "_hybrid_policy", None)
        role = getattr(self, "_hybrid_role", None)
        if pol is None or role not in ("gate_up", "down"):
            return orig_gl_fwd(self, inp, *args, **kwargs)

        _TLS.hybrid_ctx = (pol, role)
        try:
            return orig_gl_fwd(self, inp, *args, **kwargs)
        finally:
            _TLS.hybrid_ctx = None

    fn_cls.forward = hybrid_gl_forward
    fn_cls.backward = hybrid_gl_backward
    fn_cls._hybrid_patched = True
    gl_cls.forward = hybrid_module_gl_fwd
    gl_cls._hybrid_patched = True


# ---------------------------------------------------------------------------
# 3. Trainer -> Rollout Symmetric 16-Expert Batched Export
# ---------------------------------------------------------------------------
def _patch_verl_compressed_tensors(mod):
    orig_preset = getattr(mod, "_preset_of", None)
    if orig_preset is not None and not getattr(orig_preset, "_hybrid_patched", False):

        @functools.wraps(orig_preset)
        def wrapped_preset_of(scheme):
            wq = getattr(scheme, "weights", None)
            aq = getattr(scheme, "input_activations", None)
            if (
                wq is not None
                and aq is not None
                and getattr(wq, "num_bits", None) == 4
                and getattr(aq, "num_bits", None) == 4
                and getattr(wq, "group_size", None) == 32
                and getattr(aq, "group_size", None) == 32
            ):
                return ("MXFP4", None)
            return orig_preset(scheme)

        wrapped_preset_of._hybrid_patched = True
        mod._preset_of = wrapped_preset_of

    qcls = getattr(mod, "CompressedTensorsWeightQuantizer", None)
    if qcls is None or getattr(qcls.__call__, "_hybrid_patched", False):
        return
    orig_call = qcls.__call__
    batch_size = int(os.environ.get("MXFP8_EXPERT_QUANT_BATCH", "16"))

    @functools.wraps(orig_call)
    def hybrid_batched_call(self, weights):
        import torch

        _W4A8_NZ_CACHE.clear()
        _MXFP4_W_CACHE.clear()

        def _flush(chunk):
            groups = defaultdict(list)
            for idx, (_, tensor, prec, rht) in enumerate(chunk):
                groups[(prec, rht, tensor.shape, tensor.dtype, tensor.device)].append(idx)
            by_index = {}
            for (prec, rht, _, _, _), indices in groups.items():
                if prec == "bf16":
                    for idx in indices:
                        by_index[idx] = ("bf16", chunk[idx][1].contiguous(), None)
                    continue
                is_fp4_wt = prec in ("mxfp4", "w4a8")
                if len(indices) == 1:
                    src = chunk[indices[0]][1]
                    if is_fp4_wt and rht > 0:
                        src = apply_rht(src, rht)
                    q, s = quant_mxfp4_row(src) if is_fp4_wt else quant_mxfp8_row_sync(src)
                    by_index[indices[0]] = (prec, q, s)
                else:
                    batch = torch.stack([chunk[i][1] for i in indices], dim=0)
                    if is_fp4_wt and rht > 0:
                        batch = apply_rht(batch, rht)
                    q_b, s_b = quant_mxfp4_row(batch) if is_fp4_wt else quant_mxfp8_row_sync(batch)
                    for pos, idx in enumerate(indices):
                        by_index[idx] = (prec, q_b[pos].contiguous(), s_b[pos].contiguous())

            for idx, (name, _, _, _) in enumerate(chunk):
                prec, w_out, s_out = by_index[idx]
                if prec == "bf16":
                    yield name, w_out
                else:
                    prefix = name[: -len("weight")]
                    w_key = "weight_packed" if prec in ("mxfp4", "w4a8") else "weight"
                    yield prefix + self._compressed_key(w_key), w_out
                    yield prefix + self._compressed_key("weight_scale"), s_out

        chunk = []
        for name, tensor in weights:
            mp = _PACKED_EXPERTS_RE.match(name)
            if mp is not None and tensor.device.type == "npu" and tensor.ndim == 3:
                if chunk:
                    yield from _flush(chunk)
                    chunk.clear()
                pol = get_layer_policy(int(mp.group("lid")))
                prefix, proj = mp.group("prefix"), mp.group("proj")
                is_down = proj == "down_proj"
                prec = pol.down_prec if is_down else pol.gate_up_prec
                rht = pol.down_rht if is_down else pol.gate_up_rht
                if prec == "bf16":
                    yield name, tensor.contiguous()
                    continue
                is_fp4_wt = prec in ("mxfp4", "w4a8")
                src = apply_rht(tensor, rht) if (is_fp4_wt and rht > 0) else tensor
                q_b, s_b = quant_mxfp4_row(src) if is_fp4_wt else quant_mxfp8_row_sync(src)
                w_key = self._compressed_key("weight_packed" if is_fp4_wt else "weight")
                s_key = self._compressed_key("weight_scale")
                if proj == "gate_up_proj":
                    for eid in range(q_b.shape[0]):
                        qg, qu = q_b[eid].chunk(2, dim=0)
                        sg, su = s_b[eid].chunk(2, dim=0)
                        yield f"{prefix}.{eid}.gate_proj.{w_key}", qg.contiguous()
                        yield f"{prefix}.{eid}.gate_proj.{s_key}", sg.contiguous()
                        yield f"{prefix}.{eid}.up_proj.{w_key}", qu.contiguous()
                        yield f"{prefix}.{eid}.up_proj.{s_key}", su.contiguous()
                else:
                    for eid in range(q_b.shape[0]):
                        yield f"{prefix}.{eid}.down_proj.{w_key}", q_b[eid].contiguous()
                        yield f"{prefix}.{eid}.down_proj.{s_key}", s_b[eid].contiguous()
                continue

            m = _EXPERT_WEIGHT_RE.match(name)
            if m is not None and tensor.device.type == "npu" and tensor.ndim == 2:
                pol = get_layer_policy(int(m.group(2)))
                is_down = m.group(4) == "down_proj"
                prec = pol.down_prec if is_down else pol.gate_up_prec
                rht = pol.down_rht if is_down else pol.gate_up_rht
                chunk.append((name, tensor, prec, rht))
                if len(chunk) >= batch_size:
                    yield from _flush(chunk)
                    chunk.clear()
                continue

            if chunk:
                yield from _flush(chunk)
                chunk.clear()
            yield from orig_call(self, ((name, tensor),))
        if chunk:
            yield from _flush(chunk)

    hybrid_batched_call._hybrid_patched = True
    qcls.__call__ = hybrid_batched_call


# ---------------------------------------------------------------------------
# 4. Rollout vLLM-Ascend Per-Layer Weights + Unfused Bit-Exact Forward + Reload
# ---------------------------------------------------------------------------
def _layer_policy_for_vllm_layer(layer) -> LayerPolicy:
    pol = getattr(layer, "_hybrid_policy", None)
    if pol is not None:
        return pol
    for attr in ("prefix", "layer_name"):
        val = getattr(layer, attr, None)
        lid = parse_layer_id(val) if isinstance(val, str) else None
        if lid is not None:
            pol = get_layer_policy(lid)
            layer._hybrid_policy = pol
            return pol
    raise RuntimeError(
        f"Cannot resolve MoE layer_id for vLLM layer: "
        f"prefix={getattr(layer, 'prefix', None)!r}, layer_name={getattr(layer, 'layer_name', None)!r}"
    )


def _patch_vllm_method_adapters(mod):
    cls = getattr(mod, "AscendFusedMoEMethod", None)
    if cls is None or getattr(cls, "_hybrid_patched", False):
        return
    orig_create = cls.create_weights

    @functools.wraps(orig_create)
    def hybrid_create_weights(
        self, layer, num_experts, hidden_size, intermediate_size_per_partition, params_dtype, **extra_weight_attrs
    ):
        import torch
        from vllm.model_executor.layers.fused_moe import FusedMoeWeightScaleSupported
        from vllm.model_executor.utils import set_weight_attrs
        from vllm_ascend.quantization.methods.w4a4.w4a4_mxfp4 import AscendW4A4MXFP4DynamicFusedMoEMethod

        if not isinstance(self.quant_method, AscendW4A4MXFP4DynamicFusedMoEMethod):
            return orig_create(
                self,
                layer,
                num_experts,
                hidden_size,
                intermediate_size_per_partition,
                params_dtype,
                **extra_weight_attrs,
            )

        pol = _layer_policy_for_vllm_layer(layer)
        gs = getattr(self.quant_method, "group_size", 32)
        weight_params = {}
        scale_params = {}

        def _alloc(prefix: str, prec: str, rows: int, cols: int):
            if prec in ("mxfp4", "w4a8"):
                weight_params[f"{prefix}_weight_packed"] = torch.empty(num_experts, rows, cols // 2, dtype=torch.uint8)
                scale_params[f"{prefix}_weight_scale"] = torch.empty(num_experts, rows, cols // gs, dtype=torch.uint8)
            elif prec == "mxfp8":
                weight_params[f"{prefix}_weight"] = torch.empty(num_experts, rows, cols, dtype=torch.float8_e4m3fn)
                scale_params[f"{prefix}_weight_scale"] = torch.empty(num_experts, rows, cols // gs, dtype=torch.uint8)
            else:
                weight_params[f"{prefix}_weight"] = torch.empty(num_experts, rows, cols, dtype=params_dtype)

        _alloc("w13", pol.gate_up_prec, 2 * intermediate_size_per_partition, hidden_size)
        _alloc("w2", pol.down_prec, hidden_size, intermediate_size_per_partition)

        for param_key, param_value in weight_params.items():
            param = torch.nn.Parameter(param_value, requires_grad=False)
            layer.register_parameter(param_key, param)
            set_weight_attrs(param, extra_weight_attrs)

        scale_attrs = dict(extra_weight_attrs)
        scale_attrs["quant_method"] = FusedMoeWeightScaleSupported.CHANNEL.value
        for param_key, param_value in scale_params.items():
            param = torch.nn.Parameter(param_value, requires_grad=False)
            layer.register_parameter(param_key, param)
            set_weight_attrs(param, scale_attrs)
            param.quant_method = FusedMoeWeightScaleSupported.GROUP.value

    cls.create_weights = hybrid_create_weights
    cls._hybrid_patched = True


def _patch_vllm_w4a4_mxfp4(mod):
    cls = getattr(mod, "AscendW4A4MXFP4DynamicFusedMoEMethod", None)
    if cls is None or getattr(cls, "_hybrid_patched", False):
        return

    orig_apply = cls.apply
    norm_scale = mod.maybe_normalize_mxfp_scale_layout
    dispose_t = mod.dispose_tensor

    def _swap_param(layer, src_name: str, dst_name: str):
        if hasattr(layer, src_name):
            setattr(layer, dst_name, getattr(layer, src_name))
            delattr(layer, src_name)

    def hybrid_process_weights(self, layer):
        pol = _layer_policy_for_vllm_layer(layer)
        if pol.gate_up_prec == "mxfp4":
            _swap_param(layer, "w13_weight_packed", "w13_weight")
        if pol.down_prec in ("mxfp4", "w4a8"):
            _swap_param(layer, "w2_weight_packed", "w2_weight")

        orig_shapes = getattr(layer, "_mxfp4_original_shapes", {})
        base_nz = getattr(layer, "_w4a8_base_nz", {})
        for w_name, s_name, prec in (
            ("w13_weight", "w13_weight_scale", pol.gate_up_prec),
            ("w2_weight", "w2_weight_scale", pol.down_prec),
        ):
            w = getattr(layer, w_name)
            orig_shapes[w_name] = tuple(w.data.shape)
            if prec == "w4a8":
                # Keep persistent contiguous non-view FRACTAL_NZ_C0_16 storage for ACLGraph .data_ptr() stability.
                new_nz = _pack_w4a8_nz(w.data.contiguous())
                if w_name in base_nz:
                    base_nz[w_name].copy_(new_nz)
                    w.data = base_nz[w_name].transpose(1, 2)
                else:
                    base_nz[w_name] = new_nz
                    w.data = new_nz.transpose(1, 2)
            else:
                w.data = w.data.transpose(1, 2)
            if prec != "bf16" and getattr(layer, s_name, None) is not None:
                s = getattr(layer, s_name)
                g, n, k = s.data.shape
                assert k % 2 == 0, f"Expected even MX scale count on {s_name}, got {k}"
                orig_shapes[s_name] = (g, n, k)
                s.data = s.data.reshape(g, n, k // 2, 2).transpose(1, 2)

        layer._w4a8_base_nz = base_nz
        layer._mxfp4_original_shapes = orig_shapes
        layer._mxfp4_transformed = True

    def hybrid_restore_weights(self, layer):
        import torch

        if not getattr(layer, "_mxfp4_transformed", False):
            return
        pol = _layer_policy_for_vllm_layer(layer)
        orig_shapes = layer._mxfp4_original_shapes
        for w_name, s_name, prec in (
            ("w13_weight", "w13_weight_scale", pol.gate_up_prec),
            ("w2_weight", "w2_weight_scale", pol.down_prec),
        ):
            w = getattr(layer, w_name)
            if prec == "w4a8":
                w.data = torch.empty(orig_shapes[w_name], dtype=torch.uint8, device=w.device)
            else:
                w.data = w.data.transpose(1, 2)
            if prec != "bf16" and s_name in orig_shapes:
                s = getattr(layer, s_name)
                s.data = s.data.transpose(1, 2).reshape(orig_shapes[s_name])
            if prec in ("mxfp4", "w4a8"):
                _swap_param(layer, w_name, f"{w_name}_packed")
        layer._mxfp4_transformed = False

    @functools.wraps(orig_apply)
    def hybrid_apply(self, layer, x, topk_weights, topk_ids, shared_experts, shared_experts_input):
        pol = _layer_policy_for_vllm_layer(layer)
        # Pre-Permute RHT on [B, H] BEFORE top-k routing (8x fewer rows, ACLGraph capturable).
        if pol.gate_up_prec == "mxfp4" and pol.gate_up_rht > 0:
            x = apply_rht(x, pol.gate_up_rht)
        return orig_apply(self, layer, x, topk_weights, topk_ids, shared_experts, shared_experts_input)

    def hybrid_gmm1(self, mlp_compute_input):
        layer = mlp_compute_input.layer
        pol = _layer_policy_for_vllm_layer(layer)
        x = mlp_compute_input.hidden_states
        requantized = mlp_compute_input.dynamic_scale is None

        if pol.gate_up_prec == "mxfp8":
            xq, xs = _mx_quant_act(x, "mxfp8")
            dispose_t(x)
            return _gmm(
                xq,
                layer.w13_weight,
                mlp_compute_input.group_list,
                prec="mxfp8",
                weight_scale=layer.w13_weight_scale,
                act_scale=norm_scale(xs),
                group_list_type=mlp_compute_input.group_list_type,
            )

        # mxfp4 (x was already pre-rotated in hybrid_apply).
        if requantized:
            xq, xs = _mx_quant_act(x, "mxfp4")
            dispose_t(x)
        else:
            xq, xs = x, mlp_compute_input.dynamic_scale
        out = _gmm(
            xq,
            layer.w13_weight,
            mlp_compute_input.group_list,
            prec="mxfp4",
            weight_scale=layer.w13_weight_scale,
            act_scale=norm_scale(xs),
            group_list_type=mlp_compute_input.group_list_type,
        )
        if not requantized:
            dispose_t(x)
        return out

    def hybrid_act_quant(self, mlp_compute_input, hidden_states):
        pol = _layer_policy_for_vllm_layer(mlp_compute_input.layer)
        if pol.down_prec == "bf16":
            return hidden_states, None
        h_in = (
            apply_rht(hidden_states, pol.down_rht)
            if (pol.down_prec in ("w4a8", "mxfp4") and pol.down_rht > 0)
            else hidden_states
        )
        q, s = _mx_quant_act(h_in, "mxfp4" if pol.down_prec == "mxfp4" else "mxfp8")
        return q, norm_scale(s)

    def hybrid_gmm1_act_quant(self, mlp_compute_input):
        import torch_npu

        h1 = hybrid_gmm1(self, mlp_compute_input)
        return hybrid_act_quant(self, mlp_compute_input, torch_npu.npu_swiglu(h1))

    def hybrid_gmm2(self, mlp_compute_input, hidden_states, act_out_scale):
        layer = mlp_compute_input.layer
        pol = _layer_policy_for_vllm_layer(layer)
        if pol.down_prec == "bf16":
            return _gmm(
                hidden_states,
                layer.w2_weight,
                mlp_compute_input.group_list,
                prec="bf16",
                group_list_type=mlp_compute_input.group_list_type,
            )
        return _gmm(
            hidden_states,
            layer.w2_weight,
            mlp_compute_input.group_list,
            prec=pol.down_prec,
            weight_scale=layer.w2_weight_scale,
            act_scale=norm_scale(act_out_scale),
            group_list_type=mlp_compute_input.group_list_type,
        )

    cls.process_weights_after_loading = hybrid_process_weights
    cls.restore_weights_for_rl_loading = hybrid_restore_weights
    cls.apply = hybrid_apply
    cls.apply_gmm1 = hybrid_gmm1
    cls.apply_gmm1_act_quant = hybrid_gmm1_act_quant
    cls.apply_act_quant = hybrid_act_quant
    cls.apply_gmm2 = hybrid_gmm2
    # Force bit-exact unfused path so train and rollout SwiGLU + quant match.
    cls.supports_fused_activation = lambda self, activation: False
    cls._hybrid_patched = True


# ---------------------------------------------------------------------------
# 5. Checkpoint Save/Load Safety Guards
# ---------------------------------------------------------------------------
def _patch_megatron_checkpoint_manager(mod):
    cls = getattr(mod, "MegatronCheckpointManager", None)
    if cls is None or getattr(cls, "_hybrid_ckpt_patched", False):
        return

    orig_save_hf = getattr(cls, "_save_model_as_hf_via_bridge", None)
    if orig_save_hf is not None:

        @functools.wraps(orig_save_hf)
        def wrapped_save_hf(self, *args, **kwargs):
            import sync_opt_hook

            prev = getattr(sync_opt_hook, "_IN_CKPT_SAVE", False)
            sync_opt_hook._IN_CKPT_SAVE = True
            try:
                return orig_save_hf(self, *args, **kwargs)
            finally:
                sync_opt_hook._IN_CKPT_SAVE = prev

        cls._save_model_as_hf_via_bridge = wrapped_save_hf

    orig_load = getattr(cls, "load_checkpoint", None)
    if orig_load is not None:

        @functools.wraps(orig_load)
        def wrapped_load(self, *args, **kwargs):
            res = orig_load(self, *args, **kwargs)
            if (
                (not getattr(self, "should_load_hf_model", True))
                and (not getattr(self, "should_load_dist_ckpt_model", True))
                and getattr(self, "should_load_optimizer", False)
                and getattr(self, "optimizer", None) is not None
            ):
                opts = getattr(self.optimizer, "chained_optimizers", [self.optimizer])
                copied = 0
                for opt in opts:
                    fn = getattr(opt, "_copy_main_params_to_model_params", None)
                    if callable(fn):
                        fn()
                        copied += 1
                synced = 0
                for m in getattr(self, "model", None) or []:
                    fn = getattr(m, "start_param_sync", None)
                    if callable(fn):
                        fn(force_sync=True)
                        synced += 1
                if getattr(self, "rank", 0) == 0:
                    print(
                        f"[w4a4_hybrid_hook] RESTORED_MODEL_FROM_OPTIMIZER_MAIN_PARAMS "
                        f"(copied_opts={copied}, synced_chunks={synced})",
                        flush=True,
                    )
            return res

        cls.load_checkpoint = wrapped_load

    cls._hybrid_ckpt_patched = True


_TARGET_HOOKS = {
    "megatron.core.transformer.moe.moe_layer": _patch_megatron_moe_layer,
    "transformer_engine.pytorch.module.grouped_linear": _patch_te_grouped_linear,
    "verl.utils.qat.compressed_tensors": _patch_verl_compressed_tensors,
    "verl.utils.checkpoint.megatron_checkpoint_manager": _patch_megatron_checkpoint_manager,
    "vllm_ascend.quantization.method_adapters": _patch_vllm_method_adapters,
    "vllm_ascend.quantization.methods.w4a4.w4a4_mxfp4": _patch_vllm_w4a4_mxfp4,
}


class _HybridE2EFinder(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname not in _TARGET_HOOKS:
            return None
        spec = importlib.machinery.PathFinder.find_spec(fullname, path)
        if spec is None or spec.loader is None:
            return None
        orig_exec = spec.loader.exec_module

        def exec_module(module):
            orig_exec(module)
            if fullname == "verl.utils.qat.compressed_tensors":
                try:
                    import sync_opt_hook

                    if sync_opt_hook._INSTALLED:
                        sync_opt_hook._patch_compressed_tensors(module)
                except Exception:
                    pass
            _TARGET_HOOKS[fullname](module)

        spec.loader.exec_module = exec_module
        return spec


def install():
    global _INSTALLED
    if _INSTALLED or not ENABLED:
        return
    _INSTALLED = True
    sys.meta_path.insert(0, _HybridE2EFinder())
    for name, fn in _TARGET_HOOKS.items():
        if name in sys.modules:
            fn(sys.modules[name])
