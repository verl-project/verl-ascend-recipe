"""Use rollout's measured four GEMM tiles inside Actor's physical TP2 attention projection."""

import os
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path

import torch
import torch.distributed as dist
from torch.nn import functional as F

_native_control = ContextVar("hy4_native_o_projection_control", default=False)


@contextmanager
def native_control(enabled):
    token = _native_control.set(enabled)
    try:
        yield
    finally:
        _native_control.reset(token)


class NativeVJP(torch.autograd.Function):
    @staticmethod
    def forward(ctx, native, canonical):
        return canonical

    @staticmethod
    def backward(ctx, grad_output):
        # Both projections are the same linear map. Keep Megatron's own sequence
        # gather, weight gradient accumulation, main_grad hooks and bias handling.
        return grad_output, None


def project(module, x, width=8192):
    from megatron.core import parallel_state

    group = parallel_state.get_tensor_model_parallel_group()
    w = module.weight
    bias = getattr(module, "bias", None)
    world = dist.get_world_size(group)
    if world == 4:
        local_width = width // 2
        if (
            w.shape != (6144, local_width)
            or x.shape[-1] != local_width
            or x.shape[0] % 4
            or w.dtype != torch.bfloat16
            or x.dtype != w.dtype
            or (bias is not None and bias.numel())
        ):
            raise RuntimeError("78L TP4 row projection layout differs")
        with torch.no_grad():
            partial = F.linear(x.contiguous(), w.contiguous())
            recv = torch.empty_like(partial)
            dist.all_to_all_single(recv, partial.contiguous(), group=group)
            p0, p1, p2, p3 = recv.chunk(4, dim=0)
            return ((p0 + p1) + p2) + p3
    if (
        world != 2
        or w.shape != (6144, width)
        or x.shape[-1] != width
        or x.shape[0] % 2
        or w.dtype != torch.bfloat16
        or x.dtype != w.dtype
        or (bias is not None and bias.numel() != 0)
    ):
        raise RuntimeError(
            f"Unexpected HY4 row projection: input={x.shape}/{x.dtype}, "
            f"weight={w.shape}/{w.dtype}, tp={world}, "
            f"bias={None if bias is None else tuple(bias.shape)}"
        )
    with torch.no_grad():
        # Same native BF16 GEMM and add operations as rollout. No logit or score cast.
        tiles = [
            F.linear(part.contiguous(), weight.contiguous())
            for part, weight in zip(x.chunk(2, dim=-1), w.chunk(2, dim=1), strict=True)
        ]
        send = torch.stack(tiles, dim=1)
        recv = torch.empty_like(send)
        dist.all_to_all_single(recv, send, group=group)
        lo, hi = recv.chunk(2, dim=0)
        return ((lo[:, 0] + lo[:, 1]) + hi[:, 0]) + hi[:, 1]


def select_ihc_pre(module):
    if getattr(module, "_hy4_eager_pre_selected", False):
        return
    if not module.use_fused_ihc:
        raise RuntimeError("iHC control expected fused pre in the original configuration")
    module.use_fused_ihc = False
    eager = module.forward

    def forward(x):
        if _native_control.get():
            return module._forward_fused_ihc(x)
        return eager(x)

    module.forward = forward
    module._hy4_eager_pre_selected = True


def install_dense(model):
    if getattr(model, "_hy4_dense_checked", False):
        return
    directory = Path(os.environ["HY4_TOP64_OUT"])
    if (directory / "dense-arithmetic").is_file():
        for layer in model.modules():
            if getattr(layer, "layer_number", None) == 1 and hasattr(layer, "mlp"):
                install(layer.mlp.linear_fc2, kind="dense")
    if (directory / "ihc-eager-pre").is_file():
        for layer in model.modules():
            if hasattr(layer, "hc_attn_pre") and hasattr(layer, "hc_mlp_pre"):
                select_ihc_pre(layer.hc_attn_pre)
                select_ihc_pre(layer.hc_mlp_pre)
                from hy4_ihc_gate_tiles import bind

                bind(layer.hc_attn_pre, rollout=False, announce=getattr(layer, "layer_number", None) == 1)
                bind(layer.hc_mlp_pre, rollout=False)
    if (directory / "fp32-expert-combine").is_file():
        for module in model.modules():
            shared = getattr(module, "shared_experts", None)
            if shared is not None and hasattr(shared, "linear_fc2"):
                if (directory / "shared-fc1-rows").is_file():
                    from hy4_shared_fc1_rows import install_actor

                    install_actor(shared.linear_fc1)
                if getattr(shared.config, "moe_shared_expert_overlap", False):
                    raise RuntimeError("Shared FC2 A/B requires the non-overlapped native projection")
                install(shared.linear_fc2, kind="shared")
    model._hy4_dense_checked = True


def install(module, kind="attention"):
    directory = Path(os.environ["HY4_TOP64_OUT"])
    if not (directory / "projection-arithmetic").is_file():
        return
    if getattr(module, "_hy4_row_installed", False):
        return
    width = {"attention": 8192, "dense": 9216, "shared": 1024}[kind]
    control_kind = "dense" if (directory / "dense-arithmetic").is_file() else "attention"
    if (directory / "ihc-eager-pre").is_file():
        control_kind = "ihc"
    native = module.forward

    shared_default = (directory / "shared-arithmetic").is_file()

    def forward(x, *args, **kwargs):
        if kind == "shared":
            from nine_moe_control import use_shared_tiles

            if not (shared_default or use_shared_tiles()):
                return native(x, *args, **kwargs)
        if _native_control.get() and kind == control_kind:
            return native(x, *args, **kwargs)
        if args or kwargs:
            raise RuntimeError("Unexpected arguments for HY4 row-parallel projection")
        canonical = project(module, x, width)
        if torch.is_grad_enabled() and (x.requires_grad or module.weight.requires_grad):
            original, bias = native(x)
            if original.shape != canonical.shape or original.dtype != canonical.dtype:
                raise RuntimeError("HY4 projection native VJP layout differs")
            return NativeVJP.apply(original, canonical), bias
        return canonical, None

    module.forward = forward
    module._hy4_row_installed = True
