"""Model-agnostic Transformer / MoE / Hybrid-GDN architecture introspector & patcher.

Automatically discovers layers and categorizes linear / MoE projections across:
  - Dense Transformers (Llama, Qwen2/2.5/3 Dense, Mistral, Gemma)
  - Standard HF MoE (Qwen3-30B-A3B, Mixtral, DeepSeek-V2/V3/R1)
  - Fused-3D HF MoE + Hybrid GDN/Attn (Qwen3.5-35B-A3B, transformers >= 4.57)
  - Multimodal VLMs wrapping a text backbone (e.g., Qwen3_5MoeForConditionalGeneration)
"""

from __future__ import annotations

import contextlib
import functools
from dataclasses import dataclass, field
from typing import Callable, Iterator, Optional

import torch
import torch.nn as nn

from .quant_ops import QuantSpec, simulated_linear


@dataclass
class LayerDescriptor:
    layer_id: int
    module: nn.Module
    layer_type: str  # "full_attn" | "linear_attn" | "hybrid" | "unknown"
    mlp_kind: str  # "dense" | "moe_list" | "moe_fused3d" | "unknown"
    mlp_module: Optional[nn.Module] = None
    gate_up_modules: list[nn.Module] = field(default_factory=list)
    down_modules: list[nn.Module] = field(default_factory=list)
    attn_linear_modules: list[tuple[str, nn.Module]] = field(default_factory=list)
    shared_modules: list[tuple[str, nn.Module]] = field(default_factory=list)
    num_experts: int = 0


@dataclass
class ModelTopology:
    model_name: str
    arch_class: str
    num_layers: int
    is_moe: bool
    num_experts: int
    num_experts_per_tok: int
    hidden_size: int
    layers: list[LayerDescriptor]

    def summary_dict(self) -> dict:
        return {
            "model_name": self.model_name,
            "arch_class": self.arch_class,
            "num_layers": self.num_layers,
            "is_moe": self.is_moe,
            "num_experts": self.num_experts,
            "num_experts_per_tok": self.num_experts_per_tok,
            "hidden_size": self.hidden_size,
            "layer_types": [layer.layer_type for layer in self.layers],
            "mlp_kinds": sorted({layer.mlp_kind for layer in self.layers}),
        }


def find_decoder_layers(model: nn.Module) -> nn.ModuleList:
    """Locate the main Transformer block ModuleList across HF model wrappers."""
    candidates = [
        ("model", "language_model", "layers"),
        ("language_model", "model", "layers"),
        ("language_model", "layers"),
        ("model", "layers"),
        ("transformer", "h"),
        ("gpt_neox", "layers"),
        ("layers",),
    ]
    for path in candidates:
        cur = model
        ok = True
        for attr in path:
            if hasattr(cur, attr):
                cur = getattr(cur, attr)
            else:
                ok = False
                break
        if ok and isinstance(cur, (nn.ModuleList, list)) and len(cur) > 0:
            return cur
    # Fallback: largest nn.ModuleList in model
    best = None
    for _, mod in model.named_modules():
        if isinstance(mod, nn.ModuleList) and len(mod) >= 4:
            if best is None or len(mod) > len(best):
                best = mod
    if best is None:
        raise RuntimeError(f"Could not locate Transformer layers in {type(model).__name__}")
    return best


def _detect_layer_type(layer: nn.Module, idx: int, cfg) -> str:
    # Check explicit HF config.layer_types first (e.g., Qwen3.5)
    text_cfg = getattr(cfg, "text_config", cfg)
    layer_types = getattr(text_cfg, "layer_types", None)
    if layer_types and idx < len(layer_types):
        lt = str(layer_types[idx]).lower()
        if "linear" in lt or "gdn" in lt or "mamba" in lt or "delta" in lt:
            return "linear_attn"
        if "full" in lt or "attn" in lt:
            return "full_attn"
    if hasattr(layer, "linear_attn") or hasattr(layer, "mamba") or hasattr(layer, "gdn"):
        return "linear_attn"
    if hasattr(layer, "self_attn") or hasattr(layer, "attn"):
        return "full_attn"
    return "unknown"


def introspect_model(model: nn.Module, model_name: str = "") -> ModelTopology:
    """Inspect any HF Transformer / MoE / Hybrid model into a uniform ModelTopology."""
    cfg = getattr(model, "config", None)
    text_cfg = getattr(cfg, "text_config", cfg) if cfg is not None else None
    layers_ml = find_decoder_layers(model)

    layer_descs: list[LayerDescriptor] = []
    max_experts = 0

    for idx, layer in enumerate(layers_ml):
        ltype = _detect_layer_type(layer, idx, cfg)
        mlp = (
            getattr(layer, "mlp", None)
            or getattr(layer, "block_sparse_moe", None)
            or getattr(layer, "feed_forward", None)
        )

        mlp_kind = "unknown"
        gu_mods: list[nn.Module] = []
        dn_mods: list[nn.Module] = []
        sh_mods: list[tuple[str, nn.Module]] = []
        attn_mods: list[tuple[str, nn.Module]] = []
        n_exp = 0

        # Attention / GDN projections
        for attn_attr in ("self_attn", "linear_attn", "attn"):
            am = getattr(layer, attn_attr, None)
            if am is not None:
                for pname, sub in am.named_modules():
                    if isinstance(sub, nn.Linear):
                        attn_mods.append((f"{attn_attr}.{pname}", sub))

        # MLP / MoE projections
        if mlp is not None:
            experts = getattr(mlp, "experts", None)
            if isinstance(experts, nn.ModuleList) and len(experts) > 0:
                mlp_kind = "moe_list"
                n_exp = len(experts)
                for exp in experts:
                    for gattr in ("gate_proj", "up_proj", "gate_up_proj", "w1", "w3"):
                        m = getattr(exp, gattr, None)
                        if isinstance(m, nn.Linear):
                            gu_mods.append(m)
                    for dattr in ("down_proj", "w2"):
                        m = getattr(exp, dattr, None)
                        if isinstance(m, nn.Linear):
                            dn_mods.append(m)
            elif experts is not None and (hasattr(experts, "gate_up_proj") or hasattr(experts, "down_proj")):
                # Fused 3D-parameter MoE (e.g., Qwen3.5-35B-A3B in transformers 4.57)
                mlp_kind = "moe_fused3d"
                gu_p = getattr(experts, "gate_up_proj", None)
                if gu_p is not None and hasattr(gu_p, "shape"):
                    n_exp = int(gu_p.shape[0])
                elif hasattr(experts, "num_experts"):
                    n_exp = int(experts.num_experts)
                gu_mods.append(experts)
                dn_mods.append(experts)
            else:
                # Dense MLP
                mlp_kind = "dense"
                for gattr in ("gate_proj", "up_proj", "gate_up_proj", "w1", "w3", "fc1"):
                    m = getattr(mlp, gattr, None)
                    if isinstance(m, nn.Linear):
                        gu_mods.append(m)
                for dattr in ("down_proj", "w2", "fc2"):
                    m = getattr(mlp, dattr, None)
                    if isinstance(m, nn.Linear):
                        dn_mods.append(m)

            # Shared expert(s)
            for sattr in ("shared_expert", "shared_experts"):
                sm = getattr(mlp, sattr, None)
                if sm is not None:
                    for pname, sub in sm.named_modules():
                        if isinstance(sub, nn.Linear):
                            sh_mods.append((f"{sattr}.{pname}", sub))

        max_experts = max(max_experts, n_exp)
        layer_descs.append(
            LayerDescriptor(
                layer_id=idx,
                module=layer,
                layer_type=ltype,
                mlp_kind=mlp_kind,
                mlp_module=mlp,
                gate_up_modules=gu_mods,
                down_modules=dn_mods,
                attn_linear_modules=attn_mods,
                shared_modules=sh_mods,
                num_experts=n_exp,
            )
        )

    return ModelTopology(
        model_name=model_name or getattr(cfg, "_name_or_path", type(model).__name__),
        arch_class=type(model).__name__,
        num_layers=len(layer_descs),
        is_moe=max_experts > 0,
        num_experts=max_experts,
        num_experts_per_tok=int(getattr(text_cfg, "num_experts_per_tok", getattr(text_cfg, "top_k", 0)) or 0),
        hidden_size=int(getattr(text_cfg, "hidden_size", 0) or 0),
        layers=layer_descs,
    )


def _fused3d_moe_forward(
    mod: nn.Module,
    hidden_states: torch.Tensor,
    top_k_index: torch.Tensor,
    top_k_weights: torch.Tensor,
    gu_spec: QuantSpec,
    dn_spec: QuantSpec,
    observer: Optional[Callable[[str, torch.Tensor, torch.Tensor], None]] = None,
) -> torch.Tensor:
    """Universal quantized forward for fused 3D-parameter MoE experts (e.g., Qwen3.5)."""
    final_hidden_states = torch.zeros_like(hidden_states)
    num_experts = int(mod.gate_up_proj.shape[0])
    with torch.no_grad():
        expert_mask = torch.nn.functional.one_hot(top_k_index, num_classes=num_experts).permute(2, 1, 0)
        expert_hit = torch.greater(expert_mask.sum(dim=(-1, -2)), 0).nonzero()

    act_fn = getattr(mod, "act_fn", torch.nn.functional.silu)
    obs_gu_x = []
    obs_dn_x = []

    for expert_idx in expert_hit:
        e = int(expert_idx[0].item())
        top_x, token_idx = torch.where(expert_mask[e])
        curr = hidden_states[token_idx]
        w_gu = mod.gate_up_proj[e]
        w_dn = mod.down_proj[e]

        if observer is not None:
            obs_gu_x.append(curr.detach())

        # Handle both [2*I, H] and [H, 2*I] layouts safely
        if w_gu.shape[-1] == curr.shape[-1]:
            gu_out = simulated_linear(curr, w_gu, None, gu_spec)
        else:
            gu_out = simulated_linear(curr, w_gu.t().contiguous(), None, gu_spec)

        gate, up = gu_out.chunk(2, dim=-1)
        mid = act_fn(gate) * up

        if observer is not None:
            obs_dn_x.append(mid.detach())

        if w_dn.shape[-1] == mid.shape[-1]:
            dn_out = simulated_linear(mid, w_dn, None, dn_spec)
        else:
            dn_out = simulated_linear(mid, w_dn.t().contiguous(), None, dn_spec)

        weighted = dn_out * top_k_weights[token_idx, top_x, None]
        final_hidden_states.index_add_(0, token_idx, weighted.to(final_hidden_states.dtype))

    if observer is not None:
        if obs_gu_x:
            observer("gate_up", torch.cat(obs_gu_x, dim=0), mod.gate_up_proj[0].detach())
        if obs_dn_x:
            observer("down", torch.cat(obs_dn_x, dim=0), mod.down_proj[0].detach())

    return final_hidden_states


@contextlib.contextmanager
def patch_model_quantization(
    topology: ModelTopology,
    layer_policies: dict[int, dict[str, QuantSpec]],
) -> Iterator[None]:
    """Context manager that temporarily injects hardware-true quantization into chosen layers/projections.

    layer_policies[layer_id] may contain keys: "gate_up", "down", "attn", "shared".
    Restores every patched module cleanly on exit.
    """
    saved: list[tuple[nn.Module, str, object]] = []

    try:
        for ldesc in topology.layers:
            pol = layer_policies.get(ldesc.layer_id)
            if not pol:
                continue

            gu_spec = pol.get("gate_up", QuantSpec())
            dn_spec = pol.get("down", QuantSpec())
            attn_spec = pol.get("attn", QuantSpec())
            sh_spec = pol.get("shared", QuantSpec())

            # 1. Routed MoE or Dense MLP
            if ldesc.mlp_kind == "moe_fused3d" and (not gu_spec.is_noop or not dn_spec.is_noop):
                exp_mod = ldesc.gate_up_modules[0]
                saved.append((exp_mod, "forward", exp_mod.forward))

                def _make_fused_fwd(m, gs, ds):
                    def _fwd(hidden_states, top_k_index, top_k_weights):
                        return _fused3d_moe_forward(m, hidden_states, top_k_index, top_k_weights, gs, ds)

                    return _fwd

                exp_mod.forward = _make_fused_fwd(exp_mod, gu_spec, dn_spec)
            else:
                if not gu_spec.is_noop:
                    for mod in ldesc.gate_up_modules:
                        saved.append((mod, "forward", mod.forward))
                        mod.forward = functools.partial(
                            lambda m, sp, x: simulated_linear(x, m.weight, m.bias, sp), mod, gu_spec
                        )
                if not dn_spec.is_noop:
                    for mod in ldesc.down_modules:
                        saved.append((mod, "forward", mod.forward))
                        mod.forward = functools.partial(
                            lambda m, sp, x: simulated_linear(x, m.weight, m.bias, sp), mod, dn_spec
                        )

            # 2. Optional Attention / GDN linear projections
            if not attn_spec.is_noop:
                for _, mod in ldesc.attn_linear_modules:
                    saved.append((mod, "forward", mod.forward))
                    mod.forward = functools.partial(
                        lambda m, sp, x: simulated_linear(x, m.weight, m.bias, sp), mod, attn_spec
                    )

            # 3. Optional Shared Expert projections
            if not sh_spec.is_noop:
                for _, mod in ldesc.shared_modules:
                    saved.append((mod, "forward", mod.forward))
                    mod.forward = functools.partial(
                        lambda m, sp, x: simulated_linear(x, m.weight, m.bias, sp), mod, sh_spec
                    )

        yield
    finally:
        for mod, attr, orig in reversed(saved):
            setattr(mod, attr, orig)
