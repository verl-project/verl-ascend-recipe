"""Stage 1 (Outlier & SQNR Profiling) + Stage 2 (Causal Single-Layer Perturbation & Shootout)."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Callable

import torch
import torch.nn as nn
import torch.nn.functional as F

from .model_adapter import ModelTopology, _fused3d_moe_forward, patch_model_quantization
from .quant_ops import QuantSpec, compute_tensor_quant_metrics


@dataclass
class LayerProfile:
    layer_id: int
    layer_type: str
    mlp_kind: str
    # Stage 1 activation & weight outlier metrics
    gu_act_max_over_rms: float = 0.0
    gu_act_kurtosis: float = 0.0
    gu_act_top1_ch: float = 0.0
    gu_act_sqnr_mxfp4: float = 99.0
    gu_act_sqnr_r32_cx: float = 99.0
    gu_w_sqnr_r32_cx: float = 99.0

    dn_act_max_over_rms: float = 0.0
    dn_act_kurtosis: float = 0.0
    dn_act_top1_ch: float = 0.0
    dn_act_sqnr_mxfp4: float = 99.0
    dn_act_sqnr_r32_cx: float = 99.0
    dn_act_sqnr_mxfp8: float = 99.0
    dn_w_sqnr_r32_cx: float = 99.0

    # Stage 2 causal single-layer end-to-end logits perturbation metrics
    kl_fwd_dn_w4a4: float = 0.0
    kl_rev_dn_w4a4: float = 0.0
    flip_dn_w4a4: float = 0.0

    kl_fwd_dn_w4a8: float = 0.0
    kl_rev_dn_w4a8: float = 0.0
    flip_dn_w4a8: float = 0.0

    kl_fwd_gu_w4a4: float = 0.0
    kl_rev_gu_w4a4: float = 0.0
    flip_gu_w4a4: float = 0.0

    kl_fwd_attn_mxfp8: float = 0.0
    kl_rev_attn_mxfp8: float = 0.0

    def to_dict(self) -> dict:
        return self.__dict__.copy()


@dataclass
class RecipeEvalResult:
    name: str
    description: str
    kl_fwd: float
    kl_rev: float
    top1_flip: float
    ppl_ratio: float
    elapsed_sec: float
    down_prec: str
    gate_up_prec: str
    rht_block: int
    use_cx: bool
    down_bf16_layers: list[int] = field(default_factory=list)
    full_fp8_layers: list[int] = field(default_factory=list)

    def to_dict(self) -> dict:
        return self.__dict__.copy()


def _extract_logits(output) -> torch.Tensor:
    if isinstance(output, torch.Tensor):
        return output
    if hasattr(output, "logits"):
        return output.logits
    if isinstance(output, (tuple, list)) and len(output) > 0:
        return output[0]
    raise TypeError(f"Unsupported model forward output type: {type(output)}")


@torch.no_grad()
def _forward_logits_cpu(model: nn.Module, batches: list[torch.Tensor]) -> list[torch.Tensor]:
    """Run forward over calibration batches and cache teacher logits safely on CPU."""
    cached: list[torch.Tensor] = []
    for input_ids in batches:
        out = model(input_ids=input_ids, use_cache=False)
        logits = _extract_logits(out)
        # Keep float32 for smaller vocabs (machine-exact KL); float16 for huge vocabs (>32K) to save RAM
        cache_dtype = torch.float32 if logits.shape[-1] <= 32768 else torch.float16
        l2d = logits[0].detach().to(dtype=cache_dtype, device="cpu")
        cached.append(l2d)
    return cached


@torch.no_grad()
def _eval_kl_against_teacher(
    model: nn.Module,
    batches: list[torch.Tensor],
    teacher_logits_cpu: list[torch.Tensor],
    chunk_tokens: int = 128,
) -> tuple[float, float, float, float]:
    """Compute token-weighted (KL_fwd, KL_rev, Top1Flip, PPL_ratio) vs cached BF16 teacher."""
    sum_kl_fwd = 0.0
    sum_kl_rev = 0.0
    sum_flip = 0.0
    sum_nll_ref = 0.0
    sum_nll_q = 0.0
    total_tok = 0
    total_nll_tok = 0

    for input_ids, ref_cpu in zip(batches, teacher_logits_cpu, strict=False):
        out = model(input_ids=input_ids, use_cache=False)
        q_logits = _extract_logits(out)[0].detach()  # [T, V] on device
        dev = q_logits.device
        T = q_logits.shape[0]
        ids_1d = input_ids[0].to(dev)

        for s in range(0, T, chunk_tokens):
            e = min(T, s + chunk_tokens)
            ref_c = ref_cpu[s:e].to(device=dev, dtype=torch.float32)
            q_c = q_logits[s:e].float()

            log_p = F.log_softmax(ref_c, dim=-1)
            log_q = F.log_softmax(q_c, dim=-1)
            p = log_p.exp()
            q = log_q.exp()

            kl_fwd = (p * (log_p - log_q)).sum(dim=-1)
            kl_rev = (q * (log_q - log_p)).sum(dim=-1)
            flips = (ref_c.argmax(dim=-1) != q_c.argmax(dim=-1)).float()

            sum_kl_fwd += float(kl_fwd.sum().item())
            sum_kl_rev += float(kl_rev.sum().item())
            sum_flip += float(flips.sum().item())
            total_tok += e - s

            # Next-token NLL for PPL ratio
            if e > s + 1 or e < T:
                nxt_end = min(e, T - 1)
                if nxt_end > s:
                    tgt = ids_1d[s + 1 : nxt_end + 1]
                    n_sub = nxt_end - s
                    nll_ref = -log_p[:n_sub].gather(-1, tgt.unsqueeze(-1)).squeeze(-1)
                    nll_q = -log_q[:n_sub].gather(-1, tgt.unsqueeze(-1)).squeeze(-1)
                    sum_nll_ref += float(nll_ref.sum().item())
                    sum_nll_q += float(nll_q.sum().item())
                    total_nll_tok += n_sub

    denom = max(1, total_tok)
    mean_kl_fwd = max(0.0, sum_kl_fwd / denom)
    mean_kl_rev = max(0.0, sum_kl_rev / denom)
    mean_flip = sum_flip / denom
    if total_nll_tok > 0:
        delta_nll = (sum_nll_q - sum_nll_ref) / total_nll_tok
        ppl_ratio = math.exp(min(max(delta_nll, -10.0), 10.0))
    else:
        ppl_ratio = 1.0
    return mean_kl_fwd, mean_kl_rev, mean_flip, ppl_ratio


@torch.no_grad()
def run_stage1_outlier_profile(
    model: nn.Module,
    topology: ModelTopology,
    batches: list[torch.Tensor],
    rht_block: int = 32,
    use_cx: bool = True,
    log_fn: Callable[[str], None] = print,
) -> tuple[list[LayerProfile], list[torch.Tensor]]:
    """Stage 1: Single clean BF16 pass capturing teacher logits + per-layer outlier/SQNR profile."""
    t0 = time.time()
    profiles = [
        LayerProfile(layer_id=layer.layer_id, layer_type=layer.layer_type, mlp_kind=layer.mlp_kind)
        for layer in topology.layers
    ]

    spec_naive = QuantSpec("mxfp4", "mxfp4", rht_block=0, use_cx=False)
    spec_r32_cx = QuantSpec("mxfp4", "mxfp4", rht_block=rht_block, use_cx=use_cx)
    spec_fp8 = QuantSpec("mxfp8", "mxfp8", rht_block=0, use_cx=False)

    # Accumulators per layer (keep max outlier & mean SQNR across batches)
    acc: dict[int, dict[str, list[dict[str, float]]]] = {
        layer.layer_id: {"gu_x": [], "dn_x": [], "gu_x_r": [], "dn_x_r": [], "dn_x_8": []} for layer in topology.layers
    }

    hooks = []
    saved_fused = []

    def _record(lid: int, kind: str, x: torch.Tensor):
        if x.numel() == 0:
            return
        if kind == "gate_up":
            acc[lid]["gu_x"].append(compute_tensor_quant_metrics(x, spec_naive, is_weight=False))
            acc[lid]["gu_x_r"].append(compute_tensor_quant_metrics(x, spec_r32_cx, is_weight=False))
        elif kind == "down":
            acc[lid]["dn_x"].append(compute_tensor_quant_metrics(x, spec_naive, is_weight=False))
            acc[lid]["dn_x_r"].append(compute_tensor_quant_metrics(x, spec_r32_cx, is_weight=False))
            acc[lid]["dn_x_8"].append(compute_tensor_quant_metrics(x, spec_fp8, is_weight=False))

    # Attach lightweight hooks
    for ldesc in topology.layers:
        lid = ldesc.layer_id
        if ldesc.mlp_kind == "moe_fused3d" and ldesc.gate_up_modules:
            exp_mod = ldesc.gate_up_modules[0]
            saved_fused.append((exp_mod, exp_mod.forward))

            def _make_obs_fwd(m, layer_idx):
                def _obs(kind, x_t, _w_t):
                    _record(layer_idx, kind, x_t)

                def _fwd(hidden_states, top_k_index, top_k_weights):
                    return _fused3d_moe_forward(
                        m, hidden_states, top_k_index, top_k_weights, QuantSpec(), QuantSpec(), observer=_obs
                    )

                return _fwd

            exp_mod.forward = _make_obs_fwd(exp_mod, lid)
        else:
            # For standard MoE list or Dense MLP, hook first/all down & gate_up modules (aggregate per batch)
            def _make_pre_hook(layer_idx: int, kind: str):
                def _hook(_mod, inp):
                    if not inp or not isinstance(inp[0], torch.Tensor) or inp[0].numel() == 0:
                        return
                    x = inp[0].detach().reshape(-1, inp[0].shape[-1])
                    # Subsample per expert hit to keep memory tiny
                    if x.shape[0] > 256:
                        x = x[:256]
                    _record(layer_idx, kind, x)

                return _hook

            # For moe_list (many experts), hook up to 16 evenly spaced experts + all if dense
            gu_targets = (
                ldesc.gate_up_modules
                if len(ldesc.gate_up_modules) <= 16
                else ldesc.gate_up_modules[:: max(1, len(ldesc.gate_up_modules) // 16)]
            )
            dn_targets = (
                ldesc.down_modules
                if len(ldesc.down_modules) <= 16
                else ldesc.down_modules[:: max(1, len(ldesc.down_modules) // 16)]
            )
            for m in gu_targets:
                hooks.append(m.register_forward_pre_hook(_make_pre_hook(lid, "gate_up")))
            for m in dn_targets:
                hooks.append(m.register_forward_pre_hook(_make_pre_hook(lid, "down")))

    try:
        teacher_logits = _forward_logits_cpu(model, batches)
    finally:
        for h in hooks:
            h.remove()
        for m, orig in reversed(saved_fused):
            m.forward = orig

    # Aggregate Stage 1 activation stats + weight SQNR per layer
    for ldesc, prof in zip(topology.layers, profiles, strict=False):
        lid = ldesc.layer_id
        if acc[lid]["gu_x"]:
            prof.gu_act_max_over_rms = max(m["max_over_rms"] for m in acc[lid]["gu_x"])
            prof.gu_act_kurtosis = sum(m["kurtosis"] for m in acc[lid]["gu_x"]) / len(acc[lid]["gu_x"])
            prof.gu_act_top1_ch = max(m["top1_ch_ratio"] for m in acc[lid]["gu_x"])
            prof.gu_act_sqnr_mxfp4 = sum(m["sqnr_db"] for m in acc[lid]["gu_x"]) / len(acc[lid]["gu_x"])
            prof.gu_act_sqnr_r32_cx = sum(m["sqnr_db"] for m in acc[lid]["gu_x_r"]) / len(acc[lid]["gu_x_r"])
        if acc[lid]["dn_x"]:
            prof.dn_act_max_over_rms = max(m["max_over_rms"] for m in acc[lid]["dn_x"])
            prof.dn_act_kurtosis = sum(m["kurtosis"] for m in acc[lid]["dn_x"]) / len(acc[lid]["dn_x"])
            prof.dn_act_top1_ch = max(m["top1_ch_ratio"] for m in acc[lid]["dn_x"])
            prof.dn_act_sqnr_mxfp4 = sum(m["sqnr_db"] for m in acc[lid]["dn_x"]) / len(acc[lid]["dn_x"])
            prof.dn_act_sqnr_r32_cx = sum(m["sqnr_db"] for m in acc[lid]["dn_x_r"]) / len(acc[lid]["dn_x_r"])
            prof.dn_act_sqnr_mxfp8 = sum(m["sqnr_db"] for m in acc[lid]["dn_x_8"]) / len(acc[lid]["dn_x_8"])

        # Sample weight quantization SQNR
        if ldesc.mlp_kind == "moe_fused3d" and ldesc.gate_up_modules:
            em = ldesc.gate_up_modules[0]
            prof.gu_w_sqnr_r32_cx = compute_tensor_quant_metrics(
                em.gate_up_proj[: min(8, em.gate_up_proj.shape[0])], spec_r32_cx, is_weight=True
            )["sqnr_db"]
            prof.dn_w_sqnr_r32_cx = compute_tensor_quant_metrics(
                em.down_proj[: min(8, em.down_proj.shape[0])], spec_r32_cx, is_weight=True
            )["sqnr_db"]
        else:
            if ldesc.gate_up_modules:
                w_sample = ldesc.gate_up_modules[0].weight
                prof.gu_w_sqnr_r32_cx = compute_tensor_quant_metrics(w_sample, spec_r32_cx, is_weight=True)["sqnr_db"]
            if ldesc.down_modules:
                w_sample = ldesc.down_modules[0].weight
                prof.dn_w_sqnr_r32_cx = compute_tensor_quant_metrics(w_sample, spec_r32_cx, is_weight=True)["sqnr_db"]

    log_fn(f"[Stage 1] Completed BF16 teacher + {len(profiles)}-layer outlier/SQNR profile in {time.time() - t0:.1f}s")
    return profiles, teacher_logits


@torch.no_grad()
def run_stage2_causal_perturbation(
    model: nn.Module,
    topology: ModelTopology,
    batches: list[torch.Tensor],
    teacher_logits: list[torch.Tensor],
    profiles: list[LayerProfile],
    rht_block: int = 32,
    use_cx: bool = True,
    probe_down_w4a8: bool = True,
    probe_gate_up: bool = True,
    probe_attn_mxfp8: bool = False,
    log_fn: Callable[[str], None] = print,
) -> list[LayerProfile]:
    """Stage 2: Causal isolated single-layer quantization perturbation against BF16 teacher logits."""
    t0 = time.time()
    spec_w4a4 = QuantSpec("mxfp4", "mxfp4", rht_block=rht_block, use_cx=use_cx)
    spec_w4a8 = QuantSpec("mxfp4", "mxfp8", rht_block=rht_block, use_cx=use_cx)
    spec_fp8 = QuantSpec("mxfp8", "mxfp8", rht_block=0, use_cx=False)

    n = len(topology.layers)
    for idx, (ldesc, prof) in enumerate(zip(topology.layers, profiles, strict=False)):
        tl = time.time()
        # 1. Isolate down_proj under W4A4 + RHT + CX (strongest stress test for down_proj)
        with patch_model_quantization(topology, {ldesc.layer_id: {"down": spec_w4a4}}):
            kf, kr, fl, _ = _eval_kl_against_teacher(model, batches, teacher_logits)
            prof.kl_fwd_dn_w4a4, prof.kl_rev_dn_w4a4, prof.flip_dn_w4a4 = kf, kr, fl

        # 2. Isolate down_proj under W4A8 + RHT + CX (tests H3-v2 down_proj sensitivity)
        if probe_down_w4a8:
            with patch_model_quantization(topology, {ldesc.layer_id: {"down": spec_w4a8}}):
                kf, kr, fl, _ = _eval_kl_against_teacher(model, batches, teacher_logits)
                prof.kl_fwd_dn_w4a8, prof.kl_rev_dn_w4a8, prof.flip_dn_w4a8 = kf, kr, fl

        # 3. Isolate gate_up_proj under W4A4 + RHT + CX
        if probe_gate_up:
            with patch_model_quantization(topology, {ldesc.layer_id: {"gate_up": spec_w4a4}}):
                kf, kr, fl, _ = _eval_kl_against_teacher(model, batches, teacher_logits)
                prof.kl_fwd_gu_w4a4, prof.kl_rev_gu_w4a4, prof.flip_gu_w4a4 = kf, kr, fl

        # 4. Optional Attention/GDN MXFP8 sensitivity probe
        if probe_attn_mxfp8 and ldesc.attn_linear_modules:
            with patch_model_quantization(topology, {ldesc.layer_id: {"attn": spec_fp8}}):
                kf, kr, _, _ = _eval_kl_against_teacher(model, batches, teacher_logits)
                prof.kl_fwd_attn_mxfp8, prof.kl_rev_attn_mxfp8 = kf, kr

        log_fn(
            f"[Stage 2] L{ldesc.layer_id:02d}/{n - 1:02d} ({ldesc.layer_type:11s}) | "
            f"DN_W4A4 KL={prof.kl_rev_dn_w4a4:.5f} | DN_W4A8 KL={prof.kl_rev_dn_w4a8:.5f} | "
            f"GU_W4A4 KL={prof.kl_rev_gu_w4a4:.5f} | "
            f"DN_Outlier={prof.dn_act_max_over_rms:5.1f}x ({time.time() - tl:.1f}s)"
        )

    log_fn(f"[Stage 2] Finished {n}-layer causal perturbation sweep in {time.time() - t0:.1f}s")
    return profiles


@torch.no_grad()
def run_recipe_shootout(
    model: nn.Module,
    topology: ModelTopology,
    batches: list[torch.Tensor],
    teacher_logits: list[torch.Tensor],
    down_bf16_layers: list[int],
    full_fp8_layers: list[int],
    rht_block: int = 32,
    use_cx: bool = True,
    log_fn: Callable[[str], None] = print,
) -> list[RecipeEvalResult]:
    """Run whole-model end-to-end KL shootout across candidate recipes using auto-selected fallback layers."""
    bf16_set = set(down_bf16_layers)
    fp8_set = set(full_fp8_layers)

    def _build_policy(gu_spec: QuantSpec, dn_spec: QuantSpec, use_fb: bool) -> dict[int, dict[str, QuantSpec]]:
        pol: dict[int, dict[str, QuantSpec]] = {}
        fp8_s = QuantSpec("mxfp8", "mxfp8", rht_block=0, use_cx=False)
        bf16_s = QuantSpec("bf16", "bf16")
        for layer in topology.layers:
            lid = layer.layer_id
            if use_fb and lid in fp8_set:
                pol[lid] = {"gate_up": fp8_s, "down": fp8_s}
            else:
                pol[lid] = {
                    "gate_up": gu_spec,
                    "down": bf16_s if (use_fb and lid in bf16_set) else dn_spec,
                }
        return pol

    candidates = [
        (
            "Naive_MXFP4_NoRHT_NoCX",
            "Baseline W4A4 (RHT=0, No CX, 0 fallback)",
            QuantSpec("mxfp4", "mxfp4", rht_block=0, use_cx=False),
            QuantSpec("mxfp4", "mxfp4", rht_block=0, use_cx=False),
            False,
            "mxfp4",
            "mxfp4",
            0,
            False,
        ),
        (
            "Full_W4A4_RHT_CX_0FB",
            f"All-layer W4A4 + RHT={rht_block} + CX (0 fallback)",
            QuantSpec("mxfp4", "mxfp4", rht_block=rht_block, use_cx=use_cx),
            QuantSpec("mxfp4", "mxfp4", rht_block=rht_block, use_cx=use_cx),
            False,
            "mxfp4",
            "mxfp4",
            rht_block,
            use_cx,
        ),
        (
            "W4A4_AutoFallback",
            f"W4A4 + RHT={rht_block} + CX + Auto BF16 down_proj {down_bf16_layers}",
            QuantSpec("mxfp4", "mxfp4", rht_block=rht_block, use_cx=use_cx),
            QuantSpec("mxfp4", "mxfp4", rht_block=rht_block, use_cx=use_cx),
            True,
            "mxfp4",
            "mxfp4",
            rht_block,
            use_cx,
        ),
        (
            "Auto_H3v2_W4A8Down",
            f"H3-v2: GU=MXFP4+RHT={rht_block}+CX, DN=W4A8+RHT={rht_block}+CX, BF16={down_bf16_layers}",
            QuantSpec("mxfp4", "mxfp4", rht_block=rht_block, use_cx=use_cx),
            QuantSpec("mxfp4", "mxfp8", rht_block=rht_block, use_cx=use_cx),
            True,
            "w4a8",
            "mxfp4",
            rht_block,
            use_cx,
        ),
        (
            "Auto_H2v2_MXFP8Down",
            f"H2-v2: GU=MXFP4+RHT={rht_block}+CX, DN=MXFP8, BF16={down_bf16_layers}",
            QuantSpec("mxfp4", "mxfp4", rht_block=rht_block, use_cx=use_cx),
            QuantSpec("mxfp8", "mxfp8", rht_block=0, use_cx=False),
            True,
            "mxfp8",
            "mxfp4",
            rht_block,
            use_cx,
        ),
        (
            "All_MXFP8_Floor",
            "Reference lower bound: all MLP/MoE in MXFP8",
            QuantSpec("mxfp8", "mxfp8", rht_block=0, use_cx=False),
            QuantSpec("mxfp8", "mxfp8", rht_block=0, use_cx=False),
            False,
            "mxfp8",
            "mxfp8",
            0,
            False,
        ),
    ]

    results: list[RecipeEvalResult] = []
    for name, desc, gu_s, dn_s, use_fb, dn_p, gu_p, rht_b, cx_f in candidates:
        t0 = time.time()
        pol = _build_policy(gu_s, dn_s, use_fb)
        with patch_model_quantization(topology, pol):
            kf, kr, fl, ppl_r = _eval_kl_against_teacher(model, batches, teacher_logits)
        dt = time.time() - t0
        res = RecipeEvalResult(
            name=name,
            description=desc,
            kl_fwd=kf,
            kl_rev=kr,
            top1_flip=fl,
            ppl_ratio=ppl_r,
            elapsed_sec=dt,
            down_prec=dn_p,
            gate_up_prec=gu_p,
            rht_block=rht_b,
            use_cx=cx_f,
            down_bf16_layers=list(down_bf16_layers) if use_fb else [],
            full_fp8_layers=list(full_fp8_layers) if use_fb else [],
        )
        results.append(res)
        log_fn(
            f"[Shootout] {name:24s} | KL_fwd={kf:.5f} | KL_rev={kr:.5f} | "
            f"Top1Flip={fl * 100:5.2f}% | PPL_ratio={ppl_r:.4f} ({dt:.1f}s)"
        )
    return results
