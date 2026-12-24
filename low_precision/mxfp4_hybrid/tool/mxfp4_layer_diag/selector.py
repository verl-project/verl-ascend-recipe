"""Principled automatic fallback-layer & quantization recipe recommender.

Combines:
  1. Causal single-layer end-to-end Logits KL (primary ground-truth signal),
  2. Activation outlier severity (max/RMS & SQNR drop entering down_proj),
using robust median + MAD (Median Absolute Deviation) thresholding to pinpoint
sensitive fallback layers without any hardcoded layer indices or model assumptions.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from statistics import median
from typing import Optional

from .profiler import LayerProfile, RecipeEvalResult


@dataclass
class SelectionConfig:
    mad_k_down: float = 2.5  # Robust z-score threshold for down_proj BF16 fallback
    min_ratio_median_down: float = 1.8  # Layer KL must also be >= 1.8x median to avoid noise
    mad_k_gate_up: float = 3.5  # Stricter threshold for full-layer MXFP8 fallback
    min_ratio_median_gu: float = 2.5
    max_fallback_ratio: float = 0.125  # Cap BF16 fallback at <= 12.5% of layers (e.g. <=5/40, <=6/48)
    outlier_mad_k: float = 3.0  # Secondary SwiGLU outlier spike detector (catches long-ctx bombs)
    rht_block: int = 32
    use_cx: bool = True


@dataclass
class LayerDecision:
    layer_id: int
    layer_type: str
    down_score: float
    down_z_mad: float
    down_ratio_med: float
    outlier_z_mad: float
    gu_z_mad: float
    action: str  # "BF16_DOWN_FALLBACK" | "FULL_FP8_FALLBACK" | "QUANTIZE"
    reasons: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return self.__dict__.copy()


@dataclass
class DiagnosisRecommendation:
    down_bf16_layers: list[int]
    full_fp8_layers: list[int]
    recommended_recipe: str  # "H2-v2" | "H3-v2" | "W4A4-Protected"
    recommended_down_prec: str  # "mxfp8" | "w4a8" | "mxfp4"
    recommended_gate_up_prec: str  # "mxfp4"
    rht_block: int
    use_cx: bool
    layer_decisions: list[LayerDecision]
    rationale: list[str]
    env_exports: dict[str, str]

    def to_dict(self) -> dict:
        return {
            "down_bf16_layers": self.down_bf16_layers,
            "full_fp8_layers": self.full_fp8_layers,
            "recommended_recipe": self.recommended_recipe,
            "recommended_down_prec": self.recommended_down_prec,
            "recommended_gate_up_prec": self.recommended_gate_up_prec,
            "rht_block": self.rht_block,
            "use_cx": self.use_cx,
            "rationale": self.rationale,
            "env_exports": self.env_exports,
            "layer_decisions": [d.to_dict() for d in self.layer_decisions],
        }


def _robust_stats(values: list[float]) -> tuple[float, float]:
    """Return (median, sigma_mad = 1.4826 * MAD) with safe non-zero floor."""
    if not values:
        return 0.0, 1e-12
    med = float(median(values))
    abs_devs = [abs(v - med) for v in values]
    mad = float(median(abs_devs))
    sigma = max(1.4826 * mad, abs(med) * 0.12, 1e-9)
    return med, sigma


def select_fallback_layers(
    profiles: list[LayerProfile],
    cfg: Optional[SelectionConfig] = None,
) -> tuple[list[int], list[int], list[LayerDecision], list[str]]:
    """Select DOWN_BF16_LAYERS and FULL_FP8_LAYERS from Stage 1 + Stage 2 profiles."""
    cfg = cfg or SelectionConfig()
    n = len(profiles)
    if n == 0:
        return [], [], [], ["No layers found."]

    has_causal_dn_w4a4 = max(p.kl_rev_dn_w4a4 for p in profiles) >= 1e-6
    has_causal_dn_w4a8 = max(p.kl_rev_dn_w4a8 for p in profiles) >= 1e-6
    has_causal_gu = max(p.kl_rev_gu_w4a4 for p in profiles) >= 1e-6

    # Primary down_proj sensitivity signal:
    # Blend W4A4 causal KL + W4A8 causal KL (if both available) so layers that blow up under BOTH
    # 4-bit activation and 8-bit activation rank strictly at the top!
    if has_causal_dn_w4a4 and has_causal_dn_w4a8:
        m4, _ = _robust_stats([p.kl_rev_dn_w4a4 for p in profiles])
        m8, _ = _robust_stats([p.kl_rev_dn_w4a8 for p in profiles])
        dn_scores = [
            0.55 * (p.kl_rev_dn_w4a4 / max(m4, 1e-9)) + 0.45 * (p.kl_rev_dn_w4a8 / max(m8, 1e-9)) for p in profiles
        ]
        signal_desc = "causal_kl(0.55*DN_W4A4 + 0.45*DN_W4A8)"
    elif has_causal_dn_w4a4:
        dn_scores = [p.kl_rev_dn_w4a4 for p in profiles]
        signal_desc = "causal_kl(DN_W4A4)"
    else:
        # Stage-1 fast-only fallback: combine activation outlier ratio & inverse SQNR
        dn_scores = [p.dn_act_max_over_rms * (1.0 + max(0.0, 20.0 - p.dn_act_sqnr_r32_cx) / 10.0) for p in profiles]
        signal_desc = "stage1_outlier_sqnr(DN)"

    dn_med, dn_sig = _robust_stats(dn_scores)

    # Secondary outlier spike signal (SwiGLU output entering down_proj)
    out_scores = [p.dn_act_max_over_rms for p in profiles]
    out_med, out_sig = _robust_stats(out_scores)

    # gate_up causal KL signal (for FULL_FP8_LAYERS)
    gu_scores = [p.kl_rev_gu_w4a4 for p in profiles] if has_causal_gu else [p.gu_act_max_over_rms for p in profiles]
    gu_med, gu_sig = _robust_stats(gu_scores)

    max_fb = max(1, int(math.ceil(cfg.max_fallback_ratio * n)))

    decisions: list[LayerDecision] = []
    dn_candidates: list[tuple[float, int]] = []
    gu_candidates: list[tuple[float, int]] = []

    for p, ds, os_, gs in zip(profiles, dn_scores, out_scores, gu_scores, strict=False):
        z_dn = (ds - dn_med) / dn_sig
        r_dn = ds / max(dn_med, 1e-9)
        z_out = (os_ - out_med) / out_sig
        r_out = os_ / max(out_med, 1e-9)
        z_gu = (gs - gu_med) / gu_sig
        r_gu = gs / max(gu_med, 1e-9)

        reasons: list[str] = []
        flag_dn = False
        flag_gu = False

        if z_dn >= cfg.mad_k_down and r_dn >= cfg.min_ratio_median_down:
            flag_dn = True
            reasons.append(f"down_proj KL spike ({r_dn:.2f}x median, z_MAD={z_dn:.1f})")

        if z_out >= cfg.outlier_mad_k and r_out >= 2.0 and r_dn >= 1.25:
            flag_dn = True
            reasons.append(f"SwiGLU activation outlier ({os_:.1f}x RMS, {r_out:.2f}x median)")

        if has_causal_gu and z_gu >= cfg.mad_k_gate_up and r_gu >= cfg.min_ratio_median_gu:
            flag_gu = True
            reasons.append(f"gate_up KL spike ({r_gu:.2f}x median, z_MAD={z_gu:.1f})")

        if flag_dn:
            # Priority combines causal KL z-score + outlier z-score
            dn_candidates.append((z_dn + 0.35 * max(0.0, z_out), p.layer_id))
        if flag_gu:
            gu_candidates.append((z_gu, p.layer_id))

        decisions.append(
            LayerDecision(
                layer_id=p.layer_id,
                layer_type=p.layer_type,
                down_score=ds,
                down_z_mad=z_dn,
                down_ratio_med=r_dn,
                outlier_z_mad=z_out,
                gu_z_mad=z_gu,
                action="QUANTIZE",
                reasons=reasons,
            )
        )

    # Cap fallback counts to preserve >= 87.5% low-bit coverage
    dn_candidates.sort(key=lambda x: x[0], reverse=True)
    selected_dn = sorted(lid for _, lid in dn_candidates[:max_fb])

    gu_candidates.sort(key=lambda x: x[0], reverse=True)
    max_gu_fb = max(1, max_fb // 2)
    selected_gu = sorted(lid for _, lid in gu_candidates[:max_gu_fb] if lid not in selected_dn)

    dn_set = set(selected_dn)
    gu_set = set(selected_gu)
    for dec in decisions:
        if dec.layer_id in gu_set:
            dec.action = "FULL_FP8_FALLBACK"
        elif dec.layer_id in dn_set:
            dec.action = "BF16_DOWN_FALLBACK"
        elif dec.reasons:
            dec.reasons.append(f"(below top-{max_fb} budget cap)")

    rationale = [
        (
            f"Detection signal: {signal_desc} across {n} layers "
            f"(budget cap <= {max_fb} layers = {cfg.max_fallback_ratio * 100:.1f}%)."
        ),
        (
            f"Selected DOWN_BF16_LAYERS = {selected_dn} "
            f"({len(selected_dn)}/{n} layers, {len(selected_dn) / n * 100:.1f}%)."
        ),
        f"Selected FULL_FP8_LAYERS  = {selected_gu} ({len(selected_gu)}/{n} layers).",
    ]
    return selected_dn, selected_gu, decisions, rationale


def build_recommendation(
    profiles: list[LayerProfile],
    shootout: list[RecipeEvalResult],
    down_bf16_layers: list[int],
    full_fp8_layers: list[int],
    decisions: list[LayerDecision],
    rationale: list[str],
    rht_block: int = 32,
    use_cx: bool = True,
) -> DiagnosisRecommendation:
    """Choose the best production recipe (H2-v2 vs H3-v2 vs W4A4-Protected) and emit env vars."""
    by_name = {r.name: r for r in shootout}
    rec_recipe = "H2-v2"
    rec_down = "mxfp8"

    r_w4 = by_name.get("W4A4_AutoFallback")
    r_h3 = by_name.get("Auto_H3v2_W4A8Down")
    r_h2 = by_name.get("Auto_H2v2_MXFP8Down")
    r_naive = by_name.get("Naive_MXFP4_NoRHT_NoCX")
    r_0fb = by_name.get("Full_W4A4_RHT_CX_0FB")

    out_rationale = list(rationale)
    if r_naive and r_h2:
        red = (1.0 - r_h2.kl_rev / max(r_naive.kl_rev, 1e-12)) * 100.0
        out_rationale.append(
            f"End-to-end KL reduction: Naive MXFP4 ({r_naive.kl_rev:.5f}) -> Auto H2 ({r_h2.kl_rev:.5f}, -{red:.1f}%)."
        )
    if r_0fb and r_w4 and down_bf16_layers:
        fb_red = (1.0 - r_w4.kl_rev / max(r_0fb.kl_rev, 1e-12)) * 100.0
        out_rationale.append(
            f"Auto fallback {down_bf16_layers} alone cuts W4A4 KL by "
            f"{fb_red:.1f}% ({r_0fb.kl_rev:.5f} -> {r_w4.kl_rev:.5f})."
        )

    if r_w4 and r_h2 and r_w4.kl_rev <= r_h2.kl_rev * 1.15 and r_w4.kl_rev <= 0.008:
        rec_recipe = "W4A4-Protected"
        rec_down = "mxfp4"
        out_rationale.append("Pure W4A4 + AutoFallback already matches H2 within 15% KL -> max compression/speed.")
    elif r_h3 and r_h2 and r_h3.kl_rev <= r_h2.kl_rev * 1.12:
        rec_recipe = "H3"
        rec_down = "w4a8"
        out_rationale.append(
            f"H3 (W4A8 down, KL={r_h3.kl_rev:.5f}) is within 12% of H2 "
            f"(MXFP8 down, KL={r_h2.kl_rev:.5f}) -> recommended for smaller HBM footprint."
        )
    else:
        rec_recipe = "H2"
        rec_down = "mxfp8"
        if r_h2 and r_h3:
            out_rationale.append(
                f"H2 (MXFP8 down, KL={r_h2.kl_rev:.5f}) clearly outperforms H3 "
                f"(KL={r_h3.kl_rev:.5f}) -> recommended for 0-PTQ accuracy parity."
            )

    env_exports = {
        "W4A4_HYBRID_ENABLED": "1",
        "W4A4_HYBRID_RHT": str(rht_block),
        "W4A4_MX_SCALE_ALG": "2" if use_cx else "0",  # 2 = CX scaling algorithm
        "W4A4_MX_DST_TYPE_MAX": "6.0" if use_cx else "0.0",
        "W4A4_HYBRID_GATE_UP_PREC": "mxfp4",
        "W4A4_HYBRID_DOWN_PREC": rec_down,
        "W4A4_HYBRID_DGRAD_PREC": "mxfp8",
        "W4A4_HYBRID_WGRAD_PREC": "mxfp8",
        "W4A4_HYBRID_DOWN_BF16_LAYERS": ",".join(str(x) for x in down_bf16_layers),
        "W4A4_HYBRID_FULL_FP8_LAYERS": ",".join(str(x) for x in full_fp8_layers),
        "W4A4_CACHE_MXFP4": "1",
        "W4A8_CACHE_NZ": "1",
    }

    return DiagnosisRecommendation(
        down_bf16_layers=down_bf16_layers,
        full_fp8_layers=full_fp8_layers,
        recommended_recipe=rec_recipe,
        recommended_down_prec=rec_down,
        recommended_gate_up_prec="mxfp4",
        rht_block=rht_block,
        use_cx=use_cx,
        layer_decisions=decisions,
        rationale=out_rationale,
        env_exports=env_exports,
    )


def format_env_script(rec: DiagnosisRecommendation, model_name: str) -> str:
    alg_name = "CX" if rec.use_cx else "Standard-MXFP4"
    lines = [
        "#!/usr/bin/env bash",
        f"# Auto-generated by mxfp4-layer-diag for model: {model_name}",
        f"# Recommended Recipe: {rec.recommended_recipe} (RHT={rec.rht_block} + {alg_name})",
        f"# Fallback BF16 down_proj layers: {rec.down_bf16_layers}",
        f"# Fallback MXFP8 full layers    : {rec.full_fp8_layers}",
        "",
    ]
    for k, v in rec.env_exports.items():
        comment = "  # CX scaling algorithm (dst_type_max=6.0)" if k == "W4A4_MX_SCALE_ALG" and v == "2" else ""
        lines.append(f'export {k}="{v}"{comment}')
    lines.append("")
    return "\n".join(lines)
