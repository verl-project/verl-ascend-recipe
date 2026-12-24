"""Command-line entrypoint for mxfp4-layer-diag."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

from .calibrator import load_prompts, prepare_token_batches
from .model_adapter import introspect_model
from .profiler import run_recipe_shootout, run_stage1_outlier_profile, run_stage2_causal_perturbation
from .quant_ops import HAS_NPU
from .report_html import render_html_report
from .selector import SelectionConfig, build_recommendation, format_env_script, select_fallback_layers


def _load_hf_model_and_tokenizer(model_path: str, device: str, dtype_str: str, trust_remote_code: bool):
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer  # type: ignore

    dtype_map = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}
    torch_dtype = dtype_map[dtype_str]

    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=trust_remote_code)
    cfg = AutoConfig.from_pretrained(model_path, trust_remote_code=trust_remote_code)

    load_kwargs = {"torch_dtype": torch_dtype, "trust_remote_code": trust_remote_code}
    if device == "auto":
        load_kwargs["device_map"] = "auto"

    # Handle multimodal VLM wrappers (e.g. Qwen3_5MoeForConditionalGeneration) gracefully
    arch_list = getattr(cfg, "architectures", []) or []
    is_cond_gen = any("ConditionalGeneration" in a for a in arch_list)
    if is_cond_gen:
        from transformers import AutoModel  # type: ignore

        try:
            from transformers import AutoModelForImageTextToText  # type: ignore

            model = AutoModelForImageTextToText.from_pretrained(model_path, **load_kwargs)
        except Exception:
            try:
                model = AutoModelForCausalLM.from_pretrained(model_path, **load_kwargs)
            except Exception:
                model = AutoModel.from_pretrained(model_path, **load_kwargs)
    else:
        model = AutoModelForCausalLM.from_pretrained(model_path, **load_kwargs)

    if device != "auto":
        model = model.to(device)
    model.eval()
    return model, tokenizer


def run_diagnosis_on_model(
    model,
    batches: list[torch.Tensor],
    model_name: str,
    output_dir: str | Path,
    rht_block: int = 32,
    use_cx: bool = True,
    fast_profile_only: bool = False,
    skip_shootout: bool = False,
    probe_down_w4a8: bool = True,
    probe_gate_up: bool = True,
    probe_attn_mxfp8: bool = False,
    selection_cfg: SelectionConfig | None = None,
    log_fn=print,
) -> dict:
    """Programmatic API: run full 3-stage diagnosis on an already-loaded PyTorch/HF model."""
    t_all = time.time()
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    topology = introspect_model(model, model_name=model_name)
    log_fn(
        f"[Init] Model={topology.model_name} | Arch={topology.arch_class} | "
        f"Layers={topology.num_layers} | MoE={topology.is_moe} "
        f"(E={topology.num_experts}, K={topology.num_experts_per_tok}) | "
        f"Backend={'Ascend-950DT-HW' if HAS_NPU else 'PyTorch-Ref'}"
    )

    profiles, teacher_logits = run_stage1_outlier_profile(
        model, topology, batches, rht_block=rht_block, use_cx=use_cx, log_fn=log_fn
    )

    if not fast_profile_only:
        profiles = run_stage2_causal_perturbation(
            model,
            topology,
            batches,
            teacher_logits,
            profiles,
            rht_block=rht_block,
            use_cx=use_cx,
            probe_down_w4a8=probe_down_w4a8,
            probe_gate_up=probe_gate_up,
            probe_attn_mxfp8=probe_attn_mxfp8,
            log_fn=log_fn,
        )

    sel_cfg = selection_cfg or SelectionConfig(rht_block=rht_block, use_cx=use_cx)
    down_bf16, full_fp8, decisions, rationale = select_fallback_layers(profiles, sel_cfg)

    shootout = []
    if not skip_shootout:
        shootout = run_recipe_shootout(
            model,
            topology,
            batches,
            teacher_logits,
            down_bf16_layers=down_bf16,
            full_fp8_layers=full_fp8,
            rht_block=rht_block,
            use_cx=use_cx,
            log_fn=log_fn,
        )

    rec = build_recommendation(
        profiles=profiles,
        shootout=shootout,
        down_bf16_layers=down_bf16,
        full_fp8_layers=full_fp8,
        decisions=decisions,
        rationale=rationale,
        rht_block=rht_block,
        use_cx=use_cx,
    )

    report = {
        "meta": {
            "tool": "mxfp4-layer-diag",
            "backend": "ascend_950dt_hw" if HAS_NPU else "pytorch_ref",
            "rht_block": rht_block,
            "use_cx": use_cx,
            "num_batches": len(batches),
            "total_tokens": sum(int(b.numel()) for b in batches),
            "elapsed_sec": round(time.time() - t_all, 2),
        },
        "topology": topology.summary_dict(),
        "recommendation": rec.to_dict(),
        "shootout": [r.to_dict() for r in shootout],
        "layers": [p.to_dict() for p in profiles],
    }

    (out_dir / "diagnosis_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    (out_dir / "recommended_env.sh").write_text(format_env_script(rec, topology.model_name), encoding="utf-8")
    (out_dir / "diagnosis_report.html").write_text(
        render_html_report(topology, profiles, shootout, rec), encoding="utf-8"
    )

    log_fn(
        f"[Done] Recommended={rec.recommended_recipe} | DOWN_BF16_LAYERS={rec.down_bf16_layers} | "
        f"FULL_FP8_LAYERS={rec.full_fp8_layers} | Saved to {out_dir} ({time.time() - t_all:.1f}s)"
    )
    return report


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="mxfp4-layer-diag",
        description="Universal offline MXFP4/Hybrid quantization layer-sensitivity & fallback diagnostic tool.",
    )
    p.add_argument("--model", required=True, help="HuggingFace model path or ID")
    p.add_argument("--output", required=True, help="Output directory for JSON, HTML report, and recommended_env.sh")
    p.add_argument(
        "--dataset",
        default=None,
        help="Optional calibration dataset (.parquet/.jsonl/.txt); defaults to built-in math/code suite",
    )
    p.add_argument("--num-prompts", type=int, default=8, help="Number of calibration prompts (default: 8)")
    p.add_argument(
        "--max-seq-len", type=int, default=256, help="Max token length per calibration prompt (default: 256)"
    )
    p.add_argument(
        "--device",
        default="npu:0" if HAS_NPU else ("cuda:0" if torch.cuda.is_available() else "cpu"),
        help="Device (npu:0, cuda:0, cpu, or auto)",
    )
    p.add_argument("--dtype", choices=["bf16", "fp16", "fp32"], default="bf16", help="Model load dtype (default: bf16)")
    p.add_argument("--rht", type=int, default=32, help="Hadamard rotation block size (default: 32)")
    p.add_argument("--no-cx", action="store_true", help="Disable CX scaling algorithm (default: CX enabled)")
    p.add_argument(
        "--fast-profile-only",
        action="store_true",
        help="Skip Stage 2 causal single-layer sweep (ultra-fast ~15s Stage 1 outlier mode)",
    )
    p.add_argument("--skip-shootout", action="store_true", help="Skip whole-model recipe shootout")
    p.add_argument(
        "--no-probe-w4a8", action="store_true", help="Skip W4A8 down_proj causal sweep (cuts Stage 2 time by ~33%)"
    )
    p.add_argument("--no-probe-gate-up", action="store_true", help="Skip gate_up_proj causal sweep")
    p.add_argument(
        "--probe-attn-mxfp8", action="store_true", help="Also probe Attention/GDN linear projections under MXFP8"
    )
    p.add_argument("--mad-k", type=float, default=2.5, help="MAD z-score threshold for DOWN_BF16_LAYERS (default: 2.5)")
    p.add_argument(
        "--max-fallback-ratio",
        type=float,
        default=0.125,
        help="Max fraction of layers allowed to fall back to BF16 (default: 0.125)",
    )
    p.add_argument(
        "--trust-remote-code", action="store_true", default=True, help="Pass trust_remote_code=True to HF loader"
    )
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    t0 = time.time()
    print(f"[Load] Loading model from {args.model} on {args.device} ({args.dtype})...")
    model, tokenizer = _load_hf_model_and_tokenizer(args.model, args.device, args.dtype, args.trust_remote_code)
    print(f"[Load] Model loaded in {time.time() - t0:.1f}s")

    prompts = load_prompts(args.dataset, num_prompts=args.num_prompts)
    first_dev = next(model.parameters()).device
    batches = prepare_token_batches(tokenizer, prompts, max_seq_len=args.max_seq_len, device=first_dev)
    print(f"[Calib] Prepared {len(batches)} prompts ({sum(int(b.numel()) for b in batches)} tokens)")

    sel_cfg = SelectionConfig(
        mad_k_down=args.mad_k,
        max_fallback_ratio=args.max_fallback_ratio,
        rht_block=args.rht,
        use_cx=not args.no_cx,
    )
    run_diagnosis_on_model(
        model=model,
        batches=batches,
        model_name=Path(args.model).name,
        output_dir=args.output,
        rht_block=args.rht,
        use_cx=not args.no_cx,
        fast_profile_only=args.fast_profile_only,
        skip_shootout=args.skip_shootout,
        probe_down_w4a8=not args.no_probe_w4a8,
        probe_gate_up=not args.no_probe_gate_up,
        probe_attn_mxfp8=args.probe_attn_mxfp8,
        selection_cfg=sel_cfg,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
