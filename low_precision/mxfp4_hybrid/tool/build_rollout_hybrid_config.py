#!/usr/bin/env python3
"""Generate vLLM-Ascend compressed-tensors ROLLOUT_HYBRID.json for MXFP4 hybrid RL.

This script builds the mixed-precision quantization descriptor used by vLLM-Ascend
when running the MXFP4 hybrid recipe (H2 accuracy-first or H3 performance-first):
  - MoE experts use ``mxfp4-pack-quantized`` (4-bit weights & activations; per-layer
    down_proj precision is refined at runtime by ``w4a4_hybrid_hook``).
  - Non-expert linear layers default to MXFP8 unless ``--rollout-attn-bf16`` is set
    (recommended for Qwen3.5 / Qwen3 decode where small-M BF16 attention linear is faster).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

ATTN_IGNORE_PATTERNS = [
    r"re:.*self_attn\.q_proj$",
    r"re:.*self_attn\.k_proj$",
    r"re:.*self_attn\.v_proj$",
    r"re:.*self_attn\.o_proj$",
    r"re:.*self_attn\.qkv_proj$",
]

GDN_IGNORE_PATTERNS = [
    r"re:.*linear_attn\..*$",
]


def _default_hybrid_config() -> dict[str, Any]:
    """Minimal self-contained compressed-tensors config matching verl's builder."""
    return {
        "format": "mixed-precision",
        "quant_method": "compressed-tensors",
        "ignore": ["lm_head"],
        "config_groups": {
            "group_0": {
                "format": "mxfp8-quantized",
                "targets": ["Linear"],
                "weights": {
                    "num_bits": 8,
                    "type": "float",
                    "symmetric": True,
                    "strategy": "group",
                    "group_size": 32,
                    "dynamic": False,
                },
                "input_activations": {
                    "num_bits": 8,
                    "type": "float",
                    "symmetric": True,
                    "strategy": "group",
                    "group_size": 32,
                    "dynamic": True,
                },
            },
            "group_1": {
                "format": "mxfp4-pack-quantized",
                "targets": ["re:.*mlp\\.experts.*"],
                "weights": {
                    "num_bits": 4,
                    "type": "float",
                    "symmetric": True,
                    "strategy": "group",
                    "group_size": 32,
                    "dynamic": False,
                },
                "input_activations": {
                    "num_bits": 4,
                    "type": "float",
                    "symmetric": True,
                    "strategy": "group",
                    "group_size": 32,
                    "dynamic": True,
                },
            },
        },
    }


def build_hybrid_rollout_config(
    model_path: str | None = None,
    *,
    rollout_attn_bf16: bool = True,
    exclude_linear_attn: bool = False,
    extra_ignore: list[str] | None = None,
) -> dict[str, Any]:
    """Build a hybrid MXFP4/MXFP8 compressed-tensors rollout config dict."""
    config: dict[str, Any]
    try:
        from verl.utils.qat.compressed_tensors import build_compressed_tensors_config

        config = build_compressed_tensors_config(
            linear="MXFP8",
            moe="MXFP4",
            ignore=[],
            config_file=None,
            model_path=model_path or "",
        )
    except Exception:
        config = _default_hybrid_config()

    for group in config.get("config_groups", {}).values():
        targets = group.get("targets", [])
        if any("experts" in str(t) for t in targets):
            group["format"] = "mxfp4-pack-quantized"
            group["weights"]["num_bits"] = 4
            group["input_activations"]["num_bits"] = 4

    ignore = list(config.get("ignore") or [])
    if rollout_attn_bf16:
        for pat in ATTN_IGNORE_PATTERNS:
            if pat not in ignore:
                ignore.append(pat)
    if exclude_linear_attn:
        for pat in GDN_IGNORE_PATTERNS:
            if pat not in ignore:
                ignore.append(pat)
    for pat in extra_ignore or []:
        if pat not in ignore:
            ignore.append(pat)

    config["ignore"] = ignore
    config["format"] = "mixed-precision"
    return config


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build ROLLOUT_HYBRID.json for Ascend 950DT MXFP4 hybrid RL.")
    parser.add_argument("--model-path", default="", help="Path to HF model directory (optional).")
    parser.add_argument("--output", required=True, help="Output path for ROLLOUT_HYBRID.json.")
    parser.add_argument(
        "--rollout-attn-bf16",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Keep rollout self_attn projections in BF16 (default: True).",
    )
    parser.add_argument(
        "--exclude-linear-attn",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Keep Qwen3.5 GatedDeltaNet linear_attn projections in BF16 (default: False).",
    )
    parser.add_argument(
        "--ignore",
        action="append",
        default=[],
        help="Additional regex or module name to exclude from rollout quantization (repeatable).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    config = build_hybrid_rollout_config(
        model_path=args.model_path or None,
        rollout_attn_bf16=args.rollout_attn_bf16,
        exclude_linear_attn=args.exclude_linear_attn,
        extra_ignore=args.ignore,
    )
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
