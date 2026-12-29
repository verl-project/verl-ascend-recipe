"""Calibration prompt loader (built-in math/reasoning/code prompts + parquet/jsonl/txt)."""
# ruff: noqa: E501

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import torch

BUILTIN_PROMPTS: list[str] = [
    "Solve step by step: Find all positive integers n such that n^2 + 12n - 2007 is a perfect square.",
    "Let ABC be a triangle with AB = 13, BC = 14, CA = 15. Find the radius of the inscribed circle and the area of triangle ABC.",
    "Compute the sum of all positive integers k <= 100 such that 2^k + 1 is divisible by 3.",
    "A sequence is defined by a_1 = 2 and a_{n+1} = 3 a_n - 1 for n >= 1. Find a closed form for a_n and prove it by induction.",
    "How many 5-digit numbers have strictly increasing digits from left to right? Explain your combinatorial reasoning.",
    "Given real numbers x, y > 0 with x + y = 10, minimize 1/x + 4/y using Cauchy-Schwarz inequality.",
    "Implement a Python function that finds the longest strictly increasing subsequence of an integer array in O(n log n) time, and explain why the binary search invariant holds.",
    "Prove that there are infinitely many prime numbers congruent to 3 modulo 4.",
    "Find the remainder when 7^2026 is divided by 100 using Euler's totient theorem and the Chinese Remainder Theorem.",
    "A fair six-sided die is rolled repeatedly until a 6 appears. What is the expected number of rolls given that all rolls before the 6 are even?",
    "Evaluate the definite integral of x * e^(-x^2) from 0 to infinity and show each substitution step clearly.",
    "In a tournament of 16 players, every pair plays once. Prove that there exists a directed Hamiltonian path ordering the players.",
    "Write a concise proof of the spectral theorem for real symmetric matrices and discuss its relation to orthogonal Hadamard rotations.",
    "A tank initially contains 100 liters of pure water. Brine with 0.2 kg/L salt enters at 5 L/min and well-mixed solution leaves at 5 L/min. Find salt amount after 20 minutes.",
    "Find all complex roots of z^4 + 4 = 0 and express them in both rectangular and polar forms.",
    "Explain the difference between forward KL divergence KL(P||Q) and reverse KL divergence KL(Q||P) in reinforcement learning policy optimization.",
]


def load_prompts(
    dataset_path: Optional[str] = None,
    num_prompts: int = 8,
    text_column: Optional[str] = None,
) -> list[str]:
    """Load calibration prompts from parquet, jsonl, txt, or built-in reasoning suite."""
    if not dataset_path:
        return BUILTIN_PROMPTS[: max(1, min(num_prompts, len(BUILTIN_PROMPTS)))]

    p = Path(dataset_path)
    if not p.exists():
        raise FileNotFoundError(f"Calibration dataset not found: {dataset_path}")

    prompts: list[str] = []
    suffix = p.suffix.lower()
    if suffix == ".parquet":
        import pyarrow.parquet as pq  # type: ignore

        table = pq.read_table(p)
        cols = table.column_names
        col = text_column
        if col is None:
            for cand in ("prompt", "question", "problem", "text", "content", "input"):
                if cand in cols:
                    col = cand
                    break
        if col is None:
            col = cols[0]
        raw_vals = table[col].to_pylist()
        for v in raw_vals:
            txt = _extract_text(v)
            if txt and txt not in prompts:
                prompts.append(txt)
            if len(prompts) >= num_prompts:
                break
    elif suffix in (".jsonl", ".json"):
        text = p.read_text(encoding="utf-8")
        records = (
            [json.loads(line) for line in text.splitlines() if line.strip()] if suffix == ".jsonl" else json.loads(text)
        )
        if isinstance(records, dict):
            records = [records]
        for rec in records:
            txt = _extract_text(rec, text_column)
            if txt and txt not in prompts:
                prompts.append(txt)
            if len(prompts) >= num_prompts:
                break
    else:
        for line in p.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line:
                prompts.append(line)
            if len(prompts) >= num_prompts:
                break

    if not prompts:
        raise ValueError(f"No valid prompts extracted from {dataset_path}")
    return prompts[:num_prompts]


def _extract_text(obj, col: Optional[str] = None) -> str:
    if isinstance(obj, str):
        return obj.strip()
    if isinstance(obj, list):
        # Chat-message list: [{"role": "user", "content": "..."}]
        parts = []
        for item in obj:
            if isinstance(item, dict) and "content" in item:
                parts.append(str(item["content"]))
            elif isinstance(item, str):
                parts.append(item)
        return "\n".join(parts).strip()
    if isinstance(obj, dict):
        if col and col in obj:
            return _extract_text(obj[col])
        for cand in ("prompt", "question", "problem", "content", "text", "input"):
            if cand in obj:
                return _extract_text(obj[cand])
    return ""


def prepare_token_batches(
    tokenizer,
    prompts: list[str],
    max_seq_len: int = 256,
    device: Optional[torch.device] = None,
) -> list[torch.Tensor]:
    """Tokenize calibration prompts into fixed-bound 1D/2D input_ids tensors."""
    batches: list[torch.Tensor] = []
    for text in prompts:
        if hasattr(tokenizer, "apply_chat_template") and getattr(tokenizer, "chat_template", None):
            try:
                formatted = tokenizer.apply_chat_template(
                    [{"role": "user", "content": text}],
                    tokenize=False,
                    add_generation_prompt=True,
                )
            except Exception:
                formatted = text
        else:
            formatted = text
        ids = tokenizer.encode(formatted, add_special_tokens=True)
        if len(ids) > max_seq_len:
            ids = ids[:max_seq_len]
        if len(ids) < 4:
            continue
        t = torch.tensor([ids], dtype=torch.long)
        if device is not None:
            t = t.to(device)
        batches.append(t)
    return batches
