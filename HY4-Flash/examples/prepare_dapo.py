"""Prepare text-only DAPO prompts for HY4-Flash GRPO."""

import argparse
import json
import re
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
from transformers import AutoTokenizer


def prepare(source, tokenizer):
    rows = []
    with source.open(encoding="utf-8") as stream:
        for index, line in enumerate(stream):
            sample = json.loads(line)
            prompt, label = sample["prompt"], sample["label"]
            if not re.fullmatch(r"-?[0-9]+", label):
                raise ValueError(f"Invalid integer label at line {index + 1}")
            encoded = tokenizer.apply_chat_template(
                prompt, add_generation_prompt=True, tokenize=True, reasoning_effort="no_think"
            )
            tokens = encoded["input_ids"] if hasattr(encoded, "keys") else encoded
            if len(tokens) > 1024:
                continue
            rows.append(
                dict(
                    prompt=prompt,
                    data_source="math_dapo",
                    reward_model=dict(style="rule", ground_truth=label),
                    extra_info=dict(index=index),
                )
            )
    if len(rows) < 32:
        raise ValueError("Need at least 32 prompts for a training batch")
    return pa.Table.from_pylist(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    table = prepare(args.source, tokenizer)
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "train.parquet").open("xb") as stream:
        pq.write_table(table, stream)
