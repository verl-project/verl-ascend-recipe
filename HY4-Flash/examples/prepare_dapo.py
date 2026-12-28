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
    skipped = 0
    with source.open(encoding="utf-8") as stream:
        for index, line in enumerate(stream):
            sample = json.loads(line)
            prompt, label = sample["prompt"], sample["label"]
            if (
                len(prompt) != 1
                or prompt[0]["role"] != "user"
                or not isinstance(label, str)
                or not re.fullmatch(r"-?[0-9]+", label)
            ):
                raise ValueError(f"Invalid prompt or integer label at line {index + 1}")
            encoded = tokenizer.apply_chat_template(
                prompt, add_generation_prompt=True, tokenize=True, reasoning_effort="no_think"
            )
            tokens = encoded["input_ids"] if hasattr(encoded, "keys") else encoded
            if len(tokens) > 1024:
                skipped += 1
                continue
            rows.append(
                dict(
                    prompt=prompt,
                    data_source="math_dapo",
                    ability="math",
                    reward_model=dict(style="rule", ground_truth=label),
                    extra_info=dict(
                        split="train", index=index, question=prompt[0]["content"], answer=label, ground_truth=label
                    ),
                )
            )
    if not rows:
        raise ValueError("No prompts fit the 1024-token budget")
    print(f"Kept {len(rows)} prompts, skipped {skipped} overlong prompts")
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
