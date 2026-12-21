#!/usr/bin/env python3
"""Convert the local Geometry3K files to verl's multimodal RL schema."""

import sys
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

source, output = map(Path, sys.argv[1:])
output.mkdir(parents=True, exist_ok=True)
for split, filename in (("train", "train.parquet"), ("validation", "validation.parquet")):
    (shard,) = sorted((source / "data").glob(f"{split}-*.parquet"))
    dataset = pq.ParquetFile(shard)
    rows = []
    for batch in dataset.iter_batches(batch_size=64):
        for row in batch.to_pylist():
            problem = row["problem"]
            images = row["images"]
            if not images or problem.count("<image>") != len(images):
                raise ValueError(f"{split} row {len(rows)} has unmatched image placeholders")
            rows.append(
                {
                    "data_source": "hiyouga/geometry3k",
                    "prompt": [{"role": "user", "content": problem + "\nPut your final answer inside \\boxed{}."}],
                    "images": images,
                    "ability": "math",
                    "reward_model": {"style": "rule", "ground_truth": row["answer"]},
                    "extra_info": {"split": split, "index": len(rows)},
                }
            )
    if len(rows) != dataset.metadata.num_rows:
        raise ValueError(f"{split} conversion lost records")
    target = output / filename
    temporary = output / f".{filename}.partial"
    pq.write_table(pa.Table.from_pylist(rows), temporary)
    temporary.replace(target)
    print(f"{target} {len(rows)} samples")
