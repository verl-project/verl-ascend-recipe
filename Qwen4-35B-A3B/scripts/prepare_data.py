"""Reserve the last 30 DAPO IDs for a final independent logprob probe."""

import argparse
import hashlib
import json
from pathlib import Path


def train_rows(path):
    import pyarrow.parquet as pq

    unique = {}
    for batch in pq.ParquetFile(path).iter_batches(batch_size=8192):
        for row in batch.to_pylist():
            key = row["extra_info"]["index"]
            if row["data_source"] != "math_dapo" or not str(row["reward_model"]["ground_truth"]).strip():
                raise ValueError(f"Invalid DAPO training example {key}")
            row["extra_info"] = {"index": key, "question_id": key}
            if unique.setdefault(key, row) != row:
                raise ValueError(f"Conflicting training rows for ID {key}")
    if len(unique) != 17917:
        raise ValueError(f"Expected 17917 unique DAPO IDs but got {len(unique)}")
    return list(unique.values())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("dapo_parquet", type=Path)
    parser.add_argument("out_dir", type=Path)
    args = parser.parse_args()
    train = train_rows(args.dapo_parquet)
    train, probe = train[:-30], train[-30:]
    args.out_dir.mkdir(parents=True, exist_ok=False)
    for name, rows in [("dapo_train", train), ("dapo_probe", probe)]:
        path = args.out_dir / f"{name}.jsonl"
        with path.open("x", encoding="utf-8", newline="\n") as out:
            for row in rows:
                print(json.dumps(row, ensure_ascii=False), file=out)
        print(path.name, len(rows), hashlib.sha256(path.read_bytes()).hexdigest())


if __name__ == "__main__":
    main()
