"""Normalize CountBenchQA and recover labels only from exact question/pixel matches."""

import hashlib
import io
import json
import sys
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
from PIL import Image


def decode(value):
    return json.loads(value) if isinstance(value, str) else value


def image_key(blob):
    with Image.open(io.BytesIO(blob)) as image:
        image = image.convert("RGB")
        return image.size, hashlib.sha256(image.tobytes()).hexdigest()


source, reference, target = map(Path, sys.argv[1:])
labels = {}
for row in pq.read_table(reference).to_pylist():
    key = (row["question"], image_key(row["image"]["bytes"]))
    if key in labels and labels[key] != row["number"]:
        raise ValueError("Conflicting reference labels")
    labels[key] = row["number"]
rows = pq.read_table(source).to_pylist()
recovered = 0
for row in rows:
    row["prompt"] = decode(row["prompt"])
    row["extra_info"] = decode(row["extra_info"])
    row["reward_model"] = decode(row["reward_model"])
    if row["reward_model"].get("ground_truth") in ("", None):
        key = (row["extra_info"]["raw_question"], image_key(row["images"][0]["bytes"]))
        if key not in labels:
            raise ValueError("No exact question/image match for missing label")
        row["reward_model"]["ground_truth"] = str(labels[key])
        row["extra_info"]["raw_answer"] = labels[key]
        recovered += 1
    row["data_source"] = "CountBenchQA"
    row["ability"] = "visual_counting"
    row["prompt"][-1]["content"] += "\nReturn the final count as a single integer in <answer>...</answer>."
target.parent.mkdir(parents=True, exist_ok=True)
pq.write_table(pa.Table.from_pylist(rows), target)
print(f"Prepared {len(rows)} rows; recovered {recovered} labels by exact question/pixel match: {target}")
