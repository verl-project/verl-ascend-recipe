#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 2 ]]; then
    printf 'Usage: %s <verified-veRL-checkout> <new-output-directory>\n' "$0" >&2
    exit 2
fi

repo=$(cd "$1" && pwd)
base=5b550b0c3dad8c7bb7aab834a3fe195f8cdfc517
revision=fd21e533e1e50d0662a2bf7b223e60511bd5f8b7
url="https://huggingface.co/datasets/hiyouga/geometry3k/resolve/$revision/data"
git -C "$repo" cat-file -e "$base:examples/data_preprocess/geo3k.py"
mkdir -- "$2"
out=$(cd "$2" && pwd)
mkdir -p "$out/raw/data"
for split in train test; do
    file="$split-00000-of-00001.parquet"
    curl --fail --location --retry 2 "$url/$file" -o "$out/raw/data/$file"
done
(
    cd "$out/raw/data"
    sha256sum -c <<'SHA'
83f540e29dea49f6a7ef4e6e09cb79b79d3c0f975dfd742c669f863038045de9  train-00000-of-00001.parquet
86d76af5feffd642dac209acb9ea31ecbd6b0fdcd87004f501c272a39eabdb5c  test-00000-of-00001.parquet
SHA
)
git -C "$repo" show "$base:examples/data_preprocess/geo3k.py" > "$out/preprocess.py"
export HF_HOME="$out/hf"
export HF_HUB_OFFLINE=1 ASCEND_RT_VISIBLE_DEVICES="" CUDA_VISIBLE_DEVICES=""
PYTHONPATH="$repo" python "$out/preprocess.py" \
    --local_dataset_path "$out/raw" --local_dir "$out/prepared"

python - "$out/prepared" <<'PY'
import hashlib
from pathlib import Path
import sys

import pyarrow.compute as pc
import pyarrow.parquet as pq

for split, expected in (("train", 2101), ("test", 601)):
    path = Path(sys.argv[1]) / f"{split}.parquet"
    table = pq.ParquetFile(path)
    if table.metadata.num_rows != expected:
        raise ValueError(f"Unexpected {split} row count")
    for batch in table.iter_batches(columns=["images", "prompt"], batch_size=24):
        if any(count != 1 for count in pc.list_value_length(batch.column("images")).to_pylist()):
            raise ValueError(f"Expected one image per {split} row")
        for prompt in batch.column("prompt").to_pylist():
            if sum(message["content"].count("<image>") for message in prompt) != 1:
                raise ValueError(f"Expected one image placeholder per {split} row")
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    print(split, expected, digest)
PY
