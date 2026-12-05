import hashlib
import json
import os
import re
import struct
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

root = Path(os.environ.get("DIFF0_ROOT", Path(__file__).resolve().parents[3] / ".deepseek_v4_diff0"))
source = Path(os.environ.get("DIFF0_PROXY_MODEL_PATH", "/mnt/weight/DeepSeek-V4-Flash-BF16"))
dataset_root = Path(os.environ.get("GSM8K_JSONL_DIR", "/mnt/share/datasets/gsm8k"))
proxy = root / "proxy4"
proxy.mkdir(parents=True, exist_ok=True)
config = json.loads((source / "config.json").read_text())
config["num_hidden_layers"] = 4
config["num_nextn_predict_layers"] = 0
config["compress_ratios"] = config["compress_ratios"][:4]
(proxy / "config.json").write_text(json.dumps(config, indent=2))
index = json.loads((source / "model.safetensors.index.json").read_text())


def keep(key):
    if key.startswith("layers."):
        return int(key.split(".")[1]) < 4
    return not key.startswith("mtp.")


index["weight_map"] = {k: v for k, v in index["weight_map"].items() if keep(k)}
total_size = 0
for shard in set(index["weight_map"].values()):
    with open(source / shard, "rb") as f:
        header_size = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(header_size))
    for key, filename in index["weight_map"].items():
        if filename == shard:
            offsets = header[key]["data_offsets"]
            total_size += offsets[1] - offsets[0]
index["metadata"] = {"total_size": total_size}
(proxy / "model.safetensors.index.json").write_text(json.dumps(index, indent=2))
for shard in set(index["weight_map"].values()):
    path = proxy / shard
    if not path.exists():
        path.symlink_to(source / shard)
for path in source.iterdir():
    if path.name.startswith("tokenizer") or path.name in (
        "special_tokens_map.json",
        "generation_config.json",
        "chat_template.jinja",
        "encoding",
    ):
        target = proxy / path.name
        if not target.exists():
            target.symlink_to(path, target_is_directory=path.is_dir())
(root / "data").mkdir(exist_ok=True)
report = {"proxy_keys": len(index["weight_map"]), "shards": len(set(index["weight_map"].values())), "splits": {}}
for split in ("train", "test"):
    path = dataset_root / ("test_old.jsonl" if split == "test" else "train.jsonl")
    rows = []
    for i, line in enumerate(path.read_text().splitlines()):
        item = json.loads(line)
        answer = item["answer"]
        match = re.search(r"####\s*(-?[0-9.,]+)", answer)
        if match is None:
            raise ValueError(f"{split}:{i}: no numeric answer")
        rows.append(
            dict(
                data_source="openai/gsm8k",
                prompt=[
                    dict(
                        role="user",
                        content=item["question"]
                        + ' Let\'s think step by step and output the final answer after "####".',
                    )
                ],
                ability="math",
                reward_model=dict(style="rule", ground_truth=match[1].replace(",", "")),
                extra_info=dict(split=split, index=i, answer=answer, question=item["question"]),
            )
        )
    pq.write_table(pa.Table.from_pylist(rows), root / "data" / (split + ".parquet"))
    report["splits"][split] = dict(rows=len(rows), source_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
(root / "preparation.json").write_text(json.dumps(report, indent=2))
print(json.dumps(report))
