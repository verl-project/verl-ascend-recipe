"""Read-only BF16 recipe guard. Reads safetensors headers, never tensor payloads.

Passing is structural validation only, not numerical or runtime validation.
"""

import argparse
import json
import struct
from pathlib import Path


def inspect(root, mode="bf16", allow_incomplete=False):
    root = Path(root).resolve()
    if (root / "INCOMPLETE").exists() and not allow_incomplete:
        raise ValueError("Incomplete conversion directory")
    config = json.loads((root / "config.json").read_text())
    index = json.loads((root / "model.safetensors.index.json").read_text())
    mapping = index["weight_map"]
    if not mapping:
        raise ValueError("Empty weight index")
    headers = {}
    for filename in sorted(set(mapping.values())):
        path = (root / filename).resolve()
        if not path.is_relative_to(root):
            raise ValueError("Shard path escapes model directory")
        with path.open("rb") as stream:
            length_bytes = stream.read(8)
            if len(length_bytes) != 8:
                raise ValueError(f"Truncated header: {filename}")
            size = struct.unpack("<Q", length_bytes)[0]
            if size > 100_000_000 or size > path.stat().st_size - 8:
                raise ValueError(f"Invalid header size: {filename}")
            headers[filename] = json.loads(stream.read(size))
        payload_size = path.stat().st_size - 8 - size
        for key, entry in headers[filename].items():
            if key == "__metadata__":
                continue
            if mapping.get(key) != filename:
                raise ValueError(f"Unindexed or duplicate tensor: {filename}:{key}")
            start, end = entry["data_offsets"]
            if not 0 <= start <= end <= payload_size:
                raise ValueError(f"Invalid tensor bounds: {key}")
    errors, dtypes = [], {}
    for key, filename in mapping.items():
        if key not in headers[filename]:
            errors.append(f"Indexed tensor missing: {key}")
            continue
        entry = headers[filename][key]
        dtype = entry["dtype"]
        dtypes[dtype] = dtypes.get(dtype, 0) + 1
        if mode == "quantized-source" and key.endswith(".weight") and dtype in {"F8_E4M3", "F8_E5M2", "I8"}:
            scale = key[:-7] + ".scale"
            if scale not in mapping or scale not in headers[mapping[scale]]:
                errors.append(f"Missing required scale: {scale}")
        if mode == "bf16" and (dtype.startswith("F8") or dtype in {"I8", "U8", "F4"}) and key.endswith(".weight"):
            errors.append(f"Quantized weight remains: {key} ({dtype})")
    if mode == "bf16":
        if config.get("quantization_config"):
            errors.append("BF16 candidate still declares quantization_config")
        if config.get("expert_dtype") in {"fp4", "fp8", "int8", "int4"}:
            errors.append("BF16 candidate still declares quantized expert_dtype")
        if any(key.endswith(".scale") for key in mapping):
            errors.append("Quantization scale tensors remain in BF16 candidate")
    return {
        "mode": mode,
        "passed": not errors,
        "errors": errors,
        "shards": len(headers),
        "tensors": len(mapping),
        "dtypes": dtypes,
        "validation_scope": "headers/index/config only; no numerical or model-load validation",
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model_dir")
    parser.add_argument("--mode", choices=["bf16", "quantized-source"], default="bf16")
    args = parser.parse_args()
    try:
        result = inspect(args.model_dir, args.mode)
    except (ValueError, KeyError, OSError, TypeError) as error:
        result = {"passed": False, "errors": [str(error)]}
    print(json.dumps(result, indent=2))
    raise SystemExit(0 if result["passed"] else 1)
