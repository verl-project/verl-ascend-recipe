"""Validate the authorized source baseline and apply the model patches to disposable copies."""

import argparse
import hashlib
import json
import subprocess
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    for key in ("verl", "vllm", "megatron-lm", "megatron-bridge", "mindspeed-bridge"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--apply", action="store_true", help="Write changes after checking all inputs")
    args = parser.parse_args()
    patches = Path(__file__).resolve().parent / "patch"
    roots = {
        "verl": args.verl,
        "verl-hy4": args.verl,
        "vllm": args.vllm,
        "megatron-lm": args.megatron_lm,
        "megatron-bridge": args.megatron_bridge,
        "mindspeed-bridge": args.mindspeed_bridge,
    }
    index = json.loads((patches / "sha256.json").read_text())

    def verify(stage):
        errors = []
        for name, entry in index.items():
            key = entry["patch"] or "verl-hy4"
            path = roots[key] / name
            if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != entry[stage]:
                errors.append(str(path))
        if errors:
            raise SystemExit(f"Wrong {stage} image or missing file(s)\n" + "\n".join(errors))

    verify("before")
    for check in (True, False):
        if not check and not args.apply:
            print("All inputs and patches verified. Pass --apply to write the changes.")
            return
        for key, root in roots.items():
            cmd = ["git", "-c", "core.autocrlf=false", "apply", "--whitespace=error"]
            if check:
                cmd.append("--check")
            subprocess.run([*cmd, str(patches / (key + ".patch"))], cwd=root, check=True)
    verify("after")
    print(f"Verified {len(index)} files after applying the patches.")


if __name__ == "__main__":
    main()
