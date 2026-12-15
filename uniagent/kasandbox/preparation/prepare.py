"""Prepare pinned Uni-Agent patches or bind benchmark rows to E2B templates.

Upstream does not know deployment template IDs. Data preparation is optional;
training reads configured Parquet files directly and does not run this script.
"""

import argparse
import json
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

REQUIRED = (
    "instance_id",
    "repo",
    "version",
    "base_commit",
    "patch",
    "test_patch",
    "problem_statement",
    "FAIL_TO_PASS",
    "PASS_TO_PASS",
)


def prepare(source, manifest, output, smoke_only=False):
    """Bind source instances to prebuilt templates and explicit dataset splits."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    # The manifest owns instance selection, template IDs and split assignments.
    catalog = json.loads(Path(manifest).read_text())
    if catalog.get("schema_version") != 1 or not catalog.get("instances"):
        raise ValueError("Expected schema_version=1 and a nonempty instances mapping")
    path = Path(source)
    # Read benchmark records from the requested source format.
    if str(source).startswith("hf://"):
        from datasets import load_dataset

        rows = load_dataset(str(source)[5:], split="test")
    elif path.suffix == ".parquet":
        rows = pq.read_table(path).to_pylist()
        # Existing Uni-Agent datasets keep the original SWE-Bench row inside
        # reward metadata. Accept these so template bindings can be refreshed.
        if rows and "instance_id" not in rows[0]:
            extracted = []
            for row in rows:
                metadata = row.get("extra_info", {}).get("tools_kwargs", {}).get("reward", {}).get("metadata", {})
                if metadata.get("instance_id") in catalog["instances"]:
                    extracted.append(metadata)
            # Discard unselected embedded rows after extracting their benchmark metadata.
            rows = extracted
    else:
        text = path.read_text()
        rows = json.loads(text) if path.suffix == ".json" else [json.loads(x) for x in text.splitlines() if x.strip()]
    # The manifest selects instances; require each selected ID exactly once.
    selected = {}
    for row in rows:
        iid = row["instance_id"]
        if iid in catalog["instances"]:
            if iid in selected:
                raise ValueError(f"Duplicate dataset instance: {iid}")
            selected[iid] = row
    # Stop if any requested template binding has no matching benchmark record.
    missing = set(catalog["instances"]) - selected.keys()
    if missing:
        raise ValueError(f"Manifest instances missing from source: {sorted(missing)}")
    # Template IDs are task-specific and may not be reused across instances.
    splits = {"train": [], "validation": []}
    templates = set()
    for iid, binding in catalog["instances"].items():
        template = binding["template"]
        if not isinstance(template, str) or not template.strip() or template in templates:
            raise ValueError(f"Missing or reused task-specific template for {iid}")
        # Record each template once to avoid sharing a task-specific checkout.
        templates.add(template)
        split = binding["split"]
        # Only explicit smoke mode duplicates a binding into both output files.
        if split == "smoke":
            if not smoke_only:
                raise ValueError("Smoke manifest requires --smoke-only; it is not a train/held-out split")
            destinations = ["train", "validation"]
        elif split in splits and not smoke_only:
            destinations = [split]
        else:
            raise ValueError(f"Invalid split/mode combination: {split}")
        # Keep the benchmark fields expected by the native SWE-bench task.
        row = selected[iid]
        metadata = {key: row[key] for key in REQUIRED}
        metadata["version"] = str(metadata["version"])
        # Normalize test-name arrays to the JSON strings expected by the task schema.
        for key in ("FAIL_TO_PASS", "PASS_TO_PASS"):
            value = metadata[key]
            if isinstance(value, str):
                value = json.loads(value)
            if not isinstance(value, list):
                raise ValueError(f"{iid}: {key} must be a list")
            metadata[key] = json.dumps(value)
        # Match the native task_runner row schema; no custom runner is needed.
        task = {
            "name": "swe_bench",
            "sandbox": {"provider": "e2b", "sandbox_kwargs": {"template": template}},
            "metadata": metadata,
        }
        # Place the prompt and task binding where the native runner reads them.
        item = {
            "data_source": "swe_bench/e2b",
            "prompt": [{"role": "user", "content": metadata["problem_statement"]}],
            "extra_info": {"tools_kwargs": {"task": task}},
        }
        for destination in destinations:
            splits[destination].append(item)
    # Reject empty training data before creating output files.
    if not splits["train"]:
        raise ValueError("At least one train manifest entry is required")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    for name, rows in splits.items():
        pq.write_table(pa.Table.from_pylist(rows), output / f"{name}.parquet")
    # Save the exact bindings beside the Parquet files for later inspection.
    (output / "binding_manifest.json").write_text(json.dumps(catalog, indent=2) + "\n")
    (output / "dataset_info.json").write_text(
        json.dumps(
            {
                # Record whether these outputs deliberately reuse smoke instances.
                "smoke_only": smoke_only,
                "task_count": len(catalog["instances"]),
                "counts": {k: len(v) for k, v in splits.items()},
                "source": str(path.resolve()),
            },
            indent=2,
        )
        + "\n"
    )


def setup(args):
    """Prepare a dedicated pinned checkout and idempotently apply the installer."""
    target = Path(args.target).resolve()
    revision = "04d38d47b9085709c2e3700bd913020d601a82bc"

    def git(*values, **kw):
        return subprocess.run(["git", "-C", str(target), *values], **kw)

    # Create a dedicated checkout only when the target directory is absent.
    if not target.exists():
        target.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            ["git", "clone", "--no-checkout", "https://github.com/verl-project/uni-agent.git", str(target)], check=True
        )
        git("checkout", "--detach", revision, check=True)
    # Check existing directories too; never switch a user checkout to another revision.
    actual = git("rev-parse", "HEAD", capture_output=True, text=True, check=True).stdout.strip()
    if actual != revision:
        raise SystemExit(f"Use a dedicated checkout at {revision}")
    for name in ("claude-install",):
        patch = str(ROOT.parent / "claude_local" / (name + ".patch"))
        # A successful reverse check means this exact patch is already installed.
        if git("apply", "--reverse", "--check", patch, capture_output=True).returncode == 0:
            continue
        git("apply", "--check", patch, check=True)
        git("apply", patch, check=True)
    print(f"Prepared Uni-Agent: {target}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    install = commands.add_parser("setup")
    install.add_argument("--target", default=os.environ.get("UNI_AGENT_ROOT", str(ROOT / ".runtime/uni-agent")))
    data = commands.add_parser("data")
    data.add_argument("--source", required=True)
    data.add_argument("--manifest", required=True)
    data.add_argument("--output-dir", required=True)
    data.add_argument("--smoke-only", action="store_true")
    args = parser.parse_args()
    if args.command == "setup":
        setup(args)
    else:
        prepare(args.source, args.manifest, args.output_dir, args.smoke_only)
