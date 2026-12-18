#!/usr/bin/env python3
"""Convert exported AgentENV metadata without sampling or changing dataset splits.

The native runner expects E2B configuration fields; exported AgentENV rows use
older names. Convert these before training so native tasks can read them directly.
"""

import argparse
import json
from copy import deepcopy
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq


def convert(row):
    """Normalize one task binding, preserving the prompt and other row fields."""
    # Normalize a copy so callers keep the original dataset row.
    row = deepcopy(row)
    task = row["extra_info"]["tools_kwargs"]["task"]
    metadata = task["metadata"]
    # Older prepared files used a custom task name; recover the source benchmark.
    if task["name"] == "agentenv_swe_v2":
        task["name"] = metadata["source_task"]
    if task["name"] not in ("swe_bench", "swe_rebench"):
        raise ValueError("Expected a SWE-bench or SWE-rebench task")
    if task.pop("eval_build_commands", None):
        raise ValueError("Move custom build commands into the native benchmark install configuration")

    # Replace the legacy template binding with native E2B provider arguments.
    # Arrow structs fill absent fields with None when rows use different schemas.
    sandbox = task["sandbox"] = {key: value for key, value in task["sandbox"].items() if value is not None}
    if sandbox["provider"] == "agentenv":
        template = sandbox.pop("template_id")
        if sandbox.pop("image", template) != template:
            raise ValueError("Conflicting AgentENV template IDs")
        if sandbox.pop("workdir", "/testbed") != "/testbed":
            raise ValueError("Native SWE tasks use /testbed")
        sandbox.pop("architecture", None)
        # Keep export provenance out of the native provider's strict config.
        provenance = {
            key: sandbox.pop(key)
            for key in ("build_id", "template_alias", "original_image", "verification_status")
            if key in sandbox
        }
        if provenance:
            existing = metadata.setdefault("agentenv_export", {})
            if any(key in existing and existing[key] != value for key, value in provenance.items()):
                raise ValueError("Conflicting AgentENV export metadata")
            existing.update(provenance)
        sandbox["provider"] = "e2b"
        options = sandbox.setdefault("sandbox_kwargs", {})
        if options.get("template", template) != template:
            raise ValueError("Conflicting E2B template ID")
        options["template"] = template
        options.setdefault("user", "root")
    if sandbox["provider"] != "e2b" or not sandbox.get("sandbox_kwargs", {}).get("template"):
        raise ValueError("Expected an E2B template ID")

    # Check the fields consumed by the selected native task, without changing them.
    required = ["instance_id", "repo", "base_commit", "test_patch", "problem_statement"]
    required += ["version"] if task["name"] == "swe_bench" else ["test_cmd", "log_parser"]
    for key in required:
        if metadata.get(key) is None:
            raise ValueError(f"Missing native task metadata: {key}")
    # Native SWE-bench scoring reads JSON strings; normalize exported lists too.
    for key in ("FAIL_TO_PASS", "PASS_TO_PASS"):
        tests = metadata[key]
        tests = json.loads(tests) if isinstance(tests, str) else tests
        if not isinstance(tests, list) or not all(isinstance(test, str) for test in tests):
            raise ValueError(f"Expected a test-name list: {key}")
        metadata[key] = json.dumps(tests)
    # Preserve install/test commands: native tasks own evaluation and scoring.
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError("Choose a new output file")
    # Read one existing split; the converter does not choose training/validation rows.
    rows = pq.read_table(args.input).to_pylist()
    if not rows:
        raise ValueError("Input dataset is empty")
    # Each input split stays a separate file; no sampling or split creation.
    rows = [convert(row) for row in rows]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    # Exclusive creation prevents overwriting a dataset that appeared after the check.
    with args.output.open("xb") as stream:
        pq.write_table(pa.Table.from_pylist(rows), stream)
    print(f"Wrote {len(rows)} rows to {args.output}")


if __name__ == "__main__":
    main()
