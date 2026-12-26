"""Verify pinned recipe source patches and optionally replay it in new checkouts."""

import argparse
import hashlib
import json
import os
import re
import subprocess
from pathlib import Path

RECIPE_DIR = Path(__file__).resolve().parent.parent
PATCH_DIR = RECIPE_DIR / "patch"
LOCK_FILE = Path(__file__).with_name("source-lock-post7.json")


def git(repo, *args, patch=None):
    return (
        subprocess.run(
            ["git", "-C", str(repo), "-c", "core.autocrlf=false", *args],
            input=patch,
            stdout=subprocess.PIPE,
            check=True,
            env={**os.environ, "GIT_TERMINAL_PROMPT": "0"},
        )
        .stdout.decode()
        .strip()
    )


def verify(manifest, patch_dir):
    patch_dir = patch_dir.resolve()
    result = {}
    listed = set()
    for repo, pin in manifest["sources"].items():
        if not re.fullmatch(r"[A-Za-z0-9_-]+", repo):
            raise ValueError(f"Invalid repository name {repo}")
        if not pin["repository"].startswith("https://"):
            raise ValueError(f"Expected an HTTPS repository for {repo}")
        for key in ("commit", "expected_candidate_tree"):
            if not re.fullmatch(r"[0-9a-f]{40}", pin[key]):
                raise ValueError(f"Invalid {key} for {repo}")
        patches = []
        for name in pin.get("candidate_patch_series", ()):
            path = (patch_dir / name).resolve()
            if not path.is_relative_to(patch_dir) or path.suffix != ".patch" or path in listed:
                raise ValueError(f"Invalid or duplicate patch path for {repo}: {name}")
            listed.add(path)
            patches.append(path.read_bytes())
        if patches and hashlib.sha256(b"".join(patches)).hexdigest() != pin["candidate_patch_series_sha256"]:
            raise ValueError(f"Patch series SHA-256 mismatch for {repo}")
        result[repo] = patches
    for artifact, pin in manifest.get("artifact_patches", {}).items():
        path = (patch_dir / pin["patch"]).resolve()
        if not path.is_relative_to(patch_dir) or path.suffix != ".patch" or path in listed:
            raise ValueError(f"Invalid artifact patch path for {artifact}")
        listed.add(path)
        if hashlib.sha256(path.read_bytes()).hexdigest() != pin["patch_sha256"]:
            raise ValueError(f"Artifact patch SHA-256 mismatch for {artifact}")
    if listed != {path.resolve() for path in patch_dir.rglob("*.patch")}:
        raise ValueError("Patch directory and source manifest contain different files")
    return result


def replay(sources, patches_by_repo, output):
    output.mkdir(parents=True, exist_ok=False)
    bridge = "MindSpeed-Bridge"
    gitlinks = sources.get(bridge, {}).get("gitlinks", {})
    for repo, pin in sources.items():
        checkout = output / bridge / "3rdparty" / repo if repo in gitlinks else output / repo
        checkout.mkdir(parents=True, exist_ok=repo in gitlinks)
        git(checkout, "init", "--quiet")
        git(checkout, "-c", "credential.helper=", "fetch", "--no-tags", "--depth=1", pin["repository"], pin["commit"])
        git(checkout, "checkout", "--quiet", "--detach", pin["commit"])
        if repo in gitlinks and pin["commit"] != gitlinks[repo]:
            raise ValueError(f"{repo} does not match the pinned Bridge gitlink")
        for patch in patches_by_repo[repo]:
            git(checkout, "apply", "--index", "--check", "-", patch=patch)
            git(checkout, "apply", "--index", "-", patch=patch)
        tree = git(checkout, "write-tree")
        if tree != pin["expected_candidate_tree"]:
            raise ValueError(f"{repo}: expected {pin['expected_candidate_tree']}, got {tree}")
        print(repo, pin["commit"], tree, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="New directory for anonymous source fetch and patch replay")
    parser.add_argument("--source-profile", choices=("post7",), default="post7")
    options = parser.parse_args()
    if options.output is not None and (options.output.exists() or options.output.is_symlink()):
        parser.error(f"choose a new source directory: {options.output}")
    manifest = json.loads(LOCK_FILE.read_text(encoding="utf-8"))
    patches = verify(manifest, PATCH_DIR)
    print(f"Verified {len(patches)} source pins and {sum(map(len, patches.values()))} patches", flush=True)
    if options.output is not None:
        replay(manifest["sources"], patches, options.output)


if __name__ == "__main__":
    main()
