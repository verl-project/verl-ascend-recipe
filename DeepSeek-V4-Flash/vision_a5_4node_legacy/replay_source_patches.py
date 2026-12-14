"""Verify a pinned recipe source archive and optionally replay it in new checkouts."""

import argparse
import hashlib
import json
import os
import re
import subprocess
import tempfile
from pathlib import Path
from zipfile import ZipFile

VERL_PATCH = Path(__file__).resolve().parent.parent / "patch/A5/verl-dsv4-vision-a5.patch"
RELEASE = "https://github.com/RiceOnlyPig/verl-ascend-recipe/releases/download/c05-post4-draft-inputs-v1"
SOURCE_PROFILES = {
    "post4": ("source-lock.json", "c05-post4-source-patches.zip"),
    "post7": ("source-lock-post7.json", "c05-post7-minimal-source-patches.zip"),
}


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


def verify(manifest, archive):
    with archive.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != manifest["source_candidate_sha256"]:
            raise ValueError("Source archive SHA-256 differs from the pinned manifest")
    result = {}
    with ZipFile(archive) as bundle:
        for repo, pin in manifest["sources"].items():
            if not re.fullmatch(r"[A-Za-z0-9_-]+", repo):
                raise ValueError(f"Invalid repository name {repo}")
            if not pin["repository"].startswith("https://"):
                raise ValueError(f"Expected an HTTPS repository for {repo}")
            for key in ("commit", "expected_candidate_tree"):
                if not re.fullmatch(r"[0-9a-f]{40}", pin[key]):
                    raise ValueError(f"Invalid {key} for {repo}")
            patches = [
                VERL_PATCH.read_bytes() if repo == "verl" and name == "patches/verl.patch" else bundle.read(name)
                for name in pin.get("candidate_patch_series", ())
            ]
            if patches and hashlib.sha256(b"".join(patches)).hexdigest() != pin["candidate_patch_series_sha256"]:
                raise ValueError(f"Patch series SHA-256 mismatch for {repo}")
            result[repo] = patches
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


def run(archive, output, lock_name):
    lock = Path(__file__).with_name(lock_name)
    manifest = json.loads(lock.read_text(encoding="utf-8"))
    patches = verify(manifest, archive)
    print(f"Verified {len(patches)} source pins and {sum(map(len, patches.values()))} patches", flush=True)
    if output is not None:
        replay(manifest["sources"], patches, output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, help="Local source patch archive. With no --output, only verify it.")
    parser.add_argument("--output", type=Path, help="New directory for anonymous source fetch and patch replay")
    parser.add_argument("--source-profile", choices=SOURCE_PROFILES, default="post7")
    options = parser.parse_args()
    if options.output is None and options.archive is None:
        parser.error("provide --output to replay the patches, or --archive to verify a local archive")
    if options.output is not None and (options.output.exists() or options.output.is_symlink()):
        parser.error(f"choose a new source directory: {options.output}")
    lock_name, archive_name = SOURCE_PROFILES[options.source_profile]
    if options.archive is not None:
        run(options.archive, options.output, lock_name)
    else:
        with tempfile.TemporaryDirectory() as tmp:
            archive = Path(tmp) / archive_name
            subprocess.run(["curl", "-fsSL", f"{RELEASE}/{archive.name}", "-o", str(archive)], check=True)
            run(archive, options.output, lock_name)
