"""Verify pinned recipe source patches and optionally replay it in new checkouts."""

import argparse
import difflib
import hashlib
import json
import os
import re
import subprocess
from pathlib import Path

RECIPE_DIR = Path(__file__).resolve().parent.parent
PATCH_DIR = RECIPE_DIR / "patch"
LOCK_FILE = Path(__file__).with_name("source-lock-post7.json")


def git(repo, *args, patch=None, raw=False):
    output = (
        subprocess.run(
            ["git", "-C", str(repo), "-c", "core.autocrlf=false", "-c", "core.longpaths=true", *args],
            input=patch,
            stdout=subprocess.PIPE,
            check=True,
            env={**os.environ, "GIT_TERMINAL_PROMPT": "0"},
        )
        .stdout
    )
    return output if raw else output.decode().strip()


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
        for change in pin.get("upstream_commits", ()):
            ids = [change[k] for k in ("pr", "mr") if k in change]
            if (not re.fullmatch(r"[0-9a-f]{40}", change["commit"]) or len(ids) != 1
                    or type(ids[0]) is not int or ids[0] <= 0):
                raise ValueError(f"Invalid upstream commit for {repo}")
            if "paths" in change:
                paths = change["paths"]
                if "base" not in change or not isinstance(paths, list) or not paths or not all(
                    isinstance(path, str) and re.fullmatch(r"[a-zA-Z0-9_.-]+(?:/[a-zA-Z0-9_.-]+)*", path)
                    and not {".", "..", ".git"}.intersection(path.lower().split("/")) for path in paths
                ):
                    raise ValueError(f"Invalid upstream path selection for {repo}")
            for path in change.get("context_paths", ()):
                if path not in change.get("paths", ()) or not path.endswith(".py"):
                    raise ValueError(f"Invalid context path for {repo}")
            if "base" in change or "count" in change:
                if not re.fullmatch(r"[0-9a-f]{40}", change.get("base", "")) or not (
                    type(change.get("count")) is int and 1 <= change["count"] <= 100
                ):
                    raise ValueError(f"Invalid upstream range for {repo}")
        if "upstream_mr" in pin:
            mr = pin["upstream_mr"]
            if not isinstance(mr["number"], int) or not re.fullmatch(r"[0-9a-f]{40}", mr["commit"]):
                raise ValueError(f"Invalid upstream MR for {repo}")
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
    if listed != {path.resolve() for path in patch_dir.rglob("*.patch")}:
        raise ValueError("Patch directory and source manifest contain different files")
    return result


def transplant_lines(original, updated, target):
    """Replay upstream edits with three matching lines on at least one side."""
    old, new, dest = (text.splitlines(keepends=True) for text in (original, updated, target))
    end = len(dest)
    for tag, i, j, start, stop in reversed(difflib.SequenceMatcher(None, old, new, autojunk=False).get_opcodes()):
        if tag == "equal":
            continue
        offsets = set()
        for left, right in ((i - 3, j), (i, j + 3)):
            if left >= 0 and right <= len(old):
                context = old[left:right]
                offsets.update(
                    k + i - left for k in range(len(dest)) if dest[k : k + len(context)] == context
                )
        if len(offsets) != 1 or next(iter(offsets)) + j - i > end:
            raise ValueError(f"Missing, ambiguous or reordered upstream context at line {i + 1}")
        end = offsets.pop()
        dest[end : end + j - i] = new[start:stop]
    return b"".join(dest)


def replay(sources, patches_by_repo, output):
    output.mkdir(parents=True, exist_ok=False)
    bridge = "MindSpeed-Bridge"
    gitlinks = sources.get(bridge, {}).get("gitlinks", {})
    for repo, pin in sources.items():
        checkout = output / bridge / "3rdparty" / repo if repo in gitlinks else output / repo
        checkout.mkdir(parents=True, exist_ok=repo in gitlinks)
        git(checkout, "init", "--quiet")
        if repo in gitlinks:
            actual = git(output / bridge, "rev-parse", f"HEAD:3rdparty/{repo}")
            if actual != gitlinks[repo] or actual != pin["commit"]:
                raise ValueError(f"{repo} does not match the pinned Bridge gitlink")
        # An explicit MR head replaces the checkout, never the recorded Bridge baseline.
        revision = pin.get("upstream_mr", pin)["commit"]
        git(checkout, "-c", "credential.helper=", "fetch", "--no-tags", "--depth=1", pin["repository"], revision)
        git(checkout, "checkout", "--quiet", "--detach", revision)
        for change in pin.get("upstream_commits", ()):
            tip = change["commit"]
            count = change.get("count", 1)
            git(checkout, "-c", "credential.helper=", "fetch", "--no-tags", f"--depth={count + 1}",
                pin["repository"], tip)
            if "base" in change:
                # Use the final PR diff to avoid conflicts in intermediate revisions of the same documentation.
                base = change["base"]
                if git(checkout, "rev-parse", f"{tip}~{count}") != base:
                    raise ValueError(f"Unexpected upstream base for {repo}")
                context_paths = change.get("context_paths", ())
                paths = [path for path in change.get("paths", ()) if path not in context_paths]
                if paths or not context_paths:
                    delta = git(checkout, "diff", "--binary", "--full-index", base, tip, "--", *paths, raw=True)
                    git(checkout, "apply", "--3way", "--index", "-", patch=delta)
                for path in context_paths:
                    versions = [git(checkout, "show", f"{rev}:{path}", raw=True) for rev in (base, tip, "")]
                    blob = git(checkout, "hash-object", "-w", "--stdin", patch=transplant_lines(*versions))
                    git(checkout, "update-index", "--cacheinfo", "100644", blob, path)
                    git(checkout, "checkout-index", "--force", "--", path)
            else:
                git(checkout, "cherry-pick", "--no-commit", tip)
        for patch in patches_by_repo[repo]:
            git(checkout, "apply", "--index", "--check", "-", patch=patch)
            git(checkout, "apply", "--index", "-", patch=patch)
        # The index can be complete even when checkout skipped long paths on Windows.
        git(checkout, "diff", "--quiet", "--ignore-submodules=all")
        tree = git(checkout, "write-tree")
        if tree != pin["expected_candidate_tree"]:
            raise ValueError(f"{repo}: expected {pin['expected_candidate_tree']}, got {tree}")
        print(repo, revision, tree, flush=True)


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
