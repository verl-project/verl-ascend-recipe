"""Regression tests for DeepSeek-V4-Flash mbridge patches preserving non-float tensor dtypes."""

from __future__ import annotations

import re
import textwrap
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
PATCH_DIR = REPO_ROOT / "DeepSeek-V4-Flash" / "patch"

BASE_PATCH = PATCH_DIR / "mbridge.patch"
R3_PATCH = PATCH_DIR / "r3" / "mbridge.patch"
A5_PATCH = PATCH_DIR / "A5" / "mbridge_A5.patch"

HUNK_HEADER_RE = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")

# Exact _weight_to_mcore_format cast block from mbridge v0.15.1 (mbridge/core/bridge.py:767-774).
UPSTREAM_V0151_CAST_BLOCK = [
    "        if (",
    '            hasattr(self, "dtype")',
    "            and self.dtype is not None",
    '            and "expert_bias" not in mcore_weights_name',
    "        ):",
    "            hf_weights = [",
    "                w.to(self.dtype) if w.dtype != self.dtype else w for w in hf_weights",
    "            ]",
]


def _extract_file_hunks(patch_text: str, target_file: str) -> list[tuple[int, int, int, int, list[str]]]:
    """Parse all unified-diff hunks for target_file and validate hunk line counts."""
    lines = patch_text.splitlines()
    hunks: list[tuple[int, int, int, int, list[str]]] = []
    in_target = False
    i = 0
    while i < len(lines):
        line = lines[i]
        if line.startswith("diff --git "):
            in_target = line.endswith(f" b/{target_file}")
            i += 1
            continue
        if in_target and line.startswith("@@ "):
            match = HUNK_HEADER_RE.match(line)
            assert match is not None, f"Malformed hunk header: {line}"
            old_start = int(match.group(1))
            old_count = int(match.group(2)) if match.group(2) is not None else 1
            new_start = int(match.group(3))
            new_count = int(match.group(4)) if match.group(4) is not None else 1
            i += 1
            body: list[str] = []
            while i < len(lines) and not lines[i].startswith(("diff --git ", "@@ ")):
                body.append(lines[i])
                i += 1
            actual_old = sum(1 for entry in body if entry.startswith((" ", "-")))
            actual_new = sum(1 for entry in body if entry.startswith((" ", "+")))
            assert actual_old == old_count, (
                f"{target_file} hunk @{old_start}: expected {old_count} old, got {actual_old}"
            )
            assert actual_new == new_count, (
                f"{target_file} hunk @{new_start}: expected {new_count} new, got {actual_new}"
            )
            hunks.append((old_start, old_count, new_start, new_count, body))
            continue
        i += 1
    return hunks


def _validate_all_patch_hunks(patch_path: Path) -> None:
    """Validate every file and hunk header line count in a unified diff patch."""
    lines = patch_path.read_text(encoding="utf-8").splitlines()
    hunk_count = 0
    i = 0
    while i < len(lines):
        line = lines[i]
        if line.startswith("@@ "):
            match = HUNK_HEADER_RE.match(line)
            assert match is not None, f"{patch_path.name}: malformed hunk header: {line}"
            old_count = int(match.group(2)) if match.group(2) is not None else 1
            new_count = int(match.group(4)) if match.group(4) is not None else 1
            i += 1
            body: list[str] = []
            while i < len(lines) and not lines[i].startswith(("diff --git ", "@@ ")):
                if lines[i] == r"\ No newline at end of file":
                    i += 1
                    continue
                body.append(lines[i])
                i += 1
            actual_old = sum(1 for entry in body if entry.startswith((" ", "-")))
            actual_new = sum(1 for entry in body if entry.startswith((" ", "+")))
            assert actual_old == old_count, f"{patch_path.name} hunk #{hunk_count}: old {actual_old} != {old_count}"
            assert actual_new == new_count, f"{patch_path.name} hunk #{hunk_count}: new {actual_new} != {new_count}"
            hunk_count += 1
            continue
        i += 1
    assert hunk_count > 0, f"{patch_path.name} contained no diff hunks"


def _apply_cast_hunks(base_lines: list[str], patch_paths: list[Path]) -> list[str]:
    """Apply mbridge/core/bridge.py hunks touching the _weight_to_mcore_format cast block."""
    current = list(base_lines)
    for patch_path in patch_paths:
        hunks = _extract_file_hunks(patch_path.read_text(encoding="utf-8"), "mbridge/core/bridge.py")
        for _, _, _, _, body in hunks:
            if not any("hf_weights = [" in entry for entry in body):
                continue
            # Extract the contiguous cast-block slice from this hunk (stopping before unrelated trailing lines).
            old_seq: list[str] = []
            new_seq: list[str] = []
            for entry in body:
                prefix, content = entry[0], entry[1:]
                if content.strip().startswith(("if len(hf_weights)", "if self._is_expert_gemm_name")):
                    break
                if prefix in (" ", "-"):
                    old_seq.append(content)
                if prefix in (" ", "+"):
                    new_seq.append(content)
            # Trim blank lines outside the cast block.
            while old_seq and not old_seq[-1].strip():
                old_seq.pop()
            while new_seq and not new_seq[-1].strip():
                new_seq.pop()

            # Match old_seq contiguously inside current and replace with new_seq.
            matched_idx = None
            for start in range(len(current) - len(old_seq) + 1):
                if current[start : start + len(old_seq)] == old_seq:
                    matched_idx = start
                    break
            assert matched_idx is not None, (
                f"Hunk in {patch_path.name} did not apply cleanly to cast block:\n"
                f"Expected: {old_seq}\nActual: {current}"
            )
            current[matched_idx : matched_idx + len(old_seq)] = new_seq
    return current


def _compile_cast_fn(cast_lines: list[str]):
    """Compile the patched cast block into an executable Python function."""
    dedented = textwrap.dedent("\n".join(cast_lines))
    src = "def _apply_cast(self, mcore_weights_name, hf_weights):\n"
    src += textwrap.indent(dedented, "    ") + "\n"
    src += "    return hf_weights[0]\n"
    ns: dict[str, object] = {}
    exec(compile(src, "<mbridge_patched_cast>", "exec"), ns)
    return ns["_apply_cast"]


class _DummyBridge:
    _FP32_HF_PARAM_KEYS = ("expert_bias", "sink", "ape", "hc_base", "hc_fn", "hc_scale")

    def __init__(self, dtype):
        self.dtype = dtype

    def _is_fp32_hf_param(self, mcore_weights_name: str) -> bool:
        return any(k in mcore_weights_name for k in self._FP32_HF_PARAM_KEYS)


class _StubTensor:
    """Lightweight tensor stub so cast-guard behavior is verified even without torch."""

    def __init__(self, dtype: str, is_float: bool):
        self.dtype = dtype
        self._is_float = is_float

    def is_floating_point(self) -> bool:
        return self._is_float

    def to(self, dtype: str) -> _StubTensor:
        return _StubTensor(dtype=dtype, is_float=dtype.startswith("float") or dtype == "bfloat16")


@pytest.mark.parametrize("patch_path", [BASE_PATCH, R3_PATCH, A5_PATCH], ids=["base", "r3", "a5"])
def test_mbridge_patches_have_valid_unified_diff_hunks(patch_path: Path):
    assert patch_path.is_file(), f"Missing patch file: {patch_path}"
    _validate_all_patch_hunks(patch_path)


@pytest.mark.parametrize(
    "patch_chain",
    [
        [BASE_PATCH],
        [BASE_PATCH, R3_PATCH],
        [A5_PATCH],
    ],
    ids=["base", "base+r3", "a5"],
)
def test_patched_cast_block_preserves_non_float_tensors_stub(patch_chain: list[Path]):
    patched_lines = _apply_cast_hunks(UPSTREAM_V0151_CAST_BLOCK, patch_chain)
    cast_fn = _compile_cast_fn(patched_lines)
    bridge = _DummyBridge(dtype="bfloat16")

    tid2eid = _StubTensor(dtype="int64", is_float=False)
    out_tid2eid = cast_fn(bridge, "decoder.layers.0.mlp.router.tid2eid", [tid2eid])
    assert out_tid2eid.dtype == "int64"

    router_weight = _StubTensor(dtype="float32", is_float=True)
    out_weight = cast_fn(bridge, "decoder.layers.0.mlp.router.weight", [router_weight])
    assert out_weight.dtype == "bfloat16"

    expert_bias = _StubTensor(dtype="float32", is_float=True)
    out_bias = cast_fn(bridge, "decoder.layers.0.mlp.router.expert_bias", [expert_bias])
    assert out_bias.dtype == "float32"


@pytest.mark.parametrize(
    "patch_chain",
    [
        [BASE_PATCH],
        [BASE_PATCH, R3_PATCH],
        [A5_PATCH],
    ],
    ids=["base", "base+r3", "a5"],
)
def test_patched_cast_block_preserves_tid2eid_int64_torch(patch_chain: list[Path]):
    torch = pytest.importorskip("torch")

    patched_lines = _apply_cast_hunks(UPSTREAM_V0151_CAST_BLOCK, patch_chain)
    cast_fn = _compile_cast_fn(patched_lines)
    bridge = _DummyBridge(dtype=torch.bfloat16)

    # Confirm the underlying bf16 rounding hazard that corrupts 383 -> 384 and odd ids in 257..383.
    tid2eid = torch.arange(384, dtype=torch.int64)
    corrupted = tid2eid.to(torch.bfloat16).to(torch.int64)
    assert int(corrupted.max().item()) == 384
    assert not torch.equal(corrupted, tid2eid)

    # Patched cast must leave int64 tid2eid completely untouched.
    out_tid2eid = cast_fn(bridge, "decoder.layers.0.mlp.router.tid2eid", [tid2eid])
    assert out_tid2eid.dtype is torch.int64
    assert int(out_tid2eid.max().item()) == 383
    assert torch.equal(out_tid2eid, tid2eid)

    # Other non-floating-point tensors (int32 / bool) must also pass through unchanged.
    int32_table = torch.tensor([0, 257, 383], dtype=torch.int32)
    out_int32 = cast_fn(bridge, "decoder.layers.0.mlp.router.index_map", [int32_table])
    assert out_int32.dtype is torch.int32
    assert torch.equal(out_int32, int32_table)

    # Regular float32 weights must still be cast to target bfloat16.
    router_weight = torch.randn(8, 16, dtype=torch.float32)
    out_weight = cast_fn(bridge, "decoder.layers.0.mlp.router.weight", [router_weight])
    assert out_weight.dtype is torch.bfloat16

    # expert_bias must remain exempted in float32 as before.
    expert_bias = torch.randn(384, dtype=torch.float32)
    out_bias = cast_fn(bridge, "decoder.layers.0.mlp.router.expert_bias", [expert_bias])
    assert out_bias.dtype is torch.float32
    assert torch.equal(out_bias, expert_bias)
