# SPDX-License-Identifier: Apache-2.0
"""CPU checks. Set WORKSPACE_DIR to a --source-only checkout before running pytest."""

import ast
import os
import shlex
import subprocess
from pathlib import Path
from unittest.mock import patch

import pytest

torch = pytest.importorskip("torch")
ROOT = Path(__file__).resolve().parent
WORK = Path(os.environ.get("WORKSPACE_DIR", "/nonexistent"))
needs_sources = pytest.mark.skipif(not (WORK / "verl/.git").exists(), reason="run install.sh --source-only")


@needs_sources
def test_patch_imports():
    """Check cross-repo Python imports without importing NPU libraries."""
    modules = {"q4_textgr_chunks": ROOT / "ops/q4_textgr_chunks.py"}
    required = set()
    for repo in ("verl", "FSDPTurbo", "vllm", "vllm-ascend"):
        folder = WORK / repo
        for path in folder.glob("q4_*.py"):
            # The actor and rollout may carry the same helper on PYTHONPATH.
            other = modules.setdefault(path.stem, path)
            assert other.read_bytes() == path.read_bytes(), (other, path)
        changed = subprocess.check_output(
            ["git", "diff", "--cached", "--name-only", "--", "*.py"], cwd=folder, text=True
        )
        assert changed.strip(), f"Missing staged patch in {folder}"
        for name in changed.splitlines():
            path = folder / name
            for node in ast.walk(ast.parse(path.read_bytes(), filename=str(path))):
                if isinstance(node, ast.ImportFrom) and node.module:
                    required.add(node.module)
                elif isinstance(node, ast.Import):
                    required.update(alias.name for alias in node.names)
    missing = {name for name in required if name.startswith("q4_") and name not in modules}
    assert not missing


@pytest.mark.parametrize("save", [False, True])
@pytest.mark.parametrize("gate", [None, 1])
@pytest.mark.parametrize("length", [1, 128, 129, 257])
def test_chunks(monkeypatch, length, gate, save):
    monkeypatch.syspath_prepend(str(ROOT / "ops"))
    from q4_textgr_chunks import forward

    sizes = []

    def fake_op(rows, down, up, *, w_gate, channels, gamma, eps, need_backward):
        assert rows.is_contiguous()
        assert (down, up, w_gate, channels, gamma, eps, need_backward) == (2, 3, gate, 4, 5, 1e-6, save)
        sizes.append(rows.shape[1])
        empty = rows.new_empty(0)
        return (rows, rows if gate else empty, *([rows] * 3 if save else [empty] * 3))

    x = torch.arange(length * 2).reshape(1, length, 2)
    with patch.object(torch.ops.cann_ops_transformer, "text_gated_residual", fake_op, create=True):
        outputs = forward(x, 2, 3, gate, 5, 4, 1e-6, save)
    assert sizes == [min(128, length - i) for i in range(0, length, 128)]
    for value, present in zip(outputs, [True, gate, save, save, save], strict=True):
        assert torch.equal(value, x) if present else value.numel() == 0


@needs_sources
def test_capture_and_recount(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(WORK / "verl"))
    monkeypatch.syspath_prepend(str(ROOT))
    monkeypatch.setenv("Q4_EXACT_EVIDENCE", str(tmp_path))
    from check_evidence import summarize
    from q4_logprob_evidence import capture

    a = torch.tensor([[0.0, -1.0, 2.0]])
    b = torch.tensor([[-0.0, -1.0, 3.0]])
    mask = torch.tensor([[1, 1, 0]])
    capture(a, b, mask, "old", step=1)
    with pytest.raises(ValueError, match="No valid update"):
        summarize(tmp_path, 1)
    capture(a, a, mask, "update")
    with pytest.raises(ValueError, match="Expected old steps"):
        summarize(tmp_path, 2)
    result = summarize(tmp_path, 1)
    assert result["old"] == {"files": 1, "tokens": 2, "bad": 1, "ratio": 0.5, "max_abs_diff": 0.0}
    assert result["update"]["bad"] == 0


@needs_sources
@pytest.mark.parametrize("mode", ["train", "exact"])
def test_hydra_config(tmp_path, mode):
    from hydra import compose, initialize_config_dir

    (tmp_path / "config.json").write_text('{"model_type":"qwen4_moe","text_config":{"ple_layer_ids":[0]}}')
    (tmp_path / "train.jsonl").touch()
    (tmp_path / "test.parquet").touch()
    env = {
        "PATH": os.environ["PATH"],
        "WORKSPACE_DIR": str(WORK),
        "MODEL_PATH": str(tmp_path),
        "TRAIN_FILE": str(tmp_path / "train.jsonl"),
        "TEST_FILE": str(tmp_path / "test.parquet"),
        "MODE": mode,
        "Q4_EXACT_EVIDENCE": "/unused",
    }
    cmd = ["bash", str(ROOT / "examples/run_qwen4_35b_a3b_fsdp_turbo.sh"), "--dry-run"]
    preview = subprocess.check_output(cmd, env=env, text=True)
    overrides = shlex.split(preview.splitlines()[-1])[3:]
    with initialize_config_dir(config_dir=str(WORK / "verl/verl/trainer/config"), version_base=None):
        cfg = compose(config_name="ppo_trainer", overrides=overrides)
    worker = cfg.actor_rollout_ref
    assert worker.actor.strategy == worker.ref.strategy == "fsdp_turbo"
    assert worker.actor.use_kl_loss and worker.rollout.calculate_log_probs
    assert worker.rollout.n == 5 and worker.rollout.tensor_model_parallel_size == 4
    assert (cfg.data.max_prompt_length, cfg.data.max_response_length) == (1024, 2048)
    assert not cfg.algorithm.rollout_correction.bypass_mode
    assert cfg.ray_kwargs.ray_init.address == "local"
    ray_env = cfg.ray_kwargs.ray_init.runtime_env.env_vars
    assert ("Q4_EXACT_EVIDENCE" in ray_env) == (mode == "exact")
    for folder in ("verl", "FSDPTurbo", "vllm", "vllm-ascend", "textgr"):
        assert str(WORK / folder) in ray_env.PYTHONPATH.split(os.pathsep)


@needs_sources
@pytest.mark.parametrize("installed", ["3.6.0.post2", "3.6.0.post3"])
def test_training_install_preserves_container(monkeypatch, tmp_path, installed):
    monkeypatch.setenv("WORKSPACE_DIR", str(tmp_path))
    monkeypatch.syspath_prepend(str(ROOT))
    import runtime

    monkeypatch.setattr(runtime, "ROOT", tmp_path)
    monkeypatch.setattr(runtime.sys, "prefix", str(tmp_path / "venv"))
    (tmp_path / "verl").symlink_to(WORK / "verl", target_is_directory=True)
    versions = {"triton-ascend": installed, "torch": "2.10.0+cpu", "torch-npu": "2.10.0.post7"}

    def lookup(name):
        if name not in versions:
            raise runtime.metadata.PackageNotFoundError(name)
        return versions[name]

    with patch.object(runtime.metadata, "version", lookup), patch.object(runtime.subprocess, "run") as run:
        runtime.install_training_deps()
    command = run.call_args.args[0]
    assert "TransferQueue==0.1.12" in command
    assert not any(arg.startswith("triton") for arg in command)
    pins = (tmp_path / "image-constraints.txt").read_text().splitlines()
    assert f"triton-ascend=={installed}" in pins and "torch==2.10.0+cpu" in pins


@pytest.mark.parametrize("native", [True, False])
def test_overlay_in_existing_custom_ops_dir(monkeypatch, tmp_path, native):
    from types import SimpleNamespace

    monkeypatch.setenv("WORKSPACE_DIR", str(tmp_path))
    monkeypatch.syspath_prepend(str(ROOT))
    import runtime

    monkeypatch.setattr(runtime, "ROOT", tmp_path)
    monkeypatch.delenv("TEXTGR_SOURCE_ROOT", raising=False)
    monkeypatch.delenv("TEXTGR_SO", raising=False)
    if native:
        extension = tmp_path / "local.so"
        extension.touch()
        monkeypatch.setenv("TEXTGR_SO", str(extension))
    else:
        extension = ROOT / "ops/q4_textgr_chunks.py"

    image = tmp_path / "image"
    for name in ("vllm", "vllm_ascend"):
        (image / name).mkdir(parents=True)
        (image / name / "_version.py").touch()
        (tmp_path / runtime.REPOS[name] / name).mkdir(parents=True)
    source = image / "vllm_ascend"
    dest = tmp_path / "vllm-ascend/vllm_ascend"
    (source / "_build_info.py").touch()
    (source / "vllm_ascend_C.so").touch()
    (source / "_cann_ops_custom/vendors").mkdir(parents=True)
    (dest / "_cann_ops_custom").mkdir()
    (dest / "_cann_ops_custom/.gitkeep").touch()

    def spec(name):
        return SimpleNamespace(origin=str(image / name / "__init__.py"))

    with patch.object(runtime.importlib.util, "find_spec", spec):
        runtime.prepare()
        runtime.prepare()
    assert (dest / "_cann_ops_custom/.gitkeep").is_file()
    assert (dest / "_cann_ops_custom/vendors").resolve() == source / "_cann_ops_custom/vendors"
    assert (tmp_path / "textgr" / ("q4_textgr_chunks" + extension.suffix)).resolve() == extension
