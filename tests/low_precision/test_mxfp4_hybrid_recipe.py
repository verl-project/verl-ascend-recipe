import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from low_precision.mxfp4_hybrid.tool import build_rollout_hybrid_config as hybrid_cfg

REPO_ROOT = Path(__file__).resolve().parents[2]
RECIPE = REPO_ROOT / "low_precision" / "mxfp4_hybrid"
Q35_DIR = RECIPE / "examples" / "Qwen3.5-35B-A3B"
Q30_DIR = RECIPE / "examples" / "Qwen3-30B-A3B"


def test_required_verl_and_assets_exist():
    req = (RECIPE / "REQUIRED_VERL.txt").read_text(encoding="utf-8")
    for field in ("UPSTREAM=", "MODE=", "COMMIT=", "PIP_INSTALL="):
        assert field in req
    assert (RECIPE / "install.sh").is_file()
    assert (RECIPE / "patches" / "verl_mxfp4_mxfp8_reload.diff").is_file()
    assert (RECIPE / "hooks" / "sitecustomize.py").is_file()
    assert (RECIPE / "hooks" / "w4a4_hybrid_hook.py").is_file()
    assert (RECIPE / "hooks" / "sync_opt_hook.py").is_file()
    assert (RECIPE / "hooks" / "resume_oom_fix_hook.py").is_file()


def test_build_hybrid_rollout_config_cli(tmp_path):
    out = tmp_path / "ROLLOUT_HYBRID.json"
    subprocess.run(
        [
            sys.executable,
            "-B",
            hybrid_cfg.__file__,
            "--output",
            str(out),
            "--rollout-attn-bf16",
            "--exclude-linear-attn",
        ],
        check=True,
        capture_output=True,
    )
    cfg = json.loads(out.read_text(encoding="utf-8"))
    assert cfg["format"] == "mixed-precision"
    assert any(g.get("format") == "mxfp4-pack-quantized" for g in cfg["config_groups"].values())
    assert r"re:.*self_attn\.q_proj$" in cfg["ignore"]
    assert r"re:.*linear_attn\..*$" in cfg["ignore"]


@pytest.mark.skipif(not shutil.which("bash"), reason="shell validation requires Bash")
@pytest.mark.parametrize(
    "script",
    [
        RECIPE / "install.sh",
        Q35_DIR / "run_qwen3_5_35b_mxfp4_acc.sh",
        Q35_DIR / "run_qwen3_5_35b_mxfp4_perf.sh",
        Q30_DIR / "run_qwen3_30b_mxfp4_acc.sh",
        Q30_DIR / "run_qwen3_30b_mxfp4_perf.sh",
    ],
)
def test_shell_scripts_pass_syntax_check(script):
    subprocess.run(["bash", "-n", script.as_posix()], check=True, capture_output=True)


def _capture_launcher(script: Path, tmp_path: Path, extra_env: dict[str, str] | None = None):
    cfg_path = tmp_path / "precreated_rollout.json"
    cfg_path.write_text("{}", encoding="utf-8")
    env = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith(("W4A4_", "ROLLOUT_", "ACTOR_", "CKPTS_DIR", "TE_DISABLE_"))
    }
    env["ROLLOUT_CONFIG_FILE"] = cfg_path.as_posix()
    env["CKPTS_DIR"] = (tmp_path / "ckpts").as_posix()
    if extra_env:
        env.update(extra_env)

    # Intercept exec bash + python3 so perf wrappers and acc launchers both emit env + argv safely.
    shim_dir = tmp_path / "bin"
    shim_dir.mkdir(exist_ok=True)
    py_shim = shim_dir / "python3"
    py_shim.write_text(
        "#!/usr/bin/env bash\n"
        'printf "ENV:W4A4_HYBRID_ENABLED=%s\\n" "${W4A4_HYBRID_ENABLED:-}"\n'
        'printf "ENV:W4A4_HYBRID_RHT=%s\\n" "${W4A4_HYBRID_RHT:-}"\n'
        'printf "ENV:W4A4_MX_SCALE_ALG=%s\\n" "${W4A4_MX_SCALE_ALG:-}"\n'
        'printf "ENV:W4A4_HYBRID_DOWN_PREC=%s\\n" "${W4A4_HYBRID_DOWN_PREC:-}"\n'
        'printf "ENV:W4A4_HYBRID_DOWN_BF16_LAYERS=%s\\n" "${W4A4_HYBRID_DOWN_BF16_LAYERS:-}"\n'
        'printf "ENV:W4A4_HYBRID_DGRAD_PREC=%s\\n" "${W4A4_HYBRID_DGRAD_PREC:-}"\n'
        'printf "ENV:W4A4_HYBRID_WGRAD_PREC=%s\\n" "${W4A4_HYBRID_WGRAD_PREC:-}"\n'
        'printf "ENV:PYTHONPATH=%s\\n" "${PYTHONPATH:-}"\n'
        'for arg in "$@"; do printf "ARG:%s\\n" "$arg"; done\n',
        encoding="utf-8",
    )
    py_shim.chmod(0o755)
    env["PATH"] = f"{shim_dir.as_posix()}:{env.get('PATH', '')}"

    res = subprocess.run(
        ["bash", script.as_posix()],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=True,
    )
    captured_env = {}
    captured_args = []
    for line in res.stdout.splitlines():
        if line.startswith("ENV:"):
            k, v = line[4:].split("=", 1)
            captured_env[k] = v
        elif line.startswith("ARG:"):
            captured_args.append(line[4:])
    return captured_env, captured_args


@pytest.mark.skipif(not shutil.which("bash"), reason="the launchers require Bash")
def test_qwen35_acc_and_perf_launchers(tmp_path):
    acc_env, acc_args = _capture_launcher(Q35_DIR / "run_qwen3_5_35b_mxfp4_acc.sh", tmp_path)
    assert acc_env["W4A4_HYBRID_ENABLED"] == "1"
    assert acc_env["W4A4_HYBRID_RHT"] == "32"
    assert acc_env["W4A4_MX_SCALE_ALG"] == "2"
    assert acc_env["W4A4_HYBRID_DOWN_PREC"] == "mxfp8"
    assert acc_env["W4A4_HYBRID_DOWN_BF16_LAYERS"] == "1,2,5,6"
    assert acc_env["W4A4_HYBRID_DGRAD_PREC"] == "mxfp8"
    assert acc_env["W4A4_HYBRID_WGRAD_PREC"] == "mxfp8"
    assert "low_precision/mxfp4_hybrid/hooks" in acc_env["PYTHONPATH"]
    assert "actor_rollout_ref.rollout.tensor_model_parallel_size=1" in acc_args
    assert "actor_rollout_ref.rollout.data_parallel_size=8" in acc_args
    assert "actor_rollout_ref.rollout.expert_parallel_size=1" in acc_args
    assert "actor_rollout_ref.rollout.checkpoint_engine.update_weights_bucket_megabytes=1024" in acc_args
    assert (
        "++actor_rollout_ref.rollout.engine_kwargs.vllm.compilation_config.cudagraph_capture_sizes=[1,2,4,8,16,32]"
        in acc_args
    )

    perf_env, perf_args = _capture_launcher(Q35_DIR / "run_qwen3_5_35b_mxfp4_perf.sh", tmp_path)
    assert perf_env["W4A4_HYBRID_DOWN_PREC"] == "w4a8"
    assert "trainer.experiment_name=qwen3_5_35b_mxfp4_h3_perf" in perf_args


@pytest.mark.skipif(not shutil.which("bash"), reason="the launchers require Bash")
def test_qwen30b_acc_and_perf_launchers(tmp_path):
    acc_env, acc_args = _capture_launcher(Q30_DIR / "run_qwen3_30b_mxfp4_acc.sh", tmp_path)
    assert acc_env["W4A4_HYBRID_DOWN_PREC"] == "mxfp8"
    assert acc_env["W4A4_HYBRID_DOWN_BF16_LAYERS"] == "0,1,3"
    assert "trainer.total_training_steps=200" in acc_args

    perf_env, perf_args = _capture_launcher(Q30_DIR / "run_qwen3_30b_mxfp4_perf.sh", tmp_path)
    assert perf_env["W4A4_HYBRID_DOWN_PREC"] == "w4a8"
    assert "++actor_rollout_ref.actor.megatron.override_transformer_config.recompute_method=block" in perf_args
    assert "++actor_rollout_ref.actor.megatron.override_transformer_config.recompute_num_layers=24" in perf_args


def test_w4a4_hybrid_hook_layer_policy(monkeypatch):
    import importlib

    from low_precision.mxfp4_hybrid.hooks import w4a4_hybrid_hook as hook

    assert hook.parse_layer_id("model.layers.12.mlp.experts") == 12
    assert hook.parse_layer_id("lm_head") is None
    assert hook._parse_int_set("1, 2, 5, 6") == frozenset({1, 2, 5, 6})

    monkeypatch.setenv("W4A4_HYBRID_ENABLED", "0")
    monkeypatch.setenv("W4A4_HYBRID_RHT", "32")
    monkeypatch.setenv("W4A4_HYBRID_DOWN_PREC", "w4a8")
    monkeypatch.setenv("W4A4_HYBRID_DOWN_BF16_LAYERS", "1,2,5,6")
    monkeypatch.setenv("W4A4_HYBRID_FULL_FP8_LAYERS", "39")
    monkeypatch.setenv("W4A4_HYBRID_DGRAD_PREC", "mxfp8")
    importlib.reload(hook)

    p0 = hook.get_layer_policy(0)
    assert (p0.gate_up_prec, p0.gate_up_rht, p0.down_prec, p0.down_rht, p0.dgrad_prec) == (
        "mxfp4",
        32,
        "w4a8",
        32,
        "mxfp8",
    )
    p1 = hook.get_layer_policy(1)
    assert (p1.gate_up_prec, p1.gate_up_rht, p1.down_prec, p1.down_rht) == ("mxfp4", 32, "bf16", 0)
    p39 = hook.get_layer_policy(39)
    assert (p39.gate_up_prec, p39.gate_up_rht, p39.down_prec, p39.down_rht) == ("mxfp8", 0, "mxfp8", 0)
