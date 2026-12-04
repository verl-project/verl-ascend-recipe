import json
import os
import shutil
import struct
import subprocess
import sys
from math import prod
from pathlib import Path

import pytest

from low_precision.tool import smart_create_quant_weight_dir as quant_dir

RECIPE = Path(__file__).resolve().parents[2] / "low_precision" / "fsdp_turbo"
EXAMPLES = RECIPE / "examples" / "Qwen3.5-35B-A3B"
EXPERTS = "model.language_model.layers.0.mlp.experts"


@pytest.fixture
def checkpoint(tmp_path):
    """A small BF16 checkpoint with both fused expert weights in each layer."""
    src = tmp_path / "source"
    src.mkdir()
    shapes = dict.fromkeys(("model.language_model.embed_tokens.weight", "lm_head.weight"), (4, 64))
    for block in ("blocks.0.attn.qkv", "blocks.0.attn.proj", "blocks.0.mlp", "merger"):
        names = (f"{block}.linear_fc1", f"{block}.linear_fc2") if block.endswith(("mlp", "merger")) else (block,)
        for name in names:
            shapes[f"model.visual.{name}.weight"] = (8, 8)
    for i in range(2):
        layer = f"model.language_model.layers.{i}"
        for proj in ("q_proj", "k_proj", "v_proj", "o_proj"):
            shapes[f"{layer}.self_attn.{proj}.weight"] = (64, 64)
        for proj in ("gate_proj", "up_proj", "down_proj"):
            shapes[f"{layer}.mlp.shared_expert.{proj}.weight"] = (64, 64)
        shapes[f"{layer}.mlp.gate.weight"] = (2, 64)
        shapes[f"{layer}.mlp.shared_expert_gate.weight"] = (1, 64)
        shapes[f"{layer}.mlp.experts.gate_up_proj"] = (2, 128, 64)
        shapes[f"{layer}.mlp.experts.down_proj"] = (2, 64, 64)

    header = {}
    offset = 0
    for name, shape in shapes.items():
        end = offset + 2 * prod(shape)
        header[name] = {"dtype": "BF16", "shape": shape, "data_offsets": [offset, end]}
        offset = end
    encoded = json.dumps(header).encode()
    encoded += b" " * (-len(encoded) % 8)
    shard = "model.safetensors"
    (src / shard).write_bytes(struct.pack("<Q", len(encoded)) + encoded + bytes(offset))
    (src / quant_dir.INDEX_FILENAME).write_text(json.dumps({"weight_map": dict.fromkeys(shapes, shard)}))
    (src / "config.json").write_text(json.dumps({"num_hidden_layers": 2, "num_experts": 2}))
    return src


def test_expert_templates_inherit_fused_exclusions_per_layer(checkpoint, tmp_path):
    output = tmp_path / "export"
    quant_dir.create_qwen3_5_quant_model_description(
        checkpoint, output, exclude_pattern=[r".*\.layers\.0\.mlp\.experts\.(gate_up_proj|down_proj)$"]
    )
    desc = json.loads((output / quant_dir.QUANT_DESC_FILENAME).read_text())
    for layer, expected in ((0, "FLOAT"), (1, "W8A8_MXFP8")):
        prefix = f"model.language_model.layers.{layer}.mlp.experts"
        for projection in ("gate_up_proj", "down_proj", "0.gate_proj.weight", "0.up_proj.weight", "0.down_proj.weight"):
            assert desc[f"{prefix}.{projection}"] == expected


@pytest.mark.parametrize(
    "pattern",
    [
        r".*\.experts\.gate_up_proj$",
        r".*\.experts\.0\.gate_proj\.weight$",
        r".*\.experts\.0\..*\.weight$",
        r".*\.experts\.1\.down_proj\.weight$",
    ],
)
def test_inconsistent_expert_quantization_preserves_previous_description(checkpoint, tmp_path, pattern):
    output = tmp_path / "export"
    output.mkdir()
    desc = output / quant_dir.QUANT_DESC_FILENAME
    desc.write_text('{"previous": true}')
    with pytest.raises(ValueError, match=r"layers\.0\.mlp\.experts"):
        quant_dir.create_qwen3_5_quant_model_description(checkpoint, output, exclude_pattern=[pattern])
    assert json.loads(desc.read_text()) == {"previous": True}


def test_validator_detects_stale_fused_weight_even_if_templates_agree(checkpoint, tmp_path):
    desc, cfg = quant_dir.create_qwen3_5_quant_model_description(checkpoint, tmp_path / "export")
    desc[f"{EXPERTS}.down_proj"] = "FLOAT"
    errors = quant_dir.validate_qwen3_5_description(desc, cfg)
    assert any(f"{EXPERTS}.down_proj" in error and "0.down_proj.weight" in error for error in errors)


def test_cli_rejects_mixed_experts_before_replacing_descriptor(checkpoint, tmp_path):
    output = tmp_path / "existing-export"
    output.mkdir()
    (checkpoint / quant_dir.QUANT_DESC_FILENAME).write_text('{"source": true}')
    target = output / quant_dir.QUANT_DESC_FILENAME
    target.write_text('{"previous": true}')
    previous_shard = output / "model.safetensors"
    previous_shard.write_bytes(b"previous checkpoint")
    result = subprocess.run(
        [
            sys.executable,
            "-B",
            quant_dir.__file__,
            str(checkpoint),
            str(output),
            "--profile",
            "qwen3_5_moe",
            "--exclude_pattern",
            r".*\.experts\.down_proj$",
            "--quiet",
        ],
        capture_output=True,
    )
    assert result.returncode != 0
    assert json.loads(target.read_text()) == {"previous": True}
    assert previous_shard.read_bytes() == b"previous checkpoint"


@pytest.mark.parametrize("profile", [[], ["--profile", "qwen3_5_moe"]], ids=["regex", "qwen3_5_moe"])
def test_cli_writes_the_selected_description(checkpoint, tmp_path, profile):
    output = tmp_path / "export"
    (checkpoint / quant_dir.QUANT_DESC_FILENAME).write_text('{"source": true}')
    subprocess.run(
        [sys.executable, "-B", quant_dir.__file__, str(checkpoint), str(output), "--quiet", *profile],
        capture_output=True,
        check=True,
    )
    desc = json.loads((output / quant_dir.QUANT_DESC_FILENAME).read_text())
    assert "source" not in desc
    assert desc[f"{EXPERTS}.gate_up_proj"] == ("W8A8_MXFP8" if profile else "FLOAT")
    assert (f"{EXPERTS}.0.up_proj.weight" in desc) == bool(profile)
    assert (output / "model.safetensors").read_bytes() == (checkpoint / "model.safetensors").read_bytes()
    assert json.loads((checkpoint / quant_dir.QUANT_DESC_FILENAME).read_text()) == {"source": True}


@pytest.mark.skipif(not shutil.which("bash"), reason="the launchers require Bash")
@pytest.mark.parametrize("arm", ["a5", "mxfp8"])
@pytest.mark.parametrize(
    ("overrides", "expected"),
    [
        ({}, ("8", "8", "8")),
        ({"NDEVICES_PER_NODE": "4"}, ("4", "4", "4")),
        ({"NDEVICES_PER_NODE": "16", "FSDP_SIZE": "8", "EP_SIZE": "4"}, ("16", "8", "4")),
    ],
)
def test_npu_launcher_passes_selected_topology_to_trainer(tmp_path, arm, overrides, expected):
    env = {k: v for k, v in os.environ.items() if k not in {"NDEVICES_PER_NODE", "FSDP_SIZE", "EP_SIZE"}}
    script = EXAMPLES / f"run_qwen3_5_35b_fsdp_turbo_{arm}.sh"
    # Capture the real launcher's argv at the trainer boundary without starting training.
    result = subprocess.run(
        ["bash", "-c", 'python3() { printf "%s\\n" "$@"; }\nsource "$1"', "test-launcher", script.as_posix()],
        cwd=tmp_path,
        env={**env, "DEVICE": "npu", **overrides},
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=True,
    )
    args = result.stdout.splitlines()
    devices, fsdp, ep = expected
    assert f"trainer.n_gpus_per_node={devices}" in args
    for worker in ("actor", "ref"):
        prefix = f"actor_rollout_ref.{worker}.fsdp_config.turbo_config.distributed"
        assert f"{prefix}.fully_shard_parallel_size={fsdp}" in args
        assert f"{prefix}.expert_parallel_size={ep}" in args
