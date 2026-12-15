import json
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).parents[2]
SCRIPT = ROOT / "dapo_predictor" / "run_ews.sh"


def run_with_mock_python(tmp_path, overrides=None):
    capture = tmp_path / "argv.json"
    python = tmp_path / "mock-python"
    checkout = tmp_path / "checkout"
    config = checkout / "recipe" / "dapo" / "config" / "dapo_trainer.yaml"
    config.parent.mkdir(parents=True)
    config.touch()
    python.write_text(
        "#!/usr/bin/env python3\n"
        "import json, os, sys\n"
        "with open(os.environ['ARGV_CAPTURE'], 'w') as stream:\n"
        "    json.dump(sys.argv[1:], stream)\n",
        encoding="utf-8",
    )
    python.chmod(0o755)
    env = os.environ.copy()
    for key in (
        "BACKEND",
        "NPU_COUNT",
        "TP_SIZE",
        "BATCH_SIZE",
        "RESPONSE_LENGTH",
        "PROMPT_LENGTH",
        "ROLLOUT_N",
        "SLOTS_PER_SERVER",
        "SAVE_FREQ",
        "TOTAL_EPOCHS",
        "PREDICTOR_ENABLE",
        "MIN_EPOCH",
        "MIN_SAMPLES",
        "D2_CANDIDATE_REPORT",
    ):
        env.pop(key, None)
    env.update(
        {
            "MODEL_PATH": "/models/test-model",
            "TRAIN_FILE": "/data/train.parquet",
            "TEST_FILE": "/data/test.parquet",
            "OUTPUT_DIR": "/output/checkpoints",
            "PYTHON": str(python),
            "ARGV_CAPTURE": str(capture),
        }
    )
    if overrides:
        env.update(overrides)
    subprocess.run(["bash", str(SCRIPT)], cwd=checkout, env=env, check=True)
    return json.loads(capture.read_text(encoding="utf-8"))


def assignments(argv):
    return {item.split("=", 1)[0]: item.split("=", 1)[1] for item in argv if "=" in item}


def test_launcher_passes_default_training_values_to_entrypoint(tmp_path):
    argv = run_with_mock_python(tmp_path)
    values = assignments(argv)

    assert argv[:2] == ["-m", "recipe.dapo_predictor.main_dapo_predictor_reorder"]
    assert values["data.train_files"] == "/data/train.parquet"
    assert values["data.val_files"] == "/data/test.parquet"
    assert values["actor_rollout_ref.model.path"] == "/models/test-model"
    assert values["trainer.n_gpus_per_node"] == "2"
    assert values["actor_rollout_ref.rollout.tensor_model_parallel_size"] == "1"
    assert values["data.train_batch_size"] == "8"
    assert values["trainer.default_local_dir"] == "/output/checkpoints"


def test_launcher_applies_environment_overrides_to_training_arguments(tmp_path):
    argv = run_with_mock_python(
        tmp_path,
        {
            "NPU_COUNT": "8",
            "TP_SIZE": "2",
            "BATCH_SIZE": "16",
            "PROMPT_LENGTH": "2048",
            "RESPONSE_LENGTH": "4096",
            "ROLLOUT_N": "4",
            "SLOTS_PER_SERVER": "32",
            "TOTAL_EPOCHS": "7",
        },
    )
    values = assignments(argv)

    assert values["trainer.n_gpus_per_node"] == "8"
    assert values["actor_rollout_ref.rollout.tensor_model_parallel_size"] == "2"
    assert values["data.train_batch_size"] == "16"
    assert values["data.max_prompt_length"] == "2048"
    assert values["data.max_response_length"] == "4096"
    assert values["actor_rollout_ref.rollout.n"] == "4"
    assert values["actor_rollout_ref.rollout.max_num_seqs"] == "32"
    assert values["trainer.total_epochs"] == "7"
