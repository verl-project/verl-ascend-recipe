"""Hydra entry point, optional so the existing JSON tools stay dependency-free."""

import json
import sys
from pathlib import Path

from .estimator import estimate_from_config


def main():
    if not any(arg.startswith(("+estimator.", "++estimator.")) for arg in sys.argv[1:]):
        from .training.__main__ import main as training_main

        return training_main()

    import hydra
    from omegaconf import OmegaConf

    @hydra.main(config_path="pkg://verl.trainer.config", config_name="ppo_trainer", version_base=None)
    def run(cfg):
        options = OmegaConf.to_container(cfg.estimator, resolve=True) if "estimator" in cfg else {}
        if "hbm_gib" not in options:
            raise ValueError("set +estimator.hbm_gib to the per-device capacity")
        output = options.pop("output", None)
        if isinstance(options.get("extras"), str):
            options["extras"] = json.loads(Path(options["extras"]).read_text(encoding="utf-8"))
        report = estimate_from_config(cfg, **options)
        report.print_summary()
        if output:
            report.export_json(output)

    run()


if __name__ == "__main__":
    main()
