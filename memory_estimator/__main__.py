"""Estimate memory from the same Hydra overrides as the verl trainer."""

import json
from pathlib import Path

from .estimator import estimate_from_config


def main():
    try:
        import hydra
        from omegaconf import OmegaConf
    except ModuleNotFoundError as exc:
        raise SystemExit("The CLI requires the K3 verl environment. See memory_estimator/README.md.") from exc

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
