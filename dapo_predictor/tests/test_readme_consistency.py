import re
from pathlib import Path

ROOT = Path(__file__).parents[2]
README = ROOT / "dapo_predictor" / "README.md"
LAUNCHER = ROOT / "dapo_predictor" / "run_ews.sh"


def test_readme_shell_commands_reference_existing_recipe_scripts():
    text = README.read_text(encoding="utf-8")
    commands = re.findall(r"(?m)^\s*(?:[A-Z_]+=[^\s]+\s+)*bash\s+([^\s\\]+\.sh)", text)

    assert commands
    for command in commands:
        path = command.removeprefix("recipe/")
        assert (ROOT / path).is_file(), f"README command points to missing script: {command}"


def test_readme_launcher_environment_variables_exist_in_script():
    readme = README.read_text(encoding="utf-8")
    launcher = LAUNCHER.read_text(encoding="utf-8")
    documented = re.search(r"The launcher exposes\s+(.+?)\.", readme).group(1)
    variables = re.findall(r"`([A-Z][A-Z0-9_]*)`", documented)

    assert variables
    for variable in variables:
        assert re.search(rf"\$\{{{variable}:-", launcher), f"README documents unsupported {variable} override"


def test_readme_parameter_table_defaults_match_recipe_defaults():
    readme = README.read_text(encoding="utf-8")
    defaults = {}
    for option, default in re.findall(r"^\|\s*`([^`]+)`\s*\|\s*([^|]+)\|", readme, re.MULTILINE):
        defaults[option] = default.strip().strip("`")

    sources = {
        "backend": (ROOT / "dapo_predictor" / "config.py").read_text(encoding="utf-8"),
        "activation.min_epoch": (ROOT / "dapo_predictor" / "length_scheduler" / "lifecycle.py").read_text(
            encoding="utf-8"
        ),
        "activation.min_samples": (ROOT / "dapo_predictor" / "length_scheduler" / "lifecycle.py").read_text(
            encoding="utf-8"
        ),
        "risk_weight": (ROOT / "dapo_predictor" / "predictor_worker.py").read_text(encoding="utf-8"),
        "ews.slots_per_server": (ROOT / "dapo_predictor" / "ews_manager.py").read_text(encoding="utf-8"),
    }
    source_patterns = {
        "backend": r'predictor\.backend\s*=\s*"([^"]+)"',
        "activation.min_epoch": r"min_epoch:\s*int\s*=\s*(\d+)",
        "activation.min_samples": r"min_samples:\s*int\s*=\s*(\d+)",
        "risk_weight": r'cfg\.get\("risk_weight",\s*([0-9.]+)\)',
        "ews.slots_per_server": r'cfg\.get\("slots_per_server",\s*(\d+)\)',
    }

    for option, source in sources.items():
        match = re.search(source_patterns[option], source)
        assert match, f"could not find implementation default for {option}"
        assert defaults.get(option) == match.group(1), (
            f"README default for {option} is {defaults.get(option)!r}; implementation uses {match.group(1)!r}"
        )
