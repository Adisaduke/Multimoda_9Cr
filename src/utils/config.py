"""
Configuration loader.

Rule (locked in Document 3 — Research Coding Rules):
    Never hard-code paths or hyperparameters; keep them in configuration files.

This module is the single place that reads YAML configs into Python objects.
Every other module should receive its settings through this, not by opening
YAML files directly.
"""

from pathlib import Path
import yaml

CONFIG_DIR = Path(__file__).resolve().parents[2] / "configs"


def load_config(name: str) -> dict:
    """
    Load a single config file by name, e.g. load_config("dataset")
    reads configs/dataset.yaml and returns its contents as a dict.
    """
    path = CONFIG_DIR / f"{name}.yaml"
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")
    with open(path, "r") as f:
        return yaml.safe_load(f)


def load_all_configs() -> dict:
    """
    Load every config file in configs/ into one dict keyed by filename.
    Useful for run.py, which needs the full picture at once.
    """
    configs = {}
    for path in sorted(CONFIG_DIR.glob("*.yaml")):
        configs[path.stem] = load_config(path.stem)
    return configs


if __name__ == "__main__":
    # Quick manual check: python -m src.utils.config
    all_configs = load_all_configs()
    for name, content in all_configs.items():
        print(f"--- {name} ---")
        print(content)
