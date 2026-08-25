"""
Main entry point for the Paper 3 multimodal 9% Cr steels pipeline.

Per the locked Implementation Roadmap, this script grows one phase at
a time. Right now (Phase 1 — Project Foundation) it only proves the
environment and config system work. Do not add Phase 2+ calls here
until those modules actually exist — an import of a module that
isn't built yet is exactly the kind of "build ahead of stable ground"
this roadmap is designed to avoid.

Usage:
    python run.py
"""

from src.utils.config import load_all_configs
from src.utils.seed import set_seed
from src.utils.logger import get_logger


def main():
    logger = get_logger("phase1_foundation_check")

    logger.info("Loading all configuration files...")
    configs = load_all_configs()
    for name in configs:
        logger.info(f"  loaded config: {name}.yaml")

    seed = configs.get("training", {}).get("training", {}).get("seed", 42)
    logger.info(f"Setting global random seed to {seed}")
    set_seed(seed)

    logger.info("Phase 1 check complete: environment and config system are working.")
    logger.info("Next: Phase 2 — Dataset & Validation (needs the NETL raw data in data/raw/).")


if __name__ == "__main__":
    main()
