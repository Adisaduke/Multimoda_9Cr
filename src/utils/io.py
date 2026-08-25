"""
IO helpers.

Centralizes save/load logic so, e.g., "how do we save a results dict"
is answered once and reused everywhere (Phase 9 evaluation, Phase 14
publication assets, etc.) instead of reinvented per module.
"""

import json
from pathlib import Path


def save_json(data: dict, path: str) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(data, f, indent=2)


def load_json(path: str) -> dict:
    with open(path, "r") as f:
        return json.load(f)
