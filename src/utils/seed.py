"""
Random seed control.

Rule (locked): Set and record random seeds for every run.
This module makes seeding a single function call so no experiment
can silently skip it.
"""

import os
import random
import numpy as np


def set_seed(seed: int = 42) -> None:
    """
    Set the seed for every source of randomness used in this project.
    Call this once at the start of every script/experiment, before
    building the dataset or model.
    """
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)

    # Torch is seeded here too, but imported lazily so this module has
    # no hard dependency on torch being installed yet (Phase 1 goal:
    # environment should not error out before dependencies exist).
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    except ImportError:
        pass
