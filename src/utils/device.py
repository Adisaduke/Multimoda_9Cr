"""
Device utility — detects whether a GPU is available and returns the
right torch.device to use.

Use this in every script that trains images (this Stage A comparison,
and later Phase 7's multimodal model) so GPU support is handled once,
consistently, instead of being reimplemented (or forgotten) per file.
"""

import torch


def get_device():
    if torch.cuda.is_available():
        device = torch.device("cuda")
        print(f"Using GPU: {torch.cuda.get_device_name(0)}")
    else:
        device = torch.device("cpu")
        print("No GPU available — using CPU (expect this to be slow for image training).")
    return device
