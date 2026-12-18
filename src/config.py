"""Load config.yaml (the single place for dates, paths and settings) and seed every RNG."""
import random

import numpy as np
import torch
import yaml


def load_config(path: str = "config.yaml") -> dict:
    """Return config.yaml as a dict."""
    with open(path) as f:
        return yaml.safe_load(f)


def set_seed(seed: int) -> None:
    """Seed random, numpy and torch; deterministic torch ops on CPU (CLAUDE.md 6)."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)  # raise instead of silently using a nondeterministic op
