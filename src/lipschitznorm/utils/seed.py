"""Random seed handling (Ten Simple Rules, rule 6)."""

import os
import random

import numpy as np
import torch


def set_seed(seed: int, deterministic: bool = False) -> None:
    """Seed Python's ``random``, NumPy and PyTorch (CPU and every CUDA device).

    Args:
        seed: The seed value.
        deterministic: Also ask PyTorch to use deterministic algorithms. Some scatter
            operations used by PyG have no deterministic CUDA implementation, so this is
            off by default; CPU runs are reproducible either way.
    """
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.use_deterministic_algorithms(True, warn_only=True)
        torch.backends.cudnn.benchmark = False
