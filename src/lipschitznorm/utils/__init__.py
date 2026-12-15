"""General-purpose helpers."""

import torch

from lipschitznorm.utils.plotting import plot_grad_flow
from lipschitznorm.utils.seed import set_seed


def get_device(device_id: int) -> torch.device:
    """Return ``cuda:<device_id>`` or the CPU when ``device_id`` is negative."""
    if device_id > -1:
        return torch.device(f"cuda:{device_id}")
    return torch.device("cpu")


def count_parameters(model: torch.nn.Module) -> int:
    """Number of trainable parameters of ``model``."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


__all__ = ["count_parameters", "get_device", "plot_grad_flow", "set_seed"]
