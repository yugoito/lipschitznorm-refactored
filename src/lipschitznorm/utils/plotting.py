"""Plotting helpers."""

from collections.abc import Iterable
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # no GUI needed: figures are written to files

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from torch import nn  # noqa: E402


def plot_grad_flow(named_parameters: Iterable[tuple[str, nn.Parameter]], output_path: str | Path) -> Path:
    """Save a bar plot of the mean / max absolute gradient of every weight to ``output_path``.

    Useful for spotting vanishing / exploding gradients in deep models. Call it after
    ``loss.backward()``, e.g. ``plot_grad_flow(model.named_parameters(), "grad_flow.png")``.
    The original version called ``plt.show()``, which blocks on machines without a display.
    """
    ave_grads = []
    max_grads = []
    layers = []
    for name, param in named_parameters:
        if param.requires_grad and param.grad is not None and "bias" not in name:
            layers.append(name.replace(".weight", "").replace("layers.", ""))
            ave_grads.append(param.grad.abs().mean().item())
            max_grads.append(param.grad.abs().max().item())

    fig, ax = plt.subplots()
    positions = np.arange(len(max_grads))
    ax.bar(positions, max_grads, alpha=0.1, lw=1, color="c")
    ax.bar(positions, ave_grads, alpha=0.1, lw=1, color="b")
    ax.hlines(0, 0, len(ave_grads) + 1, lw=2, color="k")
    ax.set_xticks(range(len(ave_grads)), layers, rotation="vertical")
    ax.set_xlim(left=0, right=len(ave_grads))
    ax.set_xlabel("Layers")
    ax.set_ylabel("average gradient")
    ax.set_title("Gradient flow")
    ax.grid(True)
    ax.legend(
        [Line2D([0], [0], color=c, lw=4) for c in ("c", "b", "k")],
        ["max-gradient", "mean-gradient", "zero-gradient"],
    )
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    return output_path
