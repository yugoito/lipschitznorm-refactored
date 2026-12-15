"""PairNorm (Zhao & Akoglu, ICLR 2020)."""

import torch
from torch import Tensor, nn
from torch_geometric.utils import scatter


class PairNorm(nn.Module):
    """Center node features and rescale them so that their mean squared norm is ``s**2``.

    Args:
        s: Target root-mean-square norm of the output rows.
    """

    def __init__(self, s: float = 1) -> None:
        super().__init__()
        self.s = s

    def forward(self, x: Tensor, batch: Tensor | None = None) -> Tensor:
        """Normalize ``x`` of shape ``[N, F]``; ``batch`` assigns nodes to graphs."""
        if batch is None:
            batch = torch.zeros(x.size(0), dtype=torch.long, device=x.device)

        x_c = x - scatter(x, batch, dim=0, reduce="mean")[batch]
        rms = scatter((x_c * x_c).sum(dim=-1, keepdim=True), batch, dim=0, reduce="mean").sqrt()
        return self.s * x_c / rms[batch]
