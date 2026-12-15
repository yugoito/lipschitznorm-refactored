"""NeighborNorm: scale node features by their neighbourhood standard deviation."""

import torch
from torch import Tensor, nn
from torch_geometric.utils import scatter


class NeighborNorm(nn.Module):
    """Normalize node features by the standard deviation over each node's neighbourhood.

    Args:
        scale: Multiplicative constant applied after normalization.
        eps: Added inside the square root (the gradient of ``sqrt`` at 0 is ``nan``).
    """

    def __init__(self, scale: float = 1, eps: float = 1e-12) -> None:
        super().__init__()
        self.scale = scale
        self.eps = eps

    def forward(self, x: Tensor, edge_index: Tensor) -> Tensor:
        """Normalize node features ``x`` of shape ``[N, F]`` over the graph ``edge_index``."""
        index_i, index_j = edge_index[0], edge_index[1]
        mean = scatter(src=x[index_j], index=index_i, dim=0, reduce="mean")
        reduced_x = (x - mean) ** 2

        std = torch.sqrt(scatter(src=reduced_x[index_j], index=index_i, dim=0, reduce="mean") + self.eps)
        out = self.scale * x / std
        infs = torch.isinf(out)
        out[infs] = x[infs]
        return out
