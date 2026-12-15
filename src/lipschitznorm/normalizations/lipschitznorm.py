"""LipschitzNorm for GAT attention scores (Dasoulas et al., ICML 2021, Eq. 9)."""

import torch
from torch import Tensor, nn
from torch_geometric.utils import scatter


class LipschitzNorm(nn.Module):
    """Divide GAT attention scores by an upper bound of their Lipschitz constant.

    Args:
        att_norm: Constant in front of ``||a||`` (``4`` in the paper).
        recenter: Subtract the neighbourhood mean of ``x`` before computing the norms.
        scale_individually: Use one norm per attention head instead of a single norm.
        eps: Small value added to the denominator for numerical stability.
    """

    def __init__(
        self,
        att_norm: float = 4,
        recenter: bool = False,
        scale_individually: bool = True,
        eps: float = 1e-12,
    ) -> None:
        super().__init__()
        self.att_norm = att_norm
        self.eps = eps
        self.recenter = recenter
        self.scale_individually = scale_individually

    def forward(self, x: Tensor, att: tuple[Tensor, Tensor], alpha: Tensor, index: Tensor) -> Tensor:
        """Normalize ``alpha``.

        Args:
            x: Source-node features of every edge, shape ``[E, H, C]``.
            att: Attention vectors ``(a_l, a_r)``, each of shape ``[1, H, C]``.
            alpha: Unnormalized attention scores, shape ``[E, H]``.
            index: Target node of every edge, shape ``[E]``.

        Returns:
            Normalized scores with the same shape as ``alpha``.
        """
        att_l, att_r = att

        if self.recenter:
            mean = scatter(src=x, index=index, dim=0, reduce="mean")
            x = x - mean[index]

        # Squared norms are computed as a sum of squares: ``torch.norm(x) ** 2`` and ``sqrt(0)``
        # have NaN / infinite gradients when a row of ``x`` is exactly zero (e.g. after dropout).
        norm_x = (x * x).sum(dim=-1)
        max_norm = scatter(src=norm_x, index=index, dim=0, reduce="max")
        max_norm = torch.sqrt(max_norm[index] + norm_x + self.eps)  # max_j ||x_j||^2 + ||x_i||^2

        # scaling factor = 4 * ||a||, where a = [a_l | a_r]
        if self.scale_individually:
            norm_att = self.att_norm * torch.norm(torch.cat((att_l, att_r), dim=-1), dim=-1)
        else:
            norm_att = self.att_norm * torch.norm(torch.cat((att_l, att_r), dim=-1))

        return alpha / (norm_att * max_norm + self.eps)
