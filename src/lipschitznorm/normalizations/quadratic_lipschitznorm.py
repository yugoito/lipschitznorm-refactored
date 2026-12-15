"""LipschitzNorm for dot-product (Transformer) attention (Dasoulas et al., ICML 2021, Eq. 12)."""

import torch
from torch import Tensor, nn
from torch_geometric.utils import scatter


class QuadraticLipschitzNorm(nn.Module):
    """Divide dot-product attention scores by an upper bound of their Lipschitz constant.

    Args:
        eps: Small value added to the denominator for numerical stability.
    """

    def __init__(self, eps: float = 1e-12) -> None:
        super().__init__()
        self.eps = eps

    def forward(self, Q: Tensor, K: Tensor, V: Tensor, alpha: Tensor, index: Tensor) -> Tensor:
        """Normalize ``alpha``.

        Args:
            Q: Queries of every edge, shape ``[E, H, C]``.
            K: Keys of every edge, shape ``[E, H, C]``.
            V: Values of every edge, shape ``[E, H, C]``.
            alpha: Unnormalized attention scores, shape ``[E, H]``.
            index: Target node of every edge, shape ``[E]``.

        Returns:
            Normalized scores with the same shape as ``alpha``.
        """
        Q_F = torch.norm(Q, dim=[0, 2])  # Frobenius norm of Q, per head
        K_2 = torch.norm(K, dim=-1)
        V_2 = torch.norm(V, dim=-1)
        K_inf_2 = scatter(src=K_2, index=index, dim=0, reduce="max")
        V_inf_2 = scatter(src=V_2, index=index, dim=0, reduce="max")

        uv = Q_F * K_inf_2
        uw = Q_F * V_inf_2
        vw = K_inf_2 * V_inf_2

        max_over_norms = torch.max(torch.stack([uv, uw, vw]), dim=0).values
        return alpha / (max_over_norms[index] + self.eps)


# Name used by the original code; kept for backward compatibility.
Quadratic_LipschitzNorm = QuadraticLipschitzNorm  # noqa: N816
