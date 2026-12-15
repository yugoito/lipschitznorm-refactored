"""DeepGAT: a stack of GAT layers whose attention scores can be normalized (LipschitzNorm)."""

from typing import Literal, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from torch.nn import Linear, Parameter
from torch_geometric.data import Data
from torch_geometric.nn.conv import MessagePassing
from torch_geometric.nn.inits import glorot, zeros
from torch_geometric.nn.norm import PairNorm
from torch_geometric.typing import Adj, OptPairTensor, OptTensor, Size, SparseTensor
from torch_geometric.utils import add_self_loops, remove_self_loops, softmax

from lipschitznorm.normalizations.lipschitznorm import LipschitzNorm
from lipschitznorm.normalizations.neighbornorm import NeighborNorm


class DeepGATConv(MessagePassing):
    _alpha: OptTensor

    def __init__(
        self,
        in_channels: int | tuple[int, int],
        out_channels: int,
        heads: int = 1,
        concat: bool = True,
        negative_slope: float = 0.2,
        dropout: float = 0.0,
        add_self_loops: bool = True,
        bias: bool = True,
        norm: LipschitzNorm | None = None,
        **kwargs,
    ) -> None:
        super().__init__(aggr="add", node_dim=0, **kwargs)

        self.in_channels = in_channels
        self.out_channels = out_channels
        self.heads = heads
        self.concat = concat
        self.negative_slope = negative_slope
        self.dropout = dropout
        self.add_self_loops = add_self_loops
        self.num_nodes, self.num_features, self.degrees = None, None, None
        self.norm = norm  # normalization method: {lipschitznorm, neighbornorm, pairnorm, None}

        if isinstance(in_channels, int):
            self.lin_l = Linear(in_channels, heads * out_channels, bias=False)
            self.lin_r = self.lin_l
        else:
            self.lin_l = Linear(in_channels[0], heads * out_channels, False)
            self.lin_r = Linear(in_channels[1], heads * out_channels, False)
        self.att_l = Parameter(torch.Tensor(1, heads, out_channels))
        self.att_r = Parameter(torch.Tensor(1, heads, out_channels))

        if bias and concat:
            self.bias = Parameter(torch.Tensor(heads * out_channels))
        elif bias and not concat:
            self.bias = Parameter(torch.Tensor(out_channels))
        else:
            self.register_parameter("bias", None)

        self._alpha = None

        self.reset_parameters()

    def reset_parameters(self) -> None:
        glorot(self.lin_l.weight)
        glorot(self.lin_r.weight)
        glorot(self.att_l)
        glorot(self.att_r)
        zeros(self.bias)

    def forward(
        self,
        x: Tensor | OptPairTensor,
        edge_index: Adj,
        size: Size = None,
        return_attention_weights: bool | None = None,
    ) -> Tensor | tuple[Tensor, tuple[Tensor, Tensor]] | tuple[Tensor, SparseTensor]:
        r"""

        Args:
            return_attention_weights (bool, optional): If set to :obj:`True`,
                will additionally return the tuple
                :obj:`(edge_index, attention_weights)`, holding the computed
                attention weights for each edge. (default: :obj:`None`)
        """
        self.num_nodes, self.num_features = x.shape[0], x.shape[1]
        self.edge_index = edge_index

        H, C = self.heads, self.out_channels

        x_l: OptTensor = None
        x_r: OptTensor = None
        alpha_l: OptTensor = None
        alpha_r: OptTensor = None

        if isinstance(x, Tensor):
            assert x.dim() == 2, "Static graphs not supported in `GATConv`."
            x_l = x_r = self.lin_l(x).view(-1, H, C)  # Theta parameter: lin_l, lin_r

            alpha_l = (x_l * self.att_l).sum(dim=-1)
            alpha_r = (x_r * self.att_r).sum(dim=-1)

        else:
            x_l, x_r = x[0], x[1]
            assert x[0].dim() == 2, "Static graphs not supported in `GATConv`."
            x_l = self.lin_l(x_l).view(-1, H, C)  # Theta parameter: lin_l, lin_r
            alpha_l = (x_l * self.att_l).sum(dim=-1)
            if x_r is not None:
                x_r = self.lin_r(x_r).view(-1, H, C)
                alpha_r = (x_r * self.att_r).sum(dim=-1)

        assert x_l is not None
        assert alpha_l is not None

        if self.add_self_loops:
            if isinstance(edge_index, Tensor):
                num_nodes = x_l.size(0)
                if x_r is not None:
                    num_nodes = min(num_nodes, x_r.size(0))
                if size is not None:
                    num_nodes = min(size[0], size[1])
                edge_index, _ = remove_self_loops(edge_index)
                edge_index, _ = add_self_loops(edge_index, num_nodes=num_nodes)
            elif isinstance(edge_index, SparseTensor):
                edge_index = edge_index.set_diag()

        # propagate_type: (x: OptPairTensor, alpha: OptPairTensor)

        out = self.propagate(edge_index, x=(x_l, x_r), alpha=(alpha_l, alpha_r), size=size)

        alpha = self._alpha
        self._alpha = None
        self.edge_index = None

        out = out.view(-1, self.heads * self.out_channels) if self.concat else out.mean(dim=1)

        if self.bias is not None:
            out += self.bias

        if isinstance(return_attention_weights, bool):
            assert alpha is not None
            if isinstance(edge_index, Tensor):
                return out, (edge_index, alpha)
            elif isinstance(edge_index, SparseTensor):
                return out, edge_index.set_value(alpha, layout="coo")
        else:
            return out

    def message(
        self,
        x_j: Tensor,
        alpha_j: Tensor,
        alpha_i: OptTensor,
        index: Tensor,
        ptr: OptTensor,
        size_i: Optional[int],  # noqa: UP045  (PyG cannot inspect `X | None` here)
    ) -> Tensor:

        alpha = alpha_j if alpha_i is None else alpha_j + alpha_i

        if self.norm is not None:
            alpha = self.norm(x_j, att=(self.att_l, self.att_r), alpha=alpha, index=index)

        alpha = F.leaky_relu(alpha, self.negative_slope)
        alpha = softmax(alpha, index, ptr, size_i)

        self._alpha = alpha
        alpha = F.dropout(alpha, p=self.dropout, training=self.training)

        return x_j * alpha.unsqueeze(-1)

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}({self.in_channels}, {self.out_channels}, heads={self.heads})"


GATNormName = Literal["lipschitznorm", "lipschitznorm-si", "neighbornorm", "pairnorm", "pairnorm-si"]


class DeepGAT(nn.Module):
    """``num_layers`` GAT layers followed by a linear classifier.

    Args:
        idim: Number of input features.
        hdim: Hidden dimension of every head.
        odim: Number of classes.
        heads: Number of attention heads.
        num_layers: Number of GAT layers.
        norm: Normalization method. Any other value (e.g. ``None`` or ``"None"``) means none.
        ogb: Read the adjacency from ``data.adj_t`` (OGB datasets) instead of ``data.edge_index``.
    """

    def __init__(
        self,
        idim: int,
        hdim: int,
        odim: int,
        heads: int,
        num_layers: int,
        norm: GATNormName | str | None = None,
        ogb: bool = False,
    ) -> None:

        super().__init__()
        self.num_layers = num_layers
        self.norm_name = norm
        self.ogb = ogb
        # Normalization methods
        if self.norm_name == "pairnorm":
            self.norm = None
            self.pairnorm = PairNorm(scale_individually=False)
        elif self.norm_name == "pairnorm-si":
            self.norm = None
            self.pairnorm = PairNorm(scale_individually=True)
        elif self.norm_name == "lipschitznorm":
            self.norm = LipschitzNorm(scale_individually=False)
        elif self.norm_name == "lipschitznorm-si":
            self.norm = LipschitzNorm(scale_individually=True)
        elif self.norm_name == "neighbornorm":
            self.norm = NeighborNorm(scale=0.1)
        else:
            self.norm = None

        self.layers = nn.ModuleList([DeepGATConv(hdim, hdim, heads=heads, dropout=0.3, norm=self.norm)])
        for _ in range(1, num_layers):
            self.layers.append(DeepGATConv(heads * hdim, hdim, heads=heads, dropout=0.3, norm=self.norm))

        self.lin = nn.Linear(idim, hdim)
        self.fc1 = nn.Linear(heads * hdim, odim)

    def forward(self, batched_data: Data) -> Tensor:
        """Return log-probabilities of shape ``[N, odim]``."""
        if self.ogb:
            x, edge_index = batched_data.x, batched_data.adj_t
        else:
            x, edge_index = batched_data.x, batched_data.edge_index

        h = self.lin(x)
        for i, layer in enumerate(self.layers):
            h = F.dropout(h, p=0.6, training=self.training)
            h = layer(h, edge_index)
            if i < self.num_layers - 1:
                h = F.elu(h)
            if self.norm_name == "pairnorm" or self.norm_name == "pairnorm-si":
                h = self.pairnorm(h)

        return F.log_softmax(self.fc1(h), dim=1)
