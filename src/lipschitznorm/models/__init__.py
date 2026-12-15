"""Deep attention-based GNNs used in the experiments."""

from lipschitznorm.models.deepgat import DeepGAT, DeepGATConv
from lipschitznorm.models.deepgt import DeepGT, DeepTransformerConv

__all__ = ["DeepGAT", "DeepGATConv", "DeepGT", "DeepTransformerConv"]
