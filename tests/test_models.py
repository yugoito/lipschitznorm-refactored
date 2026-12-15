"""Smoke tests: the models run on a tiny random graph and return one row per node."""

import pytest
import torch
from torch_geometric.data import Data

from lipschitznorm.models import DeepGAT, DeepGT

from .conftest import NUM_CLASSES, NUM_FEATURES, NUM_NODES


@pytest.mark.parametrize(
    "norm", [None, "None", "lipschitznorm", "lipschitznorm-si", "pairnorm", "pairnorm-si"]
)
@pytest.mark.parametrize(("num_layers", "heads"), [(1, 1), (3, 2)])
def test_deepgat_forward(graph: Data, norm: str | None, num_layers: int, heads: int) -> None:
    model = DeepGAT(
        idim=NUM_FEATURES, hdim=4, odim=NUM_CLASSES, heads=heads, num_layers=num_layers, norm=norm
    )
    out = model(graph)
    assert out.shape == (NUM_NODES, NUM_CLASSES)
    # The model returns log-probabilities.
    torch.testing.assert_close(out.exp().sum(dim=1), torch.ones(NUM_NODES))


@pytest.mark.parametrize("norm", [None, "layernorm", "lipschitznorm", "lipschitznorm+layernorm", "pairnorm"])
@pytest.mark.parametrize(("num_layers", "heads"), [(1, 1), (3, 2)])
def test_deepgt_forward(graph: Data, norm: str | None, num_layers: int, heads: int) -> None:
    model = DeepGT(idim=NUM_FEATURES, hdim=4, odim=NUM_CLASSES, num_layers=num_layers, heads=heads, norm=norm)
    out = model(graph)
    assert out.shape == (NUM_NODES, NUM_CLASSES)
    assert torch.isfinite(out).all()


def test_deepgat_backward_gives_finite_gradients(graph: Data) -> None:
    model = DeepGAT(idim=NUM_FEATURES, hdim=4, odim=NUM_CLASSES, heads=2, num_layers=10, norm="lipschitznorm")
    model(graph).sum().backward()
    for name, param in model.named_parameters():
        assert param.grad is not None, name
        assert torch.isfinite(param.grad).all(), name
