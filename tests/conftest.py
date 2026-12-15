"""Shared fixtures: small random graphs so that no dataset has to be downloaded."""

import pytest
import torch
from torch_geometric.data import Data

NUM_NODES = 12
NUM_FEATURES = 6
NUM_CLASSES = 3


@pytest.fixture
def generator() -> torch.Generator:
    return torch.Generator().manual_seed(0)


@pytest.fixture
def edge_index(generator: torch.Generator) -> torch.Tensor:
    """Random directed edges in which every node has at least one incoming edge."""
    src = torch.randint(0, NUM_NODES, (40,), generator=generator)
    dst = torch.randint(0, NUM_NODES, (40,), generator=generator)
    dst[:NUM_NODES] = torch.arange(NUM_NODES)
    return torch.stack([src, dst])


@pytest.fixture
def graph(generator: torch.Generator, edge_index: torch.Tensor) -> Data:
    """A tiny node-classification graph with the Planetoid mask layout."""
    x = torch.randn(NUM_NODES, NUM_FEATURES, generator=generator)
    y = torch.randint(0, NUM_CLASSES, (NUM_NODES,), generator=generator)
    train_mask = torch.zeros(NUM_NODES, dtype=torch.bool)
    val_mask = torch.zeros(NUM_NODES, dtype=torch.bool)
    test_mask = torch.zeros(NUM_NODES, dtype=torch.bool)
    train_mask[:4], val_mask[4:8], test_mask[8:] = True, True, True
    return Data(
        x=x, y=y, edge_index=edge_index, train_mask=train_mask, val_mask=val_mask, test_mask=test_mask
    )
