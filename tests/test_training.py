"""Tests for the shared training loop, data helpers and utilities."""

from pathlib import Path

import pytest
import torch
from torch_geometric.data import Data

from lipschitznorm.data import generate_missing_feature_setting
from lipschitznorm.models import DeepGAT
from lipschitznorm.training import EpochResult, accuracy, compute_test_accuracy, fit
from lipschitznorm.utils import count_parameters, get_device, plot_grad_flow

from .conftest import NUM_CLASSES, NUM_FEATURES


def test_accuracy() -> None:
    output = torch.tensor([[0.9, 0.1], [0.2, 0.8], [0.7, 0.3], [0.4, 0.6]])
    labels = torch.tensor([0, 1, 1, 1])
    assert accuracy(output, labels).item() == pytest.approx(0.75)


def make_model() -> DeepGAT:
    return DeepGAT(idim=NUM_FEATURES, hdim=4, odim=NUM_CLASSES, heads=2, num_layers=2, norm="lipschitznorm")


def test_fit_smoke(graph: Data) -> None:
    history = fit(make_model(), graph, nepoch=3, lr=0.01, weight_decay=5e-4, verbose=False)
    assert len(history) == 3
    assert all(isinstance(r, EpochResult) for r in history)
    for r in history:
        assert torch.isfinite(torch.tensor(r.loss_train))
        assert 0.0 <= r.acc_val <= 1.0
    assert set(history[0].to_dict()) == {
        "epoch",
        "loss_train",
        "acc_train",
        "loss_val",
        "acc_val",
        "acc_test",
    }


def test_fit_reduces_training_loss(graph: Data) -> None:
    """Dropout makes single epochs noisy, so compare averages over the first and last epochs."""
    torch.manual_seed(0)
    history = fit(make_model(), graph, nepoch=150, lr=0.01, weight_decay=0.0, lr_patience=-1, verbose=False)
    losses = [r.loss_train for r in history]
    assert all(torch.isfinite(torch.tensor(losses)))
    assert sum(losses[-20:]) / 20 < sum(losses[:20]) / 20


def test_early_stopping_stops_before_nepoch(graph: Data) -> None:
    history = fit(make_model(), graph, nepoch=500, lr=0.5, weight_decay=0.0, es_patience=3, verbose=False)
    assert len(history) < 500


def test_test_accuracy_is_a_probability(graph: Data) -> None:
    assert 0.0 <= compute_test_accuracy(make_model(), graph) <= 1.0


@pytest.mark.parametrize("missing_rate", [0, 50, 100])
def test_missing_feature_setting(tmp_path: Path, graph: Data, missing_rate: int) -> None:
    original_x = graph.x.clone()
    data = generate_missing_feature_setting(tmp_path, "Toy", graph, missing_rate=missing_rate)
    erased = (data.x == 0).all(dim=1)
    # Training nodes always keep their features.
    assert not erased[data.train_mask].any()
    n_pool = int((~data.train_mask).sum())
    assert int(erased.sum()) == int(n_pool * missing_rate / 100)
    assert (tmp_path / "Toy" / "indices" / f"indices_missing_rate={missing_rate}.npy").exists()
    torch.testing.assert_close(data.x[~erased], original_x[~erased])


def test_missing_feature_indices_are_cached(tmp_path: Path, graph: Data) -> None:
    first = generate_missing_feature_setting(tmp_path, "Toy", graph.clone(), missing_rate=50).x
    second = generate_missing_feature_setting(tmp_path, "Toy", graph.clone(), missing_rate=50).x
    torch.testing.assert_close(first, second)


def test_get_device() -> None:
    assert get_device(-1) == torch.device("cpu")
    assert get_device(1) == torch.device("cuda:1")


def test_count_parameters() -> None:
    assert count_parameters(torch.nn.Linear(3, 2)) == 3 * 2 + 2


def test_plot_grad_flow_writes_file(tmp_path: Path, graph: Data) -> None:
    model = make_model()
    model(graph).sum().backward()
    path = plot_grad_flow(model.named_parameters(), tmp_path / "grad.png")
    assert path.exists() and path.stat().st_size > 0
