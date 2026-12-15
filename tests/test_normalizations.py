"""Tests for LipschitzNorm, QuadraticLipschitzNorm and PairNorm."""

import pytest
import torch
from torch_geometric.utils import scatter

from lipschitznorm.normalizations import (
    LipschitzNorm,
    PairNorm,
    Quadratic_LipschitzNorm,
    QuadraticLipschitzNorm,
)

NUM_EDGES, NUM_NODES, CHANNELS = 50, 10, 8


@pytest.fixture
def index() -> torch.Tensor:
    """Target node of every edge; every node receives at least one edge."""
    index = torch.randint(0, NUM_NODES, (NUM_EDGES,), generator=torch.Generator().manual_seed(1))
    index[:NUM_NODES] = torch.arange(NUM_NODES)
    return index


def gat_inputs(heads: int) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor], torch.Tensor]:
    g = torch.Generator().manual_seed(2)
    x = torch.randn(NUM_EDGES, heads, CHANNELS, generator=g)
    att = (torch.randn(1, heads, CHANNELS, generator=g), torch.randn(1, heads, CHANNELS, generator=g))
    alpha = (x * att[0]).sum(-1) + (x * att[1]).sum(-1)
    return x, att, alpha


# ---------------------------------------------------------------- LipschitzNorm
@pytest.mark.parametrize("heads", [1, 4])
@pytest.mark.parametrize("scale_individually", [True, False])
def test_lipschitznorm_keeps_shape(index: torch.Tensor, heads: int, scale_individually: bool) -> None:
    x, att, alpha = gat_inputs(heads)
    out = LipschitzNorm(scale_individually=scale_individually)(x, att, alpha, index)
    assert out.shape == alpha.shape
    assert torch.isfinite(out).all()


@pytest.mark.parametrize("heads", [1, 4])
def test_lipschitznorm_bounds_scores(index: torch.Tensor, heads: int) -> None:
    """|a^T [x_i | x_j]| <= ||a|| * sqrt(||x_i||^2 + ||x_j||^2), so normalized scores are at most 1/4."""
    x, att, alpha = gat_inputs(heads)
    out = LipschitzNorm(scale_individually=True)(x, att, alpha, index)
    assert out.abs().max() <= 0.25 + 1e-6


@pytest.mark.parametrize("heads", [1, 4])
@pytest.mark.parametrize("scale", [0.01, 10.0, 1000.0])
def test_lipschitznorm_is_scale_invariant(index: torch.Tensor, heads: int, scale: float) -> None:
    """Multiplying the features by a constant must not change the normalized scores."""
    x, att, alpha = gat_inputs(heads)
    norm = LipschitzNorm()
    expected = norm(x, att, alpha, index)
    actual = norm(scale * x, att, scale * alpha, index)
    torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-6)


def test_lipschitznorm_uses_per_head_maximum(index: torch.Tensor) -> None:
    """Regression test: with several heads, head h must only use the norms of head h."""
    x, att, alpha = gat_inputs(heads=4)
    out = LipschitzNorm(scale_individually=True)(x, att, alpha, index)
    for h in range(4):
        out_h = LipschitzNorm(scale_individually=True)(
            x[:, h : h + 1], (att[0][:, h : h + 1], att[1][:, h : h + 1]), alpha[:, h : h + 1], index
        )
        torch.testing.assert_close(out[:, h : h + 1], out_h)


def test_lipschitznorm_recenter_runs_and_differs(index: torch.Tensor) -> None:
    x, att, alpha = gat_inputs(heads=2)
    x = x + 5.0  # a large common offset that re-centering removes
    plain = LipschitzNorm(recenter=False)(x, att, alpha, index)
    centered = LipschitzNorm(recenter=True)(x, att, alpha, index)
    assert centered.shape == plain.shape
    assert not torch.allclose(centered, plain)


# -------------------------------------------------------- QuadraticLipschitzNorm
@pytest.mark.parametrize("heads", [1, 4])
def test_quadratic_lipschitznorm_keeps_shape(index: torch.Tensor, heads: int) -> None:
    g = torch.Generator().manual_seed(3)
    q, k, v = (torch.randn(NUM_EDGES, heads, CHANNELS, generator=g) for _ in range(3))
    alpha = (q * k).sum(-1)
    out = QuadraticLipschitzNorm()(q, k, v, alpha, index)
    assert out.shape == alpha.shape
    assert torch.isfinite(out).all()


def test_quadratic_lipschitznorm_scales_like_inverse_square(index: torch.Tensor) -> None:
    """Q, K, V all scaled by c: alpha grows like c^2 and the bound like c^2, so the output is unchanged."""
    g = torch.Generator().manual_seed(4)
    q, k, v = (torch.randn(NUM_EDGES, 2, CHANNELS, generator=g) for _ in range(3))
    alpha = (q * k).sum(-1)
    norm = QuadraticLipschitzNorm()
    expected = norm(q, k, v, alpha, index)
    c = 7.0
    actual = norm(c * q, c * k, c * v, c**2 * alpha, index)
    torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-6)


def test_quadratic_lipschitznorm_old_name_is_alias() -> None:
    assert Quadratic_LipschitzNorm is QuadraticLipschitzNorm


# --------------------------------------------------------------------- PairNorm
@pytest.mark.parametrize("s", [1.0, 0.5, 3.0])
def test_pairnorm_centers_and_rescales(s: float) -> None:
    x = torch.randn(30, 16, generator=torch.Generator().manual_seed(5)) * 4 + 2
    out = PairNorm(s=s)(x)
    torch.testing.assert_close(out.mean(dim=0), torch.zeros(16), atol=1e-5, rtol=0)
    mean_sq_norm = (out**2).sum(dim=-1).mean()
    torch.testing.assert_close(mean_sq_norm, torch.tensor(s**2), rtol=1e-4, atol=1e-5)


def test_pairnorm_normalizes_each_graph_of_a_batch() -> None:
    x = torch.randn(20, 4, generator=torch.Generator().manual_seed(6))
    batch = torch.tensor([0] * 8 + [1] * 12)
    out = PairNorm()(x, batch)
    means = scatter(out, batch, dim=0, reduce="mean")
    torch.testing.assert_close(means, torch.zeros(2, 4), atol=1e-5, rtol=0)
