"""Rule 6 of "Ten Simple Rules": the same seed must give the same result."""

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
from torch_geometric.data import Data

from lipschitznorm.cli import build_parser
from lipschitznorm.models import DeepGAT, DeepGT
from lipschitznorm.training import fit, make_output_dir, run_trials, save_results
from lipschitznorm.utils import set_seed

from .conftest import NUM_CLASSES, NUM_FEATURES


def test_set_seed_fixes_all_generators() -> None:
    def draw() -> tuple[float, float, torch.Tensor]:
        return random.random(), float(np.random.rand()), torch.rand(3)

    set_seed(123)
    first = draw()
    set_seed(123)
    second = draw()
    assert first[:2] == second[:2]
    torch.testing.assert_close(first[2], second[2])


def train_once(graph: Data, seed: int, model_cls: type) -> list[dict[str, float]]:
    set_seed(seed)
    if model_cls is DeepGAT:
        model = DeepGAT(NUM_FEATURES, 4, NUM_CLASSES, heads=2, num_layers=3, norm="lipschitznorm")
    else:
        model = DeepGT(NUM_FEATURES, 4, NUM_CLASSES, num_layers=3, heads=2, norm="lipschitznorm")
    history = fit(model, graph, nepoch=5, lr=0.01, weight_decay=5e-4, verbose=False)
    return [r.to_dict() for r in history]


def test_same_seed_same_training(graph: Data) -> None:
    for model_cls in (DeepGAT, DeepGT):
        assert train_once(graph, 0, model_cls) == train_once(graph, 0, model_cls)


def test_different_seed_different_training(graph: Data) -> None:
    assert train_once(graph, 0, DeepGAT) != train_once(graph, 1, DeepGAT)


def make_opt(tmp_path: Path, *extra: str) -> argparse.Namespace:
    args = ["--outputdir", str(tmp_path), "--nexps", "2", "--nepoch", "3", "--quiet", "--seed", "7", *extra]
    return build_parser(default_norms=["None"], default_layers=[2]).parse_args(args)


def test_outputs_are_recorded(tmp_path: Path, graph: Data) -> None:
    opt = make_opt(tmp_path, "--xp", "unit", "--save")
    output_dir = make_output_dir(opt, script="unit-test")

    def build() -> DeepGAT:
        return DeepGAT(NUM_FEATURES, 4, NUM_CLASSES, heads=1, num_layers=2, norm=None)

    summary = run_trials(build, graph, opt, norm="None", num_layers=2, es_patience=-1, output_dir=output_dir)
    save_results(output_dir, [summary])

    assert output_dir.name.endswith("_unit")
    config = json.loads((output_dir / "config.json").read_text())
    assert config["args"]["seed"] == 7
    assert {"python", "torch", "torch_geometric", "git_commit"} <= set(config["environment"])

    results = json.loads((output_dir / "results.json").read_text())
    assert results[0]["seeds"] == [7, 8]
    assert len(results[0]["test_accs"]) == 2
    assert (output_dir / "results.csv").read_text().startswith("norm,num_layers,mean_test_acc")
    assert len(list((output_dir / "history").glob("*.json"))) == 2
    assert len(list((output_dir / "models").glob("*.pt"))) == 2


def test_run_trials_is_reproducible(tmp_path: Path, graph: Data) -> None:
    def build() -> DeepGAT:
        return DeepGAT(NUM_FEATURES, 4, NUM_CLASSES, heads=2, num_layers=2, norm="lipschitznorm")

    opt = make_opt(tmp_path)
    first = run_trials(build, graph, opt, norm="lipschitznorm", num_layers=2, es_patience=-1)
    second = run_trials(build, graph, opt, norm="lipschitznorm", num_layers=2, es_patience=-1)
    assert first.test_accs == second.test_accs
