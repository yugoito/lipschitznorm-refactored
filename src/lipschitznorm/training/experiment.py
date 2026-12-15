"""Repeat a training run several times and collect the test accuracies."""

import argparse
import json
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch_geometric.data import Data

from lipschitznorm.training.loop import compute_test_accuracy, fit
from lipschitznorm.utils import count_parameters


def make_experiment_dir(opt: argparse.Namespace) -> Path | None:
    """Create ``experiments/<dataset>/<datetime>/`` and dump the config when ``--save`` is set."""
    if not opt.save:
        return None
    expfolder = Path("experiments") / opt.dataset / time.strftime("%Y%m%d_%H%M%S")
    expfolder.mkdir(parents=True, exist_ok=True)
    with open(expfolder / "config.json", "w") as f:
        json.dump(vars(opt), f, sort_keys=True, indent=4)
    return expfolder


def run_trials(
    build_model: Callable[[], nn.Module],
    data: Data,
    opt: argparse.Namespace,
    *,
    norm: str | None,
    num_layers: int,
    es_patience: int,
    expfolder: Path | None = None,
) -> list[float]:
    """Train ``opt.nexps`` freshly initialised models and return their test accuracies."""
    accs: list[float] = []
    for exp in range(opt.nexps):
        print("*******************************")
        print(f"Beginning experiment {exp} with normalization {norm} ...")
        print("*******************************")
        model = build_model().to(data.x.device)
        print(model)
        print(f"Number of Model parameters:  {count_parameters(model)}")

        history = fit(
            model,
            data,
            nepoch=opt.nepoch,
            lr=opt.lr,
            weight_decay=opt.weight_decay,
            lr_patience=opt.lr_patience,
            es_patience=es_patience,
        )
        if expfolder is not None:
            filename = (
                f"model={model.__class__.__name__}_norm={norm}_nl={num_layers}"
                f"_nheads={opt.heads}_hdim={opt.hidden_dim}.pth"
            )
            torch.save([r.to_dict() for r in history], expfolder / filename)

        acc = compute_test_accuracy(model, data)
        print(f"Test accuracy= {acc}")
        accs.append(acc)
    print(f"Mean test accuracy: {np.mean(accs)}")
    return accs
