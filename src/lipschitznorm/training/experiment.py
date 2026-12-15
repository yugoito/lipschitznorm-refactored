"""Run experiments and record everything needed to reproduce them.

Every run of a script writes to ``<outputdir>/<YYYYmmdd_HHMMSS>_<xp>/``::

    config.json        all arguments + seed, git commit, library versions
    history/*.json     per-epoch metrics of every run (raw data behind plots)
    results.json       test accuracy of every run, mean and std per configuration
    results.csv        the same table as CSV
    models/*.pt        trained weights (only with --save)
"""

import argparse
import csv
import json
import platform
import subprocess
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch_geometric
from torch import nn
from torch_geometric.data import Data

from lipschitznorm.training.loop import compute_test_accuracy, fit
from lipschitznorm.utils import count_parameters, set_seed


def _git_commit() -> str | None:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True, timeout=10
        )
        return out.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None


def environment_info() -> dict[str, Any]:
    """Versions of the software used for a run (Ten Simple Rules, rule 3)."""
    return {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "torch_geometric": torch_geometric.__version__,
        "numpy": np.__version__,
        "platform": platform.platform(),
        "git_commit": _git_commit(),
    }


def make_output_dir(opt: argparse.Namespace, script: str) -> Path:
    """Create ``<outputdir>/<datetime>_<xp>/`` and write ``config.json`` into it."""
    output_dir = Path(opt.outputdir) / f"{time.strftime('%Y%m%d_%H%M%S')}_{opt.xp}"
    output_dir.mkdir(parents=True, exist_ok=True)
    config = {"script": script, "args": vars(opt), "environment": environment_info()}
    (output_dir / "config.json").write_text(json.dumps(config, indent=2, sort_keys=True))
    print(f"Writing results to {output_dir}")
    return output_dir


@dataclass
class TrialSummary:
    """Test accuracies of all runs of one (normalization, depth) configuration."""

    norm: str | None
    num_layers: int
    seeds: list[int] = field(default_factory=list)
    test_accs: list[float] = field(default_factory=list)

    @property
    def mean(self) -> float:
        return float(np.mean(self.test_accs))

    @property
    def std(self) -> float:
        return float(np.std(self.test_accs))

    def to_dict(self) -> dict[str, Any]:
        return {**asdict(self), "mean_test_acc": self.mean, "std_test_acc": self.std}


def run_trials(
    build_model: Callable[[], nn.Module],
    data: Data,
    opt: argparse.Namespace,
    *,
    norm: str | None,
    num_layers: int,
    es_patience: int,
    output_dir: Path | None = None,
) -> TrialSummary:
    """Train ``opt.nexps`` models with seeds ``opt.seed, opt.seed + 1, ...`` and test them."""
    summary = TrialSummary(norm=norm, num_layers=num_layers)
    for exp in range(opt.nexps):
        seed = opt.seed + exp
        set_seed(seed)
        print(f"*** norm={norm} num_layers={num_layers} run={exp} seed={seed} ***")
        model = build_model().to(data.x.device)
        print(f"Number of model parameters: {count_parameters(model)}")

        history = fit(
            model,
            data,
            nepoch=opt.nepoch,
            lr=opt.lr,
            weight_decay=opt.weight_decay,
            lr_patience=opt.lr_patience,
            es_patience=es_patience,
            verbose=not opt.quiet,
        )
        acc = compute_test_accuracy(model, data)
        print(f"Test accuracy= {acc}")
        summary.seeds.append(seed)
        summary.test_accs.append(acc)

        if output_dir is not None:
            run_name = f"model={model.__class__.__name__}_norm={norm}_nl={num_layers}_seed={seed}"
            history_dir = output_dir / "history"
            history_dir.mkdir(exist_ok=True)
            (history_dir / f"{run_name}.json").write_text(
                json.dumps([r.to_dict() for r in history], indent=1)
            )
            if opt.save:
                (output_dir / "models").mkdir(exist_ok=True)
                torch.save(model.state_dict(), output_dir / "models" / f"{run_name}.pt")

    print(f"Mean test accuracy: {summary.mean:.4f} ± {summary.std:.4f}")
    return summary


def save_results(output_dir: Path, summaries: list[TrialSummary]) -> None:
    """Write ``results.json`` and ``results.csv`` (one row per configuration)."""
    rows = [s.to_dict() for s in summaries]
    (output_dir / "results.json").write_text(json.dumps(rows, indent=2))
    with open(output_dir / "results.csv", "w", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=["norm", "num_layers", "mean_test_acc", "std_test_acc", "seeds", "test_accs"]
        )
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
