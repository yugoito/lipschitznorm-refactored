"""Command-line arguments shared by the experiment scripts."""

import argparse
from collections.abc import Sequence

DEFAULT_LAYERS = [1, 5, 10, 15, 20, 25, 30, 35]


def build_parser(
    *,
    default_norms: Sequence[str] | None = None,
    default_layers: Sequence[int] | None = None,
    default_es_patience: int = -1,
) -> argparse.ArgumentParser:
    """Return the argument parser.

    ``default_norms`` / ``default_layers`` add the ``--norms`` / ``--layers`` options used by the
    depth experiments, which loop over every (normalization, depth) pair.
    """
    p = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)

    g = p.add_argument_group("data")
    g.add_argument("--datadir", type=str, default="./data", help="where datasets are downloaded")
    g.add_argument("--dataset", type=str, default="Cora", help="Planetoid dataset: Cora, CiteSeer, PubMed")
    g.add_argument(
        "--missing_rate", type=int, default=0, help="%% of non-training nodes whose features are erased"
    )

    g = p.add_argument_group("model")
    g.add_argument("--norm", type=str, default=None, help="normalization (single-run scripts)")
    g.add_argument("--beta", action="store_true", help="gated skip connection in DeepGT")
    g.add_argument("--hidden_dim", type=int, default=64, help="hidden dimension of every head")
    g.add_argument("--heads", type=int, default=8, help="number of attention heads")
    g.add_argument("--num_layers", type=int, default=3, help="number of attention layers (single-run)")
    if default_norms is not None:
        g.add_argument("--norms", nargs="+", default=list(default_norms), help="normalizations to compare")
    if default_layers is not None:
        g.add_argument(
            "--layers", nargs="+", type=int, default=list(default_layers), help="depths to compare"
        )

    g = p.add_argument_group("training")
    g.add_argument("--nepoch", type=int, default=200, help="number of epochs")
    g.add_argument("--lr", type=float, default=0.01, help="learning rate")
    g.add_argument("--weight_decay", type=float, default=5e-4, help="L2 penalty")
    g.add_argument("--lr_patience", type=int, default=50, help="> 0 enables ReduceLROnPlateau")
    g.add_argument("--es_patience", type=int, default=default_es_patience, help="> 0 enables early stopping")
    g.add_argument("--nexps", type=int, default=5, help="number of runs per configuration")
    g.add_argument("--seed", type=int, default=0, help="base random seed; run i uses seed + i")
    g.add_argument("--device", type=int, default=0, help="-1: CPU, >= 0: CUDA device id")

    g = p.add_argument_group("output")
    g.add_argument("--outputdir", type=str, default="outputs", help="root directory of the results")
    g.add_argument("--xp", type=str, default="exp", help="experiment name (suffix of the output dir)")
    g.add_argument("--save", action="store_true", help="also save the trained weights (state_dict)")
    g.add_argument("--quiet", action="store_true", help="do not print per-epoch metrics")
    return p
