"""Train the deep Graph Transformer (DeepGT) on Cora / PubMed with increasing depth.

Every (normalization, depth) pair of ``--norms`` x ``--layers`` is trained ``--nexps`` times.

Example:
    uv run python scripts/train_deepgt_depth.py --device -1 --dataset Cora \
        --norms None lipschitznorm --layers 2 5 10 --heads 1 --nepoch 200 --lr 0.001
"""

from lipschitznorm.cli import DEFAULT_LAYERS, build_parser
from lipschitznorm.data import load_planetoid
from lipschitznorm.models import DeepGT
from lipschitznorm.training import make_output_dir, run_trials, save_results
from lipschitznorm.utils import get_device

DEFAULT_NORMS = ["None", "layernorm", "lipschitznorm", "lipschitznorm+layernorm"]
# The original script always used a patience of 400 for the Graph Transformer.
DEFAULT_ES_PATIENCE = 400


def main() -> None:
    parser = build_parser(
        default_norms=DEFAULT_NORMS, default_layers=DEFAULT_LAYERS, default_es_patience=DEFAULT_ES_PATIENCE
    )
    opt = parser.parse_args()
    output_dir = make_output_dir(opt, script="train_deepgt_depth.py")
    device = get_device(opt.device)

    dataset, data = load_planetoid(opt.datadir, opt.dataset)
    data = data.to(device)
    print(data)

    summaries = []
    for norm in opt.norms:
        for num_layers in opt.layers:

            def build_model(norm: str = norm, num_layers: int = num_layers) -> DeepGT:
                return DeepGT(
                    idim=dataset.num_features,
                    hdim=opt.hidden_dim,
                    odim=dataset.num_classes,
                    num_layers=num_layers,
                    heads=opt.heads,
                    norm=norm,
                    beta=opt.beta,
                )

            summaries.append(
                run_trials(
                    build_model,
                    data,
                    opt,
                    norm=norm,
                    num_layers=num_layers,
                    es_patience=opt.es_patience,
                    output_dir=output_dir,
                )
            )
            save_results(output_dir, summaries)  # keep partial results if the run is interrupted


if __name__ == "__main__":
    main()
