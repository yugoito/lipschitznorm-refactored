"""Train the deep Graph Transformer (DeepGT) on Cora / PubMed with increasing depth."""

from lipschitznorm.cli import build_parser
from lipschitznorm.data import load_planetoid
from lipschitznorm.models import DeepGT
from lipschitznorm.training import make_experiment_dir, run_trials
from lipschitznorm.utils import get_device

LAYERS = [1, 5, 10, 15, 20, 25, 30, 35]
NORMS = ["None", "layernorm", "lipschitznorm", "lipschitznorm+layernorm"]
# The original script always used a patience of 400 when early stopping was enabled.
GT_ES_PATIENCE = 400


def main() -> None:
    opt = build_parser().parse_args()
    expfolder = make_experiment_dir(opt)
    device = get_device(opt.device)

    dataset, data = load_planetoid(opt.datadir, opt.dataset)
    data = data.to(device)
    print(data)

    es_patience = GT_ES_PATIENCE if opt.es_patience > 0 else -1
    for norm in NORMS:
        for num_layers in LAYERS:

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

            run_trials(
                build_model,
                data,
                opt,
                norm=norm,
                num_layers=num_layers,
                es_patience=es_patience,
                expfolder=expfolder,
            )


if __name__ == "__main__":
    main()
