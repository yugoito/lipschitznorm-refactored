"""Train DeepGAT on Cora / CiteSeer / PubMed with increasing depth."""

from lipschitznorm.cli import build_parser
from lipschitznorm.data import load_planetoid
from lipschitznorm.models import DeepGAT
from lipschitznorm.training import make_experiment_dir, run_trials
from lipschitznorm.utils import get_device

LAYERS = [1, 5, 10, 15, 20, 25, 30, 35]
NORMS = ["None", "maxnorm", "pairnorm-si", "pairnorm"]


def main() -> None:
    opt = build_parser().parse_args()
    expfolder = make_experiment_dir(opt)
    device = get_device(opt.device)

    dataset, data = load_planetoid(opt.datadir, opt.dataset)
    data = data.to(device)
    print(data)

    for norm in NORMS:
        for num_layers in LAYERS:

            def build_model(norm: str = norm, num_layers: int = num_layers) -> DeepGAT:
                return DeepGAT(
                    idim=dataset.num_features,
                    hdim=opt.hidden_dim,
                    odim=dataset.num_classes,
                    heads=opt.heads,
                    num_layers=num_layers,
                    norm=norm,
                )

            run_trials(
                build_model,
                data,
                opt,
                norm=norm,
                num_layers=num_layers,
                es_patience=opt.es_patience,
                expfolder=expfolder,
            )


if __name__ == "__main__":
    main()
