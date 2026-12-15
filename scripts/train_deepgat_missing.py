"""Train DeepGAT on Cora / CiteSeer / PubMed under the missing-feature setting."""

from lipschitznorm.cli import build_parser
from lipschitznorm.data import generate_missing_feature_setting, load_planetoid
from lipschitznorm.models import DeepGAT
from lipschitznorm.training import make_experiment_dir, run_trials
from lipschitznorm.utils import get_device


def main() -> None:
    opt = build_parser().parse_args()
    expfolder = make_experiment_dir(opt)
    device = get_device(opt.device)

    dataset, data = load_planetoid(opt.datadir, opt.dataset)
    data = generate_missing_feature_setting(opt.datadir, opt.dataset, data, missing_rate=opt.missing_rate)
    data = data.to(device)
    print(data)

    def build_model() -> DeepGAT:
        return DeepGAT(
            idim=dataset.num_features,
            hdim=opt.hidden_dim,
            odim=dataset.num_classes,
            heads=opt.heads,
            num_layers=opt.num_layers,
            norm=opt.norm,
        )

    run_trials(
        build_model,
        data,
        opt,
        norm=opt.norm,
        num_layers=opt.num_layers,
        es_patience=opt.es_patience,
        expfolder=expfolder,
    )


if __name__ == "__main__":
    main()
