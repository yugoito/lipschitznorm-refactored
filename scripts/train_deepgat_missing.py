"""Train DeepGAT on Cora / CiteSeer / PubMed under the missing-feature setting.

Example:
    uv run python scripts/train_deepgat_missing.py --device -1 --dataset Cora \
        --norm lipschitznorm --num_layers 5 --heads 4 --missing_rate 100 --nepoch 1000 --lr 0.005
"""

from lipschitznorm.cli import build_parser
from lipschitznorm.data import generate_missing_feature_setting, load_planetoid
from lipschitznorm.models import DeepGAT
from lipschitznorm.training import make_output_dir, run_trials, save_results
from lipschitznorm.utils import get_device, set_seed


def main() -> None:
    opt = build_parser().parse_args()
    output_dir = make_output_dir(opt, script="train_deepgat_missing.py")
    device = get_device(opt.device)

    set_seed(opt.seed)  # the erased nodes are drawn (and cached) with this seed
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

    summary = run_trials(
        build_model,
        data,
        opt,
        norm=opt.norm,
        num_layers=opt.num_layers,
        es_patience=opt.es_patience,
        output_dir=output_dir,
    )
    save_results(output_dir, [summary])


if __name__ == "__main__":
    main()
