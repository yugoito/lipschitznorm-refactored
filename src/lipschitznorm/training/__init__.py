"""Training / evaluation loops shared by all experiment scripts."""

from lipschitznorm.training.experiment import make_experiment_dir, run_trials
from lipschitznorm.training.loop import (
    EpochResult,
    accuracy,
    compute_test_accuracy,
    evaluate,
    fit,
    train_epoch,
)

__all__ = [
    "EpochResult",
    "accuracy",
    "evaluate",
    "fit",
    "make_experiment_dir",
    "run_trials",
    "compute_test_accuracy",
    "train_epoch",
]
