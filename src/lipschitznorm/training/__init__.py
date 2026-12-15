"""Training / evaluation loops shared by all experiment scripts."""

from lipschitznorm.training.experiment import (
    TrialSummary,
    environment_info,
    make_output_dir,
    run_trials,
    save_results,
)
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
    "TrialSummary",
    "accuracy",
    "compute_test_accuracy",
    "environment_info",
    "evaluate",
    "fit",
    "make_output_dir",
    "run_trials",
    "save_results",
    "train_epoch",
]
