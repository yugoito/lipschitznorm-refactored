"""Full-batch node-classification training loop.

The three original scripts each contained their own copy of ``train()`` / ``test()`` and of
the early-stopping logic; they now all use the functions below.
"""

import time
from dataclasses import asdict, dataclass

import torch
from torch import Tensor, nn
from torch_geometric.data import Data
from tqdm import trange


@dataclass
class EpochResult:
    """Metrics of one training epoch."""

    epoch: int
    loss_train: float
    acc_train: float
    loss_val: float
    acc_val: float
    acc_test: float

    def to_dict(self) -> dict[str, float]:
        return asdict(self)


def accuracy(output: Tensor, labels: Tensor) -> Tensor:
    """Fraction of rows of ``output`` whose arg-max equals ``labels``."""
    preds = output.argmax(dim=1).type_as(labels)
    return preds.eq(labels).double().sum() / len(labels)


def train_epoch(
    model: nn.Module, data: Data, optimizer: torch.optim.Optimizer, criterion: nn.Module
) -> tuple[float, float]:
    """One full-batch gradient step on the training nodes. Returns ``(loss, accuracy)``."""
    model.train()
    optimizer.zero_grad()
    output = model(data)
    loss = criterion(output[data.train_mask], data.y[data.train_mask])
    acc = accuracy(output[data.train_mask], data.y[data.train_mask])
    loss.backward()
    optimizer.step()
    return loss.item(), acc.item()


@torch.no_grad()
def evaluate(model: nn.Module, data: Data, criterion: nn.Module) -> dict[str, float]:
    """Validation loss / accuracy and test accuracy in eval mode."""
    model.eval()
    output = model(data)
    return {
        "loss_val": criterion(output[data.val_mask], data.y[data.val_mask]).item(),
        "acc_val": accuracy(output[data.val_mask], data.y[data.val_mask]).item(),
        "acc_test": accuracy(output[data.test_mask], data.y[data.test_mask]).item(),
    }


@torch.no_grad()
def compute_test_accuracy(model: nn.Module, data: Data) -> float:
    """Accuracy on the test nodes."""
    model.eval()
    output = model(data)
    return accuracy(output[data.test_mask], data.y[data.test_mask]).item()


def fit(
    model: nn.Module,
    data: Data,
    *,
    nepoch: int,
    lr: float,
    weight_decay: float,
    lr_patience: int = 50,
    es_patience: int = -1,
    verbose: bool = True,
) -> list[EpochResult]:
    """Train ``model`` with Adam and return the metrics of every epoch.

    Behaviour of the original scripts is kept:

    * ``lr_patience > 0`` enables ``ReduceLROnPlateau`` (with PyTorch's default patience)
      on the validation loss.
    * ``es_patience > 0`` enables early stopping when the validation loss has not improved
      for ``es_patience`` epochs (checked only after epoch 5).
    """
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    criterion = nn.CrossEntropyLoss()
    lr_scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer) if lr_patience > 0 else None

    history: list[EpochResult] = []
    min_val_loss = float("inf")
    epochs_no_improve = 0
    t_initial = time.time()
    for epoch in trange(nepoch, disable=not verbose):
        t_epoch = time.time()
        loss_train, acc_train = train_epoch(model, data, optimizer, criterion)
        metrics = evaluate(model, data, criterion)
        if lr_scheduler is not None:
            lr_scheduler.step(metrics["loss_val"])

        result = EpochResult(epoch=epoch, loss_train=loss_train, acc_train=acc_train, **metrics)
        history.append(result)
        if verbose:
            print(
                f"Epoch: {epoch:04d} loss_train: {loss_train:.4f} acc_train: {acc_train:.4f} "
                f"loss_val: {result.loss_val:.4f} acc_val: {result.acc_val:.4f} "
                f"acc_test: {result.acc_test:.4f} time: {time.time() - t_epoch:.4f}s"
            )

        if es_patience > 0:
            if result.loss_val < min_val_loss:
                epochs_no_improve = 0
                min_val_loss = result.loss_val
            else:
                epochs_no_improve += 1
            if epoch > 5 and epochs_no_improve >= es_patience:
                print("Early Stopping !")
                break

    if verbose:
        print(f"Optimization Finished! Total time elapsed: {time.time() - t_initial:.4f}s")
    return history
