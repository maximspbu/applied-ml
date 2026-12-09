"""Staged fine-tuning: gradual unfreezing, layer-wise learning rates, adaptive LR."""

import copy
import random
from collections.abc import Callable, Sequence
from contextlib import nullcontext
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from finetune.models import count_parameters, layer_groups

# Builds the training set for the given augmentations (they change between stages).
TrainSetFactory = Callable[[tuple[str, ...]], Dataset]


@dataclass(frozen=True)
class Stage:
    """One stage of training: the top ``trainable_groups`` layer groups are trained."""

    trainable_groups: int
    augmentations: tuple[str, ...]
    max_epochs: int


@dataclass(frozen=True)
class OptimConfig:
    head_lr: float = 1e-3
    # Learning rate of group j (0 = head) is head_lr * layer_decay ** j.
    layer_decay: float = 0.5
    weight_decay: float = 0.05
    label_smoothing: float = 0.1
    # Linear warm-up from warmup_start * lr over the first epoch of every stage,
    # so that newly unfrozen layers are not destroyed by large first updates.
    warmup_start: float = 0.1
    # Adaptive LR: multiply all LRs by plateau_factor when the validation loss
    # has not improved for plateau_patience epochs.
    plateau_factor: float = 0.3
    plateau_patience: int = 1
    # A stage ends early when validation accuracy has not improved for this many epochs.
    stage_patience: int = 3


@dataclass(frozen=True)
class LoaderConfig:
    batch_size: int = 64
    eval_batch_size: int = 256
    num_workers: int = 4


@dataclass
class TrainResult:
    history: pd.DataFrame
    best_val_accuracy: float
    stage_starts: list[int] = field(default_factory=list)  # global epoch of every stage start


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def make_loader(dataset: Dataset, config: LoaderConfig, shuffle: bool, seed: int = 0) -> DataLoader:
    batch_size = config.batch_size if shuffle else config.eval_batch_size
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=config.num_workers,
        persistent_workers=False,
        generator=torch.Generator().manual_seed(seed),
    )


class _Precision:
    """fp16 autocast with gradient scaling on CUDA, plain fp32 elsewhere."""

    def __init__(self, device: torch.device) -> None:
        self.enabled = device.type == "cuda"
        self.device = device
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.enabled)

    def autocast(self):
        return torch.autocast("cuda", dtype=torch.float16) if self.enabled else nullcontext()


def _freeze(model: nn.Module, groups: list[list[nn.Parameter]], trainable_groups: int) -> None:
    for index, group in enumerate(groups):
        for param in group:
            param.requires_grad_(index < trainable_groups)


def _make_optimizer(
    groups: list[list[nn.Parameter]], trainable_groups: int, config: OptimConfig
) -> torch.optim.Optimizer:
    param_groups = []
    for index, group in enumerate(groups[:trainable_groups]):
        lr = config.head_lr * config.layer_decay**index
        # No weight decay on biases and normalization scales (1-d tensors).
        decay = [p for p in group if p.ndim > 1]
        no_decay = [p for p in group if p.ndim <= 1]
        param_groups += [
            {"params": decay, "lr": lr, "base_lr": lr, "weight_decay": config.weight_decay},
            {"params": no_decay, "lr": lr, "base_lr": lr, "weight_decay": 0.0},
        ]
    return torch.optim.AdamW([g for g in param_groups if g["params"]])


def _set_lr_scale(optimizer: torch.optim.Optimizer, scale: float) -> None:
    for group in optimizer.param_groups:
        group["lr"] = group["base_lr"] * scale


@torch.no_grad()
def predict(model: nn.Module, loader: DataLoader, device: torch.device) -> tuple[np.ndarray, np.ndarray]:
    """Class probabilities and true targets of a whole dataset."""
    model.eval()
    precision = _Precision(device)
    probs, targets = [], []
    for images, labels in loader:
        with precision.autocast():
            logits = model(images.to(device, non_blocking=True))
        probs.append(torch.softmax(logits.float(), dim=1).cpu().numpy())
        targets.append(labels.numpy())
    return np.concatenate(probs), np.concatenate(targets)


def _evaluate(model: nn.Module, loader: DataLoader, device: torch.device) -> tuple[float, float]:
    probs, targets = predict(model, loader, device)
    loss = float(-np.log(probs[np.arange(len(targets)), targets] + 1e-12).mean())
    accuracy = float((probs.argmax(axis=1) == targets).mean())
    return loss, accuracy


def _train_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    precision: _Precision,
    warmup: tuple[float, float] | None,
) -> tuple[float, float]:
    """One pass over ``loader``; ``warmup`` = (start, end) LR scale for linear warm-up."""
    model.train()
    total_loss, correct, seen = 0.0, 0, 0
    for step, (images, labels) in enumerate(loader):
        if warmup is not None:
            start, end = warmup
            _set_lr_scale(optimizer, start + (end - start) * step / max(1, len(loader) - 1))
        images = images.to(precision.device, non_blocking=True)
        labels = labels.to(precision.device, non_blocking=True)

        with precision.autocast():
            logits = model(images)
            loss = criterion(logits, labels)
        optimizer.zero_grad(set_to_none=True)
        precision.scaler.scale(loss).backward()
        precision.scaler.step(optimizer)
        precision.scaler.update()

        total_loss += loss.item() * len(labels)
        correct += (logits.argmax(dim=1) == labels).sum().item()
        seen += len(labels)
    return total_loss / seen, correct / seen


def train_stages(
    model: nn.Module,
    stages: Sequence[Stage],
    train_set: TrainSetFactory,
    val_set: Dataset,
    optim: OptimConfig,
    loaders: LoaderConfig,
    device: torch.device,
    seed: int = 0,
    verbose: bool = False,
) -> TrainResult:
    """Train ``model`` stage by stage; the best validation checkpoint is kept in ``model``."""
    seed_everything(seed)
    model.to(device)
    groups = layer_groups(model)
    criterion = nn.CrossEntropyLoss(label_smoothing=optim.label_smoothing)
    precision = _Precision(device)
    val_loader = make_loader(val_set, loaders, shuffle=False)

    records: list[dict] = []
    stage_starts: list[int] = []
    best_accuracy, best_state = -1.0, copy.deepcopy(model.state_dict())
    for stage_index, stage in enumerate(stages):
        if not 1 <= stage.trainable_groups <= len(groups):
            raise ValueError(f"trainable_groups must be in [1, {len(groups)}]")
        _freeze(model, groups, stage.trainable_groups)
        optimizer = _make_optimizer(groups, stage.trainable_groups, optim)
        train_loader = make_loader(
            train_set(stage.augmentations), loaders, shuffle=True, seed=seed + stage_index
        )
        trainable = count_parameters([p for g in groups[: stage.trainable_groups] for p in g])
        stage_starts.append(len(records))

        lr_scale, best_val_loss, epochs_without_loss_gain, epochs_without_gain = 1.0, np.inf, 0, 0
        for epoch in range(stage.max_epochs):
            warmup = (optim.warmup_start, 1.0) if epoch == 0 else None
            _set_lr_scale(optimizer, lr_scale)
            train_loss, train_accuracy = _train_epoch(
                model, train_loader, optimizer, criterion, precision, warmup
            )
            val_loss, val_accuracy = _evaluate(model, val_loader, device)
            records.append(
                {
                    "stage": stage_index,
                    "epoch": len(records),
                    "trainable params": trainable,
                    "head lr": optim.head_lr * lr_scale,
                    "augmentations": "+".join(stage.augmentations) or "none",
                    "train loss": train_loss,
                    "train accuracy": train_accuracy,
                    "val loss": val_loss,
                    "val accuracy": val_accuracy,
                }
            )
            if verbose:
                print(
                    f"stage {stage_index} epoch {epoch}: val acc {val_accuracy:.4f}, val loss {val_loss:.4f}"
                )

            if val_accuracy > best_accuracy:
                best_accuracy, best_state = val_accuracy, copy.deepcopy(model.state_dict())
                epochs_without_gain = 0
            else:
                epochs_without_gain += 1
            if val_loss < best_val_loss:
                best_val_loss, epochs_without_loss_gain = val_loss, 0
            else:
                epochs_without_loss_gain += 1
                if epochs_without_loss_gain >= optim.plateau_patience:
                    lr_scale *= optim.plateau_factor
                    epochs_without_loss_gain = 0
            if epochs_without_gain >= optim.stage_patience:
                break

        # The next stage starts from the best weights found so far.
        model.load_state_dict(best_state)

    _freeze(model, groups, len(groups))
    return TrainResult(
        history=pd.DataFrame(records), best_val_accuracy=best_accuracy, stage_starts=stage_starts
    )
