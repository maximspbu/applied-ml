"""Experiments of the report: baseline, augmentation search, gradual unfreezing, pseudo-labeling."""

from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import confusion_matrix, f1_score
from torch import nn

from finetune.data import ImageData, IndexedImageDataset, Splits, build_transform
from finetune.models import create_model, layer_groups, normalization
from finetune.pseudo_labeling import select_pseudo_labels
from finetune.training import (
    LoaderConfig,
    OptimConfig,
    Stage,
    TrainResult,
    make_loader,
    predict,
    train_stages,
)


@dataclass(frozen=True)
class Context:
    data: ImageData
    splits: Splits
    image_size: int
    loaders: LoaderConfig
    device: torch.device

    @property
    def native_size(self) -> int:
        return int(self.data.images.shape[-1])

    @property
    def n_classes(self) -> int:
        return len(self.data.class_names)


@dataclass
class RunResult:
    experiment: str
    architecture: str
    train: TrainResult
    test_accuracy: float
    test_macro_f1: float
    confusion: np.ndarray
    details: dict = field(default_factory=dict)

    def summary(self) -> dict:
        return {
            "experiment": self.experiment,
            "architecture": self.architecture,
            "epochs": len(self.train.history),
            "best val accuracy": self.train.best_val_accuracy,
            "test accuracy": self.test_accuracy,
            "test macro F1": self.test_macro_f1,
            **self.details,
        }


def _dataset(
    context: Context,
    model: nn.Module,
    indices: np.ndarray,
    augmentations: Sequence[str] = (),
    targets: np.ndarray | None = None,
) -> IndexedImageDataset:
    mean, std = normalization(model)
    transform = build_transform(augmentations, context.native_size, context.image_size, mean, std)
    return IndexedImageDataset(context.data, indices, transform, targets)


def evaluate_on(context: Context, model: nn.Module, indices: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Probabilities and targets on the given images, without augmentation."""
    loader = make_loader(_dataset(context, model, indices), context.loaders, shuffle=False)
    return predict(model, loader, context.device)


def train_model(
    context: Context,
    timm_name: str,
    stages: Sequence[Stage],
    optim: OptimConfig,
    train_indices: np.ndarray | None = None,
    train_targets: np.ndarray | None = None,
    seed: int = 0,
) -> tuple[TrainResult, nn.Module]:
    """Fine-tune a fresh pretrained model; by default on the labeled split."""
    indices = context.splits.labeled if train_indices is None else train_indices
    torch.manual_seed(seed)
    model = create_model(timm_name, context.n_classes, context.image_size)
    result = train_stages(
        model,
        stages,
        train_set=lambda augs: _dataset(context, model, indices, augs, train_targets),
        val_set=_dataset(context, model, context.splits.val),
        optim=optim,
        loaders=context.loaders,
        device=context.device,
        seed=seed,
    )
    return result, model


def train_and_test(
    context: Context,
    experiment: str,
    architecture: str,
    timm_name: str,
    stages: Sequence[Stage],
    optim: OptimConfig,
    train_indices: np.ndarray | None = None,
    train_targets: np.ndarray | None = None,
    seed: int = 0,
) -> tuple[RunResult, nn.Module]:
    """Fine-tune a fresh pretrained model and measure it on the test split."""
    result, model = train_model(context, timm_name, stages, optim, train_indices, train_targets, seed)
    probs, targets = evaluate_on(context, model, context.splits.test)
    predicted = probs.argmax(axis=1)
    n_train = len(context.splits.labeled if train_indices is None else train_indices)
    run = RunResult(
        experiment=experiment,
        architecture=architecture,
        train=result,
        test_accuracy=float((predicted == targets).mean()),
        test_macro_f1=float(f1_score(targets, predicted, average="macro")),
        confusion=confusion_matrix(targets, predicted, labels=range(context.n_classes)),
        details={"seed": seed, "train images": n_train},
    )
    return run, model


def n_layer_groups(timm_name: str, context: Context) -> int:
    return len(layer_groups(create_model(timm_name, context.n_classes, context.image_size, pretrained=False)))


def full_finetuning(n_groups: int, augmentations: Sequence[str], epochs: int) -> list[Stage]:
    """Baseline: all layers are trained from the start."""
    return [Stage(n_groups, tuple(augmentations), epochs)]


def gradual_unfreezing(
    n_groups: int, schedule: Sequence[Sequence[str]], epochs: Sequence[int]
) -> list[Stage]:
    """Stage k trains the top k + 1 layer groups with augmentations ``schedule[k]``."""
    if not len(schedule) == len(epochs) == n_groups:
        raise ValueError("need one augmentation set and one epoch budget per layer group")
    return [Stage(k + 1, tuple(schedule[k]), epochs[k]) for k in range(n_groups)]


def progressive_schedule(policy: Sequence[str], n_stages: int) -> list[tuple[str, ...]]:
    """Augmentations grow with the trainable part of the network.

    The head alone has little capacity and trains on clean images; the full
    ``policy`` (in the order it was selected) is reached on the last stage.
    """
    if n_stages < 2:
        raise ValueError("need at least two stages")
    return [tuple(policy[: round(len(policy) * k / (n_stages - 1))]) for k in range(n_stages)]


def constant_schedule(policy: Sequence[str], n_stages: int) -> list[tuple[str, ...]]:
    return [tuple(policy)] * n_stages


def search_augmentations(
    context: Context,
    timm_name: str,
    candidates: Sequence[str],
    optim: OptimConfig,
    epochs: int,
    min_gain: float,
    seed: int = 0,
) -> tuple[list[str], pd.DataFrame]:
    """Iterative (greedy forward) augmentation search on the validation split.

    Every round tries to add each remaining augmentation to the current policy
    with a short full fine-tuning run and keeps the best one if it improves
    validation accuracy by at least ``min_gain``; otherwise the search stops.
    """
    n_groups = n_layer_groups(timm_name, context)

    def score(policy: Sequence[str]) -> float:
        result, _ = train_model(
            context, timm_name, full_finetuning(n_groups, policy, epochs), optim, seed=seed
        )
        return result.best_val_accuracy

    policy: list[str] = []
    best = score(policy)
    log = [{"round": 0, "candidate": "none", "policy": "none", "val accuracy": best, "accepted": True}]
    remaining = list(candidates)
    for round_index in range(1, len(candidates) + 1):
        scores = {name: score(policy + [name]) for name in remaining}
        log += [
            {
                "round": round_index,
                "candidate": name,
                "policy": "+".join(policy + [name]),
                "val accuracy": value,
                "accepted": False,
            }
            for name, value in scores.items()
        ]
        winner = max(scores, key=scores.get)
        if scores[winner] < best + min_gain:
            break
        policy.append(winner)
        remaining.remove(winner)
        best = scores[winner]
        log[-len(scores) + list(scores).index(winner)]["accepted"] = True
        if not remaining:
            break
    return policy, pd.DataFrame(log)


def pseudo_labeling(
    context: Context,
    architecture: str,
    timm_name: str,
    teacher: nn.Module,
    stages: Sequence[Stage],
    optim: OptimConfig,
    fractions: Sequence[float],
    seed: int = 0,
) -> tuple[list[RunResult], pd.DataFrame]:
    """Rounds of teacher -> pseudo-labels -> fresh student; the student becomes the next teacher.

    Every student is trained from the ImageNet weights on labeled + pseudo-labeled
    images with the same staged recipe, so the gain comes from the data only.
    The true labels of the pool are used only to report pseudo-label accuracy.
    """
    pool = context.splits.unlabeled
    true_pool = context.data.targets.numpy()
    runs: list[RunResult] = []
    log: list[dict] = []
    for round_index, fraction in enumerate(fractions, start=1):
        probs, _ = evaluate_on(context, teacher, pool)
        pseudo = select_pseudo_labels(pool, probs, fraction)
        indices = np.concatenate([context.splits.labeled, pseudo.indices])
        targets = np.concatenate([true_pool[context.splits.labeled], pseudo.labels])

        run, student = train_and_test(
            context,
            f"pseudo-labeling round {round_index}",
            architecture,
            timm_name,
            stages,
            optim,
            train_indices=indices,
            train_targets=targets,
            seed=seed,
        )
        pseudo_accuracy = pseudo.accuracy(true_pool[pseudo.indices])
        run.details |= {"pseudo-labels": len(pseudo), "pseudo-label accuracy": pseudo_accuracy}
        log.append(
            {
                "round": round_index,
                "pool fraction": fraction,
                "pseudo-labels": len(pseudo),
                "pseudo-label accuracy": pseudo_accuracy,
                "teacher pool accuracy": float((probs.argmax(axis=1) == true_pool[pool]).mean()),
                "student test accuracy": run.test_accuracy,
            }
        )
        runs.append(run)
        teacher = student
    return runs, pd.DataFrame(log)
