"""Selection of confident pseudo-labels on the unlabeled pool.

A fixed confidence threshold depends on calibration (with label smoothing 0.1
and 10 classes the maximum probability rarely exceeds ~0.91), so the pool share
is controlled directly: every round takes the most confident ``fraction`` of
the pool, split equally between the predicted classes (curriculum
pseudo-labeling, Cascante-Bonilla et al., 2021).
"""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class PseudoLabels:
    indices: np.ndarray  # dataset indices of the selected unlabeled images
    labels: np.ndarray  # predicted classes
    confidences: np.ndarray

    def __len__(self) -> int:
        return len(self.indices)

    def accuracy(self, true_labels: np.ndarray) -> float:
        """Share of correct pseudo-labels; ``true_labels`` aligned with ``indices``."""
        return float((self.labels == true_labels).mean()) if len(self) else float("nan")


def select_pseudo_labels(
    pool_indices: np.ndarray, probabilities: np.ndarray, fraction: float, min_confidence: float = 0.0
) -> PseudoLabels:
    """The most confident predictions: at most ``fraction * pool / n_classes`` per class.

    The per-class quota keeps the pseudo-labeled set balanced: easy classes would
    otherwise dominate it, and the student would inherit the teacher's bias.
    """
    if probabilities.shape[0] != len(pool_indices):
        raise ValueError("probabilities must have one row per pool image")
    if not 0.0 < fraction <= 1.0:
        raise ValueError("fraction must be in (0, 1]")

    n_classes = probabilities.shape[1]
    per_class = int(fraction * len(pool_indices) / n_classes)
    predicted = probabilities.argmax(axis=1)
    confidence = probabilities.max(axis=1)

    selected: list[np.ndarray] = []
    for label in range(n_classes):
        candidates = np.flatnonzero((predicted == label) & (confidence >= min_confidence))
        order = np.argsort(-confidence[candidates], kind="stable")
        selected.append(candidates[order[:per_class]])
    rows = np.sort(np.concatenate(selected))
    return PseudoLabels(indices=pool_indices[rows], labels=predicted[rows], confidences=confidence[rows])
