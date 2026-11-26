"""Descriptive statistics of a crowd-labeled dataset."""

from typing import Literal

import numpy as np
import pandas as pd

from crowd.aggregation import vote_matrix

DistanceMetric = Literal["nominal", "interval"]


def gini(values: np.ndarray) -> float:
    """Gini coefficient: 0 for equal values, close to 1 when one value dominates."""
    sorted_values = np.sort(np.asarray(values, dtype=float))
    if sorted_values.size == 0 or sorted_values.sum() == 0:
        raise ValueError("gini needs a non-empty array with a positive sum")
    n = sorted_values.size
    ranks = np.arange(1, n + 1)
    return float((2 * ranks - n - 1) @ sorted_values / (n * sorted_values.sum()))


def top_share(values: np.ndarray, fraction: float = 0.1) -> float:
    """Share of the total contributed by the top ``fraction`` of the values."""
    sorted_values = np.sort(np.asarray(values, dtype=float))[::-1]
    n_top = max(1, int(round(fraction * sorted_values.size)))
    return float(sorted_values[:n_top].sum() / sorted_values.sum())


def krippendorff_alpha(labels: pd.DataFrame, n_classes: int, metric: DistanceMetric = "nominal") -> float:
    """Krippendorff's alpha for labels with a variable number of raters per task.

    Uses the coincidence matrix formulation; tasks with a single label carry no
    information about agreement and are skipped.
    """
    counts = vote_matrix(labels, n_classes).to_numpy()
    raters = counts.sum(axis=1)
    counts, raters = counts[raters >= 2], raters[raters >= 2]

    # Coincidences inside a task: all ordered pairs of different labels.
    pairs = counts[:, :, None] * counts[:, None, :]
    pairs[:, np.arange(n_classes), np.arange(n_classes)] -= counts
    coincidences = (pairs / (raters - 1)[:, None, None]).sum(axis=0)

    classes = np.arange(n_classes)
    if metric == "nominal":
        distance = (classes[:, None] != classes[None, :]).astype(float)
    else:
        distance = (classes[:, None] - classes[None, :]).astype(float) ** 2

    class_totals = coincidences.sum(axis=1)
    total = class_totals.sum()
    observed = (coincidences * distance).sum() / total
    expected = (np.outer(class_totals, class_totals) * distance).sum() / (total * (total - 1))
    return float(1.0 - observed / expected)


def task_agreement(labels: pd.DataFrame, n_classes: int) -> pd.Series:
    """Share of a task's labels that match the most popular answer."""
    counts = vote_matrix(labels, n_classes)
    return (counts.max(axis=1) / counts.sum(axis=1)).rename("agreement")


def unanimity_rate(labels: pd.DataFrame, n_first: int = 3) -> float:
    """Share of tasks whose first ``n_first`` labels are identical.

    Only tasks with at least ``n_first`` labels are counted, so datasets with
    different overlap policies can be compared.
    """
    first = labels.groupby("task", sort=False).head(n_first)
    sizes = first.groupby("task")["label"].size()
    distinct = first.groupby("task")["label"].nunique()
    full = sizes[sizes == n_first].index
    return float((distinct.loc[full] == 1).mean())


def worker_accuracy_on_truth(labels: pd.DataFrame, true_labels: pd.Series, min_labels: int = 10) -> pd.Series:
    """Accuracy of workers who answered at least ``min_labels`` tasks with known truth."""
    known = labels[labels["task"].isin(true_labels.index)]
    is_correct = known["label"].to_numpy() == known["task"].map(true_labels).to_numpy()
    stats = pd.DataFrame({"worker": known["worker"], "correct": is_correct})
    per_worker = stats.groupby("worker")["correct"].agg(["mean", "count"])
    return per_worker.loc[per_worker["count"] >= min_labels, "mean"].rename("accuracy")


def dataset_summary(labels: pd.DataFrame, true_labels: pd.Series, n_classes: int, name: str) -> pd.Series:
    """One column of the statistics table used to compare datasets."""
    overlap = labels.groupby("task").size()
    activity = labels.groupby("worker").size().to_numpy()
    worker_accuracy = worker_accuracy_on_truth(labels, true_labels)
    known = labels[labels["task"].isin(true_labels.index)]
    label_accuracy = (known["label"].to_numpy() == known["task"].map(true_labels).to_numpy()).mean()

    return pd.Series(
        {
            "classes": n_classes,
            "tasks": labels["task"].nunique(),
            "workers": labels["worker"].nunique(),
            "labels": len(labels),
            "mean overlap": overlap.mean(),
            "median labels per worker": np.median(activity),
            "mean / median labels per worker": activity.mean() / np.median(activity),
            "Gini of worker activity": gini(activity),
            "share of labels by top 10% workers": top_share(activity, 0.1),
            "share of tasks with truth": labels["task"].drop_duplicates().isin(true_labels.index).mean(),
            "label accuracy on truth": label_accuracy,
            "worker accuracy, 10th percentile": worker_accuracy.quantile(0.1),
            "worker accuracy, median": worker_accuracy.median(),
            "worker accuracy, 90th percentile": worker_accuracy.quantile(0.9),
            "unanimity of the first 3 labels": unanimity_rate(labels, 3),
            "Krippendorff alpha (nominal)": krippendorff_alpha(labels, n_classes, "nominal"),
            "Krippendorff alpha (interval)": krippendorff_alpha(labels, n_classes, "interval"),
        },
        name=name,
    )
