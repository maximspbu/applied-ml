"""Plots of the report; every function draws on the given axes."""

from collections.abc import Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

METHOD_ORDER: tuple[str, ...] = (
    "MV",
    "WMV (agreement)",
    "WMV (golden)",
    "Dawid-Skene",
    "Dawid-Skene + golden",
)


def activity_rank_plot(datasets: dict[str, pd.DataFrame], ax: plt.Axes) -> None:
    """Labels per worker sorted in decreasing order, log-log (Zipf-like tail)."""
    for name, labels in datasets.items():
        counts = np.sort(labels.groupby("worker").size().to_numpy())[::-1]
        ax.loglog(np.arange(1, counts.size + 1) / counts.size, counts / counts.sum(), label=name)
    ax.set(xlabel="worker rank / number of workers", ylabel="share of all labels", title="Worker activity")
    ax.legend()


def distribution_plot(
    values: dict[str, pd.Series], ax: plt.Axes, title: str, xlabel: str, bins: Sequence[float] | int = 20
) -> None:
    """Overlaid density histograms of the same quantity in several datasets."""
    for name, series in values.items():
        ax.hist(series, bins=bins, density=True, alpha=0.5, label=name)
    ax.set(title=title, xlabel=xlabel, ylabel="density")
    ax.legend()


def label_confusion_plot(
    labels: pd.DataFrame, true_labels: pd.Series, class_names: Sequence[str], ax: plt.Axes, title: str
) -> None:
    """P(worker answer | true class), pooled over all workers."""
    known = labels[labels["task"].isin(true_labels.index)]
    table = pd.crosstab(known["task"].map(true_labels), known["label"], normalize="index")
    table = table.reindex(index=range(len(class_names)), columns=range(len(class_names)), fill_value=0.0)
    sns.heatmap(
        table,
        annot=True,
        fmt=".2f",
        cmap="Blues",
        vmin=0,
        vmax=1,
        cbar=False,
        ax=ax,
        xticklabels=class_names,
        yticklabels=class_names,
    )
    ax.set(title=title, xlabel="worker answer", ylabel="true class")


def confusion_matrices_plot(
    matrices: dict[str, np.ndarray], class_names: Sequence[str], axes: Sequence[plt.Axes]
) -> None:
    """Several confusion matrices side by side (e.g. true and estimated)."""
    for ax, (title, matrix) in zip(axes, matrices.items(), strict=True):
        sns.heatmap(
            matrix,
            annot=True,
            fmt=".2f",
            cmap="Blues",
            vmin=0,
            vmax=1,
            cbar=False,
            ax=ax,
            xticklabels=class_names,
            yticklabels=class_names,
        )
        ax.set(title=title, xlabel="answer", ylabel="true class")


def curve_plot(summary: pd.DataFrame, x: str, ax: plt.Axes, title: str, xlabel: str) -> None:
    """Mean accuracy with a +-1 std band for every method."""
    for method in METHOD_ORDER:
        rows = summary[summary["method"] == method].sort_values(x)
        if rows.empty:
            continue
        ax.plot(rows[x], rows["mean"], marker="o", label=method)
        ax.fill_between(rows[x], rows["mean"] - rows["std"], rows["mean"] + rows["std"], alpha=0.15)
    ax.set(title=title, xlabel=xlabel, ylabel="accuracy")
    ax.grid(alpha=0.3)
    ax.legend()
