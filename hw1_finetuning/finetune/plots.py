"""Uniform plots for every experiment: learning curves and test confusion matrix."""

from collections.abc import Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch

from finetune.experiments import RunResult


def show_examples(
    images: torch.Tensor, targets: torch.Tensor, class_names: Sequence[str], per_class: int = 4
) -> None:
    """A grid with ``per_class`` images of every class."""
    fig, axes = plt.subplots(per_class, len(class_names), figsize=(1.6 * len(class_names), 1.7 * per_class))
    for column, name in enumerate(class_names):
        indices = torch.nonzero(targets == column).flatten()[:per_class]
        for row, index in enumerate(indices):
            ax = axes[row, column]
            ax.imshow(images[index].permute(1, 2, 0).numpy())
            ax.set_xticks([])
            ax.set_yticks([])
            if row == 0:
                ax.set_title(name, fontsize=8)
    plt.tight_layout()
    plt.show()


def _stage_lines(ax: plt.Axes, stage_starts: Sequence[int]) -> None:
    for start in stage_starts[1:]:
        ax.axvline(start - 0.5, color="grey", linestyle="--", linewidth=0.8)


def run_report(run: RunResult, class_names: Sequence[str]) -> None:
    """Loss and accuracy curves (dashed lines = stage boundaries) and the test confusion matrix."""
    history: pd.DataFrame = run.train.history
    fig, axes = plt.subplots(1, 3, figsize=(18, 4.2), gridspec_kw={"width_ratios": [1, 1, 1.1]})
    for ax, metric in zip(axes[:2], ("loss", "accuracy"), strict=True):
        ax.plot(history["epoch"], history[f"train {metric}"], marker=".", label="train")
        ax.plot(history["epoch"], history[f"val {metric}"], marker=".", label="val")
        _stage_lines(ax, run.train.stage_starts)
        ax.set(
            xlabel="epoch",
            ylabel=metric,
            title=f"{metric.capitalize()} ({len(run.train.stage_starts)} stages)",
        )
        ax.legend()

    # Row-normalized; a class absent from the test split keeps a zero row instead of NaN.
    row_sums = run.confusion.sum(axis=1, keepdims=True)
    normalized = np.divide(run.confusion, row_sums, out=np.zeros(run.confusion.shape), where=row_sums > 0)
    sns.heatmap(
        normalized,
        annot=True,
        fmt=".2f",
        cmap="Blues",
        vmin=0,
        vmax=1,
        cbar=False,
        ax=axes[2],
        xticklabels=class_names,
        yticklabels=class_names,
        annot_kws={"fontsize": 7},
    )
    axes[2].set(title=f"Test confusion (accuracy {run.test_accuracy:.4f})", xlabel="predicted", ylabel="true")
    axes[2].tick_params(labelsize=7)
    fig.suptitle(f"{run.architecture}: {run.experiment}")
    plt.tight_layout()
    plt.show()


def comparison_plot(summary: pd.DataFrame, order: Sequence[str]) -> None:
    """Test accuracy (mean and std over seeds) of every experiment for every architecture."""
    stats = (
        summary.groupby(["experiment", "architecture"])["test accuracy"].agg(["mean", "std"]).reset_index()
    )
    architectures = stats["architecture"].unique()
    width = 0.8 / len(architectures)
    x = np.arange(len(order))

    fig, ax = plt.subplots(figsize=(11, 4.5))
    for i, architecture in enumerate(architectures):
        rows = stats[stats["architecture"] == architecture].set_index("experiment").reindex(order)
        error = rows["std"].fillna(0) if rows["std"].notna().any() else None
        ax.bar(x + i * width, rows["mean"], width, yerr=error, capsize=3, label=architecture)
    ax.set_xticks(x + width * (len(architectures) - 1) / 2, order, rotation=10)
    ax.set(ylim=(0, 1), ylabel="test accuracy", title="Test accuracy by experiment")
    ax.legend()
    plt.tight_layout()
    plt.show()
