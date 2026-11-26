"""Quality measurement of aggregation methods and the experiments of the report."""

from collections.abc import Callable, Iterable
from dataclasses import replace

import pandas as pd
from sklearn.metrics import f1_score

from crowd import aggregation as agg
from crowd.simulation import SimulationConfig, simulate

# (labels, n_classes, golden_labels) -> task probabilities
Method = Callable[[pd.DataFrame, int, pd.Series], pd.DataFrame]


def _wmv_golden(labels: pd.DataFrame, n_classes: int, golden: pd.Series) -> pd.DataFrame:
    accuracy = agg.golden_accuracy(labels, golden)
    return agg.weighted_majority_vote(labels, n_classes, agg.accuracy_to_weight(accuracy, n_classes))


METHODS: dict[str, Method] = {
    "MV": lambda labels, k, golden: agg.majority_vote(labels, k),
    "WMV (agreement)": lambda labels, k, golden: agg.iterative_weighted_majority_vote(labels, k)[0],
    "WMV (golden)": _wmv_golden,
    "Dawid-Skene": lambda labels, k, golden: agg.dawid_skene(labels, k).probabilities,
    "Dawid-Skene + golden": lambda labels, k, golden: (
        agg.dawid_skene(labels, k, known_labels=golden).probabilities
    ),
}


def quality(predicted: pd.Series, true_labels: pd.Series, n_classes: int) -> dict[str, float]:
    """Accuracy, macro F1 and mean absolute grade error on the tasks of ``true_labels``."""
    predicted = predicted.reindex(true_labels.index)
    if predicted.isna().any():
        raise ValueError("some evaluated tasks have no aggregated label")
    return {
        "accuracy": float((predicted == true_labels).mean()),
        "macro F1": float(
            f1_score(true_labels, predicted, labels=list(range(n_classes)), average="macro", zero_division=0)
        ),
        "MAE": float((predicted - true_labels).abs().mean()),
    }


def lenient_accuracy(predicted: pd.Series, accepted: pd.DataFrame) -> float:
    """Share of tasks whose label is one of the accepted expert labels."""
    tasks = accepted["task"].unique()
    pairs = pd.DataFrame({"task": tasks, "label": predicted.reindex(tasks).to_numpy()})
    hits = pairs.merge(accepted.drop_duplicates(), on=["task", "label"], how="inner")
    return len(hits) / len(tasks)


def compare_methods(
    labels: pd.DataFrame,
    n_classes: int,
    golden: pd.Series,
    true_labels: pd.Series,
    methods: Iterable[str] = tuple(METHODS),
    seed: int = 0,
) -> pd.DataFrame:
    """Quality of every method; golden tasks are excluded from ``true_labels`` by the caller."""
    rows = {}
    for name in methods:
        predicted = agg.to_hard_labels(METHODS[name](labels, n_classes, golden), seed=seed)
        rows[name] = quality(predicted, true_labels, n_classes)
    return pd.DataFrame(rows).T


def hidden_truth(config: SimulationConfig) -> tuple[pd.DataFrame, pd.Series, pd.Series, int]:
    """Simulate a dataset and split it into what a requester sees and the hidden truth."""
    dataset = simulate(config)
    tasks = dataset.tasks
    truth = tasks.loc[~tasks["is_golden"]].set_index("task")["true_label"]
    return dataset.labels, dataset.golden_labels, truth, dataset.n_classes


def compare_over_seeds(config: SimulationConfig, seeds: Iterable[int]) -> pd.DataFrame:
    """Quality of all methods on several independent simulations (long format)."""
    frames = []
    for seed in seeds:
        labels, golden, truth, n_classes = hidden_truth(replace(config, seed=seed))
        table = compare_methods(labels, n_classes, golden, truth, seed=seed)
        frames.append(table.rename_axis("method").reset_index().assign(seed=seed))
    return pd.concat(frames, ignore_index=True)


def first_labels(labels: pd.DataFrame, max_overlap: int) -> pd.DataFrame:
    """Keep the first ``max_overlap`` labels of every task, as if we paid for fewer."""
    return labels.groupby("task", sort=False).head(max_overlap)


def overlap_curve(config: SimulationConfig, overlaps: Iterable[int], seeds: Iterable[int]) -> pd.DataFrame:
    """Accuracy of every method when each task has at most ``m`` labels."""
    rows = []
    for seed in seeds:
        labels, golden, truth, n_classes = hidden_truth(replace(config, seed=seed))
        for overlap in overlaps:
            subset = first_labels(labels, overlap)
            table = compare_methods(subset, n_classes, golden, truth, seed=seed)
            rows += [
                {"seed": seed, "overlap": overlap, "method": method, "accuracy": acc}
                for method, acc in table["accuracy"].items()
            ]
    return pd.DataFrame(rows)


def parameter_curve(
    configs: dict[float, SimulationConfig], seeds: Iterable[int], parameter: str
) -> pd.DataFrame:
    """Accuracy of every method for a family of simulation settings."""
    rows = []
    for value, config in configs.items():
        table = compare_over_seeds(config, seeds)
        rows.append(table[["method", "seed", "accuracy"]].assign(**{parameter: value}))
    return pd.concat(rows, ignore_index=True)


def with_spammer_share(config: SimulationConfig, share: float) -> SimulationConfig:
    """Same project with ``share`` spammers; other types keep their proportions."""
    others = {k: v for k, v in config.worker_type_shares.items() if k != "spammer"}
    scale = (1.0 - share) / sum(others.values())
    shares = {k: v * scale for k, v in others.items()} | {"spammer": share}
    return replace(config, worker_type_shares=shares)


def summarize(results: pd.DataFrame, by: list[str], value: str = "accuracy") -> pd.DataFrame:
    """Mean and standard deviation over seeds."""
    return results.groupby(by)[value].agg(["mean", "std"]).reset_index()


def curve_table(results: pd.DataFrame, parameter: str) -> pd.DataFrame:
    """Mean accuracy over seeds: one row per ``parameter`` value, one column per method."""
    table = summarize(results, ["method", parameter]).pivot(index=parameter, columns="method", values="mean")
    return table[[method for method in METHODS if method in table.columns]]


def worker_quality_estimates(labels: pd.DataFrame, n_classes: int, golden: pd.Series) -> pd.DataFrame:
    """Worker accuracy estimated by every method that models workers."""
    agreement = agg.leave_one_out_agreement(labels, n_classes)
    estimates = pd.DataFrame(
        {
            "agreement": agreement,
            "golden": agg.golden_accuracy(labels, golden),
            "Dawid-Skene": agg.dawid_skene(labels, n_classes).worker_accuracy(),
        }
    )
    estimates.index.name = "worker"
    return estimates


def empirical_accuracy(labels: pd.DataFrame, tasks: pd.DataFrame) -> pd.Series:
    """True accuracy of every worker (needs the hidden truth)."""
    merged = labels.merge(tasks[["task", "true_label"]], on="task")
    is_correct = merged["label"] == merged["true_label"]
    return is_correct.groupby(merged["worker"]).mean().rename("true accuracy")


def rank_correlation(estimates: pd.DataFrame, truth: pd.Series) -> pd.Series:
    """Spearman correlation between estimated and true worker accuracy."""
    joined = estimates.join(truth, how="inner")
    return joined.corr(method="spearman")[truth.name].drop(truth.name)
