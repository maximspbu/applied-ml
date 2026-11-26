"""Aggregation of crowd labels: Majority Vote, Weighted Majority Vote, Dawid-Skene.

Every method takes a long table of labels with the columns ``task``, ``worker``
and ``label`` (an integer class in ``[0, n_classes)``) and returns a
``pd.DataFrame`` of class probabilities indexed by task. Use
:func:`to_hard_labels` to get one label per task.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.special import logsumexp

REQUIRED_COLUMNS: tuple[str, ...] = ("task", "worker", "label")


def _validate(labels: pd.DataFrame, n_classes: int) -> None:
    missing = set(REQUIRED_COLUMNS) - set(labels.columns)
    if missing:
        raise ValueError(f"labels have no columns {sorted(missing)}")
    if labels.empty:
        raise ValueError("labels are empty")
    if labels["label"].min() < 0 or labels["label"].max() >= n_classes:
        raise ValueError(f"labels must be integers in [0, {n_classes})")


def _encode(values: pd.Series) -> tuple[np.ndarray, pd.Index]:
    codes, uniques = pd.factorize(values, sort=True)
    return codes, pd.Index(uniques, name=values.name)


def vote_matrix(
    labels: pd.DataFrame, n_classes: int, worker_weights: pd.Series | None = None
) -> pd.DataFrame:
    """Sum of (optionally weighted) votes for every task and class."""
    _validate(labels, n_classes)
    task_codes, tasks = _encode(labels["task"])
    weights = np.ones(len(labels))
    if worker_weights is not None:
        weights = labels["worker"].map(worker_weights).to_numpy(dtype=float)
        if np.isnan(weights).any():
            raise ValueError("worker_weights must contain every worker")

    votes = np.zeros((len(tasks), n_classes))
    np.add.at(votes, (task_codes, labels["label"].to_numpy()), weights)
    return pd.DataFrame(votes, index=tasks, columns=range(n_classes))


def _normalize_rows(scores: pd.DataFrame) -> pd.DataFrame:
    values = scores.to_numpy()
    # A task whose voters all have zero weight gets a uniform distribution.
    has_votes = values.sum(axis=1, keepdims=True) > 0
    values = np.where(has_votes, values, 1.0)
    return pd.DataFrame(
        values / values.sum(axis=1, keepdims=True), index=scores.index, columns=scores.columns
    )


def to_hard_labels(probabilities: pd.DataFrame, seed: int = 0) -> pd.Series:
    """Most probable class per task; ties are broken uniformly at random.

    Deterministic tie-breaking (e.g. ``idxmax``) would always prefer the class
    with the smallest index and inflate its frequency.
    """
    rng = np.random.default_rng(seed)
    values = probabilities.to_numpy()
    is_max = np.isclose(values, values.max(axis=1, keepdims=True))
    noise = rng.random(values.shape)
    winners = np.where(is_max, noise, -1.0).argmax(axis=1)
    return pd.Series(probabilities.columns[winners], index=probabilities.index, name="label")


def majority_vote(labels: pd.DataFrame, n_classes: int) -> pd.DataFrame:
    """Share of votes for every class."""
    return _normalize_rows(vote_matrix(labels, n_classes))


def weighted_majority_vote(labels: pd.DataFrame, n_classes: int, worker_weights: pd.Series) -> pd.DataFrame:
    """Votes weighted by worker reliability, normalized per task."""
    if (worker_weights < 0).any():
        raise ValueError("worker weights must be non-negative")
    return _normalize_rows(vote_matrix(labels, n_classes, worker_weights))


def accuracy_to_weight(accuracy: pd.Series, n_classes: int, max_accuracy: float = 0.99) -> pd.Series:
    """Optimal vote weight log((K - 1) * p / (1 - p)) for a symmetric-noise worker.

    Workers that are not better than random guessing (p <= 1 / K) get zero weight.
    """
    clipped = accuracy.clip(upper=max_accuracy)
    weights = np.log((n_classes - 1) * clipped / (1.0 - clipped))
    return weights.clip(lower=0.0)


def golden_accuracy(labels: pd.DataFrame, golden_labels: pd.Series, prior_strength: float = 4.0) -> pd.Series:
    """Accuracy of every worker on control tasks with Bayesian shrinkage.

    A worker with few control answers is pulled towards the average accuracy, so
    that two correct answers out of two do not mean a 100% reliable worker.
    Workers without control answers get exactly the average.
    """
    on_golden = labels[labels["task"].isin(golden_labels.index)]
    is_correct = on_golden["label"].to_numpy() == on_golden["task"].map(golden_labels).to_numpy()
    all_workers = pd.Index(labels["worker"].unique(), name="worker")
    return _shrink_per_worker(on_golden["worker"], is_correct.astype(float), all_workers, prior_strength)


def _shrink_per_worker(
    workers: pd.Series, scores: np.ndarray, all_workers: pd.Index, prior_strength: float
) -> pd.Series:
    """Per-worker mean of ``scores`` shrunk towards the global mean."""
    stats = pd.DataFrame({"worker": workers.to_numpy(), "score": scores})
    per_worker = stats.groupby("worker")["score"].agg(["sum", "count"]).reindex(all_workers, fill_value=0)
    global_mean = scores.mean()
    smoothed = (per_worker["sum"] + prior_strength * global_mean) / (per_worker["count"] + prior_strength)
    return smoothed.rename("accuracy")


def leave_one_out_agreement(
    labels: pd.DataFrame,
    n_classes: int,
    worker_weights: pd.Series | None = None,
    prior_strength: float = 4.0,
) -> pd.Series:
    """How often a worker agrees with the weighted vote of the other workers.

    The worker's own vote is removed from the task's votes, otherwise every
    worker would agree with a result they helped to produce. A tie between
    several classes counts as a partial agreement 1 / (number of tied classes).
    """
    votes = vote_matrix(labels, n_classes, worker_weights)
    own_weight = np.ones(len(labels))
    if worker_weights is not None:
        own_weight = labels["worker"].map(worker_weights).to_numpy(dtype=float)

    answers = labels["label"].to_numpy()
    others = votes.to_numpy()[votes.index.get_indexer(labels["task"])]
    others[np.arange(len(labels)), answers] -= own_weight
    has_others = others.sum(axis=1) > 1e-9

    is_max = np.isclose(others, others.max(axis=1, keepdims=True))
    agreement = is_max[np.arange(len(labels)), answers] / is_max.sum(axis=1)

    all_workers = pd.Index(labels["worker"].unique(), name="worker")
    return _shrink_per_worker(
        labels["worker"][has_others], agreement[has_others], all_workers, prior_strength
    )


def iterative_weighted_majority_vote(
    labels: pd.DataFrame, n_classes: int, n_iterations: int = 3
) -> tuple[pd.DataFrame, pd.Series]:
    """Weighted Majority Vote without control tasks.

    Worker accuracy is estimated as leave-one-out agreement with the others'
    vote (unweighted on the first pass), converted to vote weights, and the
    estimate is repeated with the new weights. Returns the probabilities and
    the final worker weights.
    """
    if labels.groupby("task").size().max() < 2:
        # Nobody can be compared with others: no information about reliability.
        weights = pd.Series(1.0, index=pd.Index(labels["worker"].unique(), name="worker"))
        return weighted_majority_vote(labels, n_classes, weights), weights

    weights = None
    for _ in range(n_iterations):
        accuracy = leave_one_out_agreement(labels, n_classes, weights)
        weights = accuracy_to_weight(accuracy, n_classes)
    return weighted_majority_vote(labels, n_classes, weights), weights


@dataclass(frozen=True)
class DawidSkeneResult:
    """Fitted parameters of the Dawid-Skene model."""

    probabilities: pd.DataFrame  # task posteriors, (n_tasks, n_classes)
    priors: np.ndarray  # class priors, (n_classes,)
    confusion_matrices: np.ndarray  # P(answer | true class), (n_workers, n_classes, n_classes)
    workers: pd.Index
    # Penalized log-likelihood (log-likelihood + log Dirichlet prior of the
    # confusion matrices) after every iteration; EM never decreases it.
    objective: tuple[float, ...]

    @property
    def n_iterations(self) -> int:
        return len(self.objective)

    def worker_accuracy(self) -> pd.Series:
        """Expected accuracy of every worker under the fitted class priors."""
        diagonals = np.diagonal(self.confusion_matrices, axis1=1, axis2=2)
        return pd.Series(diagonals @ self.priors, index=self.workers, name="accuracy")


def dawid_skene(
    labels: pd.DataFrame,
    n_classes: int,
    max_iter: int = 100,
    tol: float = 1e-6,
    prior_strength: float = 1.0,
    prior_accuracy: float | None = None,
    known_labels: pd.Series | None = None,
) -> DawidSkeneResult:
    """Dawid-Skene EM (Dawid & Skene, 1979) initialized with Majority Vote.

    Args:
        labels: crowd labels with the columns task, worker, label.
        n_classes: number of classes.
        max_iter: maximum number of EM iterations.
        tol: stop when the objective improves by less than ``tol`` per label.
        prior_strength: Dirichlet pseudo-counts added to every row of every
            confusion matrix. They keep the matrices of workers with few labels
            away from zeros and extreme values (MAP estimate instead of MLE).
        prior_accuracy: share of the pseudo-counts put on the diagonal. ``None``
            spreads them uniformly, i.e. assumes a random worker a priori; a
            value like 0.7 assumes a decent worker until the data says otherwise.
        known_labels: optional true labels of control tasks; their posteriors are
            fixed to one-hot vectors (semi-supervised Dawid-Skene).
    """
    _validate(labels, n_classes)
    task_codes, tasks = _encode(labels["task"])
    worker_codes, workers = _encode(labels["worker"])
    answers = labels["label"].to_numpy()

    # One-hot answers of every label, used to accumulate per-worker counts.
    answer_one_hot = np.eye(n_classes)[answers]
    posteriors = majority_vote(labels, n_classes).reindex(tasks).to_numpy().copy()

    known_mask = np.zeros(len(tasks), dtype=bool)
    known_one_hot = np.zeros((len(tasks), n_classes))
    if known_labels is not None:
        known = known_labels[known_labels.index.isin(tasks)]
        rows = tasks.get_indexer(known.index)
        known_mask[rows] = True
        known_one_hot[rows, known.to_numpy(dtype=int)] = 1.0
        posteriors[known_mask] = known_one_hot[known_mask]

    diagonal_share = 1.0 / n_classes if prior_accuracy is None else prior_accuracy
    if not 0.0 < diagonal_share < 1.0:
        raise ValueError("prior_accuracy must be in (0, 1)")
    off_diagonal = (1.0 - diagonal_share) / (n_classes - 1)
    pseudo_counts = prior_strength * np.where(np.eye(n_classes, dtype=bool), diagonal_share, off_diagonal)

    objective: list[float] = []
    for _ in range(max_iter):
        # M-step: class priors and confusion matrices from the soft assignments.
        priors = posteriors.mean(axis=0)
        counts = np.tile(pseudo_counts, (len(workers), 1, 1))
        np.add.at(counts, worker_codes, posteriors[task_codes][:, :, None] * answer_one_hot[:, None, :])
        confusions = counts / counts.sum(axis=2, keepdims=True)

        # E-step: log P(true class) + sum over the task labels of log P(answer | class).
        log_scores = np.tile(np.log(priors + 1e-12), (len(tasks), 1))
        np.add.at(log_scores, task_codes, np.log(confusions[worker_codes, :, answers]))
        log_norm = logsumexp(log_scores, axis=1, keepdims=True)
        posteriors = np.exp(log_scores - log_norm)
        posteriors[known_mask] = known_one_hot[known_mask]

        log_prior = (pseudo_counts * np.log(confusions)).sum()
        objective.append(float(log_norm.sum() + log_prior))
        if len(objective) > 1 and objective[-1] - objective[-2] < tol * len(labels):
            break

    return DawidSkeneResult(
        probabilities=pd.DataFrame(posteriors, index=tasks, columns=range(n_classes)),
        priors=priors,
        confusion_matrices=confusions,
        workers=workers,
        objective=tuple(objective),
    )
