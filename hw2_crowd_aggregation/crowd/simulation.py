"""Simulation of a crowdsourcing relevance-labeling project.

The generator reproduces the effects that make aggregation of real crowd labels
hard: workers of different skill (experts, regular workers, lenient / strict
workers and spammers), ordinal confusions between neighbouring grades, tasks of
different difficulty with a shared "decoy" answer (correlated errors), a long
tail of worker activity, dynamic overlap and control (golden) tasks.
"""

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

WORKER_TYPES: tuple[str, ...] = ("expert", "regular", "biased", "spammer")


@dataclass(frozen=True)
class SimulationConfig:
    """Parameters of a simulated labeling project."""

    n_tasks: int = 4000
    n_workers: int = 200
    # Ordinal 5-grade relevance scale; the prior follows the expert labels of
    # the real Toloka Relevance-5 dataset.
    class_names: tuple[str, ...] = ("1", "2", "3", "4", "5")
    class_prior: tuple[float, ...] = (0.12, 0.27, 0.27, 0.16, 0.18)
    worker_type_shares: dict[str, float] = field(
        default_factory=lambda: {"expert": 0.10, "regular": 0.65, "biased": 0.15, "spammer": 0.10}
    )
    base_overlap: int = 3
    # Tasks whose most popular answer has less than ``min_agreement`` of the
    # votes receive ``extra_overlap`` more labels (dynamic overlap).
    extra_overlap: int = 2
    min_agreement: float = 0.5
    golden_share: float = 0.05
    golden_overlap: int = 15
    # Requesters pick unambiguous tasks as control ones: only tasks easier than
    # this difficulty quantile can become golden.
    golden_difficulty_quantile: float = 0.5
    # Sigma of the log-normal worker activity: larger means a heavier tail.
    activity_sigma: float = 1.6
    # Spammers work fast, but control tasks get them banned: net activity is average.
    spammer_activity_boost: float = 1.0
    difficulty_alpha: float = 1.0
    difficulty_beta: float = 6.0
    seed: int = 0

    def __post_init__(self) -> None:
        if len(self.class_names) != len(self.class_prior):
            raise ValueError("class_names and class_prior must have the same length")
        if not np.isclose(sum(self.class_prior), 1.0):
            raise ValueError("class_prior must sum to 1")
        if set(self.worker_type_shares) - set(WORKER_TYPES):
            raise ValueError(f"unknown worker types, expected a subset of {WORKER_TYPES}")
        if not np.isclose(sum(self.worker_type_shares.values()), 1.0):
            raise ValueError("worker_type_shares must sum to 1")
        if self.golden_share > self.golden_difficulty_quantile:
            raise ValueError("golden_share cannot exceed golden_difficulty_quantile")
        max_overlap = max(self.base_overlap + self.extra_overlap, self.golden_overlap)
        if max_overlap > self.n_workers:
            raise ValueError("overlap cannot exceed the number of workers")

    @property
    def n_classes(self) -> int:
        return len(self.class_names)


@dataclass(frozen=True)
class CrowdDataset:
    """Simulated labels together with the hidden ground truth."""

    labels: pd.DataFrame  # task, worker, label, duration_s
    tasks: pd.DataFrame  # task, true_label, difficulty, decoy, is_golden
    workers: pd.DataFrame  # worker, worker_type, activity, nominal_accuracy
    confusion_matrices: np.ndarray  # (n_workers, n_classes, n_classes)
    class_names: tuple[str, ...]

    @property
    def n_classes(self) -> int:
        return len(self.class_names)

    @property
    def golden_labels(self) -> pd.Series:
        """Known answers of control tasks, as a requester would have them."""
        golden = self.tasks[self.tasks["is_golden"]]
        return golden.set_index("task")["true_label"]


def _confusion_row(
    true_class: int, accuracy: float, shift: int, n_classes: int, rng: np.random.Generator
) -> np.ndarray:
    """Answer distribution of one worker for one true class.

    Errors decay with the ordinal distance from ``true_class + shift``: a regular
    worker (shift 0) confuses neighbouring grades, a lenient (+1) or strict (-1)
    worker systematically over- or under-grades. Dirichlet noise makes every
    worker slightly different.
    """
    classes = np.arange(n_classes)
    error_weights = np.exp(-np.abs(classes - (true_class + shift)))
    error_weights[true_class] = 0.0
    error_weights *= rng.dirichlet(np.full(n_classes, 5.0))
    error_weights /= error_weights.sum()

    row = (1.0 - accuracy) * error_weights
    row[true_class] = accuracy
    return row


def _make_worker(worker_type: str, n_classes: int, rng: np.random.Generator) -> tuple[np.ndarray, float]:
    """Return the confusion matrix and the nominal accuracy of a new worker."""
    if worker_type == "spammer":
        if rng.random() < 0.5:
            matrix = np.full((n_classes, n_classes), 1.0 / n_classes)
        else:
            # A "constant" spammer mostly clicks the same answer.
            favourite = rng.integers(n_classes)
            matrix = np.full((n_classes, n_classes), 0.1 / (n_classes - 1))
            matrix[:, favourite] = 0.9
        return matrix, float(np.mean(np.diag(matrix)))

    if worker_type == "expert":
        accuracy, shift = rng.uniform(0.88, 0.97), 0
    elif worker_type == "regular":
        accuracy, shift = float(np.clip(rng.beta(9.0, 1.5), 0.55, 0.97)), 0
    else:
        accuracy, shift = rng.uniform(0.55, 0.75), int(rng.choice([-1, 1]))

    matrix = np.stack([_confusion_row(k, accuracy, shift, n_classes, rng) for k in range(n_classes)])
    return matrix, accuracy


def _sample_workers(config: SimulationConfig, rng: np.random.Generator) -> tuple[pd.DataFrame, np.ndarray]:
    # Exact type counts (largest remainder rounding), shuffled across worker ids.
    shares = np.array(list(config.worker_type_shares.values())) * config.n_workers
    counts = np.floor(shares).astype(int)
    counts[np.argsort(counts - shares)[: config.n_workers - counts.sum()]] += 1
    worker_types = rng.permutation(np.repeat(list(config.worker_type_shares), counts))

    matrices, accuracies = zip(*(_make_worker(t, config.n_classes, rng) for t in worker_types), strict=True)
    activity = rng.lognormal(mean=0.0, sigma=config.activity_sigma, size=config.n_workers)
    activity = np.where(worker_types == "spammer", activity * config.spammer_activity_boost, activity)

    workers = pd.DataFrame(
        {
            "worker": [f"w{i:03d}" for i in range(config.n_workers)],
            "worker_type": worker_types,
            "activity": activity / activity.sum(),
            "nominal_accuracy": accuracies,
        }
    )
    return workers, np.stack(matrices)


def _sample_tasks(config: SimulationConfig, rng: np.random.Generator) -> pd.DataFrame:
    true_labels = rng.choice(config.n_classes, size=config.n_tasks, p=config.class_prior)
    difficulty = rng.beta(config.difficulty_alpha, config.difficulty_beta, size=config.n_tasks)

    # The decoy is a neighbouring grade that misleads many workers on hard tasks.
    step = rng.choice([-1, 1], size=config.n_tasks)
    decoy = true_labels + step
    out_of_range = (decoy < 0) | (decoy >= config.n_classes)
    decoy = np.where(out_of_range, true_labels - step, decoy)

    is_golden = np.zeros(config.n_tasks, dtype=bool)
    n_golden = int(round(config.golden_share * config.n_tasks))
    easy = np.flatnonzero(difficulty <= np.quantile(difficulty, config.golden_difficulty_quantile))
    is_golden[rng.choice(easy, size=n_golden, replace=False)] = True

    return pd.DataFrame(
        {
            "task": [f"t{i:05d}" for i in range(config.n_tasks)],
            "true_label": true_labels,
            "difficulty": difficulty,
            "decoy": decoy,
            "is_golden": is_golden,
        }
    )


def _answer(
    worker_idx: int,
    task: pd.Series,
    workers: pd.DataFrame,
    matrices: np.ndarray,
    rng: np.random.Generator,
) -> tuple[int, float]:
    """Generate one label and the time a worker spent on it."""
    worker_type = workers.at[worker_idx, "worker_type"]
    difficulty = float(task["difficulty"])

    if worker_type == "spammer":
        label = int(rng.choice(matrices.shape[1], p=matrices[worker_idx, task["true_label"]]))
        duration = rng.lognormal(np.log(3.0), 0.4)
        return label, float(duration)

    # Experts are misled by hard tasks half as often as other workers.
    decoy_prob = difficulty * (0.5 if worker_type == "expert" else 1.0)
    if rng.random() < decoy_prob:
        label = int(task["decoy"])
    else:
        label = int(rng.choice(matrices.shape[1], p=matrices[worker_idx, task["true_label"]]))

    base_seconds = {"expert": 14.0, "regular": 10.0, "biased": 8.0}[worker_type]
    duration = rng.lognormal(np.log(base_seconds) + difficulty, 0.5)
    return label, float(duration)


def _choose_workers(
    n_workers: int, activity: np.ndarray, excluded: set[int], rng: np.random.Generator
) -> np.ndarray:
    probs = activity.copy()
    probs[list(excluded)] = 0.0
    return rng.choice(len(activity), size=n_workers, replace=False, p=probs / probs.sum())


def simulate(config: SimulationConfig | None = None) -> CrowdDataset:
    """Simulate a labeling project and return the labels with the ground truth."""
    config = config or SimulationConfig()
    rng = np.random.default_rng(config.seed)
    workers, matrices = _sample_workers(config, rng)
    tasks = _sample_tasks(config, rng)
    activity = workers["activity"].to_numpy()

    rows: list[tuple[str, str, int, float]] = []
    for _, task in tasks.iterrows():
        first_overlap = config.golden_overlap if task["is_golden"] else config.base_overlap
        chosen = list(_choose_workers(first_overlap, activity, set(), rng))
        answers = [_answer(w, task, workers, matrices, rng) for w in chosen]

        # Dynamic overlap: an extra round of labels for tasks with disagreement.
        top_votes = np.bincount([label for label, _ in answers]).max()
        if not task["is_golden"] and top_votes / len(answers) < config.min_agreement:
            extra = list(_choose_workers(config.extra_overlap, activity, set(chosen), rng))
            chosen += extra
            answers += [_answer(w, task, workers, matrices, rng) for w in extra]

        rows.extend(
            (task["task"], workers.at[w, "worker"], label, duration)
            for w, (label, duration) in zip(chosen, answers, strict=True)
        )

    labels = pd.DataFrame(rows, columns=["task", "worker", "label", "duration_s"])
    return CrowdDataset(
        labels=labels,
        tasks=tasks,
        workers=workers,
        confusion_matrices=matrices,
        class_names=config.class_names,
    )
