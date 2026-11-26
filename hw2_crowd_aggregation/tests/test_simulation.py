import numpy as np
import pandas as pd
import pytest

from crowd.simulation import SimulationConfig, simulate


def test_simulation_is_reproducible() -> None:
    config = SimulationConfig(n_tasks=100, n_workers=30, seed=7)

    first, second = simulate(config), simulate(config)

    pd.testing.assert_frame_equal(first.labels, second.labels)


def test_labels_respect_overlap_rules(small_dataset) -> None:
    overlap = small_dataset.labels.groupby("task").size()
    golden = set(small_dataset.golden_labels.index)
    regular = overlap[~overlap.index.isin(golden)]

    assert set(regular.unique()) <= {3, 5}
    assert (overlap[overlap.index.isin(golden)] == 15).all()
    assert not small_dataset.labels.duplicated(["task", "worker"]).any()


def test_worker_types_follow_the_configured_shares(small_dataset) -> None:
    counts = small_dataset.workers["worker_type"].value_counts()

    assert counts.to_dict() == {"regular": 39, "biased": 9, "expert": 6, "spammer": 6}


def test_golden_tasks_are_easy(small_dataset) -> None:
    tasks = small_dataset.tasks

    assert tasks.loc[tasks["is_golden"], "difficulty"].max() <= tasks["difficulty"].median()


def test_confusion_matrices_are_distributions_and_experts_beat_spammers(small_dataset) -> None:
    matrices = small_dataset.confusion_matrices
    workers = small_dataset.workers
    accuracy = workers.groupby("worker_type")["nominal_accuracy"].mean()

    np.testing.assert_allclose(matrices.sum(axis=2), 1.0)
    assert accuracy["expert"] > accuracy["regular"] > accuracy["spammer"]


@pytest.mark.parametrize(
    "kwargs, message",
    [
        ({"class_prior": (0.5, 0.5)}, "same length"),
        ({"worker_type_shares": {"robot": 1.0}}, "unknown worker types"),
        ({"n_workers": 5}, "overlap cannot exceed"),
        ({"golden_share": 0.9}, "golden_share"),
    ],
)
def test_invalid_config_is_rejected(kwargs: dict, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        SimulationConfig(**kwargs)
