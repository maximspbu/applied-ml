import pandas as pd
import pytest

from crowd import evaluation as ev
from crowd.simulation import SimulationConfig
from tests.conftest import make_labels


def test_quality_metrics() -> None:
    truth = pd.Series({"t1": 0, "t2": 1, "t3": 2, "t4": 2})
    predicted = pd.Series({"t1": 0, "t2": 1, "t3": 0, "t4": 2, "extra": 1})

    metrics = ev.quality(predicted, truth, n_classes=3)

    assert metrics["accuracy"] == pytest.approx(0.75)
    assert metrics["MAE"] == pytest.approx(0.5)


def test_quality_requires_every_evaluated_task() -> None:
    with pytest.raises(ValueError, match="no aggregated label"):
        ev.quality(pd.Series({"t1": 0}), pd.Series({"t1": 0, "t2": 1}), n_classes=2)


def test_lenient_accuracy_accepts_any_expert_label() -> None:
    accepted = pd.DataFrame({"task": ["t1", "t1", "t2"], "label": [2, 3, 0]})

    assert ev.lenient_accuracy(pd.Series({"t1": 3, "t2": 1}), accepted) == pytest.approx(0.5)


def test_first_labels_keeps_the_order_of_collection() -> None:
    labels = make_labels([("t1", "a", 0), ("t1", "b", 1), ("t1", "c", 1), ("t2", "a", 0)])

    subset = ev.first_labels(labels, 2)

    assert subset["worker"].tolist() == ["a", "b", "a"]


def test_with_spammer_share_keeps_shares_normalized() -> None:
    config = ev.with_spammer_share(SimulationConfig(), 0.3)

    assert sum(config.worker_type_shares.values()) == pytest.approx(1.0)
    assert config.worker_type_shares["spammer"] == pytest.approx(0.3)


def test_compare_methods_reports_every_method(small_dataset) -> None:
    tasks = small_dataset.tasks
    truth = tasks.loc[~tasks["is_golden"]].set_index("task")["true_label"]

    table = ev.compare_methods(
        small_dataset.labels, small_dataset.n_classes, small_dataset.golden_labels, truth
    )

    assert list(table.index) == list(ev.METHODS)
    assert table["accuracy"].between(0.5, 1.0).all()


def test_curve_table_averages_over_seeds_in_method_order() -> None:
    results = pd.DataFrame(
        {
            "seed": [0, 1, 0, 1],
            "overlap": [1, 1, 1, 1],
            "method": ["Dawid-Skene", "Dawid-Skene", "MV", "MV"],
            "accuracy": [0.6, 0.8, 0.5, 0.7],
        }
    )
    table = ev.curve_table(results, "overlap")
    assert list(table.columns) == ["MV", "Dawid-Skene"]
    assert table.loc[1, "MV"] == pytest.approx(0.6)
    assert table.loc[1, "Dawid-Skene"] == pytest.approx(0.7)
