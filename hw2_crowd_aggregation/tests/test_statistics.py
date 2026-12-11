import numpy as np
import pytest

from crowd import statistics as st
from tests.conftest import make_labels


def test_gini_of_equal_and_concentrated_activity() -> None:
    assert st.gini(np.array([5, 5, 5, 5])) == pytest.approx(0.0)
    assert st.gini(np.array([0, 0, 0, 100])) == pytest.approx(0.75)


def test_top_share() -> None:
    assert st.top_share(np.array([1] * 9 + [91]), 0.1) == pytest.approx(0.91)


def test_krippendorff_alpha_hand_computed_example() -> None:
    # Coincidences: unit 1 gives (0, 0) twice, unit 2 gives (0, 1) and (1, 0).
    # Observed and expected disagreement are both 0.5, so alpha = 0.
    labels = make_labels([("u1", "a", 0), ("u1", "b", 0), ("u2", "a", 0), ("u2", "b", 1)])

    assert st.krippendorff_alpha(labels, 2) == pytest.approx(0.0)


def test_krippendorff_alpha_is_one_for_perfect_agreement_and_skips_single_labels() -> None:
    labels = make_labels([("u1", "a", 0), ("u1", "b", 0), ("u2", "a", 2), ("u2", "c", 2), ("u3", "a", 1)])

    assert st.krippendorff_alpha(labels, 3, "nominal") == pytest.approx(1.0)
    assert st.krippendorff_alpha(labels, 3, "interval") == pytest.approx(1.0)


def test_interval_alpha_penalizes_close_grades_less_than_nominal() -> None:
    labels = make_labels(
        [("u1", "a", 0), ("u1", "b", 1), ("u2", "a", 3), ("u2", "b", 3), ("u3", "a", 4), ("u3", "b", 4)]
    )

    assert st.krippendorff_alpha(labels, 5, "interval") > st.krippendorff_alpha(labels, 5, "nominal")


def test_unanimity_counts_only_tasks_with_enough_labels() -> None:
    labels = make_labels(
        [("t1", w, 0) for w in "abc"] + [("t2", "a", 0), ("t2", "b", 1), ("t2", "c", 0), ("t3", "a", 1)]
    )

    assert st.unanimity_rate(labels, 3) == pytest.approx(0.5)


def test_dataset_summary_has_sane_values(small_dataset) -> None:
    summary = st.dataset_summary(
        small_dataset.labels, small_dataset.golden_labels, small_dataset.n_classes, "sim"
    )

    assert summary["tasks"] == 600
    assert 0 < summary["Krippendorff alpha (nominal)"] < 1
    assert summary["share of tasks with truth"] == pytest.approx(0.05)
