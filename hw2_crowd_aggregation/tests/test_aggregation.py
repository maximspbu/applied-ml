import numpy as np
import pandas as pd
import pytest

from crowd import aggregation as agg
from tests.conftest import make_labels


def test_majority_vote_returns_vote_shares() -> None:
    labels = make_labels([("t1", "a", 0), ("t1", "b", 0), ("t1", "c", 2), ("t2", "a", 1)])

    probabilities = agg.majority_vote(labels, n_classes=3)

    np.testing.assert_allclose(probabilities.loc["t1"], [2 / 3, 0.0, 1 / 3])
    np.testing.assert_allclose(probabilities.loc["t2"], [0.0, 1.0, 0.0])


def test_hard_labels_break_ties_randomly_not_by_class_index() -> None:
    tied = pd.DataFrame([[0.5, 0.5]] * 400, index=[f"t{i}" for i in range(400)])

    labels = agg.to_hard_labels(tied, seed=0)

    assert 0.4 < (labels == 0).mean() < 0.6


def test_weighted_vote_lets_a_reliable_worker_outvote_two_weak_ones() -> None:
    labels = make_labels([("t1", "expert", 1), ("t1", "weak1", 0), ("t1", "weak2", 0)])
    weights = pd.Series({"expert": 3.0, "weak1": 1.0, "weak2": 1.0})

    probabilities = agg.weighted_majority_vote(labels, 2, weights)

    assert agg.to_hard_labels(probabilities).loc["t1"] == 1


def test_weighted_vote_with_all_zero_weights_is_uniform() -> None:
    labels = make_labels([("t1", "a", 0)])

    probabilities = agg.weighted_majority_vote(labels, 2, pd.Series({"a": 0.0}))

    np.testing.assert_allclose(probabilities.loc["t1"], [0.5, 0.5])


def test_weighted_vote_rejects_missing_or_negative_weights() -> None:
    labels = make_labels([("t1", "a", 0), ("t1", "b", 1)])

    with pytest.raises(ValueError, match="every worker"):
        agg.weighted_majority_vote(labels, 2, pd.Series({"a": 1.0}))
    with pytest.raises(ValueError, match="non-negative"):
        agg.weighted_majority_vote(labels, 2, pd.Series({"a": 1.0, "b": -1.0}))


def test_labels_out_of_range_are_rejected() -> None:
    with pytest.raises(ValueError, match="integers in"):
        agg.majority_vote(make_labels([("t1", "a", 3)]), n_classes=3)


def test_accuracy_to_weight_is_zero_for_random_guessing_and_grows_with_accuracy() -> None:
    weights = agg.accuracy_to_weight(pd.Series({"random": 0.25, "good": 0.7, "great": 0.95}), 4)

    assert weights["random"] == pytest.approx(0.0)
    assert 0 < weights["good"] < weights["great"]


def test_golden_accuracy_shrinks_few_answers_towards_the_mean() -> None:
    golden = pd.Series({"g1": 0, "g2": 1, "g3": 0, "g4": 1})
    rows = [("g1", "lucky", 0)]
    rows += [(g, "steady", label) for g, label in golden.items()]
    rows += [(g, "wrong", 1 - label) for g, label in golden.items()]
    labels = make_labels(rows + [("t9", "newbie", 0)])

    accuracy = agg.golden_accuracy(labels, golden, prior_strength=4.0)

    # One correct answer must not make a worker look better than four correct ones.
    assert accuracy["lucky"] < accuracy["steady"]
    assert accuracy["wrong"] < accuracy["newbie"] < accuracy["steady"]


def test_leave_one_out_agreement_ignores_the_worker_own_vote() -> None:
    # "loner" is outvoted on every task: with their own vote counted they would
    # still agree on ties; without it they never agree.
    rows = []
    for i in range(5):
        rows += [(f"t{i}", "a", 0), (f"t{i}", "b", 0), (f"t{i}", "loner", 1)]
    labels = make_labels(rows)

    agreement = agg.leave_one_out_agreement(labels, 2, prior_strength=0.0)

    assert agreement["loner"] == pytest.approx(0.0)
    assert agreement["a"] == pytest.approx(0.5)  # a sees one vote for 0 and one for 1


def test_iterative_wmv_with_single_labels_equals_majority_vote() -> None:
    labels = make_labels([("t1", "a", 0), ("t2", "b", 1), ("t3", "a", 2)])

    probabilities, weights = agg.iterative_weighted_majority_vote(labels, 3)

    pd.testing.assert_frame_equal(probabilities, agg.majority_vote(labels, 3))
    assert (weights == 1.0).all()


def test_dawid_skene_converges_and_beats_majority_vote(dense_dataset) -> None:
    truth = dense_dataset.tasks.set_index("task")["true_label"]
    labels, k = dense_dataset.labels, dense_dataset.n_classes

    result = agg.dawid_skene(labels, k)
    ds_accuracy = (agg.to_hard_labels(result.probabilities) == truth).mean()
    mv_accuracy = (agg.to_hard_labels(agg.majority_vote(labels, k)) == truth).mean()

    assert np.all(np.diff(result.objective) > -1e-6)  # EM never decreases its objective
    np.testing.assert_allclose(result.confusion_matrices.sum(axis=2), 1.0)
    np.testing.assert_allclose(result.probabilities.sum(axis=1), 1.0)
    assert ds_accuracy > mv_accuracy + 0.02


def test_dawid_skene_recovers_a_systematically_shifted_worker() -> None:
    # The "shifted" worker always answers true_class + 1: useless for voting,
    # but perfectly informative once the confusion matrix is known.
    rng = np.random.default_rng(0)
    truth = rng.integers(0, 3, size=300)
    rows = []
    for i, label in enumerate(truth):
        rows.append((f"t{i}", "shifted", (label + 1) % 3))
        rows += [(f"t{i}", f"noisy{j}", label if rng.random() < 0.6 else rng.integers(3)) for j in range(2)]
    labels = make_labels(rows)

    result = agg.dawid_skene(labels, 3)

    shifted = result.confusion_matrices[result.workers.get_loc("shifted")]
    np.testing.assert_array_equal(shifted.argmax(axis=1), [1, 2, 0])


def test_dawid_skene_keeps_known_labels_fixed() -> None:
    labels = make_labels([("t1", "a", 0), ("t1", "b", 0), ("t2", "a", 1), ("t2", "b", 1)])

    result = agg.dawid_skene(labels, 2, known_labels=pd.Series({"t1": 1}))

    np.testing.assert_allclose(result.probabilities.loc["t1"], [0.0, 1.0])


# crowd-kit uses pandas arguments deprecated in pandas 3.x (inplace=, copy=); these
# Pandas4Warning come from the reference library, not from our code.
@pytest.mark.filterwarnings("ignore::pandas.errors.Pandas4Warning")
def test_dawid_skene_matches_crowd_kit(small_dataset) -> None:
    crowdkit = pytest.importorskip("crowdkit.aggregation")
    labels = small_dataset.labels[["task", "worker", "label"]]

    ours = agg.to_hard_labels(
        agg.dawid_skene(labels, small_dataset.n_classes, prior_strength=1e-9).probabilities
    )
    reference = crowdkit.DawidSkene(n_iter=100).fit_predict(labels)

    assert (ours == reference.reindex(ours.index)).mean() > 0.97
