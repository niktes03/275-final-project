import numpy as np
import pytest

from har_hmm.evaluation import bic, count_switches, match_states, matched_accuracy, n_free_params


def test_permuted_labels_give_perfect_matched_accuracy():
    rng = np.random.default_rng(0)
    classes = np.arange(1, 7)
    labels = rng.choice(classes, size=200)
    permutation = rng.permutation(6)  # class index -> arbitrary state id
    states = permutation[labels - 1]

    state_to_class = match_states(states, labels, classes)

    assert matched_accuracy(states, labels, state_to_class) == 1.0
    np.testing.assert_array_equal(state_to_class[permutation], classes)


def test_matching_fit_on_one_set_is_applied_unchanged_to_another():
    classes = np.array([1, 2])
    state_to_class = match_states(np.array([1, 1, 0, 0]), np.array([1, 1, 2, 2]), classes)

    # On new data, state 1 still means class 1 even if that now scores worse.
    assert matched_accuracy(np.array([0, 0]), np.array([1, 1]), state_to_class) == 0.0


def test_matching_rejects_more_states_than_classes():
    with pytest.raises(ValueError, match="one-to-one"):
        match_states(np.array([0, 1, 2]), np.array([1, 2, 1]), np.array([1, 2]))


def test_bic_counts_hmm_free_parameters():
    # pi: K-1 = 2, A: K(K-1) = 6, means and variances: 2Kd = 24
    assert n_free_params(K=3, d=4) == 32
    assert bic(-100.0, K=3, d=4, n_samples=50) == pytest.approx(200.0 + 32 * np.log(50))


def test_count_switches_ignores_sequence_boundaries():
    states = np.array([0, 0, 1, 1, 0, 2, 2])
    assert count_switches(states, np.array([7])) == 3
    assert count_switches(states, np.array([4, 3])) == 2  # 1 -> 0 crosses the boundary
