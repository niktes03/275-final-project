import itertools

import numpy as np
import pytest
from scipy.special import logsumexp

from har_hmm.evaluation import match_states
from har_hmm.hmm import GaussianHMM, HMMParams, log_emission, sample


def random_params(K: int, d: int, rng: np.random.Generator) -> HMMParams:
    return HMMParams(
        startprob=rng.dirichlet(np.ones(K)),
        transmat=rng.dirichlet(np.ones(K), size=K),
        means=rng.normal(scale=2.0, size=(K, d)),
        vars=rng.uniform(0.5, 2.0, size=(K, d)),
    )


def model_with(params: HMMParams) -> GaussianHMM:
    model = GaussianHMM(n_states=len(params.startprob))
    model.startprob_, model.transmat_, model.means_, model.vars_ = params
    return model


def enumerate_paths(X: np.ndarray, params: HMMParams) -> tuple[np.ndarray, np.ndarray]:
    """All K^T state paths and their joint log-probabilities log p(X, path)."""
    T, K = len(X), len(params.startprob)
    log_B = log_emission(X, params.means, params.vars)
    paths = np.array(list(itertools.product(range(K), repeat=T)))
    log_joint = np.log(params.startprob[paths[:, 0]]) + log_B[0, paths[:, 0]]
    for t in range(1, T):
        log_joint += np.log(params.transmat[paths[:, t - 1], paths[:, t]]) + log_B[t, paths[:, t]]
    return paths, log_joint


@pytest.mark.parametrize("K, T", [(2, 1), (2, 6), (3, 4), (3, 6)])
def test_forward_and_viterbi_match_brute_force(K, T):
    rng = np.random.default_rng(K * 10 + T)
    params = random_params(K, d=2, rng=rng)
    X = rng.normal(size=(T, 2))
    paths, log_joint = enumerate_paths(X, params)
    model = model_with(params)

    assert model.score(X) == pytest.approx(logsumexp(log_joint), rel=1e-10)
    np.testing.assert_array_equal(model.predict(X), paths[np.argmax(log_joint)])


@pytest.mark.parametrize("K, T", [(2, 5), (3, 6)])
def test_posteriors_match_brute_force_marginals(K, T):
    rng = np.random.default_rng(K + T)
    params = random_params(K, d=3, rng=rng)
    X = rng.normal(size=(T, 3))
    paths, log_joint = enumerate_paths(X, params)
    path_probs = np.exp(log_joint - logsumexp(log_joint))
    expected = np.array([[path_probs[paths[:, t] == k].sum() for k in range(K)] for t in range(T)])

    gamma = model_with(params).predict_proba(X)

    np.testing.assert_allclose(gamma.sum(axis=1), 1.0, rtol=1e-12)
    np.testing.assert_allclose(gamma, expected, rtol=1e-9)


def test_em_log_likelihood_never_decreases_with_active_variance_floor():
    rng = np.random.default_rng(0)
    X, _ = sample(random_params(K=3, d=4, rng=rng), lengths=[150, 100], rng=rng)
    # A near-constant block in one dimension forces the variance floor to bind.
    X[:40, 0] = 1.0 + 1e-6 * rng.normal(size=40)

    model = GaussianHMM(n_states=4, n_restarts=3, tol=1e-8, random_state=0).fit(X, [150, 100])

    for history in model.ll_histories_:
        assert np.all(np.diff(history) >= -1e-8 * np.abs(history[:-1]))
    assert np.any(np.isclose(model.vars_[:, 0], model.var_floor_[0]))
    assert np.all(model.vars_ >= model.var_floor_)


def test_score_is_additive_over_sequences():
    rng = np.random.default_rng(1)
    params = random_params(K=3, d=2, rng=rng)
    X, _ = sample(params, lengths=[30, 20], rng=rng)
    model = model_with(params)

    assert model.score(X, lengths=[30, 20]) == pytest.approx(
        model.score(X[:30]) + model.score(X[30:]), rel=1e-12
    )


def test_fit_does_not_count_transitions_across_sequence_boundaries():
    # Sequence 1 stays near 0 and sequence 2 near 10, so the only low -> high step is the
    # artificial one at the boundary. With lengths it must not be counted (A[low, high] ~ 0).
    # As a single sequence, the low state has 50 outgoing steps, one of them to high.
    rng = np.random.default_rng(2)
    X = np.concatenate([rng.normal(0, 1, (50, 1)), rng.normal(10, 1, (50, 1))])

    def fitted_transmat(lengths):
        model = GaussianHMM(n_states=2, n_restarts=1, random_state=0).fit(X, lengths)
        low = int(np.argmin(model.means_[:, 0]))
        return model.transmat_[low, 1 - low]

    assert fitted_transmat([50, 50]) < 1e-6
    assert fitted_transmat(None) == pytest.approx(1 / 50, rel=1e-3)


def test_recovers_synthetic_parameters():
    rng = np.random.default_rng(3)
    true = HMMParams(
        startprob=np.array([0.5, 0.3, 0.2]),
        transmat=np.array([[0.90, 0.07, 0.03], [0.05, 0.85, 0.10], [0.10, 0.05, 0.85]]),
        means=np.array([[0.0, 0.0], [3.0, 0.0], [0.0, 3.0]]),
        vars=np.array([[1.0, 0.5], [0.5, 1.0], [0.8, 0.8]]),
    )
    X, states = sample(true, lengths=[500] * 10, rng=rng)

    model = GaussianHMM(n_states=3, n_restarts=3, random_state=0).fit(X, [500] * 10)
    learned_to_true = match_states(model.predict(X, [500] * 10), states, np.arange(3))
    order = np.argsort(learned_to_true)  # learned state index for true states 0, 1, 2

    assert np.abs(model.transmat_[np.ix_(order, order)] - true.transmat).max() < 0.03
    assert np.abs(model.means_[order] - true.means).max() < 0.1
    assert np.abs(model.vars_[order] - true.vars).max() < 0.1


@pytest.mark.parametrize(
    "lengths, message",
    [([3, 3], "sum to 6"), ([10, 0], "positive"), ([5.0, 5.0], "integers")],
)
def test_invalid_lengths_are_rejected(lengths, message):
    X = np.random.default_rng(0).normal(size=(10, 2))
    with pytest.raises(ValueError, match=message):
        GaussianHMM(n_states=2).fit(X, lengths)
