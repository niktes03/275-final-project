"""Gaussian hidden Markov model with diagonal covariances, fit by Baum–Welch EM.

Notation used throughout: ``N`` observations of dimension ``d``, split into
independent sequences whose sizes are given by ``lengths``; ``K`` hidden states;
``T`` is the length of a single sequence. ``log_B[t, k] = log p(x_t | z_t = k)``.

Every recursion runs in log space (log-sum-exp with the maximum shifted out), so
sequences of thousands of steps do not underflow.
"""

from __future__ import annotations

from typing import NamedTuple

import numpy as np
from scipy.special import logsumexp
from sklearn.cluster import KMeans

# EM may not decrease the log-likelihood. Allow only floating-point noise.
MONOTONICITY_RTOL = 1e-8


class HMMParams(NamedTuple):
    startprob: np.ndarray  # (K,)
    transmat: np.ndarray  # (K, K), rows sum to 1
    means: np.ndarray  # (K, d)
    vars: np.ndarray  # (K, d), diagonal covariances


def check_lengths(lengths: np.ndarray | list[int] | None, n_samples: int) -> np.ndarray:
    """Validate sequence lengths; ``None`` means one sequence of length ``n_samples``."""
    if lengths is None:
        return np.array([n_samples])
    lengths = np.asarray(lengths)
    if lengths.ndim != 1 or not np.issubdtype(lengths.dtype, np.integer):
        raise ValueError("lengths must be a 1-D array of integers")
    if np.any(lengths <= 0):
        raise ValueError("every sequence length must be positive")
    if lengths.sum() != n_samples:
        raise ValueError(f"lengths sum to {lengths.sum()} but X has {n_samples} rows")
    return lengths


def log_emission(X: np.ndarray, means: np.ndarray, vars_: np.ndarray) -> np.ndarray:
    """Diagonal-Gaussian log densities.

    Parameters
    ----------
    X : (N, d) observations.
    means, vars_ : (K, d) state means and variances.

    Returns
    -------
    log_B : (N, K) with ``log_B[n, k] = log N(X[n] | means[k], diag(vars_[k]))``.
    """
    diff = X[:, None, :] - means[None, :, :]
    mahalanobis = np.sum(diff**2 / vars_[None], axis=2)
    log_det = np.sum(np.log(vars_), axis=1)
    return -0.5 * (X.shape[1] * np.log(2 * np.pi) + log_det[None, :] + mahalanobis)


def forward(log_B: np.ndarray, log_startprob: np.ndarray, transmat: np.ndarray) -> np.ndarray:
    """Forward pass for one sequence.

    Returns ``log_alpha`` of shape (T, K), where
    ``log_alpha[t, k] = log p(x_1..x_t, z_t = k)``.
    The sequence log-likelihood is ``logsumexp(log_alpha[-1])``.
    """
    T, K = log_B.shape
    log_alpha = np.empty((T, K))
    log_alpha[0] = log_startprob + log_B[0]
    # logsumexp_i(log_alpha[t-1, i] + log A[i, j]) with the max shifted out, written as a
    # matrix-vector product: about 10x faster than calling logsumexp at every step.
    # A state that zero transition probabilities make unreachable correctly gets -inf.
    with np.errstate(divide="ignore"):
        for t in range(1, T):
            shift = log_alpha[t - 1].max()
            log_alpha[t] = log_B[t] + shift + np.log(np.exp(log_alpha[t - 1] - shift) @ transmat)
    return log_alpha


def backward(log_B: np.ndarray, transmat: np.ndarray) -> np.ndarray:
    """Backward pass for one sequence.

    Returns ``log_beta`` of shape (T, K), where
    ``log_beta[t, k] = log p(x_{t+1}..x_T | z_t = k)``.
    """
    T, K = log_B.shape
    log_beta = np.zeros((T, K))
    with np.errstate(divide="ignore"):  # same max-shifted form as in forward()
        for t in range(T - 2, -1, -1):
            log_next = log_B[t + 1] + log_beta[t + 1]
            shift = log_next.max()
            log_beta[t] = shift + np.log(transmat @ np.exp(log_next - shift))
    return log_beta


def viterbi(log_B: np.ndarray, log_startprob: np.ndarray, log_transmat: np.ndarray) -> np.ndarray:
    """Most probable state path for one sequence, shape (T,)."""
    T, K = log_B.shape
    log_delta = log_startprob + log_B[0]
    backpointers = np.empty((T, K), dtype=int)
    for t in range(1, T):
        scores = log_delta[:, None] + log_transmat  # scores[i, j]: best path ending i -> j
        backpointers[t] = np.argmax(scores, axis=0)
        log_delta = scores[backpointers[t], np.arange(K)] + log_B[t]
    path = np.empty(T, dtype=int)
    path[-1] = np.argmax(log_delta)
    for t in range(T - 1, 0, -1):
        path[t - 1] = backpointers[t, path[t]]
    return path


def sample(
    params: HMMParams, lengths: np.ndarray | list[int], rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray]:
    """Draw independent sequences from an HMM.

    Returns
    -------
    X : (N, d) observations, sequences concatenated in order.
    states : (N,) hidden states.
    """
    K = len(params.startprob)
    states = []
    for T in lengths:
        z = np.empty(T, dtype=int)
        z[0] = rng.choice(K, p=params.startprob)
        for t in range(1, T):
            z[t] = rng.choice(K, p=params.transmat[z[t - 1]])
        states.append(z)
    states = np.concatenate(states)
    noise = rng.standard_normal((len(states), params.means.shape[1]))
    return params.means[states] + noise * np.sqrt(params.vars[states]), states


def _log_params(params: HMMParams) -> tuple[np.ndarray, np.ndarray]:
    # Zero probabilities are legitimate (e.g. a state no training sequence starts in)
    # and map to -inf, which logsumexp and argmax handle correctly.
    with np.errstate(divide="ignore"):
        return np.log(params.startprob), np.log(params.transmat)


def _split(array: np.ndarray, lengths: np.ndarray) -> list[np.ndarray]:
    return np.split(array, np.cumsum(lengths)[:-1])


class GaussianHMM:
    """Diagonal-covariance Gaussian HMM trained with Baum–Welch EM.

    Parameters
    ----------
    n_states : int
        Number of hidden states K.
    n_restarts : int
        EM runs per ``fit``. The first is initialized from k-means, the rest
        randomly; the run with the highest final training log-likelihood is kept.
    max_iter : int
        Maximum EM iterations per restart.
    tol : float
        Convergence threshold on the gain in log-likelihood *per observation*.
    var_floor_ratio : float
        Each variance is kept at or above ``var_floor_ratio`` times that
        dimension's variance in the training data.
    random_state : int or None
        Seed for k-means and random initializations.

    Attributes
    ----------
    startprob_ : (K,) initial state distribution pi.
    transmat_ : (K, K) transition matrix A, ``transmat_[i, j] = p(z_t = j | z_{t-1} = i)``.
    means_ : (K, d) emission means.
    vars_ : (K, d) emission variances.
    var_floor_ : (d,) lower bound applied to every row of ``vars_``.
    ll_histories_ : list of (n_iter,) arrays
        Training log-likelihood at each EM iteration, one array per restart.
    best_restart_ : int
        Index into ``ll_histories_`` of the restart that was kept.
    ll_history_ : (n_iter,) array
        ``ll_histories_[best_restart_]``.
    """

    def __init__(
        self,
        n_states: int,
        n_restarts: int = 5,
        max_iter: int = 300,
        tol: float = 1e-4,
        var_floor_ratio: float = 1e-3,
        random_state: int | None = None,
    ) -> None:
        self.n_states = n_states
        self.n_restarts = n_restarts
        self.max_iter = max_iter
        self.tol = tol
        self.var_floor_ratio = var_floor_ratio
        self.random_state = random_state

    @property
    def params(self) -> HMMParams:
        return HMMParams(self.startprob_, self.transmat_, self.means_, self.vars_)

    def fit(self, X: np.ndarray, lengths: np.ndarray | list[int] | None = None) -> GaussianHMM:
        """Fit by EM with restarts.

        Parameters
        ----------
        X : (N, d) observations; sequences concatenated in order.
        lengths : (n_sequences,) sizes of the sequences in ``X``; ``None`` means
            one sequence. No transition is counted across a sequence boundary.
        """
        X = np.asarray(X, dtype=float)
        lengths = check_lengths(lengths, len(X))
        if len(X) < self.n_states:
            raise ValueError(f"need at least {self.n_states} observations, got {len(X)}")
        self.var_floor_ = self.var_floor_ratio * X.var(axis=0)
        if np.any(self.var_floor_ <= 0):
            raise ValueError("every feature must have positive variance")

        rng = np.random.default_rng(self.random_state)
        self.ll_histories_ = []
        best_ll = -np.inf
        for restart in range(self.n_restarts):
            if restart == 0:
                init = self._init_from_kmeans(X, lengths, int(rng.integers(2**31)))
            else:
                init = self._init_random(X, rng)
            params, history = self._run_em(X, lengths, init)
            self.ll_histories_.append(history)
            if history[-1] > best_ll:
                best_ll, best_params, self.best_restart_ = history[-1], params, restart

        self.startprob_, self.transmat_, self.means_, self.vars_ = best_params
        self.ll_history_ = self.ll_histories_[self.best_restart_]
        return self

    def score(self, X: np.ndarray, lengths: np.ndarray | list[int] | None = None) -> float:
        """Total log-likelihood ``sum_s log p(X_s)`` over the sequences in ``X``."""
        log_B = log_emission(np.asarray(X, dtype=float), self.means_, self.vars_)
        log_startprob, _ = _log_params(self.params)
        return float(
            sum(
                logsumexp(forward(seq_log_B, log_startprob, self.transmat_)[-1])
                for seq_log_B in _split(log_B, check_lengths(lengths, len(log_B)))
            )
        )

    def predict(self, X: np.ndarray, lengths: np.ndarray | list[int] | None = None) -> np.ndarray:
        """Viterbi state path for each sequence, concatenated; shape (N,)."""
        log_B = log_emission(np.asarray(X, dtype=float), self.means_, self.vars_)
        log_startprob, log_transmat = _log_params(self.params)
        return np.concatenate(
            [
                viterbi(seq_log_B, log_startprob, log_transmat)
                for seq_log_B in _split(log_B, check_lengths(lengths, len(log_B)))
            ]
        )

    def predict_proba(
        self, X: np.ndarray, lengths: np.ndarray | list[int] | None = None
    ) -> np.ndarray:
        """Posterior state marginals ``gamma[n, k] = p(z_n = k | X)``; shape (N, K)."""
        gamma, _, _, _ = self._e_step(np.asarray(X, dtype=float), check_lengths(lengths, len(X)))
        return gamma

    def _e_step(
        self, X: np.ndarray, lengths: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
        """Expected sufficient statistics under the current parameters.

        Returns
        -------
        gamma : (N, K) posterior state marginals.
        xi_sum : (K, K) expected transition counts, summed within sequences only.
        start_gamma : (K,) ``gamma`` summed over the first step of each sequence.
        log_likelihood : float, total over sequences.
        """
        log_startprob, log_transmat = _log_params(self.params)
        log_B = log_emission(X, self.means_, self.vars_)
        gammas = []
        xi_sum = np.zeros((self.n_states, self.n_states))
        start_gamma = np.zeros(self.n_states)
        log_likelihood = 0.0
        for seq_log_B in _split(log_B, lengths):
            log_alpha = forward(seq_log_B, log_startprob, self.transmat_)
            log_beta = backward(seq_log_B, self.transmat_)
            seq_ll = logsumexp(log_alpha[-1])
            gamma = np.exp(log_alpha + log_beta - seq_ll)
            # log_xi[t, i, j] = log p(z_t = i, z_{t+1} = j | X), for t within this sequence.
            log_xi = (
                log_alpha[:-1, :, None]
                + log_transmat[None]
                + (seq_log_B[1:] + log_beta[1:])[:, None, :]
                - seq_ll
            )
            xi_sum += np.exp(log_xi).sum(axis=0)
            start_gamma += gamma[0]
            gammas.append(gamma)
            log_likelihood += seq_ll
        return np.concatenate(gammas), xi_sum, start_gamma, float(log_likelihood)

    def _m_step(
        self, X: np.ndarray, gamma: np.ndarray, xi_sum: np.ndarray, start_gamma: np.ndarray
    ) -> HMMParams:
        transitions_out = xi_sum.sum(axis=1)
        if np.any(transitions_out <= 0):
            dead = np.flatnonzero(transitions_out <= 0).tolist()
            raise RuntimeError(f"states {dead} received no posterior mass; try a smaller K")
        occupancy = gamma.sum(axis=0)
        means = (gamma.T @ X) / occupancy[:, None]
        diff = X[:, None, :] - means[None]
        vars_ = np.einsum("nk,nkd->kd", gamma, diff**2) / occupancy[:, None]
        # For each state and dimension, the expected complete-data log-likelihood in v is
        # -occupancy/2 * (log v + s/v), which increases for v < s and decreases for v > s
        # (s = weighted sample variance). Its maximizer over v >= floor is therefore
        # max(s, floor), so clamping yields the constrained M-step and EM stays monotone.
        vars_ = np.maximum(vars_, self.var_floor_)
        return HMMParams(
            startprob=start_gamma / start_gamma.sum(),
            transmat=xi_sum / transitions_out[:, None],
            means=means,
            vars=vars_,
        )

    def _run_em(
        self, X: np.ndarray, lengths: np.ndarray, init: HMMParams
    ) -> tuple[HMMParams, np.ndarray]:
        self.startprob_, self.transmat_, self.means_, self.vars_ = init
        history: list[float] = []
        for iteration in range(self.max_iter + 1):
            gamma, xi_sum, start_gamma, ll = self._e_step(X, lengths)
            if history and ll < history[-1] - MONOTONICITY_RTOL * abs(history[-1]):
                raise RuntimeError(
                    f"EM log-likelihood decreased from {history[-1]:.6f} to {ll:.6f} "
                    f"at iteration {iteration}; this indicates a bug"
                )
            history.append(ll)
            converged = len(history) > 1 and (history[-1] - history[-2]) / len(X) < self.tol
            # Stop before the M-step, so the returned parameters are the ones that scored
            # history[-1] and the restart comparison in fit() is exact.
            if converged or iteration == self.max_iter:
                break
            self.startprob_, self.transmat_, self.means_, self.vars_ = self._m_step(
                X, gamma, xi_sum, start_gamma
            )
        return self.params, np.array(history)

    def _init_from_kmeans(self, X: np.ndarray, lengths: np.ndarray, seed: int) -> HMMParams:
        """Means and variances from k-means clusters; pi and A from add-one-smoothed
        counts of the cluster labels at sequence starts and within-sequence steps."""
        K = self.n_states
        kmeans = KMeans(n_clusters=K, n_init=10, random_state=seed).fit(X)
        labels = kmeans.labels_
        vars_ = np.array([X[labels == k].var(axis=0) for k in range(K)])

        seq_starts = np.cumsum(lengths) - lengths
        start_counts = np.bincount(labels[seq_starts], minlength=K) + 1.0

        is_seq_end = np.zeros(len(X), dtype=bool)
        is_seq_end[np.cumsum(lengths) - 1] = True
        within = ~is_seq_end[:-1]
        trans_counts = np.ones((K, K))
        np.add.at(trans_counts, (labels[:-1][within], labels[1:][within]), 1)

        return HMMParams(
            startprob=start_counts / start_counts.sum(),
            transmat=trans_counts / trans_counts.sum(axis=1, keepdims=True),
            means=kmeans.cluster_centers_,
            vars=np.maximum(vars_, self.var_floor_),
        )

    def _init_random(self, X: np.ndarray, rng: np.random.Generator) -> HMMParams:
        """Means at K distinct random observations, shared data variance, random A."""
        K = self.n_states
        return HMMParams(
            startprob=np.full(K, 1.0 / K),
            transmat=rng.dirichlet(np.ones(K), size=K),
            means=X[rng.choice(len(X), size=K, replace=False)],
            vars=np.tile(X.var(axis=0), (K, 1)),
        )
