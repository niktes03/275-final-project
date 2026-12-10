"""Matching unsupervised states to labels, and model-selection criteria."""

from __future__ import annotations

import numpy as np
from scipy.optimize import linear_sum_assignment


def match_states(states: np.ndarray, labels: np.ndarray, classes: np.ndarray) -> np.ndarray:
    """One-to-one state -> class assignment maximizing agreement (Hungarian algorithm).

    Parameters
    ----------
    states : (N,) integer states in ``0..K-1``.
    labels : (N,) true class labels.
    classes : (K,) the possible class labels; one-to-one matching needs exactly K.

    Returns
    -------
    state_to_class : (K,) ``state_to_class[k]`` is the class assigned to state k.
    """
    K = len(classes)
    if states.max() >= K:
        raise ValueError(f"one-to-one matching needs states in 0..{K - 1}, got {states.max()}")
    class_index = np.searchsorted(classes, labels)
    if not np.array_equal(classes[class_index], labels):
        raise ValueError("labels contain values outside classes")
    counts = np.zeros((K, K))
    np.add.at(counts, (states, class_index), 1)
    state_idx, class_idx = linear_sum_assignment(counts, maximize=True)
    state_to_class = np.empty(K, dtype=classes.dtype)
    state_to_class[state_idx] = classes[class_idx]
    return state_to_class


def matched_accuracy(states: np.ndarray, labels: np.ndarray, state_to_class: np.ndarray) -> float:
    """Fraction of observations whose matched state equals the true label."""
    return float(np.mean(state_to_class[states] == labels))


def count_switches(states: np.ndarray, lengths: np.ndarray) -> int:
    """Number of times the state changes between consecutive steps of the same sequence."""
    changes = states[1:] != states[:-1]
    changes[np.cumsum(lengths)[:-1] - 1] = False  # sequence boundaries are not switches
    return int(changes.sum())


def n_free_params(K: int, d: int) -> int:
    """Free parameters of a K-state diagonal Gaussian HMM in d dimensions:
    (K-1) for pi, K(K-1) for A, and K*d each for means and variances."""
    return (K - 1) + K * (K - 1) + 2 * K * d


def bic(log_likelihood: float, K: int, d: int, n_samples: int) -> float:
    """Bayesian information criterion, ``-2 log L + p log N`` (lower is better)."""
    return -2.0 * log_likelihood + n_free_params(K, d) * np.log(n_samples)
