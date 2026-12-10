"""UCI HAR loading, per-subject sequences, temporal-order check, and preprocessing."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler

DATASET_URL = "https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones"
ACTIVITY_NAMES = {
    1: "Walking",
    2: "Upstairs",
    3: "Downstairs",
    4: "Sitting",
    5: "Standing",
    6: "Laying",
}
SIGNAL_NAMES = [
    f"{sensor}_{axis}" for sensor in ("body_acc", "body_gyro", "total_acc") for axis in "xyz"
]
# Windows are 128 samples (2.56 s at 50 Hz) with 50% overlap, so consecutive windows of an
# uninterrupted recording share 64 samples.
WINDOW_SIZE = 128
HOP = 64
SAMPLE_RATE_HZ = 50


@dataclass(frozen=True)
class HARSplit:
    """One official split.

    Attributes
    ----------
    X : (N, 561) engineered features, one row per window.
    y : (N,) activity labels in 1..6.
    subjects : (N,) subject IDs.
    """

    X: np.ndarray
    y: np.ndarray
    subjects: np.ndarray


def _read_table(path: Path) -> np.ndarray:
    if not path.is_file():
        raise FileNotFoundError(f"missing dataset file {path}")
    return pd.read_csv(path, sep=r"\s+", header=None).to_numpy()


def _split_dir(data_dir: Path | str, split: str) -> Path:
    split_dir = Path(data_dir) / split
    if not split_dir.is_dir():
        raise FileNotFoundError(
            f"expected the UCI HAR '{split}' split at {split_dir.resolve()}. Download and unzip "
            f"the dataset from {DATASET_URL} so that '{Path(data_dir)}' contains "
            "train/ and test/, or pass --data-dir."
        )
    return split_dir


def load_split(data_dir: Path | str, split: str) -> HARSplit:
    """Load ``X_<split>.txt``, ``y_<split>.txt`` and ``subject_<split>.txt``."""
    split_dir = _split_dir(data_dir, split)
    X = _read_table(split_dir / f"X_{split}.txt").astype(float)
    y = _read_table(split_dir / f"y_{split}.txt").ravel().astype(int)
    subjects = _read_table(split_dir / f"subject_{split}.txt").ravel().astype(int)
    if not len(X) == len(y) == len(subjects):
        raise ValueError(
            f"{split}: row counts disagree (X: {len(X)}, y: {len(y)}, subjects: {len(subjects)})"
        )
    return HARSplit(X=X, y=y, subjects=subjects)


def load_signals(data_dir: Path | str, split: str) -> np.ndarray:
    """Raw inertial windows, shape (N, 128, 9), channels ordered as ``SIGNAL_NAMES``."""
    signal_dir = _split_dir(data_dir, split) / "Inertial Signals"
    channels = [_read_table(signal_dir / f"{name}_{split}.txt") for name in SIGNAL_NAMES]
    if any(channel.shape != (len(channels[0]), WINDOW_SIZE) for channel in channels):
        raise ValueError(f"{split}: inertial signal files must all be (N, {WINDOW_SIZE})")
    return np.stack(channels, axis=-1)


def sequence_lengths(subjects: np.ndarray) -> np.ndarray:
    """Lengths of the per-subject sequences, in row order.

    Each subject becomes one sequence, so the HMM never links windows of different
    people. This requires each subject's rows to be contiguous.
    """
    run_starts = np.flatnonzero(np.r_[True, subjects[1:] != subjects[:-1]])
    if len(np.unique(subjects)) != len(run_starts):
        raise ValueError("each subject's rows must be contiguous to form one sequence")
    return np.diff(np.r_[run_starts, len(subjects)])


def check_temporal_order(signals: np.ndarray, lengths: np.ndarray) -> int:
    """Count within-sequence discontinuities between consecutive windows.

    Consecutive windows of a continuous recording overlap by ``HOP`` samples, so the
    last half of window t equals the first half of window t+1. Both halves are parsed
    from identical text, so exact equality is the right test. A mismatch is a gap in
    the recording (the dataset dropped some segments); if most pairs mismatch, the rows
    are not in temporal order and modelling them as a Markov chain would be wrong.

    Parameters
    ----------
    signals : (N, 128, channels) raw windows.
    lengths : (n_sequences,) sequence sizes summing to N.

    Returns
    -------
    Number of consecutive within-sequence pairs that do not overlap.
    """
    if lengths.sum() != len(signals):
        raise ValueError(f"lengths sum to {lengths.sum()} but there are {len(signals)} windows")
    overlaps = np.all(signals[:-1, HOP:] == signals[1:, :HOP], axis=(1, 2))
    within_sequence = np.ones(len(signals) - 1, dtype=bool)
    within_sequence[np.cumsum(lengths)[:-1] - 1] = False
    n_breaks = int(np.sum(within_sequence & ~overlaps))
    if n_breaks > within_sequence.sum() / 2:
        raise ValueError(
            f"{n_breaks} of {within_sequence.sum()} consecutive windows do not overlap; "
            "rows do not appear to be in temporal order"
        )
    return n_breaks


def acceleration_magnitude(signals: np.ndarray) -> np.ndarray:
    """Total-acceleration magnitude (in g) as one time series, shape (N * 64,).

    Taking the first ``HOP`` samples of each window tiles the recording without the 50%
    overlap. Across a discontinuity the series simply jumps.
    """
    total_acc = signals[:, :HOP, [SIGNAL_NAMES.index(f"total_acc_{a}") for a in "xyz"]]
    return np.linalg.norm(total_acc, axis=-1).ravel()


def choose_pca_dim(X_train: np.ndarray, var_threshold: float) -> int:
    """Smallest d whose leading principal components of the standardized training
    features explain at least ``var_threshold`` of the variance. Uses no labels."""
    standardized = StandardScaler().fit_transform(X_train)
    cumulative = np.cumsum(PCA(svd_solver="full").fit(standardized).explained_variance_ratio_)
    return int(np.searchsorted(cumulative, var_threshold) + 1)


def make_preprocessor(d: int) -> Pipeline:
    """Standardize, then project onto d principal components. Fit on training rows only."""
    return make_pipeline(StandardScaler(), PCA(n_components=d, svd_solver="full"))
