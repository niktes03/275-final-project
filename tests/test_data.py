from pathlib import Path

import numpy as np
import pytest

from har_hmm.data import (
    DATASET_URL,
    HOP,
    SIGNAL_NAMES,
    WINDOW_SIZE,
    acceleration_magnitude,
    check_temporal_order,
    load_signals,
    load_split,
    sequence_lengths,
)


def overlapping_windows(stream: np.ndarray) -> np.ndarray:
    """Cut a (samples, 9) recording into 50%-overlapping (n, 128, 9) windows."""
    starts = range(0, len(stream) - WINDOW_SIZE + 1, HOP)
    return np.stack([stream[s : s + WINDOW_SIZE] for s in starts])


def write_split(root: Path, split: str, subjects: np.ndarray, signals: np.ndarray) -> None:
    rng = np.random.default_rng(0)
    split_dir = root / split
    (split_dir / "Inertial Signals").mkdir(parents=True)
    np.savetxt(split_dir / f"X_{split}.txt", rng.normal(size=(len(subjects), 5)))
    np.savetxt(split_dir / f"y_{split}.txt", rng.integers(1, 7, len(subjects)), fmt="%d")
    np.savetxt(split_dir / f"subject_{split}.txt", subjects, fmt="%d")
    for c, name in enumerate(SIGNAL_NAMES):
        np.savetxt(split_dir / "Inertial Signals" / f"{name}_{split}.txt", signals[:, :, c])


@pytest.fixture
def fake_dataset(tmp_path: Path) -> Path:
    rng = np.random.default_rng(1)
    # Subject 1: 6 windows with one gap after the third. Subject 3: 4 contiguous windows.
    subject1 = np.concatenate(
        [
            overlapping_windows(rng.normal(size=(4 * HOP, 9))),
            overlapping_windows(rng.normal(size=(4 * HOP, 9))),
        ]
    )
    subject3 = overlapping_windows(rng.normal(size=(5 * HOP, 9)))
    write_split(tmp_path, "train", np.repeat([1, 3], [6, 4]), np.concatenate([subject1, subject3]))
    write_split(tmp_path, "test", np.full(3, 2), overlapping_windows(rng.normal(size=(4 * HOP, 9))))
    return tmp_path


def test_load_split_returns_aligned_arrays(fake_dataset):
    train = load_split(fake_dataset, "train")

    assert train.X.shape == (10, 5)
    np.testing.assert_array_equal(train.subjects, np.repeat([1, 3], [6, 4]))
    np.testing.assert_array_equal(sequence_lengths(train.subjects), [6, 4])
    assert load_signals(fake_dataset, "train").shape == (10, WINDOW_SIZE, 9)


def test_temporal_order_check_counts_gaps_but_not_subject_boundaries(fake_dataset):
    train = load_split(fake_dataset, "train")
    signals = load_signals(fake_dataset, "train")

    assert check_temporal_order(signals, sequence_lengths(train.subjects)) == 1
    assert check_temporal_order(load_signals(fake_dataset, "test"), np.array([3])) == 0


def test_temporal_order_check_rejects_shuffled_rows(fake_dataset):
    signals = load_signals(fake_dataset, "train")[[5, 0, 3, 1, 4, 2, 9, 6, 8, 7]]
    with pytest.raises(ValueError, match="not .*temporal order"):
        check_temporal_order(signals, np.array([6, 4]))


def test_missing_dataset_reports_path_and_download_url(tmp_path):
    with pytest.raises(FileNotFoundError) as excinfo:
        load_split(tmp_path / "UCI HAR Dataset", "train")
    assert str(tmp_path / "UCI HAR Dataset" / "train") in str(excinfo.value)
    assert DATASET_URL in str(excinfo.value)


def test_row_count_mismatch_is_rejected(fake_dataset):
    np.savetxt(fake_dataset / "train" / "y_train.txt", np.ones(9), fmt="%d")
    with pytest.raises(ValueError, match="row counts disagree"):
        load_split(fake_dataset, "train")


def test_non_contiguous_subject_is_rejected():
    with pytest.raises(ValueError, match="contiguous"):
        sequence_lengths(np.array([1, 1, 2, 1]))


def test_acceleration_magnitude_tiles_first_half_of_each_window():
    signals = np.zeros((2, WINDOW_SIZE, 9))
    signals[0, :, SIGNAL_NAMES.index("total_acc_x")] = 3.0
    signals[0, :, SIGNAL_NAMES.index("total_acc_y")] = 4.0
    signals[1, :, SIGNAL_NAMES.index("total_acc_z")] = 1.0
    signals[:, :, SIGNAL_NAMES.index("body_acc_x")] = 100.0  # must be ignored

    magnitude = acceleration_magnitude(signals)

    np.testing.assert_allclose(magnitude, np.repeat([5.0, 1.0], HOP))
