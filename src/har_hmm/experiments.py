"""Reproduce every figure and table in the report.

    python -m har_hmm.experiments --data-dir "UCI HAR Dataset" --seed 0

Writes PDFs to ``figures/`` and tables to ``results/``. In order: data checks,
synthetic parameter recovery, choice of K, and the comparison of k-means, a diagonal
GMM and the HMM on held-out subjects over five seeds.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, ListedColormap
from matplotlib.patches import Patch
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, confusion_matrix
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import GroupKFold

from har_hmm.data import (
    ACTIVITY_NAMES,
    HOP,
    SAMPLE_RATE_HZ,
    HARSplit,
    acceleration_magnitude,
    check_temporal_order,
    choose_pca_dim,
    load_signals,
    load_split,
    make_preprocessor,
    sequence_lengths,
)
from har_hmm.evaluation import bic, count_switches, match_states, matched_accuracy
from har_hmm.hmm import GaussianHMM, HMMParams, sample

PCA_VAR_THRESHOLD = 0.90
K_HEADLINE = 6
K_CANDIDATES = range(2, 13)
CV_FOLDS = 5
N_RESTARTS = 5
N_SEEDS = 5
MODELS = ("k-means", "GMM (diag)", "HMM")
ACTIVITIES = np.array(sorted(ACTIVITY_NAMES))

# One fixed colour per activity so it reads the same in every figure, and a one-hue blue
# ramp for heatmaps.
ACTIVITY_COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300"]
HEATMAP = LinearSegmentedColormap.from_list(
    "blue", ["#fcfcfb", "#cde2fb", "#86b6ef", "#3987e5", "#256abf", "#184f95", "#0d366b"]
)
# Sized for a 5.5 in text column (NeurIPS style), so fonts print at 6-7.5 pt.
plt.rcParams.update(
    {
        "figure.dpi": 100,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "font.size": 7,
        "axes.titlesize": 7.5,
        "axes.labelsize": 7,
        "xtick.labelsize": 6.5,
        "ytick.labelsize": 6.5,
        "legend.fontsize": 6,
    }
)

# A 3-state, 2-D HMM with overlapping emissions, used to check that EM recovers
# known parameters.
SYNTHETIC_TRUTH = HMMParams(
    startprob=np.array([0.5, 0.3, 0.2]),
    transmat=np.array([[0.90, 0.07, 0.03], [0.05, 0.85, 0.10], [0.10, 0.05, 0.85]]),
    means=np.array([[0.0, 0.0], [3.0, 0.0], [0.0, 3.0]]),
    vars=np.array([[1.0, 0.5], [0.5, 1.0], [0.8, 0.8]]),
)
SYNTHETIC_LENGTHS = np.full(10, 500)


def fit_states(
    model_name: str,
    K: int,
    seed: int,
    Z_train: np.ndarray,
    Z_test: np.ndarray,
    train_lengths: np.ndarray,
    test_lengths: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, object]:
    """Fit one model on the training features; return train states, test states, model."""
    if model_name == "k-means":
        model = KMeans(n_clusters=K, n_init=10, random_state=seed).fit(Z_train)
        return model.predict(Z_train), model.predict(Z_test), model
    if model_name == "GMM (diag)":
        model = GaussianMixture(
            n_components=K, covariance_type="diag", n_init=N_RESTARTS, random_state=seed
        ).fit(Z_train)
        return model.predict(Z_train), model.predict(Z_test), model
    model = GaussianHMM(n_states=K, n_restarts=N_RESTARTS, random_state=seed)
    model.fit(Z_train, train_lengths)
    return model.predict(Z_train, train_lengths), model.predict(Z_test, test_lengths), model


def synthetic_recovery(seed: int, figures_dir: Path) -> dict[str, float]:
    """Fit data sampled from ``SYNTHETIC_TRUTH``, compare parameters after matching."""
    rng = np.random.default_rng(seed)
    X, states = sample(SYNTHETIC_TRUTH, SYNTHETIC_LENGTHS, rng)
    model = GaussianHMM(n_states=3, n_restarts=N_RESTARTS, random_state=seed)
    model.fit(X, SYNTHETIC_LENGTHS)
    learned_to_true = match_states(model.predict(X, SYNTHETIC_LENGTHS), states, np.arange(3))
    order = np.argsort(learned_to_true)  # learned state index for true states 0, 1, 2
    transmat = model.transmat_[np.ix_(order, order)]
    means = model.means_[order]
    errors = {
        "transmat_max_abs_error": float(np.abs(transmat - SYNTHETIC_TRUTH.transmat).max()),
        "means_max_abs_error": float(np.abs(means - SYNTHETIC_TRUTH.means).max()),
        "vars_max_abs_error": float(np.abs(model.vars_[order] - SYNTHETIC_TRUTH.vars).max()),
    }

    fig, axes = plt.subplots(1, 3, figsize=(5.5, 1.95))
    axes[0].scatter(X[:, 0], X[:, 1], s=0.5, color="#c3c2b7", label="samples", rasterized=True)
    axes[0].set_xlim(-4, 9)  # room on the right for the legend
    axes[0].scatter(*SYNTHETIC_TRUTH.means.T, s=40, marker="x", color="#0d366b", label="true")
    axes[0].scatter(*means.T, s=28, facecolors="none", edgecolors="#eb6834", label="learned")
    axes[0].set(
        title=f"Means (max error {errors['means_max_abs_error']:.3f})", xlabel="x1", ylabel="x2"
    )
    axes[0].legend(loc="upper right", markerscale=1.5, handletextpad=0.2, borderpad=0.2)
    for ax, matrix, title in [
        (axes[1], SYNTHETIC_TRUTH.transmat, "True A"),
        (axes[2], transmat, f"Learned A (max error {errors['transmat_max_abs_error']:.3f})"),
    ]:
        plot_matrix(ax, matrix, [f"state {k}" for k in range(3)], "{:.3f}", vmax=1.0)
        ax.set(title=title, xlabel="to", ylabel="from")
    fig.tight_layout()
    fig.savefig(figures_dir / "synthetic_recovery.pdf")
    plt.close(fig)
    return errors


def select_k(train: HARSplit, Z_train: np.ndarray, d: int, seed: int) -> pd.DataFrame:
    """Held-out log-likelihood by subject-grouped CV, and BIC on all training subjects.

    Standardization and PCA are refit inside each fold so validation subjects never
    influence the features they are scored on.
    """
    folds = list(GroupKFold(n_splits=CV_FOLDS).split(train.X, groups=train.subjects))
    train_lengths = sequence_lengths(train.subjects)
    rows = []
    for K in K_CANDIDATES:
        fold_ll = []
        for fit_idx, val_idx in folds:
            preprocessor = make_preprocessor(d).fit(train.X[fit_idx])
            model = GaussianHMM(n_states=K, n_restarts=N_RESTARTS, random_state=seed)
            model.fit(
                preprocessor.transform(train.X[fit_idx]), sequence_lengths(train.subjects[fit_idx])
            )
            val_ll = model.score(
                preprocessor.transform(train.X[val_idx]), sequence_lengths(train.subjects[val_idx])
            )
            fold_ll.append(val_ll / len(val_idx))
        full = GaussianHMM(n_states=K, n_restarts=N_RESTARTS, random_state=seed)
        train_ll = full.fit(Z_train, train_lengths).ll_history_[-1]
        rows.append(
            {
                "K": K,
                "heldout_ll_per_window_mean": np.mean(fold_ll),
                "heldout_ll_per_window_std": np.std(fold_ll, ddof=1),
                "train_ll": train_ll,
                "bic": bic(train_ll, K, d, len(Z_train)),
            }
        )
        print(f"  K={K:2d}  held-out LL/window {np.mean(fold_ll):9.3f}  BIC {rows[-1]['bic']:.0f}")
    return pd.DataFrame(rows)


def compare_models(
    Z_train: np.ndarray,
    Z_test: np.ndarray,
    train: HARSplit,
    test: HARSplit,
    K_values: list[int],
    seeds: list[int],
) -> tuple[pd.DataFrame, dict[str, tuple[np.ndarray, np.ndarray, object]]]:
    """Fit all models for every K and seed and score them on the test subjects.

    The state -> activity matching is fit on training predictions and applied unchanged
    to test, so no test labels are used to interpret the states.

    Returns
    -------
    per_seed : one row per (seed, K, model) with test accuracy (K=6 only), ARI and the
        number of within-subject state switches.
    headline : for the first seed at K=6, model name -> (test states, matching, model).
    """
    train_lengths = sequence_lengths(train.subjects)
    test_lengths = sequence_lengths(test.subjects)
    rows = []
    headline = {}
    for seed in seeds:
        for K in K_values:
            for name in MODELS:
                train_states, test_states, model = fit_states(
                    name, K, seed, Z_train, Z_test, train_lengths, test_lengths
                )
                row = {
                    "seed": seed,
                    "K": K,
                    "model": name,
                    "test_accuracy": np.nan,  # one-to-one matching needs K = 6
                    "test_ari": adjusted_rand_score(test.y, test_states),
                    "test_switches": count_switches(test_states, test_lengths),
                }
                if K == K_HEADLINE:
                    state_to_activity = match_states(train_states, train.y, ACTIVITIES)
                    row["test_accuracy"] = matched_accuracy(test_states, test.y, state_to_activity)
                    if seed == seeds[0]:
                        headline[name] = (test_states, state_to_activity, model)
                rows.append(row)
                print(f"  seed {seed}  K={K}  {name:10s}  ARI {row['test_ari']:.3f}")
    return pd.DataFrame(rows), headline


def metrics_table(per_seed: pd.DataFrame, selected_k: int) -> str:
    """Markdown table of mean ± std (over seeds) test accuracy and ARI."""

    def mean_std(values: pd.Series) -> str:
        return f"{values.mean():.3f} ± {values.std(ddof=1):.3f}"

    columns = ["Model", f"Accuracy (K={K_HEADLINE})", f"ARI (K={K_HEADLINE})"]
    if selected_k != K_HEADLINE:
        columns.append(f"ARI (selected K={selected_k})")
    lines = ["| " + " | ".join(columns) + " |", "|" + "---|" * len(columns)]
    for name in MODELS:
        at_six = per_seed[(per_seed.model == name) & (per_seed.K == K_HEADLINE)]
        cells = [name, mean_std(at_six.test_accuracy), mean_std(at_six.test_ari)]
        if selected_k != K_HEADLINE:
            at_selected = per_seed[(per_seed.model == name) & (per_seed.K == selected_k)]
            cells.append(mean_std(at_selected.test_ari))
        lines.append("| " + " | ".join(cells) + " |")
    n_seeds = per_seed.seed.nunique()
    note = f"\nTest subjects only; mean ± sample std over {n_seeds} seeds."
    return "\n".join(lines) + "\n" + note + "\n"


def plot_matrix(
    ax: plt.Axes,
    matrix: np.ndarray,
    labels: list[str],
    fmt: str,
    vmax: float,
    text: np.ndarray | None = None,
) -> None:
    """Heatmap with every cell annotated; ``text`` overrides the annotated values."""
    ax.imshow(matrix, cmap=HEATMAP, vmin=0, vmax=vmax)
    text = matrix if text is None else text
    for (i, j), value in np.ndenumerate(text):
        dark = matrix[i, j] > 0.55 * vmax
        ax.text(
            j,
            i,
            fmt.format(value),
            ha="center",
            va="center",
            fontsize=5.5,
            color="white" if dark else "#1a1a19",
        )
    ax.set_xticks(range(len(labels)), labels, rotation=45, ha="right")
    ax.set_yticks(range(len(labels)), labels)
    ax.spines[:].set_visible(False)


def plot_em_history(hmm: GaussianHMM, n_windows: int, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(2.7, 2.2))
    for restart, history in enumerate(hmm.ll_histories_):
        kept = restart == hmm.best_restart_
        init = "k-means init" if restart == 0 else "random init"
        ax.plot(
            np.arange(1, len(history) + 1),
            history / n_windows,
            color="#2a78d6" if kept else "#c3c2b7",
            lw=1.5 if kept else 1,
            zorder=3 if kept else 2,
            label=f"restart {restart} ({init})" + (", kept" if kept else ""),
        )
    ax.set(
        xlabel="EM iteration",
        ylabel="training log-likelihood per window",
        title=f"Baum–Welch on training subjects (K={hmm.n_states})",
    )
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_k_selection(table: pd.DataFrame, selected_k: int, bic_k: int, path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(5.5, 1.9))
    axes[0].errorbar(
        table.K,
        table.heldout_ll_per_window_mean,
        yerr=table.heldout_ll_per_window_std,
        color="#2a78d6",
        lw=1.5,
        marker="o",
        markersize=3,
        capsize=2,
    )
    axes[0].set(
        xlabel="K",
        ylabel="held-out log-likelihood per window",
        title=f"{CV_FOLDS}-fold subject-grouped CV (best K={selected_k})",
    )
    axes[1].plot(table.K, table.bic, color="#2a78d6", lw=1.5, marker="o", markersize=3)
    axes[1].set(
        xlabel="K",
        ylabel="BIC (lower is better)",
        title=f"BIC on all training subjects (best K={bic_k})",
    )
    for ax in axes:
        ax.axvline(K_HEADLINE, color="#c3c2b7", ls="--", lw=1)
        ax.text(
            K_HEADLINE,
            1.0,
            " 6 activities",
            transform=ax.get_xaxis_transform(),
            va="top",
            fontsize=6,
            color="#5f5e5a",
        )
        ax.set_xticks(list(K_CANDIDATES))
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_confusions(y_test: np.ndarray, headline: dict, per_seed: pd.DataFrame, path: Path) -> None:
    names = [ACTIVITY_NAMES[a] for a in ACTIVITIES]
    fig, axes = plt.subplots(1, len(MODELS), figsize=(5.5, 2.6))
    for ax, name in zip(axes, MODELS, strict=True):
        test_states, state_to_activity, _ = headline[name]
        counts = confusion_matrix(y_test, state_to_activity[test_states], labels=ACTIVITIES)
        plot_matrix(ax, counts / counts.sum(axis=1, keepdims=True), names, "{:d}", 1.0, counts)
        row = per_seed[(per_seed.model == name) & (per_seed.K == K_HEADLINE)].iloc[0]
        ax.set(
            title=f"{name}\nacc {row.test_accuracy:.3f}, ARI {row.test_ari:.3f}",
            xlabel="state (matched activity)",
        )
        if ax is not axes[0]:
            ax.set_yticklabels([])
    axes[0].set_ylabel("true activity")
    fig.tight_layout(w_pad=0.5)
    fig.savefig(path)
    plt.close(fig)


def plot_subject_sequence(
    test: HARSplit, test_signals: np.ndarray, headline: dict, subject: int, path: Path
) -> None:
    rows = np.flatnonzero(test.subjects == subject)
    magnitude = acceleration_magnitude(test_signals[rows])
    duration = len(rows) * HOP / SAMPLE_RATE_HZ  # each window contributes HOP new samples
    bands = {"True activity": test.y[rows]}
    for name in MODELS:
        test_states, state_to_activity, _ = headline[name]
        bands[name] = state_to_activity[test_states[rows]]

    fig, axes = plt.subplots(2, 1, figsize=(5.5, 2.6), sharex=True, height_ratios=[2, 1.4])
    axes[0].plot(np.arange(len(magnitude)) / SAMPLE_RATE_HZ, magnitude, color="#1a1a19", lw=0.25)
    axes[0].set(
        ylabel="|total acceleration| (g)",
        title=f"Test subject {subject}: raw signal and decoded activities (K=6)",
    )
    axes[1].imshow(
        np.array(list(bands.values())) - 1,
        aspect="auto",
        interpolation="nearest",
        cmap=ListedColormap(ACTIVITY_COLORS),
        vmin=0,
        vmax=len(ACTIVITIES) - 1,
        extent=(0, duration, len(bands) - 0.5, -0.5),
    )
    axes[1].set_yticks(range(len(bands)), list(bands))
    axes[1].set_xlabel("time (s)")
    axes[1].spines[:].set_visible(False)
    handles = [
        Patch(color=color, label=ACTIVITY_NAMES[a])
        for a, color in zip(ACTIVITIES, ACTIVITY_COLORS, strict=True)
    ]
    fig.legend(handles=handles, loc="lower center", ncol=len(handles), frameon=False)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(path)
    plt.close(fig)


def plot_transmat(hmm: GaussianHMM, state_to_activity: np.ndarray, path: Path) -> None:
    order = np.argsort(state_to_activity)  # states listed in activity order
    labels = [ACTIVITY_NAMES[a] for a in state_to_activity[order]]
    fig, ax = plt.subplots(figsize=(2.7, 2.2))
    plot_matrix(ax, hmm.transmat_[np.ix_(order, order)], labels, "{:.2f}", vmax=1.0)
    ax.set(
        xlabel="to state (matched activity)",
        ylabel="from state (matched activity)",
        title="Learned transition matrix A (K=6)",
    )
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--data-dir", type=Path, default=Path("UCI HAR Dataset"))
    parser.add_argument("--seed", type=int, default=0, help="first of the five seeds")
    parser.add_argument(
        "--pca-dim",
        type=int,
        default=None,
        help=f"PCA dimension d (default: smallest d reaching {PCA_VAR_THRESHOLD:.0%} "
        "cumulative explained variance on training subjects)",
    )
    args = parser.parse_args()
    start = time.perf_counter()
    figures_dir, results_dir = Path("figures"), Path("results")
    figures_dir.mkdir(exist_ok=True)
    results_dir.mkdir(exist_ok=True)

    print("Loading data")
    train = load_split(args.data_dir, "train")
    test = load_split(args.data_dir, "test")
    shared = set(train.subjects) & set(test.subjects)
    if shared:
        raise ValueError(f"subjects {sorted(shared)} appear in both train and test")
    test_signals = load_signals(args.data_dir, "test")
    discontinuities = {
        "train": check_temporal_order(
            load_signals(args.data_dir, "train"), sequence_lengths(train.subjects)
        ),
        "test": check_temporal_order(test_signals, sequence_lengths(test.subjects)),
    }

    d = args.pca_dim or choose_pca_dim(train.X, PCA_VAR_THRESHOLD)
    preprocessor = make_preprocessor(d).fit(train.X)
    Z_train, Z_test = preprocessor.transform(train.X), preprocessor.transform(test.X)
    print(f"d = {d}; within-subject discontinuities: {discontinuities}")

    print("Synthetic recovery")
    synthetic_errors = synthetic_recovery(args.seed, figures_dir)

    print("Selecting K")
    k_table = select_k(train, Z_train, d, args.seed)
    k_table.to_csv(results_dir / "k_selection.csv", index=False, float_format="%.4f")
    selected_k = int(k_table.K[k_table.heldout_ll_per_window_mean.idxmax()])
    bic_k = int(k_table.K[k_table.bic.idxmin()])
    plot_k_selection(k_table, selected_k, bic_k, figures_dir / "k_selection.pdf")

    print("Comparing models on test subjects")
    seeds = list(range(args.seed, args.seed + N_SEEDS))
    per_seed, headline = compare_models(
        Z_train, Z_test, train, test, sorted({K_HEADLINE, selected_k}), seeds
    )
    per_seed.to_csv(results_dir / "metrics_per_seed.csv", index=False, float_format="%.4f")
    (results_dir / "metrics.md").write_text(metrics_table(per_seed, selected_k))

    _, hmm_matching, hmm = headline["HMM"]
    plot_em_history(hmm, len(Z_train), figures_dir / "em_loglik.pdf")
    plot_confusions(test.y, headline, per_seed, figures_dir / "confusion_matrices.pdf")
    plot_subject_sequence(
        test,
        test_signals,
        headline,
        int(test.subjects[0]),
        figures_dir / "test_subject_sequence.pdf",
    )
    plot_transmat(hmm, hmm_matching, figures_dir / "transition_matrix.pdf")

    summary = {
        "windows": {"train": len(train.y), "test": len(test.y)},
        "subjects": {
            "train": sorted(map(int, set(train.subjects))),
            "test": sorted(map(int, set(test.subjects))),
        },
        "within_subject_discontinuities": discontinuities,
        "test_true_activity_switches": count_switches(test.y, sequence_lengths(test.subjects)),
        "pca_dim": d,
        "pca_explained_variance": float(preprocessor[-1].explained_variance_ratio_.sum()),
        "selected_k_heldout_ll": selected_k,
        "selected_k_bic": bic_k,
        "n_restarts": N_RESTARTS,
        "seeds": seeds,
        "synthetic_recovery": synthetic_errors,
        "headline_hmm": {
            "seed": seeds[0],
            "best_restart": hmm.best_restart_,
            "em_iterations_per_restart": [len(h) for h in hmm.ll_histories_],
        },
        "runtime_seconds": round(time.perf_counter() - start, 1),
    }
    (results_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"Done in {summary['runtime_seconds']} s")
    print((results_dir / "metrics.md").read_text())


if __name__ == "__main__":
    main()
