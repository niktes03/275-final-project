# Unsupervised Human Activity Segmentation with Gaussian HMMs

CS275P course project by Shikha Patel, Sakshi Nikte, Thomas Evans-Barton and Rohan Ganesh.

We train a hidden Markov model (HMM) on smartphone sensor data from the UCI HAR dataset
without using the activity labels. Then we find the most likely state sequence for each
test subject (Viterbi) and check how well the states line up with the six real activities.
We wrote the HMM code ourselves in NumPy/SciPy: forward–backward, Viterbi and Baum–Welch EM
([`src/har_hmm/hmm.py`](src/har_hmm/hmm.py)). Our approved proposal is
[`proposal.pdf`](proposal.pdf).

## Setup

```bash
python -m venv .venv && source .venv/bin/activate   # Python >= 3.10
pip install -e ".[dev]"
```

Download the *Human Activity Recognition Using Smartphones* dataset from
<https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones>.
Unzip it (there is a second zip inside), so that `UCI HAR Dataset/train` and
`UCI HAR Dataset/test` are in the repository root. Git ignores this folder.

## Running it

```bash
python -m har_hmm.experiments --data-dir "UCI HAR Dataset" --seed 0
```

This rebuilds every PDF in `figures/` and every file in `results/`. It takes about 8.5
minutes on a laptop (Apple Silicon, single process). Use `--pca-dim` to set the feature
dimension yourself.

To run the tests and lint (CI also runs these on every push):

```bash
pytest && ruff check . && ruff format --check .
```

The tests do not need the dataset. They check:

- forward and Viterbi against brute force over every possible state path
- posteriors against brute-force marginals
- that EM never lowers the log-likelihood, even when the variance floor is active
- multiple sequences
- recovering known parameters from synthetic data
- Hungarian matching
- the data loader, on a small fake dataset

## Files

```
src/har_hmm/
  hmm.py           GaussianHMM: fit (Baum–Welch), score, predict (Viterbi), predict_proba
  data.py          dataset loading, per-subject sequences, temporal-order check, PCA preprocessing
  evaluation.py    Hungarian state matching, matched accuracy, BIC
  experiments.py   CLI that produces every figure and table
tests/             pytest suite (runs without the dataset)
notebooks/         early EDA from the proposal (k-means / GMM baselines, PCA figure)
figures/           generated PDFs
results/           generated tables: metrics.md, metrics_per_seed.csv, k_selection.csv, summary.json
```

## Method

**Model.** There are K hidden states. The state z_t moves from step to step as a Markov chain
with start probabilities π and transition matrix A. In state k, the data x_t comes from a
Gaussian with mean μ_k and a diagonal covariance: x_t | z_t = k ~ N(μ_k, diag(σ²_k)).

**Inference.** Forward–backward and Viterbi work with logs, so long sequences (several
hundred windows) do not underflow. Each step of forward/backward is a log-sum-exp with the
maximum subtracted first, written as a matrix–vector product. This is about 10× faster than
calling `scipy.special.logsumexp` at every step, and the brute-force tests show it gives
exact results.

**Training.** We use Baum–Welch EM. Transitions are only counted inside a sequence. EM stops
when the log-likelihood goes up by less than 1e-4 per window. If the log-likelihood ever
goes down by more than 1e-8 (relative), the code raises an error, because that can only
happen if there is a bug.

**Starting points.** Each fit tries 5 restarts and keeps the one with the highest final
training log-likelihood. Restart 0 starts from k-means: the cluster means and variances, and
π and A from counting the k-means labels at sequence starts and between steps, with 1 added
to every count. The other 4 restarts pick K random data points as means, use the overall
data variance, and draw each row of A from a Dirichlet(1).

**Variance floor.** No variance is allowed below 1e-3 × that dimension's training variance.
For each state and dimension, the M-step objective goes up as σ² approaches the weighted
sample variance and goes down after it. So if the sample variance is below the floor, the
floor itself is the best allowed value. This means clamping is still an exact M-step, and EM
still never lowers the log-likelihood.

**Choosing K.** For K = 2 to 12 we compute two things:

- the held-out log-likelihood per window, using 5-fold `GroupKFold` over training subjects
  (standardization and PCA are refit in each fold)
- BIC on all training subjects, with (K−1) + K(K−1) + 2Kd free parameters

We pick the K with the best held-out log-likelihood. The main comparison uses K = 6, the
number of activities.

**Matching states to activities.** The model's states have no names, so we match each state
to one activity with the Hungarian algorithm (`scipy.optimize.linear_sum_assignment`).

## Design decisions

- **Train and test have different people.** We use the official split: 21 subjects (7352
  windows) for training and 9 subjects (2947 windows) for testing. The code checks that no
  subject is in both.
- **One sequence per subject.** Each subject's rows are next to each other, so each subject
  becomes one sequence. We always pass `lengths`, so the model never counts a transition
  from one person to another.
- **We checked the time order using the raw signals.** Windows overlap by 50%, so the last
  64 samples of one window should match the first 64 of the next. This is true for most
  pairs. We found 579 breaks within subjects in train (out of 7331 pairs) and 248 in test
  (out of 2938). These are places where the dataset skips part of the recording. We still
  keep one sequence per subject, and the model treats each gap as a normal step. We did not
  reorder any rows.
- **Features.** The 561 features in the dataset are highly correlated, and a diagonal
  Gaussian handles that badly. So we standardize them and use PCA, fitting both on training
  subjects only. We pick d as the smallest number of components that explain at least 90%
  of the training variance, which does not use labels. This gives d = 63 (90.1%). We did not
  tune d or K using test labels.
- **Fair comparison.** k-means (10 inits), a diagonal GMM (`sklearn`, 5 inits) and the HMM
  (5 restarts) all get the same 63 features and the same K. The diagonal GMM is the same as
  our HMM without the Markov chain (as if every row of A were the mixture weights). So the
  difference between GMM and HMM shows what the time structure adds. One difference: the
  GMM uses scikit-learn's small added covariance regularization, not our relative variance
  floor. The baseline numbers are different from the early ones in the proposal (ARI 0.42 /
  0.25), because those used all 561 standardized features on the training subjects.
- **How matching is scored.** For all three models, we fit the state → activity matching on
  the *training* predictions and then use it as-is on the test subjects. Test labels are
  only used for scoring.
- **Several seeds.** We run the comparison with seeds 0–4. The table shows mean ± sample
  std. Figures show seed 0.

## Results

Held-out log-likelihood picks K = 10 and BIC picks K = 11. Beyond about K = 8, the held-out
curve is almost flat compared with how much it varies between folds
(`figures/k_selection.pdf`). When K ≠ 6, one-to-one accuracy does not make sense, so we only
report ARI.

| Model | Accuracy (K=6) | ARI (K=6) | ARI (selected K=10) |
|---|---|---|---|
| k-means | 0.547 ± 0.018 | 0.425 ± 0.032 | 0.444 ± 0.022 |
| GMM (diag) | 0.503 ± 0.027 | 0.331 ± 0.036 | 0.383 ± 0.023 |
| HMM | 0.503 ± 0.036 | 0.345 ± 0.015 | 0.384 ± 0.049 |

Test subjects only; mean ± sample std over 5 seeds (`results/metrics.md`).

The HMM does not meet the main success goal from our proposal. At K = 6 its ARI is a little
higher than the diagonal GMM's (higher in 4 of 5 seeds) but clearly lower than k-means. The
other two goals are met: the training log-likelihood never goes down in any restart
(`figures/em_loglik.pdf`, and the code also checks this), and the model recovers known
synthetic parameters (max |ΔA| = 0.014, max |Δμ| = 0.033; `figures/synthetic_recovery.pdf`).

The confusion matrices (`figures/confusion_matrices.pdf`) show what goes wrong. With six
states, none of the three models gives *Walking* its own state. Walking windows are split
between the states matched to Upstairs and Downstairs. The state that gets matched to
Walking is a small "catch-all" state spread over every activity. All models mix up Sitting
and Standing. The HMM and GMM also put about a third of *Laying* into the Standing state,
while k-means keeps 82% of Laying in its own state.

The Markov chain does make the decoded sequence smoother. On the test subjects at K = 6, the
HMM changes state 481 ± 3 times, compared with 736 ± 67 for the GMM. But k-means also only
changes 466 ± 18 times, and the true labels change 111 times
(`results/metrics_per_seed.csv`, `figures/test_subject_sequence.pdf`). Smoothing cannot fix
states that already mix or split activities. The learned transition matrix
(`figures/transition_matrix.pdf`) has a strong diagonal, except for the catch-all state.

| Figure | What it shows |
|---|---|
| `em_loglik.pdf` | Training log-likelihood at each EM step for all restarts, with the kept restart highlighted |
| `synthetic_recovery.pdf` | True vs. learned means and transition matrix on a known 3-state HMM |
| `k_selection.pdf` | Held-out log-likelihood and BIC vs. K |
| `confusion_matrices.pdf` | Test activities × matched states for k-means, GMM, HMM (K=6) |
| `test_subject_sequence.pdf` | Test subject 2: acceleration magnitude with true and decoded activity bands |
| `transition_matrix.pdf` | Learned A, with rows and columns labeled by matched activity |

## References

- L. R. Rabiner (1989). A tutorial on hidden Markov models and selected applications in speech
  recognition. *Proceedings of the IEEE* 77(2).
- Z. Ghahramani (2001). An introduction to hidden Markov models and Bayesian networks.
  *International Journal of Pattern Recognition and Artificial Intelligence* 15(1).
- D. Anguita, A. Ghio, L. Oneto, X. Parra, J. L. Reyes-Ortiz (2013). A public domain dataset
  for human activity recognition using smartphones. *ESANN*.
- K. P. Murphy (2012). *Machine Learning: A Probabilistic Perspective*. MIT Press.
