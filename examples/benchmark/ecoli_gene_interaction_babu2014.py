# examples/benchmark/ecoli_gene_interaction_babu2014.py
"""Genetic interactions of *E. coli* double mutants (Babu 2014), gene-holdout split.

A complete benchmark run in one file: load the standardized task, describe each deleted
gene by the composition of its protein, fit ridge regression on the training part at
each penalty of the benchmark's standard grid, choose the penalty on validation, and
score the test part once.

Needs only ``pip install "torchcell>=1.8.8"``. Run it in an empty directory::

    python ecoli_gene_interaction_babu2014.py

The first run downloads the dataset store and the genome into the current directory.
"""

from __future__ import annotations

import os
from typing import Any

import numpy as np

from torchcell.endpoint_http import DEFAULT_URL
from torchcell.tasks import load_task

TASK = "ecoli-gene-interaction-babu2014"
# gene_holdout splits the genes first: a pair is test when either of its genes is a
# test gene, so every test pair holds a gene no training pair has.
SPLIT = "gene_holdout_s0"  # <family>_s<seed>; task.split_names lists every split
AMINO_ACIDS = "ACDEFGHIKLMNPQRSTVWY"
# The standard ridge grid of the benchmark baselines; 0 is ordinary least squares.
RIDGE_LAMBDAS = (0.0, 1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0, 1e3, 1e4)


def protein_features(genome: Any, locus_tag: str) -> np.ndarray:
    """Fraction of each of the 20 amino acids plus log length: 21 numbers per gene."""
    protein = str(genome[locus_tag].protein.seq)
    fractions = [protein.count(letter) / len(protein) for letter in AMINO_ACIDS]
    return np.array([*fractions, np.log(len(protein))])


def fit_predict_ridge(
    x_fit: np.ndarray, y_fit: np.ndarray, x_new: np.ndarray, penalty: float
) -> np.ndarray:
    """Fit ridge regression per target on ``x_fit`` and predict ``x_new``.

    Features are standardized with the fitting rows' mean and spread, and the model has
    an intercept. The weights minimize ``||y - z w||^2 + penalty * n * ||w||^2`` over
    the ``n`` rows where the target was measured (``y_fit`` is ``nan`` elsewhere), so
    ``penalty`` is relative to unit feature variance. ``penalty`` 0 is ordinary least
    squares, minimum norm when the fit is not unique. There is no random step.
    """
    mean = x_fit.mean(axis=0)
    spread = x_fit.std(axis=0)
    spread[spread == 0] = 1.0  # a constant feature stays zero instead of dividing by 0
    z_fit, z_new = (x_fit - mean) / spread, (x_new - mean) / spread
    predictions = np.empty((len(x_new), y_fit.shape[1]))
    for target in range(y_fit.shape[1]):
        measured = ~np.isnan(y_fit[:, target])
        z, y = z_fit[measured], y_fit[measured, target]
        u, s, vt = np.linalg.svd(z, full_matrices=False)
        kept = s > s.max() * max(z.shape) * np.finfo(float).eps  # rank of z
        gain = np.zeros_like(s)
        gain[kept] = s[kept] / (s[kept] ** 2 + penalty * len(z))
        weights = vt.T @ (gain * (u.T @ (y - y.mean())))
        predictions[:, target] = z_new @ weights + y.mean()
    return predictions


def rounded(metrics: dict[str, float]) -> dict[str, float]:
    """Metrics rounded to four decimals for printing."""
    return {name: round(value, 4) for name, value in metrics.items()}


os.environ.setdefault("TC_DATA_URL", DEFAULT_URL)  # download the built dataset store
os.environ.setdefault("DATA_ROOT", ".")  # the store and genome files go under here

task = load_task(TASK)  # samples, deleted genes, labels, genome and the pinned splits
split = task.split(SPLIT)
print(f"{task.spec.title}: {len(task):,} samples, {len(task.targets):,} target(s)")
print(f"split {SPLIT}: {split.sizes()}")

# task.genes holds locus tags, one column per deleted gene (two for a gene-pair task).
# A sample's features are the sum over its genes, which ignores the order of a pair.
# A sum is additive in the two genes, so this baseline cannot express an interaction.
by_gene = {tag: protein_features(task.genome, tag) for tag in np.unique(task.genes)}
features = np.array([sum(by_gene[tag] for tag in tags) for tags in task.genes])
labels = task.y  # (n_samples, n_targets); nan where a target was not measured

# Fit on train at every penalty and choose the penalty on validation, by the mean
# Pearson correlation over targets, while the test part stays locked. A tie goes to
# the larger penalty.
x_train, y_train = features[split.train], labels[split.train]
headline = task.spec.headline_metric
val_scores = {}
for penalty in RIDGE_LAMBDAS:
    prediction = fit_predict_ridge(x_train, y_train, features[split.val], penalty)
    val_scores[penalty] = task.score(labels[split.val], prediction)
print(
    f"validation {headline} by penalty",
    {p: round(s[headline], 4) for p, s in val_scores.items()},
)
defined = [p for p in RIDGE_LAMBDAS if not np.isnan(val_scores[p][headline])]
best = max(defined, key=lambda p: (val_scores[p][headline], p))
print(f"selected penalty {best:g}")
print("validation", rounded(val_scores[best]))

# One final evaluation of the selected penalty; unlock_test warns by design.
test = split.unlock_test(
    reason="final evaluation of the penalty selected on validation"
)
test_prediction = fit_predict_ridge(x_train, y_train, features[test], best)
print("test      ", rounded(task.score(labels[test], test_prediction)))
print(f"headline metric: {task.spec.headline_metric} (mean over targets)")
