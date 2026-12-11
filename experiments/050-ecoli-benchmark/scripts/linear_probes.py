# experiments/050-ecoli-benchmark/scripts/linear_probes.py
# [[experiments.050-ecoli-benchmark.scripts.linear_probes]]
# https://github.com/Mjvolk3/torchcell/tree/main/experiments/050-ecoli-benchmark/scripts/linear_probes
"""Linear probes on the E. coli benchmark tasks: ten gene representations, every split.

Representations of a gene (rows of a matrix over the task's genes):

- ``random``: 1,280 standard-normal numbers per gene (seed 0), no biology.
- ``one_hot``: the identity of the gene.
- ``codon_frequency``: relative frequency of the 64 codons of the coding sequence.
- ``calm``: mean-pooled CaLM codon embedding of the coding sequence (768).
- ``genslm_25m``, ``genslm_250m``: mean-pooled GenSLM codon embeddings (512, 1,840).
- ``nt_v1_2500m``, ``nt_v2_500m``: mean-pooled Nucleotide Transformer embeddings of the
  coding sequence, v1 2.5B multi-species (2,560) and v2 500M multi-species (1,024).
- ``esm2``: mean-pooled ESM-2 650M protein embedding (1,280).
- ``prot_t5``: mean-pooled ProtT5-XL-UniRef50 protein embedding (1,024).

A single-gene sample is its gene's row. A gene-pair sample is the two rows concatenated
in stored order (``concat``) or added (``sum``).

The probe is ridge regression, one fit per task, split, representation and penalty, all
targets at once, with no random step. Features ``Z`` are standardized and targets ``y``
centered with the training mean and standard deviation (so the model has an intercept),
and the weights minimize

    ||y - Z w||^2 + lambda * n_train * ||w||^2.

Scaling the penalty by the number of training samples makes ``lambda`` a penalty
relative to unit feature variance, comparable across tasks and splits of different
size. Every fit is made at each value of the standard grid ``RIDGE_LAMBDAS``, the same
grid for every dataset:

    0, 1e-4, 1e-3, 1e-2, 1e-1, 1, 10, 100, 1e3, 1e4.

``lambda = 0`` is ordinary least squares: when a representation has at least as many
features as there are training samples, or collinear features, least squares has many
solutions and the minimum-norm one is taken (the pseudo-inverse solution), which is
unique. The selected penalty of a (task, split, representation, pair combination) is
the one with the highest validation headline metric, the validation Pearson correlation
averaged over the targets; an undefined (``nan``) mean loses to any defined one, a tie
goes to the larger penalty, and when no penalty has a defined mean the largest is
selected. The test part is unlocked once per split and every penalty is scored on it,
so the table holds both the ordinary least squares rows (``lambda`` 0) and the ridge
rows (``selected`` true), and the test numbers of the other penalties for reference.

Writes ``experiments/050-ecoli-benchmark/results/probes/<task>.<feature>.csv`` (one row
per split, pair combination and penalty, with ``lambda`` and ``selected`` columns), and
for the seed-0 split of each family the validation and test predictions of the selected
penalty (``<feature>.<combine>.ridge.npz``) and of ``lambda`` 0
(``<feature>.<combine>.ols.npz``) under
``$DATA_ROOT/data/torchcell/experiments/050-ecoli-benchmark/predictions/<task>/<split>/``
(the benchmark board's baseline rows are uploaded from those).

    python experiments/050-ecoli-benchmark/scripts/linear_probes.py --task <task> [--features ...]
"""

from __future__ import annotations

import argparse
import os
import os.path as osp
import re
import time
import warnings

import numpy as np
import numpy.typing as npt
import pandas as pd
from dotenv import load_dotenv

from torchcell.tasks import (
    BenchmarkTask,
    TestSplitWarning,
    load_task,
    regression_metrics,
)

RESULTS = "experiments/050-ecoli-benchmark/results"
FEATURES = (
    "random",
    "one_hot",
    "codon_frequency",
    "calm",
    "genslm_25m",
    "genslm_250m",
    "nt_v1_2500m",
    "nt_v2_500m",
    "esm2",
    "prot_t5",
)
PREDICTIONS = "data/torchcell/experiments/050-ecoli-benchmark/predictions"
CONSTANT_TOLERANCE = 1e-6  # of the training label spread; below it, a constant
MAX_TARGETS_KEPT = 100  # predictions are kept for the leaderboard, not for 7,534 ions
RANDOM_DIM = 1280
# The standard ridge grid, for every dataset; lambda multiplies n_train * ||w||^2 of
# standardized features, and 0 is ordinary least squares (minimum norm).
RIDGE_LAMBDAS: tuple[float, ...] = (
    0.0,
    1e-4,
    1e-3,
    1e-2,
    1e-1,
    1.0,
    10.0,
    100.0,
    1e3,
    1e4,
)
Array = npt.NDArray[np.float64]


def gene_matrix(task: BenchmarkTask, feature: str) -> tuple[list[str], Array]:
    """The genes of a task (sorted) and one representation row per gene."""
    genes = sorted({str(g) for g in task.genes.ravel()})
    if feature == "random":
        return genes, np.random.default_rng(0).standard_normal((len(genes), RANDOM_DIM))
    if feature == "one_hot":
        return genes, np.eye(len(genes))
    path = osp.join(
        os.environ["DATA_ROOT"],
        "data/torchcell/experiments/050-ecoli-benchmark/embeddings",
        feature,
        f"{task.spec.assembly_set}.npz",
    )
    stored = np.load(path)
    row = {str(g): i for i, g in enumerate(stored["genes"])}
    return genes, stored["x"][[row[g] for g in genes]].astype(np.float64)


def sample_features(task: BenchmarkTask, feature: str, combine: str) -> Array:
    """One feature row per sample: the gene's row, or two rows concatenated or added."""
    genes, matrix = gene_matrix(task, feature)
    row = {g: i for i, g in enumerate(genes)}
    index = np.array([[row[str(g)] for g in pair] for pair in task.genes])
    if task.genes.shape[1] == 1:
        return matrix[index[:, 0]]
    if combine == "concat":
        return np.concatenate([matrix[index[:, 0]], matrix[index[:, 1]]], axis=1)
    return matrix[index[:, 0]] + matrix[index[:, 1]]


def ridge_path(
    x_train: Array, y_train: Array, x_eval: list[Array], lambdas: tuple[float, ...]
) -> tuple[list[list[Array]], int]:
    """Ridge predictions at every penalty of ``lambdas``, minimum-norm least squares at 0.

    Features are standardized and targets centered with training statistics, so the
    model has an intercept. ``y_train`` must hold no ``nan``. The weights minimize
    ``||y - Z w||^2 + lambda * n * ||w||^2`` for the ``n`` training rows, computed from
    one eigendecomposition of the smaller of the two Gram matrices: with ``Z^T Z = V W
    V^T`` the weights are ``V (V^T Z^T y) / (W + lambda n)``, and with ``Z Z^T = U W
    U^T`` they are ``Z^T U (U^T y) / (W + lambda n)``. A direction whose eigenvalue is
    below ``max(n, p)`` times machine epsilon of the largest is treated as absent, which
    is where the rank comes from; at ``lambda`` 0 that gives the pseudo-inverse
    (minimum-norm) solution, the unique least squares fit when the features have full
    rank, and at a positive ``lambda`` such a direction would be shrunk by a factor of
    at most that ratio anyway.

    A prediction that is constant in exact arithmetic (a one-hot gene that was not in
    training gets the intercept) comes back with rounding noise. A target whose
    predictions vary by less than ``CONSTANT_TOLERANCE`` of the training labels'
    standard deviation is set to its mean, so that noise is not scored as a correlation.

    Returns:
        ``predictions[l][e]``, the predictions at ``lambdas[l]`` for the array
        ``x_eval[e]``, and the rank of the standardized training features (below the
        number of features when the least squares solution is not unique).
    """
    mean = x_train.mean(0)
    scale = x_train.std(0)
    scale[scale == 0] = 1.0
    y_mean = y_train.mean(0)
    z = (x_train - mean) / scale
    y = y_train - y_mean
    n_rows = z.shape[0]
    cutoff = max(z.shape) * np.finfo(np.float64).eps
    if z.shape[0] >= z.shape[1]:
        w, v = np.linalg.eigh(z.T @ z)
        keep = w > w.max() * cutoff
        basis, kept = v[:, keep], w[keep]
        projected = basis.T @ (z.T @ y)
    else:
        w, u = np.linalg.eigh(z @ z.T)
        keep = w > w.max() * cutoff
        basis, kept = u[:, keep], w[keep]
        projected = basis.T @ y
    rank = int(keep.sum())
    spread = y_train.std(0)
    standardized = [(e - mean) / scale for e in x_eval]
    out = []
    for lam in lambdas:
        shrunk = projected / (kept + lam * n_rows)[:, None]
        if z.shape[0] >= z.shape[1]:
            weights = basis @ shrunk
        else:
            weights = z.T @ (basis @ shrunk)
        per_eval = []
        for e in standardized:
            prediction = e @ weights + y_mean
            flat = prediction.std(0) < CONSTANT_TOLERANCE * spread
            prediction[:, flat] = prediction[:, flat].mean(0)
            per_eval.append(prediction)
        out.append(per_eval)
    return out, rank


def fit_predict(
    x: Array,
    y: Array,
    train: npt.NDArray[np.int64],
    parts: list[npt.NDArray[np.int64]],
    lambdas: tuple[float, ...],
) -> tuple[list[list[Array]], int]:
    """``ridge_path`` over targets grouped by which training samples measured them.

    Returns ``predictions[l][e]`` for each penalty and part, and the smallest rank over
    the groups. Each group's penalty is scaled by that group's number of training rows.
    """
    measured = ~np.isnan(y[train])
    patterns, inverse = np.unique(measured, axis=1, return_inverse=True)
    out: list[list[Array]] = [
        [np.full((len(p), y.shape[1]), np.nan) for p in parts] for _ in lambdas
    ]
    ranks = []
    for k in range(patterns.shape[1]):
        columns = np.flatnonzero(inverse.ravel() == k)
        rows = train[patterns[:, k]]
        predictions, rank = ridge_path(
            x[rows], y[np.ix_(rows, columns)], [x[p] for p in parts], lambdas
        )
        ranks.append(rank)
        for lam in range(len(lambdas)):
            for e in range(len(parts)):
                out[lam][e][:, columns] = predictions[lam][e]
    return out, min(ranks)


def select_lambda(val_headline: list[float]) -> int:
    """Index of the selected penalty: the highest validation headline metric.

    An undefined (``nan``) value loses to any defined one and a tie goes to the larger
    penalty (the later index, since ``RIDGE_LAMBDAS`` is increasing). When no value is
    defined the largest penalty is selected.
    """
    values = np.asarray(val_headline, dtype=np.float64)
    finite = np.flatnonzero(~np.isnan(values))
    if len(finite) == 0:
        return len(values) - 1
    best = values[finite].max()
    return int(finite[values[finite] == best].max())


def mean_metrics(y_true: Array, y_pred: Array, prefix: str) -> dict[str, float]:
    """Mean over targets of every metric, ``nan`` when no target defines it."""
    out = {}
    for name, values in regression_metrics(y_true, y_pred).items():
        finite = values[~np.isnan(values)]
        out[f"{prefix}_{name}"] = float(finite.mean()) if len(finite) else float("nan")
    return out


def main() -> None:
    """Fit every probe of one task and write its result table."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--task", required=True)
    parser.add_argument(
        "--features", nargs="+", default=list(FEATURES), choices=FEATURES
    )
    args = parser.parse_args()
    load_dotenv(".env")
    warnings.simplefilter("once", TestSplitWarning)
    task = load_task(args.task)
    combines = ("single",) if task.genes.shape[1] == 1 else ("concat", "sum")
    headline = task.spec.headline_metric
    os.makedirs(osp.join(RESULTS, "probes"), exist_ok=True)
    for feature in args.features:
        rows = []
        for combine in combines:
            x = sample_features(task, feature, combine)
            for split_name in task.split_names:
                started = time.perf_counter()
                split = task.split(split_name)
                train, val = split.train, split.val
                test = split.unlock_test(
                    reason="final evaluation of every penalty of the ridge grid"
                )
                path, rank = fit_predict(x, task.y, train, [val, test], RIDGE_LAMBDAS)
                family, seed = re.fullmatch(r"(.+)_s(\d+)", split_name).groups()  # type: ignore[union-attr]
                if task.genes.shape[1] == 2:
                    train_genes = set(task.genes[train].ravel())
                    novel = np.array(
                        [
                            sum(g not in train_genes for g in pair)
                            for pair in task.genes[test]
                        ]
                    )
                split_rows: list[dict[str, object]] = []
                val_headline: list[float] = []
                for lam, (val_prediction, test_prediction) in zip(RIDGE_LAMBDAS, path):
                    val_scores = mean_metrics(task.y[val], val_prediction, "val")
                    val_headline.append(val_scores[f"val_{headline}"])
                    row: dict[str, object] = {
                        "task": args.task,
                        "split": split_name,
                        "family": family,
                        "seed": int(seed),
                        "feature": feature,
                        "combine": combine,
                        "lambda": lam,
                        "selected": False,
                        "n_features": x.shape[1],
                        "rank": rank,
                        "n_train": len(train),
                        "n_val": len(val),
                        "n_test": len(test),
                        **val_scores,
                        **mean_metrics(task.y[test], test_prediction, "test"),
                    }
                    if task.genes.shape[1] == 2:
                        for count, label in (
                            (0, "no_new"),
                            (1, "one_new"),
                            (2, "both_new"),
                        ):
                            keep = novel == count
                            row[f"n_test_{label}"] = int(keep.sum())
                            row[f"test_pearson_{label}"] = (
                                mean_metrics(
                                    task.y[test][keep], test_prediction[keep], "t"
                                )["t_pearson"]
                                if keep.sum() >= 3
                                else float("nan")
                            )
                    split_rows.append(row)
                chosen = select_lambda(val_headline)
                split_rows[chosen]["selected"] = True
                if seed == "0" and task.y.shape[1] <= MAX_TARGETS_KEPT:
                    out_dir = osp.join(
                        os.environ["DATA_ROOT"], PREDICTIONS, args.task, split_name
                    )
                    os.makedirs(out_dir, exist_ok=True)
                    for fit, index in (("ridge", chosen), ("ols", 0)):
                        np.savez_compressed(
                            osp.join(out_dir, f"{feature}.{combine}.{fit}.npz"),
                            val_index=val,
                            test_index=test,
                            val_prediction=path[index][0],
                            test_prediction=path[index][1],
                            rank=rank,
                            ridge_lambda=RIDGE_LAMBDAS[index],
                        )
                rows += split_rows
                ols, ridge = split_rows[0], split_rows[chosen]
                print(
                    f"{args.task} {feature} {combine} {split_name} rank {rank}/{x.shape[1]} "
                    f"ols val {ols['val_pearson']:.3f} test {ols['test_pearson']:.3f}; "
                    f"ridge lambda {RIDGE_LAMBDAS[chosen]:g} val {ridge['val_pearson']:.3f} "
                    f"test {ridge['test_pearson']:.3f} "
                    f"({time.perf_counter() - started:.0f} s)",
                    flush=True,
                )
        pd.DataFrame(rows).to_csv(
            osp.join(RESULTS, "probes", f"{args.task}.{feature}.csv"), index=False
        )


if __name__ == "__main__":
    main()
