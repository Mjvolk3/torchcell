# experiments/048-pputida-isoprenol-cgt/scripts/task_linear_baselines.py
# [[experiments.048-pputida-isoprenol-cgt.scripts.task_linear_baselines]]
# https://github.com/Mjvolk3/torchcell/tree/main/experiments/048-pputida-isoprenol-cgt/scripts/task_linear_baselines
"""Ridge and ordinary least squares on every split of the P. putida isoprenol task.

The floors every model on this task is read against. Three rows per split, and
the three are different claims, so none of them is dropped in favor of another:

``ridge``
    Ridge over the STANDARD PENALTY GRID of the E. coli benchmark, chosen on the
    validation part. This is the baseline the owner asked for, and the grid, the
    solver and the selection rule are reused VERBATIM from
    ``experiments/050-ecoli-benchmark/scripts/linear_probes.py`` at commit
    ``34491faa7`` on branch ``exp/050-ridge-baselines`` ("ridge over a standard
    penalty grid replaces OLS as the E. coli baseline", 2026-12-10), so a number
    here and a number there mean the same thing. That commit is NOT on ``main``
    yet, so the three pieces are copied here rather than imported; when #1618
    lands, this file should import them from the shared module instead of
    carrying its own copy, and a reader should check the two have not drifted.
``ridge_lambda0``
    The ``lambda`` 0 row of that same grid, which is the MINIMUM-NORM least
    squares fit. It is the 050 reference row, labeled as such.
``ols``
    Ordinary least squares as experiment 048 has defined it since 2026-11-25
    (PR #1286): the columns that do not vary across the fitted rows are DROPPED
    and the remaining ones are fit with no penalty at all. The two OLS rows are
    not the same estimator and the difference is the point of keeping both: the
    design matrix is wider than the fit is tall, so a minimum-norm solution is a
    shrinkage choice, while dropping a constant column changes no prediction.

THE PROTOCOL IS THE TASK'S OWN, FOR EVERY ROW. Fit on ``train``, choose the
penalty on ``val``, refit on ``split.refit`` (train and validation together) at
that penalty, and read ``test`` once. That is what the CGT does under ``--refit``,
so the model and its floors are scored off one protocol rather than two. The
penalty never sees the test part.

THE SELECTION RULE, verbatim from that commit: the penalty with the highest
VALIDATION PEARSON, an undefined value losing to any defined one, a tie going to
the larger penalty, and the largest penalty selected when no value is defined.
Pearson rather than this task's own design-mean Spearman headline, because
comparability with the E. coli boards is what the reuse is for; the per-penalty
table is committed beside the summary so another rule's choice is readable.

Every row is scored twice over: on DESIGN MEANS, which is the task's headline,
and per culture; and on all test cultures and on the authors' passing ones alone.
A test set with fewer than ten designs gets no rank correlation, and says so.

Writes ``results/task_linear_baselines.csv`` and ``.json`` (one row per split and
fit) and ``results/task_ridge_path.csv`` (one row per split and penalty).

    python experiments/048-pputida-isoprenol-cgt/scripts/task_linear_baselines.py
"""

from __future__ import annotations

import json
import os
import os.path as osp
import warnings

import numpy as np
import numpy.typing as npt
import pandas as pd
from dotenv import load_dotenv
from scipy.stats import pearsonr, spearmanr

from torchcell.tasks.pputida import design_means, load_task
from torchcell.tasks.task import BenchmarkTask, TestSplitWarning

load_dotenv()

TASK = "pputida-isoprenol-titer-carruthers2025"
RESULTS = osp.join(
    os.environ["EXPERIMENT_ROOT"], "048-pputida-isoprenol-cgt", "results"
)

#: Below this many designs a rank correlation over design means is noise, and the
#: cell is left empty rather than filled with a number nobody should read.
MIN_DESIGNS_FOR_RANK = 10

# --------------------------------------------------------------------------- #
# Copied VERBATIM from experiments/050-ecoli-benchmark/scripts/linear_probes.py
# at commit 34491faa7 (branch exp/050-ridge-baselines). Do not tune either copy.
# --------------------------------------------------------------------------- #
CONSTANT_TOLERANCE = 1e-6  # of the training label spread; below it, a constant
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


# --------------------------------------------------------------------------- #
# 048's own code from here down
# --------------------------------------------------------------------------- #
def indicator(task: BenchmarkTask) -> Array:
    """Multi-hot over the campaign's CRISPRi target genes, one row per culture."""
    genes = sorted({g for g in task.genes.ravel().tolist() if g})
    column = {gene: i for i, gene in enumerate(genes)}
    matrix = np.zeros((len(task.samples), len(genes)), dtype=np.float64)
    for row, targets in enumerate(task.genes):
        for gene in targets:
            if gene:
                matrix[row, column[gene]] = 1.0
    return matrix


def fit_predict_ols(
    features: Array,
    y: Array,
    fit_rows: npt.NDArray[np.int64],
    predict_rows: npt.NDArray[np.int64],
) -> tuple[Array, int]:
    """048's OLS: drop the columns that do not vary, then an unpenalized fit.

    The indicator spans the campaign's genes and only a split's own targets are
    ever nonzero, so the raw matrix is wider than the fit is tall and ``lstsq``
    would return a minimum-norm solution, which is a shrinkage choice and exactly
    what this row exists to avoid. A column constant across the fitted rows
    carries no information about the fit, so dropping it changes no prediction
    and makes the problem well posed. The surviving count is reported.
    """
    from sklearn.linear_model import LinearRegression

    informative = np.flatnonzero(features[fit_rows].std(axis=0) > 0.0)
    model = LinearRegression()
    model.fit(features[np.ix_(fit_rows, informative)], y[fit_rows])
    predicted = model.predict(features[np.ix_(predict_rows, informative)])
    return np.asarray(predicted, dtype=np.float64), int(len(informative))


def score(observed: Array, predicted: Array, n_min: int) -> dict[str, float]:
    """R-squared first, then Spearman, Pearson, MAE and RMSE.

    R-squared is ``1 - SSE / SST`` against the TEST part's own mean, so zero is
    the score of a predictor that returns the test mean and a NEGATIVE value
    means the fit does worse than that constant. It is never clipped: on a
    forward round a model fit on earlier cycles can rank the next cycle well and
    still sit below its level, and clipping would hide exactly that.

    Every metric is undefined on an empty selection, which happens where no test
    culture of a split passed the authors' CRISPRi filter. That is reported as
    ``n`` zero and the metrics as ``nan``, not as a score.
    """
    out: dict[str, float] = {"n": float(len(observed))}
    if len(observed) == 0:
        for name in ("r2", "spearman", "pearson", "mae", "rmse"):
            out[name] = float("nan")
        return out
    residual = observed - predicted
    variance = float(np.sum((observed - observed.mean()) ** 2))
    out["r2"] = (
        float("nan") if variance == 0.0 else 1.0 - float(np.sum(residual**2)) / variance
    )
    if len(observed) < n_min or float(np.std(predicted)) == 0.0:
        out["spearman"] = float("nan")
        out["pearson"] = float("nan")
    else:
        out["spearman"] = float(spearmanr(observed, predicted).statistic)
        out["pearson"] = float(pearsonr(observed, predicted).statistic)
    out["mae"] = float(np.mean(np.abs(residual)))
    out["rmse"] = float(np.sqrt(np.mean(residual**2)))
    return out


def scored_row(
    task: BenchmarkTask,
    test: npt.NDArray[np.int64],
    y: Array,
    predicted: Array,
    passing: npt.NDArray[np.bool_],
) -> dict[str, float]:
    """Design-mean and per-culture scores of one fit's test predictions."""
    observed_designs, predicted_designs, _ = design_means(task, test, predicted)
    keep = passing[test]
    row: dict[str, float] = {"test_designs": float(len(observed_designs))}
    for prefix, (observed, prediction) in {
        "design": (observed_designs, predicted_designs),
        "culture": (y[test], predicted),
        "culture_passing": (y[test][keep], predicted[keep]),
    }.items():
        for metric, value in score(observed, prediction, MIN_DESIGNS_FOR_RANK).items():
            row[f"{prefix}_{metric}"] = value
    return row


def main() -> None:
    """Score ridge and OLS on every split and write the tables."""
    os.makedirs(RESULTS, exist_ok=True)
    task = load_task(TASK)
    features = indicator(task)
    y = task.y[:, 0]
    passing = task.samples["passed_crispri_filter"].to_numpy(dtype=bool)
    rows = []
    path_rows = []
    for name in task.split_names:
        split = task.split(name)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", TestSplitWarning)
            test = split.unlock_test(
                reason="the committed linear floors of this task, one evaluation "
                "per split and penalty"
            )
        train, val, refit = split.train, split.val, split.refit
        # Penalty chosen on the validation part of a fit made on train alone.
        selection, rank = ridge_path(
            features[train], y[train, None], [features[val]], RIDGE_LAMBDAS
        )
        val_pearson = [
            score(y[val], prediction[0][:, 0], MIN_DESIGNS_FOR_RANK)["pearson"]
            for prediction in selection
        ]
        chosen = select_lambda(val_pearson)
        # Refit at every penalty on train plus validation, then read test once.
        refit_path, refit_rank = ridge_path(
            features[refit], y[refit, None], [features[test]], RIDGE_LAMBDAS
        )
        for index, lam in enumerate(RIDGE_LAMBDAS):
            path_rows.append(
                {
                    "task": TASK,
                    "split": name,
                    "ridge_lambda": lam,
                    "selected": index == chosen,
                    "val_pearson": val_pearson[index],
                    **scored_row(task, test, y, refit_path[index][0][:, 0], passing),
                }
            )
        common = {
            "task": TASK,
            "split": name,
            "train_cultures": int(len(train)),
            "val_cultures": int(len(val)),
            "refit_cultures": int(len(refit)),
            "test_cultures": int(len(test)),
            "train_feature_rank": rank,
            "refit_feature_rank": refit_rank,
        }
        rows.append(
            {
                **common,
                "fit": "ridge",
                "ridge_lambda": RIDGE_LAMBDAS[chosen],
                "n_features": int(features.shape[1]),
                **scored_row(task, test, y, refit_path[chosen][0][:, 0], passing),
            }
        )
        rows.append(
            {
                **common,
                "fit": "ridge_lambda0",
                "ridge_lambda": 0.0,
                "n_features": int(features.shape[1]),
                **scored_row(task, test, y, refit_path[0][0][:, 0], passing),
            }
        )
        predicted, n_features = fit_predict_ols(features, y, refit, test)
        rows.append(
            {
                **common,
                "fit": "ols",
                "ridge_lambda": float("nan"),
                "n_features": n_features,
                **scored_row(task, test, y, predicted, passing),
            }
        )
        ridge_row, ols_row = rows[-3], rows[-1]
        print(
            f"{name:<28} ridge lam {RIDGE_LAMBDAS[chosen]:>7g}  "
            f"design R2 {ridge_row['design_r2']:>+7.3f} rho "
            f"{ridge_row['design_spearman']:>+7.3f}   "
            f"OLS R2 {ols_row['design_r2']:>+7.3f} rho "
            f"{ols_row['design_spearman']:>+7.3f}"
        )
    table = pd.DataFrame(rows)
    table.to_csv(osp.join(RESULTS, "task_linear_baselines.csv"), index=False)
    with open(
        osp.join(RESULTS, "task_linear_baselines.json"), "w", encoding="utf-8"
    ) as handle:
        json.dump(table.to_dict("records"), handle, indent=2)
        handle.write("\n")
    pd.DataFrame(path_rows).to_csv(
        osp.join(RESULTS, "task_ridge_path.csv"), index=False
    )
    print(f"results -> {RESULTS}")


if __name__ == "__main__":
    main()
