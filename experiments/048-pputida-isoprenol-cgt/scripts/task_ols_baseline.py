# experiments/048-pputida-isoprenol-cgt/scripts/task_ols_baseline.py
# [[experiments.048-pputida-isoprenol-cgt.scripts.task_ols_baseline]]
# https://github.com/Mjvolk3/torchcell/tree/main/experiments/048-pputida-isoprenol-cgt/scripts/task_ols_baseline
"""Ordinary least squares on every split of the P. putida isoprenol task.

The floor every model on this task is read against, and the reason it is OLS is
that OLS has NO hyperparameter. Ridge carries an alpha and a tree ensemble
carries a depth and an iteration count, both set by whoever wrote the baseline,
so a model that beats them invites the question of whether the baseline was tuned
as hard as the model. On a campaign this small that question has no cheap answer.

The feature is the multi-hot indicator of the CRISPRi targets, which is exactly
what a graph model is told about the genotype minus the graph and the sequence.
It spans the campaign's genes, and a column that does not vary across the fitted
rows is dropped: the raw matrix is wider than the fit is tall, and ``lstsq`` would
then return a minimum-norm solution, which is ridge by the back door and the thing
OLS was chosen to avoid. A constant column changes no prediction, so dropping it
is not a regularizer.

The protocol is the task's own: OLS has nothing to select, so the reported model
is fit on ``split.refit`` (train and validation together, which is everything
measured before the test cycle) and the test part is read once. The score of a
fit on ``train`` alone is reported beside it, so the value of the refit is visible
rather than assumed.

Every split is scored twice over: on DESIGN MEANS, which is the task's headline,
and per culture; and on all test cultures and on the authors' passing ones alone.
A test set with fewer than ten designs gets no rank correlation, and says so.

Writes ``results/task_ols_baseline.csv`` and ``results/task_ols_baseline.json``.

    python experiments/048-pputida-isoprenol-cgt/scripts/task_ols_baseline.py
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
from sklearn.linear_model import LinearRegression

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


def indicator(task: BenchmarkTask) -> npt.NDArray[np.float64]:
    """Multi-hot over the campaign's CRISPRi target genes, one row per culture."""
    genes = sorted({g for g in task.genes.ravel().tolist() if g})
    column = {gene: i for i, gene in enumerate(genes)}
    matrix = np.zeros((len(task.samples), len(genes)), dtype=np.float64)
    for row, targets in enumerate(task.genes):
        for gene in targets:
            if gene:
                matrix[row, column[gene]] = 1.0
    return matrix


def fit_predict(
    features: npt.NDArray[np.float64],
    y: npt.NDArray[np.float64],
    fit_rows: npt.NDArray[np.int64],
    predict_rows: npt.NDArray[np.int64],
) -> tuple[npt.NDArray[np.float64], int]:
    """Fit OLS on ``fit_rows`` and predict ``predict_rows``; also the column count."""
    informative = features[fit_rows].std(axis=0) > 0.0
    model = LinearRegression()
    model.fit(features[np.ix_(fit_rows, np.flatnonzero(informative))], y[fit_rows])
    predicted = model.predict(
        features[np.ix_(predict_rows, np.flatnonzero(informative))]
    )
    return predicted, int(informative.sum())


def score(
    observed: npt.NDArray[np.float64], predicted: npt.NDArray[np.float64], n_min: int
) -> dict[str, float]:
    """Spearman, Pearson, R2 and MAE, with the rank pair withheld when too small.

    Every metric is undefined on an empty selection, which happens where no test
    culture of a split passed the authors' CRISPRi filter. That is reported as
    ``n`` zero and the metrics as ``nan``, not as a score.
    """
    out: dict[str, float] = {"n": float(len(observed))}
    if len(observed) == 0:
        for name in ("spearman", "pearson", "r2", "mae", "rmse"):
            out[name] = float("nan")
        return out
    if len(observed) < n_min or float(np.std(predicted)) == 0.0:
        out["spearman"] = float("nan")
        out["pearson"] = float("nan")
    else:
        out["spearman"] = float(spearmanr(observed, predicted).statistic)
        out["pearson"] = float(pearsonr(observed, predicted).statistic)
    residual = observed - predicted
    variance = float(np.sum((observed - observed.mean()) ** 2))
    out["r2"] = (
        float("nan") if variance == 0.0 else 1.0 - float(np.sum(residual**2)) / variance
    )
    out["mae"] = float(np.mean(np.abs(residual)))
    out["rmse"] = float(np.sqrt(np.mean(residual**2)))
    return out


def main() -> None:
    """Score OLS on every split of the task and write the table."""
    os.makedirs(RESULTS, exist_ok=True)
    task = load_task(TASK)
    features = indicator(task)
    y = task.y[:, 0]
    passing = task.samples["passed_crispri_filter"].to_numpy(dtype=bool)
    rows = []
    for name in task.split_names:
        split = task.split(name)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", TestSplitWarning)
            test = split.unlock_test(
                reason="the committed OLS floor of this task, one evaluation per split"
            )
        refit = split.refit
        predicted, n_features = fit_predict(features, y, refit, test)
        train_only, _ = fit_predict(features, y, split.train, test)
        val_predicted, _ = fit_predict(features, y, split.train, split.val)
        observed_designs, predicted_designs, _ = design_means(task, test, predicted)
        keep = passing[test]
        row: dict[str, object] = {
            "task": TASK,
            "split": name,
            "n_features": n_features,
            "refit_cultures": int(len(refit)),
            "train_cultures": int(len(split.train)),
            "val_cultures": int(len(split.val)),
            "test_cultures": int(len(test)),
            "test_designs": int(len(observed_designs)),
        }
        for prefix, (observed, prediction, n_min) in {
            "design": (observed_designs, predicted_designs, MIN_DESIGNS_FOR_RANK),
            "culture": (y[test], predicted, MIN_DESIGNS_FOR_RANK),
            "culture_passing": (y[test][keep], predicted[keep], MIN_DESIGNS_FOR_RANK),
            "culture_train_only_fit": (y[test], train_only, MIN_DESIGNS_FOR_RANK),
            "val_culture": (y[split.val], val_predicted, MIN_DESIGNS_FOR_RANK),
        }.items():
            for metric, value in score(observed, prediction, n_min).items():
                row[f"{prefix}_{metric}"] = value
        rows.append(row)
        print(
            f"{name:<34} design rho {row['design_spearman']:>+7.3f}  "
            f"culture rho {row['culture_spearman']:>+7.3f}  "
            f"design R2 {row['design_r2']:>+7.3f}  "
            f"n {row['test_designs']:>4} designs"
        )
    table = pd.DataFrame(rows)
    table.to_csv(osp.join(RESULTS, "task_ols_baseline.csv"), index=False)
    with open(
        osp.join(RESULTS, "task_ols_baseline.json"), "w", encoding="utf-8"
    ) as handle:
        json.dump(table.to_dict("records"), handle, indent=2)
        handle.write("\n")
    print(f"results -> {RESULTS}")


if __name__ == "__main__":
    main()
