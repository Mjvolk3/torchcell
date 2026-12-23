# experiments/048-pputida-isoprenol-cgt/scripts/export_task_boards.py
# [[experiments.048-pputida-isoprenol-cgt.scripts.export_task_boards]]
# https://github.com/Mjvolk3/torchcell/tree/main/experiments/048-pputida-isoprenol-cgt/scripts/export_task_boards
"""The benchmark-website metrics table and board payload of the isoprenol task.

Two artifacts, from one pass over the task's 43 pinned splits.

``results/task_board_metrics.csv`` (and ``.json``)
    One row per split and method, with the SIX metrics the benchmark board shows
    (Pearson, Spearman, R2, MSE, MAE, RMSE) at each of the three levels this task
    reports: design means, which is its headline, all test cultures, and the
    cultures that passed the authors' own CRISPRi filter. ``method_kind`` is
    ``baseline`` for the three linear floors and ``model`` for a CGT run, so the
    owner's model rows are never read as a floor.

``$DATA_ROOT/data/torchcell/experiments/048-pputida-isoprenol-cgt/boards/<slug>/``
    The board payload the ``tc-bench`` bundle builder reads, in the SAME layout
    ``experiments/050-ecoli-benchmark/scripts/export_boards.py`` writes for the
    four *E. coli* boards::

        board.json                            slug, title, description, loader,
                                              citation, targets, source
        splits.csv                            record_id,split      (every sample)
        labels.csv                            record_id,split,target,value
        submissions/<name>/predictions.csv    record_id,split,target,prediction
        submissions/<name>/metadata.json      the board's submission metadata

    A record id is the row of the source dataset (``record_index``), as it is
    there. NOTHING IS SUBMITTED: the payload is written to disk and the index of
    what was written, with a sha256 per file, is committed beside the metrics.

    A predictions file covers VALIDATION AND TEST, which is every row the board
    grades, from the two fits the forward protocol defines; see
    :func:`baseline_predictions`. A fit whose prediction is constant on either
    block is written as no submission at all, because the board's validator
    refuses a column whose correlation is undefined.

WHY THE SCRIPT REFITS THE FLOORS INSTEAD OF READING THEIR SCORES ALONE. A board
is graded from PREDICTIONS, and ``task_linear_baselines.py`` writes scores, not
predictions. So the three floors are refit here THROUGH THAT MODULE's own
functions, loaded from its file rather than copied, and every metric the refit
produces is checked against the committed ``results/task_linear_baselines.csv``
before anything is written. A disagreement above ``TOLERANCE`` stops the run: it
would mean the posted predictions and the committed scores are two different
fits. The largest disagreement found is recorded in the index.

THE BOARD'S PRIMARY METRIC IS NOT THIS TASK'S HEADLINE, and both are carried.
``TaskSpec.headline_metric`` is ``pearson`` over cultures, which is what the
service ranks a board by; the task module defines the headline as Spearman over
DESIGN MEANS (``torchcell.tasks.pputida.design_means``), because three cultures
of one construct in one cycle are three readings of one quantity. Every row
carries ``headline_metric`` and ``headline_value`` for the task's own rule and
``board_primary_metric`` and ``board_primary_value`` for the service's.

    python experiments/048-pputida-isoprenol-cgt/scripts/export_task_boards.py
"""

from __future__ import annotations

import csv
import hashlib
import importlib.util
import json
import os
import os.path as osp
import warnings
from glob import glob
from types import ModuleType
from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd
from dotenv import load_dotenv

from torchcell.tasks.pputida import PPUTIDA_TASKS, TASK_NAME, design_means
from torchcell.tasks.task import BenchmarkTask, TestSplitWarning

load_dotenv()

SCRIPTS = osp.dirname(osp.abspath(__file__))
EXPERIMENT = osp.join(os.environ["EXPERIMENT_ROOT"], "048-pputida-isoprenol-cgt")
RESULTS = osp.join(EXPERIMENT, "results")
BOARDS = osp.join(
    os.environ["DATA_ROOT"],
    "data",
    "torchcell",
    "experiments",
    "048-pputida-isoprenol-cgt",
    "boards",
)

#: The citation key of the campaign's paper in the literature mirror, as
#: ``results/carruthers_campaign_audit.json`` records it.
CITATION_KEY = "carruthersAutomationMachineLearning2025"

#: The one target of this task, under the board's naming rules.
BOARD_TARGET = "titer"

#: Where the task's page will live once it is deployed.
SITE = "https://torchcell-database.ncsa.illinois.edu/staging/benchmark/datasets/pputida"
#: Where the task's page will live once it is copied onto the website branch.
PAGE = f"{SITE}/isoprenol-titer-carruthers2025/"
#: The board of one split on the staging site, which is a live link today.
LEADERBOARD = (
    "https://torchcell-database.ncsa.illinois.edu/staging/benchmark/leaderboard/"
    "?dataset="
)
BASELINE_CODE = (
    "https://github.com/Mjvolk3/torchcell/blob/main/experiments/"
    "048-pputida-isoprenol-cgt/scripts/task_linear_baselines.py"
)
MODEL_CODE = (
    "https://github.com/Mjvolk3/torchcell/blob/main/experiments/"
    "048-pputida-isoprenol-cgt/scripts/train_isoprenol_cgt.py"
)

#: What the two prediction blocks of a submission are, carried on every
#: submission so a reader of the board knows which fit produced which block.
PROTOCOL_NOTE = (
    "Validation and test are predicted by two fits, which is the forward "
    "protocol: the validation block is the train-only fit, which is the "
    "prediction the penalty was selected on, and the test block is the refit on "
    "train plus validation, read once."
)

#: A refit metric may differ from the committed one by at most this much. The two
#: computations are the same arithmetic in the same order, so the slack is for
#: the decimal round trip through the CSV, not for a different fit.
TOLERANCE = 1e-9

#: The three linear floors: the submission name, the method name a reader sees,
#: the model family the board groups by, and the description it carries.
BASELINES: dict[str, tuple[str, str, str]] = {
    "ridge": (
        "Ridge on the CRISPRi target indicator",
        "ridge regression",
        "Ridge on a multi-hot indicator of the CRISPRi target genes, over the "
        "standard penalty grid of the E. coli benchmark. Features standardized "
        "on the fitted rows, the penalty chosen by validation Pearson on a fit "
        "made on train alone, refit on train plus validation at that penalty, "
        "test read once.",
    ),
    "ridge_lambda0": (
        "Minimum-norm least squares on the CRISPRi target indicator",
        "ordinary least squares",
        "The penalty-0 row of that same grid, which is the minimum-norm least "
        "squares fit: the indicator is wider than the fit is tall, so this is "
        "the E. coli benchmark's reference row for a linear fit with no penalty.",
    ),
    "ols": (
        "Ordinary least squares on the CRISPRi target indicator",
        "ordinary least squares",
        "Least squares with no penalty at all: the indicator columns that do not "
        "vary across the fitted rows are dropped, which changes no prediction and "
        "makes the fit unique, and the rest are fit unpenalized.",
    ),
}

#: Which split family a split name belongs to, by prefix. Order matters: the
#: first prefix a name starts with names its family.
FAMILIES: tuple[tuple[str, str], ...] = (
    ("dbtl_r", "forward DBTL round"),
    ("screen_gene_similarity_s", "gene similarity, cycle-0 screen"),
    ("screen_random_s", "random genes, cycle-0 screen"),
    ("combo_lgo_", "leave one gene out of its combinations"),
    ("design_random_s", "random designs"),
)

#: The metric levels of a row, and the key each one has in a CGT run's JSON.
LEVELS: tuple[tuple[str, str], ...] = (
    ("design", "cgt_test_design_means"),
    ("culture", "cgt"),
    ("culture_passing", "cgt_test_passing_filter"),
)

#: The six metrics a board shows, in the order the columns are written.
METRICS: tuple[str, ...] = ("pearson", "spearman", "r2", "mse", "mae", "rmse")

#: The tag a wiring-check run carries. Such a run is never a board row.
SMOKE_TAG = "smoke"

#: Why a CGT run contributes scores but no predictions file.
MODEL_PREDICTIONS_NOTE = (
    "A CGT run's test_indices are rows of the trainer's own build, which the "
    "graph query orders, and the run file stores no culture key beside them, so "
    "they cannot be mapped onto the dataset record ids a board grades by. The "
    "model rows of the metrics table are therefore the run's own reported "
    "scores, and no submission directory is written for a model. To post a CGT "
    "submission, train_isoprenol_cgt.py has to record the culture key "
    "(<replicate_id>@<cycle>) of each test row beside test_predicted."
)

Array = npt.NDArray[np.float64]


def load_baselines_module() -> ModuleType:
    """``task_linear_baselines`` loaded from its file, not copied.

    The grid, the solver, the selection rule and the scoring function come from
    the module that wrote the committed table, so a refit here is that fit and
    not a second implementation of it. Loading by path rather than by import
    because the package directory's name is not an identifier.
    """
    path = osp.join(SCRIPTS, "task_linear_baselines.py")
    spec = importlib.util.spec_from_file_location("task_linear_baselines", path)
    if spec is None or spec.loader is None:
        raise SystemExit(f"{path} cannot be loaded; it is where the floors are fit")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def family_of(split: str) -> str:
    """The family a split name belongs to."""
    for prefix, title in FAMILIES:
        if split.startswith(prefix):
            return title
    raise SystemExit(f"split {split!r} is in no known family")


def seed_of(split: str) -> int | None:
    """The seed in a split name (``design_random_s3`` is 3), or ``None``."""
    head, _, tail = split.rpartition("_s")
    return int(tail) if head and tail.isdigit() else None


def scored(floors: ModuleType, observed: Array, predicted: Array) -> dict[str, float]:
    """The six board metrics of one selection, by the floors' own scoring rule.

    :func:`task_linear_baselines.score` gives ``n``, R2, Spearman, Pearson, MAE
    and RMSE under the task's rules: R2 against the selection's own mean, and no
    rank correlation below ten designs or on a constant prediction. MSE is added
    here, in squared label units, because the board shows it and that function
    does not report it.
    """
    out = dict(floors.score(observed, predicted, floors.MIN_DESIGNS_FOR_RANK))
    residual = np.asarray(observed, dtype=np.float64) - np.asarray(
        predicted, dtype=np.float64
    )
    out["mse"] = float("nan") if len(residual) == 0 else float(np.mean(residual**2))
    return out


def level_metrics(
    floors: ModuleType,
    task: BenchmarkTask,
    test: npt.NDArray[np.int64],
    predicted: Array,
    passing: npt.NDArray[np.bool_],
) -> dict[str, float]:
    """One fit's metrics at all three levels, as flat ``<level>_<metric>`` keys."""
    y = task.y[:, 0]
    observed_designs, predicted_designs, _ = design_means(task, test, predicted)
    keep = passing[test]
    selections = {
        "design": (observed_designs, predicted_designs),
        "culture": (y[test], predicted),
        "culture_passing": (y[test][keep], predicted[keep]),
    }
    row: dict[str, float] = {}
    for level, (observed, prediction) in selections.items():
        values = scored(floors, observed, prediction)
        row[f"{level}_n"] = values["n"]
        for metric in METRICS:
            row[f"{level}_{metric}"] = values[metric]
    return row


def committed_rows(path: str) -> dict[tuple[str, str], dict[str, Any]]:
    """The committed floor scores, keyed by split and fit."""
    table = pd.read_csv(path)
    return {
        (str(row["split"]), str(row["fit"])): {str(k): v for k, v in row.items()}
        for row in table.to_dict("records")
    }


def check_against_committed(
    split: str, fit: str, row: dict[str, float], reference: dict[str, Any]
) -> float:
    """Largest absolute disagreement with the committed table, raising past it.

    Every metric the committed CSV carries is compared. Two undefined values
    agree; one undefined and one defined do not, because that is a different
    scoring decision rather than a rounding difference.
    """
    worst = 0.0
    for level, _ in LEVELS:
        for metric in ("r2", "spearman", "pearson", "mae", "rmse", "n"):
            column = f"{level}_{metric}"
            if column not in reference:
                continue
            here, there = float(row[column]), float(reference[column])
            if np.isnan(here) and np.isnan(there):
                continue
            if np.isnan(here) != np.isnan(there):
                raise SystemExit(
                    f"{split}/{fit}: {column} is {here} on the refit and {there} "
                    "in results/task_linear_baselines.csv; one of the two is "
                    "undefined, so they are not the same fit"
                )
            worst = max(worst, abs(here - there))
    if worst > TOLERANCE:
        raise SystemExit(
            f"{split}/{fit}: the refit differs from "
            f"results/task_linear_baselines.csv by {worst:g}, above {TOLERANCE:g}; "
            "the predictions written here would not be the committed scores"
        )
    return worst


def baseline_predictions(
    floors: ModuleType,
    features: Array,
    y: Array,
    train: npt.NDArray[np.int64],
    val: npt.NDArray[np.int64],
    refit: npt.NDArray[np.int64],
    predict_rows: npt.NDArray[np.int64],
) -> dict[str, tuple[Array, Array, float, int]]:
    """Predictions of the three floors for ``val`` and ``predict_rows``.

    The penalty is chosen on ``val`` from a fit made on ``train`` alone, then the
    model is refit on ``refit``, which is train and validation together. Returns
    the validation predictions, the test predictions, the penalty and the feature
    count of each fit.

    THE TWO BLOCKS COME FROM TWO FITS, and that is the protocol rather than an
    inconsistency. A board grades validation and test together, so both have to
    be predicted; the validation rows are inside ``refit``, so the refit model's
    prediction on them is in-sample and would post a validation score no held-out
    reader could reproduce. The validation block is therefore the TRAIN-ONLY fit's
    prediction, at the same penalty, which is the prediction the penalty was
    chosen on, and the test block is the refit model's, read once.
    """
    selection, _ = floors.ridge_path(
        features[train], y[train, None], [features[val]], floors.RIDGE_LAMBDAS
    )
    val_pearson = [
        floors.score(y[val], prediction[0][:, 0], floors.MIN_DESIGNS_FOR_RANK)[
            "pearson"
        ]
        for prediction in selection
    ]
    chosen = floors.select_lambda(val_pearson)
    path, _ = floors.ridge_path(
        features[refit], y[refit, None], [features[predict_rows]], floors.RIDGE_LAMBDAS
    )
    ols, n_ols = floors.fit_predict_ols(features, y, refit, predict_rows)
    ols_val, _ = floors.fit_predict_ols(features, y, train, val)
    width = int(features.shape[1])
    return {
        "ridge": (
            selection[chosen][0][:, 0],
            path[chosen][0][:, 0],
            float(floors.RIDGE_LAMBDAS[chosen]),
            width,
        ),
        "ridge_lambda0": (selection[0][0][:, 0], path[0][0][:, 0], 0.0, width),
        "ols": (
            np.asarray(ols_val, dtype=np.float64),
            np.asarray(ols, dtype=np.float64),
            float("nan"),
            n_ols,
        ),
    }


def model_runs(task: BenchmarkTask) -> dict[str, list[dict[str, Any]]]:
    """Every CGT run under ``results/task_splits``, keyed by split name.

    A run contributes a METRICS ROW and no predictions. Its ``test_indices`` are
    rows of the trainer's own build, which is ordered by whatever the graph query
    returned, and the trainer stores no culture key beside them, so they cannot
    be mapped onto the dataset's ``record_index`` from the run file alone. The
    scores it reports are its own blocks, over its own test part, which the
    pinned split file defined; the predictions behind them cannot be addressed
    per record and so no submission is written for a model. See
    :data:`MODEL_PREDICTIONS_NOTE`.

    A run tagged ``smoke`` is left out and named: it is a three-epoch wiring
    check, not a result, and a board row would read as one.
    """
    by_split: dict[str, list[dict[str, Any]]] = {}
    for path in sorted(glob(osp.join(RESULTS, "task_splits", "train_*.json"))):
        with open(path, encoding="utf-8") as handle:
            run = json.load(handle)
        split = str(run["args"]["task_split"])
        if split not in task.split_names:
            raise SystemExit(f"{path} names split {split!r}, which the task has not")
        if str(run["args"]["tag"]) == SMOKE_TAG:
            print(f"{osp.basename(path)}: a smoke run, not a result; left out")
            continue
        if "test_predicted" not in run or "test_indices" not in run:
            print(f"{osp.basename(path)}: no stored test predictions; left out")
            continue
        run["_path"] = osp.basename(path)
        by_split.setdefault(split, []).append(run)
    return by_split


def model_row(run: dict[str, Any]) -> dict[str, float]:
    """A CGT run's metrics at all three levels, read from its own blocks.

    ``mse`` of a run block is standardized by the training split's mean and
    spread (the run records that in ``mse_units``), so the squared label units
    the board shows come from ``mse_raw``. A level the run reports as ``null``,
    which is what a split with no passing test culture gives, is carried as zero
    records and undefined metrics rather than dropped.
    """
    row: dict[str, float] = {}
    for level, key in LEVELS:
        block = run["cgt"]["test"] if key == "cgt" else run.get(key)
        if block is None:
            row[f"{level}_n"] = 0.0
            row.update({f"{level}_{metric}": float("nan") for metric in METRICS})
            continue
        row[f"{level}_n"] = float(block["n"])
        for metric in METRICS:
            value = block["mse_raw"] if metric == "mse" else block[metric]
            row[f"{level}_{metric}"] = float(value)
    return row


def jsonable(value: Any) -> Any:
    """``value`` with every undefined number as ``None``, so the JSON is strict.

    An undefined metric is a decision this task makes often: no rank correlation
    below ten designs, and none at all on a split with no passing test culture.
    ``json.dump`` writes those as the bare token ``NaN``, which every strict JSON
    reader refuses, so they are written as ``null`` and the metrics table's own
    ``*_n`` column says how many records the level had.
    """
    if isinstance(value, float) and not np.isfinite(value):
        return None
    if isinstance(value, dict):
        return {key: jsonable(item) for key, item in value.items()}
    if isinstance(value, list):
        return [jsonable(item) for item in value]
    return value


def digest(path: str) -> str:
    """sha256 of a written file."""
    with open(path, "rb") as handle:
        return hashlib.sha256(handle.read()).hexdigest()


def write_board(
    directory: str,
    task: BenchmarkTask,
    split_name: str,
    part: dict[int, str],
    scored_rows: npt.NDArray[np.int64],
    submissions: list[dict[str, Any]],
) -> list[str]:
    """Write one board directory and return the paths it wrote, in order."""
    spec = PPUTIDA_TASKS[TASK_NAME]
    record_id = [str(i) for i in task.samples["record_index"]]
    y = task.y[:, 0]
    os.makedirs(directory, exist_ok=True)
    written: list[str] = []

    slug = osp.basename(directory)
    board = osp.join(directory, "board.json")
    with open(board, "w", encoding="utf-8") as handle:
        json.dump(
            {
                "slug": slug,
                "title": f"{spec.title}, {family_of(split_name)} ({split_name})",
                "description": (
                    f"{spec.title}. {spec.n_targets_note}. Split {split_name} of "
                    f"the task {TASK_NAME}: {family_of(split_name)}."
                ),
                "loader_class": spec.dataset_class,
                "citation_key": CITATION_KEY,
                "tc_data_slug": spec.dataset_slug,
                # The page was copied onto the website branch and staging was
                # rebuilt on 2026-12-23, so PAGE answers 200 and the board can
                # render its docs link. A board already posted to the service
                # keeps the metadata it was posted with until its bundle is
                # pushed again.
                "docs_url": PAGE,
                "task": TASK_NAME,
                "split": split_name,
                "family": family_of(split_name),
                "seed": seed_of(split_name),
                "targets": [BOARD_TARGET],
                "target_names": {BOARD_TARGET: spec.label},
                "headline_metric": "design_spearman",
                "board_primary_metric": spec.headline_metric,
                "source": None,
                "source_note": (
                    "The built store is not packaged for tc-data yet, so this "
                    "board names no archive. Package it with "
                    "scripts/package_dataset_lmdb.py and fill this block with the "
                    "archive, its sha256 and the content sha256 before the board "
                    "is stood up."
                ),
            },
            handle,
            indent=2,
        )
        handle.write("\n")
    written.append(board)

    splits_file = osp.join(directory, "splits.csv")
    with open(splits_file, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["record_id", "split"])
        writer.writerows([record_id[i], part[i]] for i in range(len(task)) if i in part)
    written.append(splits_file)

    labels = osp.join(directory, "labels.csv")
    with open(labels, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["record_id", "split", "target", "value"])
        for i in scored_rows:
            writer.writerow(
                [record_id[i], part[int(i)], BOARD_TARGET, repr(float(y[i]))]
            )
    written.append(labels)

    for submission in submissions:
        folder = osp.join(directory, "submissions", str(submission["name"]))
        os.makedirs(folder, exist_ok=True)
        predictions = osp.join(folder, "predictions.csv")
        with open(predictions, "w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(["record_id", "split", "target", "prediction"])
            for i, value in zip(
                submission["indices"], submission["prediction"], strict=True
            ):
                writer.writerow(
                    [record_id[i], part[int(i)], BOARD_TARGET, repr(float(value))]
                )
        written.append(predictions)
        metadata = osp.join(folder, "metadata.json")
        with open(metadata, "w", encoding="utf-8") as handle:
            json.dump(submission["metadata"], handle, indent=2)
            handle.write("\n")
        written.append(metadata)
    return written


def main() -> None:
    """Score every split, write the metrics table and the board payload."""
    floors = load_baselines_module()
    committed = committed_rows(osp.join(RESULTS, "task_linear_baselines.csv"))
    spec = PPUTIDA_TASKS[TASK_NAME]
    task = floors.load_task(TASK_NAME)
    features = floors.indicator(task)
    y = task.y[:, 0]
    passing = task.samples["passed_crispri_filter"].to_numpy(dtype=bool)
    sizes = pd.read_csv(osp.join(RESULTS, "splits_summary.csv")).set_index("split")
    runs = model_runs(task)

    rows: list[dict[str, Any]] = []
    boards: list[dict[str, Any]] = []
    worst = 0.0
    os.makedirs(BOARDS, exist_ok=True)
    for split_name in task.split_names:
        split = task.split(split_name)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", TestSplitWarning)
            test = split.unlock_test(
                reason="writing the board's private labels and the floors' "
                "predictions, one evaluation per split"
            )
        train, val, refit = split.train, split.val, split.refit
        size = sizes.loc[split_name]
        common = {
            "task": TASK_NAME,
            "split": split_name,
            "family": family_of(split_name),
            "split_seed": seed_of(split_name),
            "train_cultures": int(len(train)),
            "val_cultures": int(len(val)),
            "refit_cultures": int(len(refit)),
            "test_cultures": int(len(test)),
            "test_designs": int(size["test_design_cycles"]),
        }
        submissions: list[dict[str, Any]] = []

        predictions = baseline_predictions(floors, features, y, train, val, refit, test)
        for fit, (val_prediction, prediction, penalty, width) in predictions.items():
            metrics = level_metrics(floors, task, test, prediction, passing)
            worst = max(
                worst,
                check_against_committed(
                    split_name, fit, metrics, committed[(split_name, fit)]
                ),
            )
            title, model_family, description = BASELINES[fit]
            rows.append(
                {
                    **common,
                    "method_id": fit,
                    "method_name": title,
                    "method_kind": "baseline",
                    "model_family": model_family,
                    "encoding": "Multi-hot CRISPRi target indicator",
                    "ridge_lambda": penalty,
                    "n_features": width,
                    "model_tag": "",
                    "model_seed": "",
                    "best_epoch": "",
                    "epochs_run": "",
                    "run_file": "results/task_linear_baselines.csv",
                    **metrics,
                    "headline_metric": "design_spearman",
                    "headline_value": metrics["design_spearman"],
                    "board_primary_metric": f"culture_{spec.headline_metric}",
                    "board_primary_value": metrics[f"culture_{spec.headline_metric}"],
                }
            )
            constant = [
                name
                for name, block in (
                    ("validation", val_prediction),
                    ("test", prediction),
                )
                if len(set(block.tolist())) == 1
            ]
            if constant:
                print(
                    f"{split_name}/{fit}: the {' and '.join(constant)} prediction is "
                    "constant, so its correlation is undefined and the board's "
                    "validator refuses it; no submission written"
                )
                continue
            submissions.append(
                {
                    "name": fit,
                    "indices": np.concatenate([val, test]),
                    "prediction": np.concatenate([val_prediction, prediction]),
                    "metadata": {
                        "method_name": title,
                        "description": f"{description} {PROTOCOL_NOTE}",
                        "model_family": model_family,
                        "encoding": "Multi-hot CRISPRi target indicator",
                        "code_url": BASELINE_CODE,
                        "data_scope": "split_only",
                        "hyperparameters": (
                            {} if penalty != penalty else {"ridge_lambda": penalty}
                        ),
                    },
                }
            )

        for run in runs.get(split_name, []):
            stored = len(run["test_indices"])
            if stored != len(test):
                raise SystemExit(
                    f"{run['_path']} scored {stored} test cultures and "
                    f"{split_name} holds {len(test)}; it was run against another "
                    "split file"
                )
            tag = str(run["args"]["tag"])
            seed = int(run["args"]["seed"])
            name = f"cgt_{tag}_seed{seed}"
            metrics = model_row(run)
            label = str(run.get("model_label", "CGT"))
            rows.append(
                {
                    **common,
                    "method_id": name,
                    "method_name": f"{label} (seed {seed})",
                    "method_kind": "model",
                    "model_family": "equivariant cell graph transformer",
                    "encoding": str(run["args"]["embeddings"]),
                    "ridge_lambda": "",
                    "n_features": "",
                    "model_tag": tag,
                    "model_seed": seed,
                    "best_epoch": int(run["best_epoch"]),
                    "epochs_run": int(run["epochs_run"]),
                    "run_file": f"results/task_splits/{run['_path']}",
                    **metrics,
                    "headline_metric": "design_spearman",
                    "headline_value": metrics["design_spearman"],
                    "board_primary_metric": f"culture_{spec.headline_metric}",
                    "board_primary_value": metrics[f"culture_{spec.headline_metric}"],
                }
            )

        part = {int(i): "train" for i in train}
        part.update({int(i): "val" for i in val})
        part.update({int(i): "test" for i in test})
        # Lowercase because a bundle slug is matched against
        # ^[a-z0-9]+(-[a-z0-9]+)*$ and a leave-gene-out split carries the locus
        # tag as the release spells it, PP_0368. The longest slug this gives,
        # the gene-similarity screen's, is exactly the 64 characters allowed.
        slug = f"{TASK_NAME}-{split_name.replace('_', '-')}".lower()
        files = write_board(
            osp.join(BOARDS, slug),
            task,
            split_name,
            part,
            np.concatenate([val, test]),
            submissions,
        )
        boards.append(
            {
                "slug": slug,
                "split": split_name,
                "family": family_of(split_name),
                "seed": seed_of(split_name),
                "leaderboard_url": f"{LEADERBOARD}{slug}",
                "directory": osp.join(BOARDS, slug),
                "assigned_cultures": len(part),
                "unused_cultures": int(len(task) - len(part)),
                "scored_cultures": int(len(val) + len(test)),
                "submissions": [str(s["name"]) for s in submissions],
                "files": {
                    osp.relpath(path, osp.join(BOARDS, slug)): digest(path)
                    for path in files
                },
            }
        )
        print(
            f"{slug}: {len(val) + len(test):,} scored cultures, "
            f"{len(submissions)} submissions"
        )

    table = pd.DataFrame(rows)
    metrics_csv = osp.join(RESULTS, "task_board_metrics.csv")
    table.to_csv(metrics_csv, index=False)
    with open(
        osp.join(RESULTS, "task_board_metrics.json"), "w", encoding="utf-8"
    ) as handle:
        json.dump(jsonable(table.to_dict("records")), handle, indent=2, allow_nan=False)
        handle.write("\n")
    with open(
        osp.join(RESULTS, "task_boards_index.json"), "w", encoding="utf-8"
    ) as handle:
        json.dump(
            {
                "task": TASK_NAME,
                "splits": len(task.split_names),
                "samples": len(task),
                "metrics_table": "results/task_board_metrics.csv",
                "baseline_rows": int((table["method_kind"] == "baseline").sum()),
                "model_rows": int((table["method_kind"] == "model").sum()),
                "largest_refit_disagreement": worst,
                "refit_tolerance": TOLERANCE,
                "headline_metric": "design_spearman",
                "board_primary_metric": f"culture_{spec.headline_metric}",
                "model_predictions_note": MODEL_PREDICTIONS_NOTE,
                "boards_root": BOARDS,
                "submitted": False,
                "staging_note": (
                    "This script submits nothing. The ridge row of every board "
                    "whose linear fit is not constant was posted to the staging "
                    "service on 2026-12-23 through POST /admin/baselines, and "
                    "the service's own grader reproduced the culture-level "
                    "metrics of results/task_board_metrics.csv to 1e-12. The "
                    "board of a split is leaderboard_url. The task's page was "
                    "published to staging on 2026-12-23 and answers 200; the "
                    "boards posted before that still carry docs_url null on "
                    "the service."
                ),
                "task_page_published": True,
                "boards": boards,
            },
            handle,
            indent=2,
            allow_nan=False,
        )
        handle.write("\n")
    print(
        f"{len(table):,} rows "
        f"({int((table['method_kind'] == 'baseline').sum())} baseline, "
        f"{int((table['method_kind'] == 'model').sum())} model); "
        f"largest refit disagreement {worst:g}"
    )
    print(f"metrics -> {metrics_csv}")
    print(f"boards  -> {BOARDS}")


if __name__ == "__main__":
    main()
