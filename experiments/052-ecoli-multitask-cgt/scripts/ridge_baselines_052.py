# experiments/052-ecoli-multitask-cgt/scripts/ridge_baselines_052.py
# [[experiments.052-ecoli-multitask-cgt.scripts.ridge_baselines_052]]
# https://github.com/Mjvolk3/torchcell/tree/main/experiments/052-ecoli-multitask-cgt/scripts/ridge_baselines_052
"""Linear baselines for every label block of experiment 052, on the pinned gene folds.

Arm A0 of the design: ridge regression from the gene embedding the CGT reads (CaLM plus
ProtT5, the same ``--embeddings``) to the block's standardized labels, beside the constant
train-mean predictor. Essentiality is a classification block, so it gets logistic
regression and is scored by AUROC and average precision.

**The loss is the one the CGT reports**, so the numbers compare directly: the mean over a
block's columns of the mean squared error over that column's measured validation genes,
after standardizing every column with the mean and standard deviation of ITS OWN measured
TRAIN genes. A constant predictor therefore scores about 1.0 on a block whose validation
genes look like its train genes, and a model is better than the constant exactly when it
scores below it.

**How the fits are grouped.** A block's columns do not all have the same measured genes
(Campos 2018 morphology releases six of its fifteen features for a subset of strains; the
Rapp 2026 targeted platform reports one to five features per strain). Columns that share
one measured-gene pattern are fitted together as one multi-output ridge, and the solution
for every alpha of the grid comes from ONE economy SVD of that group's training matrix,

    w(alpha) = V diag(s / (s^2 + alpha)) U^T Y,

which is exact, not an approximation of the closed form. Alpha is chosen for the whole
block on the validation part, which is the same part the reported score comes from; so
is the CGT's epoch, which is why the two are comparable, and both are optimistic in the
same way. A column with fewer than two measured train genes, or no spread over them,
cannot be standardized and is dropped and counted.

Writes ``results/ridge_baselines_052.csv`` (one row per block, fold, model and scope,
where a scope is the whole block or one of the three target columns) and
``results/ridge_baselines_052.json`` (the mean and standard error over the five folds).

Run from the repo root:
    python experiments/052-ecoli-multitask-cgt/scripts/ridge_baselines_052.py
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import os.path as osp
import sys
import time
from typing import Any

import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score

HERE = osp.dirname(osp.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(
    0,
    osp.join(
        osp.dirname(osp.dirname(HERE)), "051-ecoli-cgt-metabolic-module", "scripts"
    ),
)

from ecoli_cgt_data import EMBEDDING_NAMES, load_embedding  # noqa: E402
from folds_052 import N_FOLDS, parts, read_folds  # noqa: E402
from multitask_store_052 import (  # noqa: E402
    BINARY_BLOCKS,
    RESULTS,
    TARGET_SLUG,
    MultitaskStore,
    load_store,
    slug_of,
)

from generate_052_cql import BLOCKS  # noqa: E402  isort:skip

#: Ridge penalties, a log grid; alpha is chosen on the validation part.
ALPHAS: tuple[float, ...] = tuple(float(a) for a in np.logspace(0.0, 6.0, 13))
#: Inverse penalties of the logistic baseline, chosen on validation the same way.
LOGISTIC_C: tuple[float, ...] = (1e-4, 1e-3, 1e-2, 1e-1, 1.0)
#: A column needs this many measured train genes to be standardized and fitted.
MIN_TRAIN_GENES = 2


class BlockSummary(BaseModel):
    """One block's ridge and constant scores, over the five folds."""

    model_config = ConfigDict(extra="forbid")

    block: str
    scope: str
    model: str
    folds: int
    width_mean: float
    width_scored_mean: float
    n_train_mean: float
    n_val_mean: float
    alpha_by_fold: list[float]
    mse_mean: float | None
    mse_se: float | None
    pearson_mean: float | None
    pearson_se: float | None
    spearman_mean: float | None
    spearman_se: float | None
    auroc_mean: float | None = None
    auroc_se: float | None = None
    average_precision_mean: float | None = None
    average_precision_se: float | None = None


class BaselineRecord(BaseModel):
    """The baseline run, its inputs and its summaries."""

    model_config = ConfigDict(extra="forbid")

    experiment: str
    ran_at: str
    host: str
    seconds: float
    embeddings: list[str]
    feature_width: int
    store_sha256: str
    folds_sha256: str
    alphas: list[float]
    logistic_c: list[float]
    min_train_genes: int
    scoring_rule: str
    summaries: list[BlockSummary]


def features(embedding_names: list[str], store: MultitaskStore) -> NDArray[np.float64]:
    """The gene embedding of every gene of the store, standardized column-wise.

    The columns are standardized over ALL genes of the store, not over a fold's train
    part: a feature column carries no label, so using every gene leaks nothing about a
    held-out gene's label, and it keeps one alpha grid comparable across folds.
    """
    blocks: list[NDArray[np.float64]] = []
    for name in embedding_names:
        loaded = load_embedding(name)
        genes = [str(g) for g in loaded["genes"]]
        if genes != sorted(genes):
            raise ValueError(f"the {name} gene list is not sorted")
        blocks.append(np.asarray(loaded["x"], dtype=np.float64)[store.token_index])
    x = np.concatenate(blocks, axis=1)
    std = x.std(axis=0)
    keep = std > 0
    if not bool(keep.all()):
        x, std = x[:, keep], std[keep]
    return (x - x.mean(axis=0)) / std


def standardize(
    y: NDArray[np.float32], train: NDArray[np.int64]
) -> tuple[NDArray[np.float64], NDArray[np.bool_]]:
    """Columns standardized by their own measured train genes; droppable mask returned."""
    block = np.asarray(y, dtype=np.float64)
    measured = ~np.isnan(block[train])
    counts = measured.sum(axis=0)
    mean = np.full(block.shape[1], np.nan)
    std = np.full(block.shape[1], np.nan)
    for column in np.flatnonzero(counts >= MIN_TRAIN_GENES):
        values = block[train, column][measured[:, column]]
        mean[column] = values.mean()
        std[column] = values.std()
    keep = (counts >= MIN_TRAIN_GENES) & (std > 0)
    z = np.full_like(block, np.nan)
    z[:, keep] = (block[:, keep] - mean[keep]) / std[keep]
    return z, keep


def ridge_predictions(
    x_train: NDArray[np.float64],
    y_train: NDArray[np.float64],
    x_val: NDArray[np.float64],
) -> dict[float, NDArray[np.float64]]:
    """Validation predictions of every alpha, from one economy SVD of the train block."""
    center = x_train.mean(axis=0)
    u, s, vt = np.linalg.svd(x_train - center, full_matrices=False)
    a = (x_val - center) @ vt.T
    y_mean = y_train.mean(axis=0)
    b = u.T @ (y_train - y_mean)
    return {alpha: (a * (s / (s**2 + alpha))) @ b + y_mean for alpha in ALPHAS}


def masked_mse(truth: NDArray[np.float64], prediction: NDArray[np.float64]) -> float:
    """The mean over columns of the squared error over each column's measured genes."""
    measured = ~np.isnan(truth) & ~np.isnan(prediction)
    error = np.where(measured, (truth - np.nan_to_num(prediction)) ** 2, 0.0)
    counts = measured.sum(axis=0)
    scored = counts > 0
    return float((error.sum(axis=0)[scored] / counts[scored]).mean())


def column_scores(
    truth: NDArray[np.float64], prediction: NDArray[np.float64]
) -> dict[str, NDArray[np.float64]]:
    """Per-column squared error, Pearson and Spearman over the measured validation genes."""
    width = truth.shape[1]
    mse = np.full(width, np.nan)
    pearson = np.full(width, np.nan)
    spearman = np.full(width, np.nan)
    for column in range(width):
        measured = ~np.isnan(truth[:, column]) & ~np.isnan(prediction[:, column])
        if not measured.any():
            continue
        y = truth[measured, column]
        p = prediction[measured, column]
        mse[column] = float(np.mean((y - p) ** 2))
        if len(y) >= 3 and y.std() > 0 and p.std() > 0:
            pearson[column] = float(np.corrcoef(y, p)[0, 1])
            spearman[column] = float(np.corrcoef(rankdata(y), rankdata(p))[0, 1])
    return {"mse": mse, "pearson": pearson, "spearman": spearman}


def aggregate(scores: dict[str, NDArray[np.float64]]) -> dict[str, float | None]:
    """The mean over the columns that could be scored, or None when none could."""
    out: dict[str, float | None] = {}
    for name, values in scores.items():
        finite = values[np.isfinite(values)]
        out[name] = float(finite.mean()) if finite.size else None
    return out


def fit_block(
    slug: str,
    store: MultitaskStore,
    x: NDArray[np.float64],
    fold: NDArray[np.int64],
    k: int,
) -> list[dict[str, Any]]:
    """Ridge and constant rows for one block and one fold."""
    y = store.y[slug]
    part = parts(fold, k)
    has = ~np.isnan(y).all(axis=1)
    train = part["train"][has[part["train"]]]
    val = part["val"][has[part["val"]]]
    z, keep = standardize(y, train)
    kept = np.flatnonzero(keep)
    base = {
        "block": slug,
        "fold": k,
        "width": int(y.shape[1]),
        "width_scored": int(keep.sum()),
        "n_train": int(len(train)),
        "n_val": int(len(val)),
    }
    if kept.size == 0 or len(train) < MIN_TRAIN_GENES or len(val) == 0:
        return [
            {**base, "model": model, "scope": "block", "alpha": None}
            for model in ("ridge", "constant")
        ]

    truth = z[np.ix_(val, kept)]
    constant = np.zeros_like(truth)
    by_alpha = {alpha: np.full(truth.shape, np.nan) for alpha in ALPHAS}
    measured_train = ~np.isnan(z[np.ix_(train, kept)])
    patterns: dict[bytes, list[int]] = {}
    for position in range(kept.size):
        patterns.setdefault(measured_train[:, position].tobytes(), []).append(position)
    for key, positions in patterns.items():
        mask = np.frombuffer(key, dtype=bool)
        rows = train[mask]
        if len(rows) < MIN_TRAIN_GENES:
            continue
        columns = kept[positions]
        predictions = ridge_predictions(x[rows], z[np.ix_(rows, columns)], x[val])
        for alpha, predicted in predictions.items():
            by_alpha[alpha][:, positions] = predicted

    best_alpha = min(ALPHAS, key=lambda alpha: masked_mse(truth, by_alpha[alpha]))
    rows: list[dict[str, Any]] = []
    for model, predicted, alpha in (
        ("ridge", by_alpha[best_alpha], best_alpha),
        ("constant", constant, None),
    ):
        scores = column_scores(truth, predicted)
        rows.append(
            {
                **base,
                "model": model,
                "scope": "block",
                "alpha": alpha,
                **aggregate(scores),
            }
        )
        if slug == TARGET_SLUG:
            names = [store.columns[slug][i] for i in kept]
            for position, name in enumerate(names):
                rows.append(
                    {
                        **base,
                        "model": model,
                        "scope": name,
                        "alpha": alpha,
                        "width": 1,
                        "width_scored": 1,
                        "mse": float(scores["mse"][position]),
                        "pearson": float(scores["pearson"][position]),
                        "spearman": float(scores["spearman"][position]),
                    }
                )
    return rows


def fit_binary(
    slug: str,
    store: MultitaskStore,
    x: NDArray[np.float64],
    fold: NDArray[np.int64],
    k: int,
) -> list[dict[str, Any]]:
    """Logistic regression and the constant base-rate predictor for a binary block.

    One gene of the essentiality block (``b3709``) resolves from two JW identifiers whose
    released calls disagree, so its stored mean is 0.5. AUROC and average precision need a
    0/1 label, so that gene is left out of the fit and the score and counted; the trainer
    keeps it, because BCE with logits reads a soft target.
    """
    y = store.y[slug]
    if y.shape[1] != 1:
        raise ValueError(f"{slug} is binary but has {y.shape[1]} columns")
    part = parts(fold, k)
    binary = np.isin(y[:, 0], (0.0, 1.0))
    excluded = int((~np.isnan(y[:, 0]) & ~binary).sum())
    train = part["train"][binary[part["train"]]]
    val = part["val"][binary[part["val"]]]
    y_train = y[train, 0]
    y_val = y[val, 0]
    base = {
        "block": slug,
        "fold": k,
        "scope": "block",
        "width": 1,
        "width_scored": 1,
        "n_train": int(len(train)),
        "n_val": int(len(val)),
        "note": f"{excluded} genes with a non-binary mean left out of the whole store",
    }
    best: dict[str, Any] | None = None
    for c in LOGISTIC_C:
        model = LogisticRegression(C=c, max_iter=2000)
        model.fit(x[train], y_train)
        score = model.predict_proba(x[val])[:, 1]
        auroc = float(roc_auc_score(y_val, score))
        if best is None or auroc > best["auroc"]:
            best = {
                "auroc": auroc,
                "average_precision": float(average_precision_score(y_val, score)),
                "alpha": 1.0 / c,
            }
    if best is None:
        raise ValueError("no logistic fit was made")
    rate = float(y_train.mean())
    return [
        {**base, "model": "logistic", **best},
        {
            **base,
            "model": "constant",
            "alpha": None,
            "auroc": 0.5,
            "average_precision": float(y_val.mean()),
            "note": base["note"] + f"; train positive rate {rate:.4f}",
        },
    ]


def summarize(rows: list[dict[str, Any]]) -> list[BlockSummary]:
    """Mean and standard error over the folds, per block, scope and model."""
    keys = sorted({(r["block"], r["scope"], r["model"]) for r in rows})
    out: list[BlockSummary] = []
    for block, scope, model in keys:
        group = [
            r
            for r in rows
            if r["block"] == block and r["scope"] == scope and r["model"] == model
        ]

        def stat(name: str) -> tuple[float | None, float | None]:
            values = [
                float(r[name])
                for r in group
                if r.get(name) is not None and np.isfinite(float(r[name]))
            ]
            if not values:
                return None, None
            array = np.asarray(values)
            se = (
                float(array.std(ddof=1) / np.sqrt(array.size))
                if array.size > 1
                else 0.0
            )
            return float(array.mean()), se

        mse, mse_se = stat("mse")
        pearson, pearson_se = stat("pearson")
        spearman, spearman_se = stat("spearman")
        auroc, auroc_se = stat("auroc")
        ap, ap_se = stat("average_precision")
        out.append(
            BlockSummary(
                block=block,
                scope=scope,
                model=model,
                folds=len(group),
                width_mean=float(np.mean([r["width"] for r in group])),
                width_scored_mean=float(np.mean([r["width_scored"] for r in group])),
                n_train_mean=float(np.mean([r["n_train"] for r in group])),
                n_val_mean=float(np.mean([r["n_val"] for r in group])),
                alpha_by_fold=[
                    float(r["alpha"]) if r.get("alpha") is not None else float("nan")
                    for r in group
                ],
                mse_mean=mse,
                mse_se=mse_se,
                pearson_mean=pearson,
                pearson_se=pearson_se,
                spearman_mean=spearman,
                spearman_se=spearman_se,
                auroc_mean=auroc,
                auroc_se=auroc_se,
                average_precision_mean=ap,
                average_precision_se=ap_se,
            )
        )
    return out


def main() -> None:
    """Fit every block on every fold and write the table and the record."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--embeddings", nargs="+", default=list(EMBEDDING_NAMES))
    parser.add_argument("--store", default=None)
    parser.add_argument(
        "--blocks", nargs="+", default=None, help="block slugs, for a partial run"
    )
    parser.add_argument("--folds", type=int, default=N_FOLDS)
    args = parser.parse_args()
    started = time.time()

    store = load_store(args.store)
    fold = read_folds(store)
    x = features(args.embeddings, store)
    slugs = args.blocks or [slug_of(d) for d, _, _, _ in BLOCKS] + [TARGET_SLUG]

    rows: list[dict[str, Any]] = []
    for slug in slugs:
        for k in range(args.folds):
            at = time.time()
            made = (
                fit_binary(slug, store, x, fold, k)
                if slug in BINARY_BLOCKS
                else fit_block(slug, store, x, fold, k)
            )
            rows.extend(made)
            headline = [r for r in made if r["scope"] == "block"]
            print(
                f"{slug:<11} fold {k} {time.time() - at:6.1f}s  "
                + "  ".join(
                    f"{r['model']} mse {r.get('mse')} pearson {r.get('pearson')} "
                    f"auroc {r.get('auroc')}"
                    for r in headline
                ),
                flush=True,
            )

    fields = [
        "block",
        "scope",
        "model",
        "fold",
        "alpha",
        "width",
        "width_scored",
        "n_train",
        "n_val",
        "mse",
        "pearson",
        "spearman",
        "auroc",
        "average_precision",
        "note",
    ]
    path = osp.join(RESULTS, "ridge_baselines_052.csv")
    with open(path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)

    folds_record = json.load(open(osp.join(RESULTS, "gene_folds_052.json")))
    record = BaselineRecord(
        experiment="052-ecoli-multitask-cgt",
        ran_at=time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        host=os.uname().nodename,
        seconds=round(time.time() - started, 1),
        embeddings=list(args.embeddings),
        feature_width=int(x.shape[1]),
        store_sha256=store.record["store_sha256"],
        folds_sha256=folds_record["csv_sha256"],
        alphas=list(ALPHAS),
        logistic_c=list(LOGISTIC_C),
        min_train_genes=MIN_TRAIN_GENES,
        scoring_rule=(
            "validation part of each fold; standardized MSE is the mean over the "
            "block's scored columns of the squared error over that column's measured "
            "validation genes, with every column standardized by its own measured train "
            "genes; alpha is chosen on the same validation part"
        ),
        summaries=summarize(rows),
    )
    out = osp.join(RESULTS, "ridge_baselines_052.json")
    with open(out, "w") as handle:
        handle.write(record.model_dump_json(indent=1))
    print(f"table -> {osp.abspath(path)}")
    print(f"record -> {osp.abspath(out)}")
    for summary in record.summaries:
        if summary.scope != "block":
            continue
        print(
            f"{summary.block:<11} {summary.model:<9} mse {summary.mse_mean} "
            f"+/- {summary.mse_se} pearson {summary.pearson_mean} "
            f"spearman {summary.spearman_mean} auroc {summary.auroc_mean}"
        )


if __name__ == "__main__":
    main()
