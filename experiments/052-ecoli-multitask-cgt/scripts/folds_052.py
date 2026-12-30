# experiments/052-ecoli-multitask-cgt/scripts/folds_052.py
# [[experiments.052-ecoli-multitask-cgt.scripts.folds_052]]
# https://github.com/Mjvolk3/torchcell/tree/main/experiments/052-ecoli-multitask-cgt/scripts/folds_052
"""Pin the five inductive gene folds of experiment 052, once, at seed 0.

THE SPLIT IS OVER GENES, NOT RECORDS. A held-out gene is held out of every one of the
nine label blocks and of both perturbation layers, so the Keio deletion of a gene whose
CRISPRi knockdown is being predicted is never in training.

Folds are stratified on two facts, because both change what a gene can be scored for:

* ``in_iml1515`` -- the gene is in an iML1515 gene-protein-reaction rule, so the
  metabolic module has a route from it to a flux;
* ``has_target`` -- the gene has at least one of the three target columns of the Rapp
  2026 metabolome, which is the only label every arm is scored on.

Within each of the four strata the genes are permuted once with ``default_rng(0)`` and
dealt round-robin, so the strata are balanced across folds to within one gene.

**Fold k protocol:** test = fold k, validation = fold (k+1) mod 5, train = the other
three. The test part is never scored during the campaign; a trainer scores it only when
``--unlock-test REASON`` is given, which puts the reason on the run record.

Writes ``results/gene_folds_052.csv`` (gene, fold, in_iml1515, has_target) and
``results/gene_folds_052.json`` (its sha256, the stratum sizes and the protocol).

Run from the repo root:
    python experiments/052-ecoli-multitask-cgt/scripts/folds_052.py
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os.path as osp
import sys
import time
from collections import Counter

import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict

HERE = osp.dirname(osp.abspath(__file__))
sys.path.insert(0, HERE)

from multitask_store_052 import (  # noqa: E402
    RESULTS,
    TARGET_SLUG,
    MultitaskStore,
    load_store,
)

from torchcell.metabolism.ecoli_gem import load_ecoli_gem  # noqa: E402

N_FOLDS = 5
SEED = 0
CSV_NAME = "gene_folds_052.csv"
JSON_NAME = "gene_folds_052.json"


class FoldRecord(BaseModel):
    """What the fold file is and how it was drawn."""

    model_config = ConfigDict(extra="forbid")

    experiment: str
    written_at: str
    csv_path: str
    csv_sha256: str
    store_sha256: str
    seed: int
    n_folds: int
    genes: int
    strata: dict[str, int]
    fold_sizes: dict[str, int]
    fold_in_iml1515: dict[str, int]
    fold_has_target: dict[str, int]
    protocol: str
    part_sizes: dict[str, dict[str, int]]


def fold_assignment(
    genes: list[str], in_gem: NDArray[np.bool_], has_target: NDArray[np.bool_]
) -> NDArray[np.int64]:
    """Fold of every gene: stratified, permuted at ``SEED``, dealt round-robin."""
    rng = np.random.default_rng(SEED)
    fold = np.full(len(genes), -1, dtype=np.int64)
    for gem_flag in (False, True):
        for target_flag in (False, True):
            rows = np.flatnonzero((in_gem == gem_flag) & (has_target == target_flag))
            order = rows[rng.permutation(len(rows))]
            fold[order] = np.arange(len(order)) % N_FOLDS
    if bool((fold < 0).any()):
        raise ValueError("a gene was left without a fold")
    return fold


def parts(fold: NDArray[np.int64], k: int) -> dict[str, NDArray[np.int64]]:
    """Row indices of the train, validation and test part of fold ``k``."""
    if not 0 <= k < N_FOLDS:
        raise ValueError(f"fold {k} is outside 0..{N_FOLDS - 1}")
    test = np.flatnonzero(fold == k)
    val = np.flatnonzero(fold == (k + 1) % N_FOLDS)
    train = np.flatnonzero((fold != k) & (fold != (k + 1) % N_FOLDS))
    return {"train": train, "val": val, "test": test}


def read_folds(store: MultitaskStore) -> NDArray[np.int64]:
    """The pinned fold of every gene of ``store``, in the store's gene order."""
    path = osp.join(RESULTS, CSV_NAME)
    record = json.load(open(osp.join(RESULTS, JSON_NAME)))
    if record["csv_sha256"] != sha256_of(path):
        raise ValueError(f"{path} does not match the sha256 of {JSON_NAME}")
    if record["store_sha256"] != store.record["store_sha256"]:
        raise ValueError(
            "the folds were drawn over a different store "
            f"({record['store_sha256'][:12]} vs {store.record['store_sha256'][:12]})"
        )
    by_gene: dict[str, int] = {}
    with open(path) as handle:
        for row in csv.DictReader(handle):
            by_gene[row["gene"]] = int(row["fold"])
    if sorted(by_gene) != sorted(store.genes):
        raise ValueError("the fold file and the store do not hold the same genes")
    return np.asarray([by_gene[gene] for gene in store.genes], dtype=np.int64)


def sha256_of(path: str) -> str:
    """The sha256 of a file."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    """Draw the folds once and write the file and its record."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--store", default=None)
    args = parser.parse_args()

    store = load_store(args.store)
    gem_genes = set(load_ecoli_gem().gene_set)
    in_gem = np.asarray([gene in gem_genes for gene in store.genes], dtype=bool)
    has_target = ~np.isnan(store.y[TARGET_SLUG]).all(axis=1)
    fold = fold_assignment(store.genes, in_gem, has_target)

    path = osp.join(RESULTS, CSV_NAME)
    with open(path, "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["gene", "fold", "in_iml1515", "has_target"])
        for i, gene in enumerate(store.genes):
            writer.writerow([gene, int(fold[i]), int(in_gem[i]), int(has_target[i])])

    strata = Counter(
        f"in_iml1515={int(g)},has_target={int(t)}" for g, t in zip(in_gem, has_target)
    )
    record = FoldRecord(
        experiment="052-ecoli-multitask-cgt",
        written_at=time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        csv_path=path,
        csv_sha256=sha256_of(path),
        store_sha256=store.record["store_sha256"],
        seed=SEED,
        n_folds=N_FOLDS,
        genes=len(store.genes),
        strata=dict(sorted(strata.items())),
        fold_sizes={str(k): int((fold == k).sum()) for k in range(N_FOLDS)},
        fold_in_iml1515={str(k): int(in_gem[fold == k].sum()) for k in range(N_FOLDS)},
        fold_has_target={
            str(k): int(has_target[fold == k].sum()) for k in range(N_FOLDS)
        },
        protocol=(
            "fold k: test = fold k, validation = fold (k+1) mod 5, train = the other "
            "three; a held-out gene is held out of every label block and both layers; "
            "the test part is scored only under --unlock-test REASON"
        ),
        part_sizes={
            str(k): {name: int(len(rows)) for name, rows in parts(fold, k).items()}
            | {
                f"{name}_with_target": int(has_target[rows].sum())
                for name, rows in parts(fold, k).items()
            }
            for k in range(N_FOLDS)
        },
    )
    out = osp.join(RESULTS, JSON_NAME)
    with open(out, "w") as handle:
        handle.write(record.model_dump_json(indent=1))
    print(f"folds -> {osp.abspath(path)}")
    print(f"record -> {osp.abspath(out)}")
    print(json.dumps(record.fold_sizes))
    print(json.dumps(record.part_sizes["0"]))


if __name__ == "__main__":
    main()
