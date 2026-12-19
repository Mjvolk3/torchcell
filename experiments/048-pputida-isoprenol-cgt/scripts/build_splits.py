# experiments/048-pputida-isoprenol-cgt/scripts/build_splits.py
# [[experiments.048-pputida-isoprenol-cgt.scripts.build_splits]]
# https://github.com/Mjvolk3/torchcell/tree/main/experiments/048-pputida-isoprenol-cgt/scripts/build_splits
"""Build the pinned split file of the P. putida isoprenol titer task.

Writes ``torchcell/tasks/data/pputida-isoprenol-titer-carruthers2025.splits.csv.gz``:
one row per benchmark sample (one released CRISPRi culture), one column per
split, each cell ``train``, ``val``, ``test`` or ``unused``. The unit that never
straddles a split is the DESIGN WITHIN A CYCLE: every culture of one construct in
one cycle is in one part.

THE FOUR FAMILIES, AND WHAT EACH ASKS.

``design_random_s0`` to ``design_random_s4``
    All campaign cultures, 80/10/10 by CONSTRUCT, every cycle in every part.
    The in-distribution ceiling every other split is read against. The group is
    the construct across all its cycles, which is stricter than the design within
    a cycle: a construct re-measured after the vector repair would otherwise put
    the same guide array in train and in test.

``dbtl_r1_temporal`` to ``dbtl_r6_temporal``, and the ``_grouped`` twins
    The forward rounds. Test is every culture of cycle *k*; train and validation
    are everything measured before it; the cycles after *k* are ``unused``,
    because they are data the lab did not have. ``_temporal`` validates on cycle
    *k - 1*, so selection faces the same one-cycle extrapolation the test does;
    ``_grouped`` validates on a fifth of the designs of every earlier cycle,
    dealt within each cycle. Round 1 has no earlier cycle to validate on, so its
    temporal variant validates on a fifth of the cycle-0 designs, which is the
    same rule its grouped twin uses and is recorded as such.

``screen_gene_similarity_s0`` to ``_s4``, and ``screen_random_s0`` to ``_s4``
    The cycle-0 screen alone: 121 single-target knockdowns over 121 genes,
    80/10/10 by whole MMseqs2 cluster at 30% identity, against the control that
    splits the same genes at random. Everything outside cycle 0 is ``unused``.

``combo_lgo_<gene>``
    One fold per gene that carries ten or more combination designs. Test is every
    culture of every combination design containing that gene; train and
    validation are the other combination designs plus the cycle-0 singles with
    that gene's OWN single knockdown held out, so the model has never seen the
    gene perturbed. The held-out single is ``unused``.

WHY THE GENE SPLITS ARE NOT PAIRED WITH THE ROUNDS. Measured here and printed by
``campaign_cycle_audit.py``: rounds 1 to 6 introduce no gene that cycle 0 did not
screen alone, so a round cannot ask a gene-generalization question. Pairing the
two would produce a split whose test genes are all in its train set.

Also writes ``results/splits_summary.csv`` (sizes of every split in cultures and
in designs, including the refit set), ``results/splits_sha256.json`` and
``results/dbtl_test_strata.csv`` (every test culture of every forward round, with
``novel_design`` and ``n_targets``), and prints the sha256 that is pinned in
``torchcell.tasks.pputida.SPLIT_SHA256``.

    python experiments/048-pputida-isoprenol-cgt/scripts/build_splits.py
"""

from __future__ import annotations

import json
import os
import os.path as osp

import numpy as np
import pandas as pd
from dotenv import load_dotenv

from torchcell.tasks.ecoli import write_splits
from torchcell.tasks.pputida import PPUTIDA_TASKS, build_task
from torchcell.tasks.splits import (
    TEST,
    TRAIN,
    UNUSED,
    VAL,
    assign_groups,
    holdout_groups,
)
from torchcell.tasks.task import BenchmarkTask

TASK = "pputida-isoprenol-titer-carruthers2025"
ASSEMBLY_SET = "pputida_KT2440_ASM756v2"
DATA = "torchcell/tasks/data"
SEQID_THRESHOLD = 30
DESIGN_SEEDS = range(5)
SCREEN_SEEDS = range(5)
ROUNDS = range(1, 7)

#: Share of the earlier cycles' designs that validates a forward round, and the
#: seed that chooses them. One value for every round and both variants, so a
#: round's two variants differ only in WHICH designs validate, not how many.
VAL_FRACTION = 0.2
VAL_SEED = 0

#: Share of the remaining designs that validates a leave-gene-out fold.
COMBO_VAL_FRACTION = 0.1

#: A gene gets its own leave-gene-out fold when it carries at least this many
#: combination designs. Below it a fold's test set is a handful of designs, where
#: a rank correlation is not a measurement.
MIN_COMBO_DESIGNS = 10


def results_dir() -> str:
    return osp.join(
        os.environ["EXPERIMENT_ROOT"], "048-pputida-isoprenol-cgt", "results"
    )


def design_cycle(samples: pd.DataFrame) -> np.ndarray:
    """The design within a cycle of every sample, which no split divides."""
    return np.array(
        [f"{c}@{y}" for c, y in zip(samples["construct"], samples["cycle"])], dtype=str
    )


def clusters(genes: list[str]) -> dict[str, str]:
    """Protein cluster of each gene, from ``cluster_kt2440_proteins.py``."""
    table = pd.read_csv(
        osp.join(
            results_dir(), "clusters", f"{ASSEMBLY_SET}.seqid{SEQID_THRESHOLD}.tsv"
        ),
        sep="\t",
        dtype=str,
    )
    cluster = dict(zip(table["locus_tag"], table["cluster"]))
    missing = [g for g in genes if g not in cluster]
    if missing:
        raise SystemExit(
            f"{len(missing)} cycle-0 target genes have no protein cluster "
            f"({missing[:5]}); run cluster_kt2440_proteins.py first"
        )
    return {g: cluster[g] for g in genes}


def design_random_split(samples: pd.DataFrame, seed: int) -> np.ndarray:
    """80/10/10 over constructs, every cycle in every part."""
    return assign_groups(samples["construct"].astype(str).tolist(), seed)


def dbtl_split(samples: pd.DataFrame, round_k: int, variant: str) -> np.ndarray:
    """One forward round: test is cycle ``round_k``, later cycles are unused."""
    cycle = samples["cycle"].to_numpy(dtype=np.int64)
    groups = design_cycle(samples)
    parts = np.full(len(samples), UNUSED, dtype="<U6")
    parts[cycle == round_k] = TEST
    pool = cycle < round_k
    if variant == "temporal" and round_k > 1:
        parts[pool] = TRAIN
        parts[cycle == round_k - 1] = VAL
        return parts
    held = holdout_groups(groups[pool], cycle[pool].astype(str), VAL_FRACTION, VAL_SEED)
    pool_parts = np.where(held, VAL, TRAIN)
    parts[pool] = pool_parts
    return parts


def screen_split(samples: pd.DataFrame, by: str, seed: int) -> np.ndarray:
    """80/10/10 over the cycle-0 screen, by protein cluster or by gene."""
    cycle = samples["cycle"].to_numpy(dtype=np.int64)
    inside = cycle == 0
    genes = samples["locus_tag"].astype(str).to_numpy()
    cluster_of = clusters(sorted(set(genes[inside].tolist())))
    key = [cluster_of[g] if by == "cluster" else g for g in genes[inside]]
    parts = np.full(len(samples), UNUSED, dtype="<U6")
    parts[inside] = assign_groups(key, seed)
    return parts


def combo_split(samples: pd.DataFrame, gene: str) -> np.ndarray:
    """Leave one gene out of every combination design it appears in."""
    cycle = samples["cycle"].to_numpy(dtype=np.int64)
    groups = design_cycle(samples)
    targets = [set(str(t).split("|")) for t in samples["locus_tag"]]
    carries = np.array([gene in t for t in targets])
    combination = cycle > 0
    parts = np.full(len(samples), UNUSED, dtype="<U6")
    parts[combination & carries] = TEST
    pool = (combination & ~carries) | ((cycle == 0) & ~carries)
    held = holdout_groups(
        groups[pool], cycle[pool].astype(str), COMBO_VAL_FRACTION, VAL_SEED
    )
    parts[pool] = np.where(held, VAL, TRAIN)
    return parts


def combination_design_counts(samples: pd.DataFrame) -> pd.Series:
    """Number of distinct combination designs each gene appears in."""
    combination = samples[samples["cycle"] > 0].drop_duplicates("construct")
    counts: dict[str, int] = {}
    for tags in combination["locus_tag"]:
        for gene in set(str(tags).split("|")):
            counts[gene] = counts.get(gene, 0) + 1
    return pd.Series(counts).sort_values(ascending=False)


def all_splits(task: BenchmarkTask) -> pd.DataFrame:
    """Every split of the task, one column each, in the order they are read."""
    samples = task.samples
    columns: dict[str, np.ndarray] = {}
    for seed in DESIGN_SEEDS:
        columns[f"design_random_s{seed}"] = design_random_split(samples, seed)
    for round_k in ROUNDS:
        for variant in ("temporal", "grouped"):
            columns[f"dbtl_r{round_k}_{variant}"] = dbtl_split(
                samples, round_k, variant
            )
    for seed in SCREEN_SEEDS:
        columns[f"screen_gene_similarity_s{seed}"] = screen_split(
            samples, "cluster", seed
        )
    for seed in SCREEN_SEEDS:
        columns[f"screen_random_s{seed}"] = screen_split(samples, "gene", seed)
    counts = combination_design_counts(samples)
    for gene in sorted(counts[counts >= MIN_COMBO_DESIGNS].index):
        columns[f"combo_lgo_{gene}"] = combo_split(samples, gene)
    return pd.DataFrame(columns)


def check(task: BenchmarkTask, splits: pd.DataFrame) -> None:
    """Refuse a split file that does not mean what the task card says it means.

    Raises:
        SystemExit: A design within a cycle is in two parts of one split, a
            forward round leaves a culture of its own universe unplaced or places
            a later cycle, a similarity split divides a protein cluster, or a
            leave-gene-out fold's training part carries the held-out gene.
    """
    samples = task.samples
    groups = design_cycle(samples)
    cycle = samples["cycle"].to_numpy(dtype=np.int64)
    targets = [set(str(t).split("|")) for t in samples["locus_tag"]]
    failures: list[str] = []

    for name in splits.columns:
        parts = splits[name].to_numpy(dtype=str)
        divided = (
            pd.DataFrame({"group": groups, "part": parts})
            .groupby("group")["part"]
            .nunique()
        )
        if int(divided.max()) != 1:
            failures.append(
                f"{name}: {int((divided > 1).sum())} design-in-cycle groups are "
                f"in more than one part"
            )
        if not (parts != UNUSED).any():
            failures.append(f"{name}: every sample is unused")

    for round_k in ROUNDS:
        for variant in ("temporal", "grouped"):
            name = f"dbtl_r{round_k}_{variant}"
            parts = splits[name].to_numpy(dtype=str)
            universe = cycle <= round_k
            if (parts[universe] == UNUSED).any():
                failures.append(
                    f"{name}: {int((parts[universe] == UNUSED).sum())} cultures of "
                    f"cycles 0 to {round_k} are in no part"
                )
            if not (parts[~universe] == UNUSED).all():
                failures.append(f"{name}: a culture after cycle {round_k} is in a part")
            if not (parts[cycle == round_k] == TEST).all():
                failures.append(f"{name}: a culture of cycle {round_k} is not test")
            if (parts[cycle < round_k] == TEST).any():
                failures.append(f"{name}: a culture before cycle {round_k} is test")

    cluster_of = clusters(sorted(set(samples["locus_tag"].astype(str)[cycle == 0])))
    for seed in SCREEN_SEEDS:
        name = f"screen_gene_similarity_s{seed}"
        parts = splits[name].to_numpy(dtype=str)
        inside = cycle == 0
        frame = pd.DataFrame(
            {
                "cluster": [
                    cluster_of[g] for g in samples["locus_tag"].astype(str)[inside]
                ],
                "part": parts[inside],
            }
        )
        shared = frame.groupby("cluster")["part"].nunique()
        if int(shared.max()) != 1:
            failures.append(
                f"{name}: {int((shared > 1).sum())} protein clusters are in more "
                f"than one part"
            )
        if not (parts[~inside] == UNUSED).all():
            failures.append(f"{name}: a culture outside cycle 0 is in a part")

    for name in [c for c in splits.columns if c.startswith("combo_lgo_")]:
        gene = name[len("combo_lgo_") :]
        parts = splits[name].to_numpy(dtype=str)
        carries = np.array([gene in t for t in targets])
        if (parts[carries & (cycle > 0)] != TEST).any():
            failures.append(f"{name}: a combination design with {gene} is not test")
        if (parts[carries] == TRAIN).any() or (parts[carries] == VAL).any():
            failures.append(
                f"{name}: {gene} appears in a training or validation design"
            )
        if int((parts == TEST).sum()) == 0:
            failures.append(f"{name}: the test part is empty")

    if failures:
        raise SystemExit("the splits do not hold:\n  " + "\n  ".join(failures))


def summary(task: BenchmarkTask, splits: pd.DataFrame) -> pd.DataFrame:
    """Cultures and designs in every part of every split, refit set included.

    Two different units are counted and they are named apart. A
    ``<part>_design_cycles`` count is the number of (construct, cycle) groups,
    which is the unit no split divides. The novel and repeated counts are over
    CONSTRUCTS, because what makes a test design novel is that its guide array
    was never measured, in any cycle the split fits on.
    """
    samples = task.samples
    groups = design_cycle(samples)
    rows = []
    for name in splits.columns:
        parts = splits[name].to_numpy(dtype=str)
        row: dict[str, object] = {"task": TASK, "split": name}
        for part in (TRAIN, VAL, TEST, UNUSED):
            row[f"{part}_cultures"] = int((parts == part).sum())
            row[f"{part}_design_cycles"] = int(len(set(groups[parts == part].tolist())))
        row["refit_cultures"] = int(((parts == TRAIN) | (parts == VAL)).sum())
        row["refit_design_cycles"] = int(
            len(set(groups[(parts == TRAIN) | (parts == VAL)].tolist()))
        )
        test = parts == TEST
        earlier = {
            str(c)
            for c, part in zip(samples["construct"], parts)
            if part in (TRAIN, VAL)
        }
        test_designs = {
            str(c) for c, part in zip(samples["construct"], parts) if part == TEST
        }
        row["test_constructs"] = int(len(test_designs))
        row["test_constructs_novel"] = int(len(test_designs - earlier))
        row["test_constructs_repeated"] = int(len(test_designs & earlier))
        row["test_cultures_passing_filter"] = int(
            (test & samples["passed_crispri_filter"].to_numpy(dtype=bool)).sum()
        )
        row["test_n_targets"] = ",".join(
            f"{t}:{n}"
            for t, n in sorted(samples["n_targets"][test].value_counts().items())
        )
        rows.append(row)
    return pd.DataFrame(rows)


def test_strata(task: BenchmarkTask, splits: pd.DataFrame) -> pd.DataFrame:
    """Every test culture of every forward round, with its strata.

    ``novel_design`` is false when the construct was already measured in a cycle
    the round trains on, which round 3 makes the common case: it repeats cycle
    2's designs on the repaired vector, so its headline is reproducibility rather
    than design generalization.
    """
    samples = task.samples
    rows = []
    for round_k in ROUNDS:
        for variant in ("temporal", "grouped"):
            name = f"dbtl_r{round_k}_{variant}"
            parts = splits[name].to_numpy(dtype=str)
            earlier = {
                str(c)
                for c, part in zip(samples["construct"], parts)
                if part in (TRAIN, VAL)
            }
            for index in np.flatnonzero(parts == TEST):
                sample = samples.iloc[int(index)]
                rows.append(
                    {
                        "split": name,
                        "record_index": int(sample["record_index"]),
                        "key": str(sample["key"]),
                        "construct": str(sample["construct"]),
                        "cycle": int(sample["cycle"]),
                        "n_targets": int(sample["n_targets"]),
                        "passed_crispri_filter": bool(sample["passed_crispri_filter"]),
                        "novel_design": str(sample["construct"]) not in earlier,
                        "titer": float(sample["titer"]),
                    }
                )
    return pd.DataFrame(rows)


def main() -> None:
    """Build the task, write its split file, its summary and its sha256."""
    load_dotenv(".env")
    out = results_dir()
    os.makedirs(out, exist_ok=True)
    task = build_task(TASK)
    print(f"{len(task)} benchmark samples, {len(task.excluded)} records set aside")
    splits = all_splits(task)
    check(task, splits)
    digest = write_splits(osp.join(DATA, f"{TASK}.splits.csv.gz"), task, splits)
    summary(task, splits).to_csv(osp.join(out, "splits_summary.csv"), index=False)
    test_strata(task, splits).to_csv(osp.join(out, "dbtl_test_strata.csv"), index=False)
    counts = combination_design_counts(task.samples)
    counts.to_csv(osp.join(out, "combination_design_counts.csv"), header=["designs"])
    with open(osp.join(out, "splits_sha256.json"), "w", encoding="utf-8") as handle:
        json.dump({TASK: digest}, handle, indent=2)
        handle.write("\n")
    print(f"{len(splits.columns)} splits")
    print(f'    "{TASK}": "{digest}",')
    print(f"results -> {out}")
    print(PPUTIDA_TASKS[TASK].title)


if __name__ == "__main__":
    main()
