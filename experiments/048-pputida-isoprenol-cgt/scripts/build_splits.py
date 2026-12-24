# experiments/048-pputida-isoprenol-cgt/scripts/build_splits.py
# [[experiments.048-pputida-isoprenol-cgt.scripts.build_splits]]
# https://github.com/Mjvolk3/torchcell/tree/main/experiments/048-pputida-isoprenol-cgt/scripts/build_splits
"""Build the pinned split file of the P. putida isoprenol titer task.

Writes ``torchcell/tasks/data/pputida-isoprenol-titer-carruthers2025.splits.csv.gz``:
one row per benchmark sample (one released CRISPRi culture), one column per
split, each cell ``train``, ``val``, ``test`` or ``unused``. The unit that never
straddles a split is the DESIGN WITHIN A CYCLE: every culture of one construct in
one cycle is in one part.

EVERY FAMILY IS BUILT TWICE, AND THE SUFFIX SAYS WHICH DATA IT IS OVER.

``<name>``
    All campaign cultures. These are the splits the task has always shipped and
    their membership is unchanged by this revision.

``<name>_qc``
    The same family over the strains the authors' proteomics filter keeps. A
    culture whose ``passed_crispri_filter`` is false is ``unused`` in every part
    of a ``_qc`` split, and the family's membership rule is recomputed on the
    passing subset rather than inherited.

Both flavors ship because they answer different questions and the paper asks
both. The filter is the authors', stated in Methods under Multiguide CRISPRi
validation: "we discarded strains with dCas9 expression below 25% of the control
in any of the replicates... Strains were discarded if any individual POI level
was above 50% that of the control in any of the replicates... This proteomics
filter was applied to the data collected in each DBTL cycle." A strain that fails
it is one whose intended knockdown did not happen, so under ``_qc`` a titer is a
reading of the genotype the split names. But the same paper reports its own
analysis unfiltered, "Data used to train the active learning model was filtered
according to the method above; however, no data was excluded in our analysis", so
the unfiltered flavor is what reproduces the published figures. The filter removes
more than half the campaign (642 of 1,416 cultures pass), which is why neither
flavor can stand in for the other and why a result names the split it used.

THE FIVE FAMILIES, AND WHAT EACH ASKS.

``design_random_s0`` to ``design_random_s4`` (and ``_qc``)
    All eligible cultures, 80/10/10 by CONSTRUCT, every cycle in every part.
    The in-distribution ceiling every other split is read against. The group is
    the construct across all its cycles, which is stricter than the design within
    a cycle: a construct re-measured after the vector repair would otherwise put
    the same guide array in train and in test.

``dbtl_r1_temporal`` to ``dbtl_r6_temporal``, the ``_grouped`` twins (and ``_qc``)
    The forward rounds. Test is every eligible culture of cycle *k*; train and
    validation are everything eligible measured before it; the cycles after *k*
    are ``unused``, because they are data the lab did not have. ``_temporal``
    validates on cycle *k - 1*, so selection faces the same one-cycle
    extrapolation the test does; ``_grouped`` validates on a fifth of the designs
    of every earlier cycle, dealt within each cycle. Round 1 has no earlier cycle
    to validate on, so its temporal variant validates on a fifth of the cycle-0
    designs, which is the same rule its grouped twin uses and is recorded as such.

``dbtl_r1_cv1`` to ``dbtl_r6_cv5`` (and ``_qc``)
    The collaborators' own protocol: a forward round scored by cross-validation,
    stated in Methods under Machine learning. "We first tested models using
    5-fold cross-validation to evaluate predictive performance. During
    cross-validation, we randomly split the data, ensuring that replicates from
    the same strain were all included in the same split. Finally, we trained a
    model on the full dataset to make recommendations."

    Test is the eligible cultures of cycle *k*, the pool is the eligible cultures
    of the cycles before it, and ``dbtl_r<k>_cv<j>`` validates on the pool's fold
    *j* and trains on the other four. The five folds of one round therefore hold
    the SAME ``train_and_val`` rows, which is what makes the one final fit of the
    paper's last sentence a single model rather than five, and is what
    :meth:`torchcell.tasks.task.BenchmarkTask.cv_folds` checks before it returns a
    family.

    The group dealt whole is the CONSTRUCT ACROSS CYCLES, the group
    ``design_random_split`` uses and one step stricter than the paper's "same
    strain": a construct re-measured on the repaired vector would otherwise put
    one guide array in two folds. Dealing runs within each cycle, so every fold
    sees every earlier cycle.

    FOLD 1 COINCIDES WITH THE ``_grouped`` TWIN ON THE EARLY ROUNDS, and the file
    therefore holds columns that are equal to each other. ``_grouped`` holds out
    :data:`VAL_FRACTION` of the design-cycle groups under :data:`VAL_SEED`, and
    fold 1 holds out a fifth of the construct groups under :data:`CV_SEED`; where
    no construct of the pool spans two cycles the two groupings are the same
    groups and the two deals are the same deal. That is true of
    ``dbtl_r1_cv1``, ``dbtl_r2_cv1``, ``dbtl_r1_cv1_qc``, ``dbtl_r2_cv1_qc`` and
    ``dbtl_r3_cv1_qc``, each equal to its ``_grouped`` twin, and of
    ``dbtl_r1_temporal`` and ``dbtl_r1_grouped``, which the task already shipped
    equal because round 1 has no earlier cycle. From round 4 unfiltered and round
    4 ``_qc`` on, constructs repeat across cycles and the columns diverge. The
    duplicates are left as they fall rather than perturbed with a different seed:
    the equality is a fact about the two definitions on this campaign, and a seed
    chosen to hide it would be arbitrary.

``screen_gene_similarity_s0`` to ``_s4``, and ``screen_random_s0`` to ``_s4``
    The cycle-0 screen alone: 121 single-target knockdowns over 121 genes,
    80/10/10 by whole MMseqs2 cluster at 30% identity, against the control that
    splits the same genes at random. Everything outside cycle 0 is ``unused``.
    The only family that asks whether a model places an UNSEEN gene.

``combo_lgo_<gene>`` (and ``_qc``)
    One fold per gene carrying :data:`MIN_COMBO_DESIGNS` or more eligible
    combination design-cycles. Test is every eligible culture of every
    combination design containing that gene; train and validation are the other
    eligible combination designs plus the eligible cycle-0 singles, with that
    gene's OWN single knockdown held out, so the model has never seen the gene
    perturbed. The held-out single is ``unused``.

WHAT THE FILTER COSTS, MEASURED HERE AND PRINTED BY THIS SCRIPT. 642 of the 1,416
cultures pass and 208 of the 465 design-cycles do; per cycle 0 to 6 the passing
designs are 68, 29, 12, 20, 22, 42 and 15, so a ``_qc`` round tests between 12
designs (round 2) and 42 (round 5). Two families are thinner in the ``_qc``
flavor than in the unfiltered one:

- ``combo_lgo_<gene>_qc`` runs over 11 genes, not 16. PP_1506, PP_1769, PP_4120,
  PP_4191 and PP_4192 carry ten or more combination design-cycles unfiltered but
  fewer than ten passing ones, so they get no ``_qc`` fold. Their unfiltered
  folds are unaffected.
- ``screen_gene_similarity_s*_qc`` and ``screen_random_s*_qc`` are NOT SHIPPED.
  The cycle-0 screen is 121 single-gene designs, of which 68 pass, and an
  80/10/10 over them leaves a test part of 5 to 7 designs depending on the seed,
  against the :data:`MIN_TEST_DESIGNS` floor of 10. :func:`drop_thin` removes
  them and prints each one's count, and :func:`check` then holds every column
  that does ship to that floor. A rank correlation over six designs is not a
  measurement, so the gene-generalization question has no filtered flavor; it is
  asked only by the ten unfiltered screen splits, over cultures that include
  strains whose knockdown is unproven.

WHY THE GENE SPLITS ARE NOT PAIRED WITH THE ROUNDS. Measured here and printed by
``campaign_cycle_audit.py``: rounds 1 to 6 introduce no gene that cycle 0 did not
screen alone, so a round cannot ask a gene-generalization question. Pairing the
two would produce a split whose test genes are all in its train set.

Also writes ``results/splits_summary.csv`` (the inventory: every split, its
flavor, its family, its round, and its sizes in cultures and in design-cycles,
the final-fit set included), ``results/splits_sha256.json`` and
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
from torchcell.tasks.pputida import PPUTIDA_TASKS, SPLITS_REVISION, build_task
from torchcell.tasks.splits import (
    CV_FOLDS,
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

#: The two flavors every family is built in. The empty suffix is over all
#: campaign cultures and names the splits the task already shipped; ``_qc`` is
#: the same family over the strains the proteomics filter keeps.
#: :func:`eligible` turns a suffix into the mask it is over, so the flavor is
#: read in exactly one place and a family is written once.
FLAVORS = ("", "_qc")

#: Share of the earlier cycles' designs that validates a forward round, and the
#: seed that chooses them. One value for every round and both variants, so a
#: round's two variants differ only in WHICH designs validate, not how many.
VAL_FRACTION = 0.2
VAL_SEED = 0

#: Seed of the cross-validation dealing. Fold *j* is dealt under
#: ``CV_SEED + j - 1``, so the whole family is reproduced from this one number.
CV_SEED = 0

#: Share of the remaining designs that validates a leave-gene-out fold.
COMBO_VAL_FRACTION = 0.1

#: A gene gets its own leave-gene-out fold when it carries at least this many
#: eligible combination design-cycles. Below it a fold's test set is a handful of
#: designs, where a rank correlation is not a measurement.
MIN_COMBO_DESIGNS = 10

#: The smallest test part, in design-cycles, that is worth shipping as a split.
#: :func:`drop_thin` removes a ``_qc`` column under it and :func:`check` holds
#: every column that ships to it, so a family the filter has thinned past the
#: point of measurement is named and dropped instead of shipping a correlation
#: over a handful of designs. It is :data:`MIN_COMBO_DESIGNS` by the same
#: argument, applied to every family rather than one.
MIN_TEST_DESIGNS = 10


def results_dir() -> str:
    return osp.join(
        os.environ["EXPERIMENT_ROOT"], "048-pputida-isoprenol-cgt", "results"
    )


def design_cycle(samples: pd.DataFrame) -> np.ndarray:
    """The design within a cycle of every sample, which no split divides."""
    return np.array(
        [f"{c}@{y}" for c, y in zip(samples["construct"], samples["cycle"])], dtype=str
    )


def eligible(samples: pd.DataFrame, flavor: str) -> np.ndarray:
    """The cultures a flavor places in a part; the rest are ``unused``.

    Args:
        samples: The task's benchmark samples.
        flavor: A member of :data:`FLAVORS`.

    Returns:
        A mask over the samples: every culture for the unfiltered flavor, and the
        cultures whose ``passed_crispri_filter`` is true for ``_qc``.

    Raises:
        ValueError: ``flavor`` is not one of :data:`FLAVORS`.
    """
    if flavor not in FLAVORS:
        raise ValueError(f"no flavor {flavor!r}; the flavors are {FLAVORS}")
    if flavor == "":
        return np.ones(len(samples), dtype=bool)
    return samples["passed_crispri_filter"].to_numpy(dtype=bool)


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


def design_random_split(
    samples: pd.DataFrame, seed: int, keep: np.ndarray
) -> np.ndarray:
    """80/10/10 over the eligible cultures' constructs, every cycle in every part."""
    parts = np.full(len(samples), UNUSED, dtype="<U6")
    parts[keep] = assign_groups(samples["construct"].astype(str).to_numpy()[keep], seed)
    return parts


def dbtl_split(
    samples: pd.DataFrame, round_k: int, variant: str, keep: np.ndarray
) -> np.ndarray:
    """One forward round: test is eligible cycle ``round_k``, later cycles unused."""
    cycle = samples["cycle"].to_numpy(dtype=np.int64)
    groups = design_cycle(samples)
    parts = np.full(len(samples), UNUSED, dtype="<U6")
    parts[keep & (cycle == round_k)] = TEST
    pool = keep & (cycle < round_k)
    if variant == "temporal" and round_k > 1:
        parts[pool] = TRAIN
        parts[keep & (cycle == round_k - 1)] = VAL
        return parts
    held = holdout_groups(groups[pool], cycle[pool].astype(str), VAL_FRACTION, VAL_SEED)
    parts[pool] = np.where(held, VAL, TRAIN)
    return parts


def deal_folds(groups: np.ndarray, strata: np.ndarray) -> np.ndarray:
    """Deal members into :data:`CV_FOLDS` folds, whole groups, within each stratum.

    Built out of :func:`torchcell.tasks.splits.holdout_groups`, so the
    randomization is the one every other split of the task uses rather than a
    second one: fold 0 is a fifth of every stratum, fold 1 a quarter of what is
    left of every stratum, fold 2 a third, fold 3 a half, and fold 4 the
    remainder. A held group leaves the remainder with all of its members, so no
    group reaches two folds.

    THE FOLDS ARE NOT EQUAL IN SIZE, AND THE IMBALANCE RUNS ONE WAY. Two
    mechanisms, both inflating the earlier folds at the expense of the later.
    ``holdout_groups`` overshoots a stratum's share by up to one group, and it
    holds a group in EVERY stratum it appears in, including strata it has not
    dealt yet, so a construct measured in two cycles is taken whole by the first
    cycle that reaches it and its later design-cycles never count against their
    own cycle's share. The second mechanism dominates, so the spread grows with
    how often the campaign repeated a construct across cycles. Measured, in
    design-cycles per fold:

    - round 1 unfiltered 24, 24, 25, 24, 24 of 121 (even would be 24.2),
    - round 4 unfiltered 77, 70, 56, 46, 42 of 291 (even 58.2),
    - round 6 unfiltered 103, 91, 78, 71, 63 of 406 (even 81.2),
    - round 6 ``_qc`` 46, 42, 38, 35, 32 of 193 (even 38.6).

    So the first fold of round 4 unfiltered is 1.8 times the last. The
    cross-validation contract is unaffected (the folds partition the pool, the
    five share one ``train_and_val``, and no construct is in two of them), but a
    mean over the five folds is not a mean over equal parts, and a per-fold score
    is read with that fold's own size beside it, which
    ``results/splits_summary.csv`` carries. Evening the folds out would mean
    counting a group's members across strata before taking it, which is a
    different dealing rule than the one the rest of the task's splits use.

    Args:
        groups: The group of each member, one entry per member.
        strata: The stratum of each member, aligned with ``groups``.

    Returns:
        The fold index of each member, 0 to ``CV_FOLDS - 1``.
    """
    fold = np.full(len(groups), CV_FOLDS - 1, dtype=np.int64)
    remaining = np.ones(len(groups), dtype=bool)
    for index in range(CV_FOLDS - 1):
        held = holdout_groups(
            groups[remaining],
            strata[remaining],
            1.0 / (CV_FOLDS - index),
            CV_SEED + index,
        )
        taken = np.flatnonzero(remaining)[held]
        fold[taken] = index
        remaining[taken] = False
    return fold


def dbtl_cv_splits(
    samples: pd.DataFrame, round_k: int, keep: np.ndarray, flavor: str
) -> dict[str, np.ndarray]:
    """The five cross-validation folds of one forward round, one flavor.

    Test is the eligible cultures of cycle ``round_k`` in all five, and the pool
    is the eligible cultures of the earlier cycles in all five, so the folds share
    one ``train_and_val`` set and differ only in which fifth of it validates. The
    group dealt whole is the construct across cycles; the stratum is the cycle, so
    every fold spans every earlier cycle.
    """
    cycle = samples["cycle"].to_numpy(dtype=np.int64)
    constructs = samples["construct"].astype(str).to_numpy()
    pool = keep & (cycle < round_k)
    test = keep & (cycle == round_k)
    fold = deal_folds(constructs[pool], cycle[pool].astype(str))
    columns: dict[str, np.ndarray] = {}
    for index in range(CV_FOLDS):
        parts = np.full(len(samples), UNUSED, dtype="<U6")
        parts[pool] = np.where(fold == index, VAL, TRAIN)
        parts[test] = TEST
        columns[f"dbtl_r{round_k}_cv{index + 1}{flavor}"] = parts
    return columns


def screen_split(
    samples: pd.DataFrame, by: str, seed: int, keep: np.ndarray
) -> np.ndarray:
    """80/10/10 over the eligible cycle-0 screen, by protein cluster or by gene."""
    cycle = samples["cycle"].to_numpy(dtype=np.int64)
    inside = keep & (cycle == 0)
    genes = samples["locus_tag"].astype(str).to_numpy()
    cluster_of = clusters(sorted(set(genes[inside].tolist())))
    key = [cluster_of[g] if by == "cluster" else g for g in genes[inside]]
    parts = np.full(len(samples), UNUSED, dtype="<U6")
    parts[inside] = assign_groups(key, seed)
    return parts


def combo_split(samples: pd.DataFrame, gene: str, keep: np.ndarray) -> np.ndarray:
    """Leave one gene out of every eligible combination design it appears in."""
    cycle = samples["cycle"].to_numpy(dtype=np.int64)
    groups = design_cycle(samples)
    targets = [set(str(t).split("|")) for t in samples["locus_tag"]]
    carries = np.array([gene in t for t in targets])
    parts = np.full(len(samples), UNUSED, dtype="<U6")
    parts[keep & carries & (cycle > 0)] = TEST
    pool = keep & ~carries
    held = holdout_groups(
        groups[pool], cycle[pool].astype(str), COMBO_VAL_FRACTION, VAL_SEED
    )
    parts[pool] = np.where(held, VAL, TRAIN)
    return parts


def combination_design_counts(samples: pd.DataFrame, keep: np.ndarray) -> pd.Series:
    """Distinct eligible combination design-cycles each gene appears in.

    Counted over design-cycles, which is the unit a fold's test part is measured
    in. On the unfiltered flavor the construct unit and the design-cycle unit
    select the same 16 genes, so this one rule reproduces the family the task
    already ships and recomputes it honestly under ``_qc``, where a design whose
    cultures all failed the filter contributes no test sample.
    """
    combination = samples[keep & (samples["cycle"] > 0)]
    combination = combination.drop_duplicates(["construct", "cycle"])
    counts: dict[str, int] = {}
    for tags in combination["locus_tag"]:
        for gene in set(str(tags).split("|")):
            counts[gene] = counts.get(gene, 0) + 1
    return pd.Series(counts).sort_values(ascending=False)


def all_splits(task: BenchmarkTask) -> pd.DataFrame:
    """Every candidate split, one column each, both flavors, in reading order.

    The unfiltered flavor of every family comes first and holds the splits the
    task already ships, then the ``_qc`` flavor of the same families in the same
    order. A column here is a candidate: :func:`drop_thin` decides which ship.
    """
    samples = task.samples
    columns: dict[str, np.ndarray] = {}
    for flavor in FLAVORS:
        keep = eligible(samples, flavor)
        for seed in DESIGN_SEEDS:
            columns[f"design_random_s{seed}{flavor}"] = design_random_split(
                samples, seed, keep
            )
        for round_k in ROUNDS:
            for variant in ("temporal", "grouped"):
                columns[f"dbtl_r{round_k}_{variant}{flavor}"] = dbtl_split(
                    samples, round_k, variant, keep
                )
        for round_k in ROUNDS:
            columns.update(dbtl_cv_splits(samples, round_k, keep, flavor))
        for seed in SCREEN_SEEDS:
            columns[f"screen_gene_similarity_s{seed}{flavor}"] = screen_split(
                samples, "cluster", seed, keep
            )
        for seed in SCREEN_SEEDS:
            columns[f"screen_random_s{seed}{flavor}"] = screen_split(
                samples, "gene", seed, keep
            )
        counts = combination_design_counts(samples, keep)
        for gene in sorted(counts[counts >= MIN_COMBO_DESIGNS].index):
            columns[f"combo_lgo_{gene}{flavor}"] = combo_split(samples, gene, keep)
    return pd.DataFrame(columns)


def drop_thin(
    task: BenchmarkTask, splits: pd.DataFrame
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Remove ``_qc`` columns whose test part is under :data:`MIN_TEST_DESIGNS`.

    Only the ``_qc`` flavor is dropped here. An unfiltered column under the floor
    would mean the task's own long-standing splits no longer measure anything,
    which is not something to absorb quietly, so :func:`check` fails the build on
    it instead.

    Returns:
        The columns that ship, and the dropped names with their test
        design-cycle counts.
    """
    groups = design_cycle(task.samples)
    dropped: dict[str, int] = {}
    for name in splits.columns:
        if not str(name).endswith("_qc"):
            continue
        parts = splits[name].to_numpy(dtype=str)
        tested = len(set(groups[parts == TEST].tolist()))
        if tested < MIN_TEST_DESIGNS:
            dropped[str(name)] = tested
    return splits.drop(columns=list(dropped)), dropped


def check(task: BenchmarkTask, splits: pd.DataFrame) -> None:
    """Refuse a split file that does not mean what the task card says it means.

    Held of EVERY column: no design within a cycle is in two parts; at least one
    sample is placed; the test part holds at least :data:`MIN_TEST_DESIGNS`
    design-cycles.

    Held of every ``_qc`` column: no culture that fails the proteomics filter is
    in any part.

    Held of a forward round: every eligible culture of cycles 0 to *k* is placed,
    no culture after *k* is, and test is exactly the eligible cultures of cycle
    *k*.

    Held of a cross-validation family: the five folds hold ONE ``train_and_val``
    set, that set is exactly the eligible pool, the five validation parts are
    disjoint and their union is that pool, no construct reaches two folds, no
    fold's validation part is empty, and every test culture is eligible.

    Held of a similarity split: no protein cluster is in two parts and nothing
    outside cycle 0 is placed.

    Held of a leave-gene-out fold: its training and validation parts do not carry
    the held-out gene, and its test part is not empty.

    Raises:
        SystemExit: Any of the above fails; the message lists every failure.
    """
    samples = task.samples
    groups = design_cycle(samples)
    cycle = samples["cycle"].to_numpy(dtype=np.int64)
    constructs = samples["construct"].astype(str).to_numpy()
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
        tested = len(set(groups[parts == TEST].tolist()))
        if tested < MIN_TEST_DESIGNS:
            failures.append(
                f"{name}: the test part is {tested} design-cycles, under the "
                f"{MIN_TEST_DESIGNS} this build ships"
            )

    qc = eligible(samples, "_qc")
    for name in [c for c in splits.columns if str(c).endswith("_qc")]:
        parts = splits[name].to_numpy(dtype=str)
        if (parts[~qc] != UNUSED).any():
            failures.append(
                f"{name}: {int((parts[~qc] != UNUSED).sum())} cultures that fail "
                f"the proteomics filter are in a part"
            )

    for flavor in FLAVORS:
        keep = eligible(samples, flavor)
        for round_k in ROUNDS:
            for variant in ("temporal", "grouped"):
                name = f"dbtl_r{round_k}_{variant}{flavor}"
                if name not in splits.columns:
                    continue
                parts = splits[name].to_numpy(dtype=str)
                universe = keep & (cycle <= round_k)
                if (parts[universe] == UNUSED).any():
                    failures.append(
                        f"{name}: {int((parts[universe] == UNUSED).sum())} eligible "
                        f"cultures of cycles 0 to {round_k} are in no part"
                    )
                if not (parts[cycle > round_k] == UNUSED).all():
                    failures.append(
                        f"{name}: a culture after cycle {round_k} is in a part"
                    )
                if not (parts[keep & (cycle == round_k)] == TEST).all():
                    failures.append(
                        f"{name}: an eligible culture of cycle {round_k} is not test"
                    )
                if (parts[cycle != round_k] == TEST).any():
                    failures.append(
                        f"{name}: a culture outside cycle {round_k} is test"
                    )
            failures.extend(
                cv_failures(
                    splits,
                    f"dbtl_r{round_k}_cv",
                    flavor,
                    keep,
                    cycle,
                    constructs,
                    round_k,
                )
            )

    for flavor in FLAVORS:
        names = [f"screen_gene_similarity_s{s}{flavor}" for s in SCREEN_SEEDS]
        if not any(name in splits.columns for name in names):
            continue
        keep = eligible(samples, flavor)
        inside = keep & (cycle == 0)
        cluster_of = clusters(sorted(set(samples["locus_tag"].astype(str)[inside])))
        for name in names:
            if name not in splits.columns:
                continue
            parts = splits[name].to_numpy(dtype=str)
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
                failures.append(
                    f"{name}: a culture outside the eligible cycle 0 is in a part"
                )

    for name in [c for c in splits.columns if str(c).startswith("combo_lgo_")]:
        bare = str(name)[len("combo_lgo_") :]
        flavor = "_qc" if bare.endswith("_qc") else ""
        gene = bare[: -len("_qc")] if flavor else bare
        keep = eligible(samples, flavor)
        parts = splits[name].to_numpy(dtype=str)
        carries = np.array([gene in t for t in targets])
        if (parts[keep & carries & (cycle > 0)] != TEST).any():
            failures.append(
                f"{name}: an eligible combination design with {gene} is not test"
            )
        if (parts[carries] == TRAIN).any() or (parts[carries] == VAL).any():
            failures.append(
                f"{name}: {gene} appears in a training or validation design"
            )
        if int((parts == TEST).sum()) == 0:
            failures.append(f"{name}: the test part is empty")

    if failures:
        raise SystemExit("the splits do not hold:\n  " + "\n  ".join(failures))


def cv_failures(
    splits: pd.DataFrame,
    base: str,
    flavor: str,
    keep: np.ndarray,
    cycle: np.ndarray,
    constructs: np.ndarray,
    round_k: int,
) -> list[str]:
    """Everything one cross-validation family has to hold, as failure messages.

    The equality that matters most is the first one. ``split.train_and_val`` is
    the set a final fit reads, and the protocol selects over five folds and then
    fits ONE model, so if the five folds disagreed about that set there would be
    five different final fits and no single model to report.
    """
    names = [f"{base}{fold}{flavor}" for fold in range(1, CV_FOLDS + 1)]
    if any(name not in splits.columns for name in names):
        return []
    columns = {name: splits[name].to_numpy(dtype=str) for name in names}
    pool = frozenset(np.flatnonzero(keep & (cycle < round_k)).tolist())
    wanted_test = frozenset(np.flatnonzero(keep & (cycle == round_k)).tolist())
    failures: list[str] = []

    fits = {
        name: frozenset(np.flatnonzero((parts == TRAIN) | (parts == VAL)).tolist())
        for name, parts in columns.items()
    }
    if len(set(fits.values())) != 1:
        failures.append(
            f"{base}*{flavor}: the {CV_FOLDS} folds hold {len(set(fits.values()))} "
            f"different train_and_val sets, so one final fit cannot stand for all"
        )
    for name, fit in fits.items():
        if fit != pool:
            failures.append(
                f"{name}: train and val together are {len(fit)} cultures, not the "
                f"{len(pool)} eligible cultures of the cycles under {round_k}"
            )

    validations = [
        frozenset(np.flatnonzero(parts == VAL).tolist()) for parts in columns.values()
    ]
    placed = sum(len(part) for part in validations)
    union: frozenset[int] = frozenset().union(*validations)
    if placed != len(union):
        failures.append(
            f"{base}*{flavor}: the {CV_FOLDS} validation parts hold {placed} "
            f"cultures over {len(union)} distinct ones, so they overlap"
        )
    if union != pool:
        failures.append(
            f"{base}*{flavor}: the validation parts cover {len(union)} cultures, "
            f"not the {len(pool)} of the pool"
        )

    folds_of: dict[str, set[int]] = {}
    for index, part in enumerate(validations):
        if not part:
            failures.append(f"{names[index]}: the validation part is empty")
        for row in part:
            folds_of.setdefault(constructs[row], set()).add(index)
    straddling = sorted(name for name, folds in folds_of.items() if len(folds) > 1)
    if straddling:
        failures.append(
            f"{base}*{flavor}: {len(straddling)} constructs are in two folds "
            f"({straddling[:5]})"
        )

    for name, parts in columns.items():
        tested = frozenset(np.flatnonzero(parts == TEST).tolist())
        if tested != wanted_test:
            failures.append(
                f"{name}: the test part is {len(tested)} cultures, not the "
                f"{len(wanted_test)} eligible cultures of cycle {round_k}"
            )
        if not keep[parts == TEST].all():
            failures.append(f"{name}: a test culture is not eligible for this flavor")
    return failures


def family_of(name: str) -> str:
    """The family a split name belongs to, which groups the inventory table."""
    bare = name[: -len("_qc")] if name.endswith("_qc") else name
    if bare.startswith("design_random_s"):
        return "design_random"
    if bare.startswith("combo_lgo_"):
        return "combo_lgo"
    if bare.startswith("screen_gene_similarity_s"):
        return "screen_gene_similarity"
    if bare.startswith("screen_random_s"):
        return "screen_random"
    for suffix in ("temporal", "grouped"):
        if bare.endswith(f"_{suffix}"):
            return f"dbtl_{suffix}"
    if "_cv" in bare:
        return "dbtl_cv"
    raise ValueError(f"{name!r} belongs to no family of this build")


def round_of(name: str) -> int:
    """The forward round of a split name, or 0 when it names no round.

    The rounds are 1 to 6, so 0 is unambiguous: a ``design_random``,
    ``screen_*`` or ``combo_lgo`` split tests no single cycle.
    """
    if not name.startswith("dbtl_r"):
        return 0
    return int(name[len("dbtl_r")])


def summary(task: BenchmarkTask, splits: pd.DataFrame) -> pd.DataFrame:
    """The inventory: every split, its flavor and its sizes in both units.

    Two different units are counted and they are named apart. A
    ``<part>_design_cycles`` count is the number of (construct, cycle) groups,
    which is the unit no split divides. The novel and repeated counts are over
    CONSTRUCTS, because what makes a test design novel is that its guide array
    was never measured, in any cycle the split fits on.

    ``family``, ``flavor`` and ``round`` are carried so the table groups without
    parsing the names again, and ``splits_revision`` because a split name is only
    half of what identifies a result. ``final_fit_cultures`` and
    ``final_fit_design_cycles`` size ``split.train_and_val``, the rows the one
    reported fit reads; they are equal across the five folds of a
    cross-validation family by construction, which :func:`cv_failures` proves.
    """
    samples = task.samples
    groups = design_cycle(samples)
    rows = []
    for name in splits.columns:
        parts = splits[name].to_numpy(dtype=str)
        row: dict[str, object] = {
            "task": TASK,
            "splits_revision": SPLITS_REVISION,
            "family": family_of(str(name)),
            "flavor": "qc_filtered" if str(name).endswith("_qc") else "unfiltered",
            "round": round_of(str(name)),
            "split": name,
        }
        for part in (TRAIN, VAL, TEST, UNUSED):
            row[f"{part}_cultures"] = int((parts == part).sum())
            row[f"{part}_design_cycles"] = int(len(set(groups[parts == part].tolist())))
        fit = (parts == TRAIN) | (parts == VAL)
        row["final_fit_cultures"] = int(fit.sum())
        row["final_fit_design_cycles"] = int(len(set(groups[fit].tolist())))
        row["refit_cultures"] = row["final_fit_cultures"]
        row["refit_design_cycles"] = row["final_fit_design_cycles"]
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
    for flavor in FLAVORS:
        for round_k in ROUNDS:
            for variant in ("temporal", "grouped"):
                name = f"dbtl_r{round_k}_{variant}{flavor}"
                if name not in splits.columns:
                    continue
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
                            "passed_crispri_filter": bool(
                                sample["passed_crispri_filter"]
                            ),
                            "novel_design": str(sample["construct"]) not in earlier,
                            "titer": float(sample["titer"]),
                        }
                    )
    return pd.DataFrame(rows)


def main() -> None:
    """Build the task, write its split file, its inventory and its sha256."""
    load_dotenv(".env")
    out = results_dir()
    os.makedirs(out, exist_ok=True)
    task = build_task(TASK)
    print(f"{len(task)} benchmark samples, {len(task.excluded)} records set aside")
    candidates = all_splits(task)
    splits, dropped = drop_thin(task, candidates)
    check(task, splits)
    digest = write_splits(osp.join(DATA, f"{TASK}.splits.csv.gz"), task, splits)
    summary(task, splits).to_csv(osp.join(out, "splits_summary.csv"), index=False)
    test_strata(task, splits).to_csv(osp.join(out, "dbtl_test_strata.csv"), index=False)
    counts = combination_design_counts(task.samples, eligible(task.samples, ""))
    counts.to_csv(osp.join(out, "combination_design_counts.csv"), header=["designs"])
    with open(osp.join(out, "splits_sha256.json"), "w", encoding="utf-8") as handle:
        json.dump({TASK: digest}, handle, indent=2)
        handle.write("\n")

    keep = eligible(task.samples, "_qc")
    designs = task.samples.drop_duplicates(["construct", "cycle"])
    print(
        f"{int(keep.sum())} of {len(task)} cultures and "
        f"{int(designs['passed_crispri_filter'].sum())} of {len(designs)} "
        f"design-cycles pass the proteomics filter"
    )
    print(f"revision {SPLITS_REVISION}, {len(splits.columns)} splits")
    inventory = pd.DataFrame(
        {
            "family": [family_of(str(c)) for c in splits.columns],
            "flavor": [
                "qc_filtered" if str(c).endswith("_qc") else "unfiltered"
                for c in splits.columns
            ],
        }
    )
    for (family, flavor), size in inventory.value_counts().sort_index().items():
        print(f"    {family} [{flavor}]: {size}")
    if dropped:
        print(
            f"{len(dropped)} candidates dropped under {MIN_TEST_DESIGNS} test designs"
        )
        for name, tested in sorted(dropped.items()):
            print(f"    {name}: {tested} test design-cycles")
    print(f'    "{TASK}": "{digest}",')
    print(f"results -> {out}")
    print(PPUTIDA_TASKS[TASK].title)


if __name__ == "__main__":
    main()
