# experiments/048-pputida-isoprenol-cgt/scripts/build_splits.py
# [[experiments.048-pputida-isoprenol-cgt.scripts.build_splits]]
# https://github.com/Mjvolk3/torchcell/tree/main/experiments/048-pputida-isoprenol-cgt/scripts/build_splits
"""Build the pinned split file of the P. putida isoprenol titer task.

Writes ``torchcell/tasks/data/pputida-isoprenol-titer-carruthers2025.splits.csv.gz``:
one row per benchmark sample (one released CRISPRi culture), one column per
split, each cell ``train``, ``val``, ``test`` or ``unused``. The unit that never
straddles a split is the DESIGN WITHIN A CYCLE: every culture of one construct in
one cycle is in one part.

THE RECOMMENDED SET IS THREE QUESTIONS, EACH POSED THE SAME WAY. Every one of
them holds out a test set, deals the rest into five cross-validation folds, and
ships in two flavors. A model is selected over the five folds, fit once on
``split.train_and_val``, and evaluated once on ``split.unlock_test(...)``.

The form comes from the campaign itself, stated in Methods under Machine
learning: "We first tested models using 5-fold cross-validation to evaluate
predictive performance. During cross-validation, we randomly split the data,
ensuring that replicates from the same strain were all included in the same
split. Finally, we trained a model on the full dataset to make recommendations."
Every fold here is GROUPED BY STRAIN, which is that sentence's requirement taken
one step further: the group is the construct across ALL its cycles, so neither
the replicates of one culture nor a design re-measured on the repaired vector can
straddle train and validation. Every fold is also STRATIFIED BY CYCLE, so each
fold holds a fifth of each cycle in the pool rather than landing in one of them.

``dbtl_r1_cv1`` to ``dbtl_r6_cv5`` -- can the next round be predicted?
    Test is cycle *k*. The pool is cycles 0 to *k - 1*, and the cycles after *k*
    are ``unused``, because they are data the lab did not have at that point.
    This is the campaign's forward question, asked six times.

``gene_similarity_cv1`` to ``gene_similarity_cv5`` -- can an unseen gene be placed?
    Test is every design-cycle, in any cycle, that knocks down a gene of a
    held-out protein cluster, so no design the model fits on contains any gene
    similar to a test gene. The clusters are MMseqs2 at 30% identity over the
    campaign's 121 target genes, which fall into 106 clusters. The held-out set
    is :data:`GENE_SIMILARITY_SEED` of a seeded cluster permutation, grown until
    it tests at least :data:`MIN_TEST_SHARE` of the design-cycles, and the seed
    is the one whose unfiltered test share lands closest to
    :data:`TARGET_TEST_SHARE`.

``random_cv1`` to ``random_cv5`` -- the in-distribution ceiling.
    Test is a fifth of the strains, held out whole and stratified by cycle. The
    order of the cycles is ignored on purpose: this is the easiest question the
    data supports and the number every other split is read against.

THE TWO FLAVORS. A split without a suffix is over all campaign cultures; a
``_qc`` split is the same question over the strains the authors' proteomics
filter keeps, with every other culture ``unused``. The test SET of a question is
chosen once and shared by both flavors (the same cycle, the same held-out
clusters, the same held-out strains), so the two differ only in which cultures of
it are eligible, and a filtered score is read against its unfiltered twin.

Both flavors ship because the paper asks both. The filter is the authors', under
Multiguide CRISPRi validation: "we discarded strains with dCas9 expression below
25% of the control in any of the replicates... Strains were discarded if any
individual POI level was above 50% that of the control in any of the
replicates... This proteomics filter was applied to the data collected in each
DBTL cycle." A strain that fails it is one whose intended knockdown did not
happen, so under ``_qc`` a titer is a reading of the genotype the split names.
But the same paper reports its own analysis unfiltered, "Data used to train the
active learning model was filtered according to the method above; however, no
data was excluded in our analysis", so the unfiltered flavor is what reproduces
the published figures. 642 of the 1,416 cultures and 208 of the 465
design-cycles pass, so neither flavor substitutes for the other.

THE 43 LEGACY SPLITS. ``design_random_s*``, ``dbtl_r<k>_temporal``,
``dbtl_r<k>_grouped``, ``screen_gene_similarity_s*``, ``screen_random_s*`` and
``combo_lgo_<gene>`` are kept in the file, byte-identical, so a result already
reported against one of them still loads. They are NOT the recommended set and
they have no ``_qc`` twin:
:data:`torchcell.tasks.pputida.RECOMMENDED_SPLITS` lists the three families
above and nothing else. Each legacy family is answered by one of them:
``design_random`` and ``screen_random`` by ``random_cv``,
``screen_gene_similarity`` and ``combo_lgo`` by ``gene_similarity_cv``, and
``dbtl_r<k>_temporal`` and ``_grouped`` by ``dbtl_r<k>_cv``, which replaces one
hand-picked validation part with five.

Also writes ``results/splits_summary.csv`` (the inventory: every split, its
family, flavor and fold, its sizes in cultures and in design-cycles, and the
held-out genes of the similarity family), ``results/splits_sha256.json`` and
``results/dbtl_test_strata.csv``, and prints the sha256 that is pinned in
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
from torchcell.tasks.pputida import (
    PPUTIDA_TASKS,
    RECOMMENDED_SPLITS,
    SPLITS_REVISION,
    build_task,
)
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

#: The two flavors every recommended family is built in. The empty suffix is over
#: all campaign cultures; ``_qc`` is the same question over the strains the
#: proteomics filter keeps. :func:`eligible` turns a suffix into the mask it is
#: over, so the flavor is read in one place and a family is written once.
FLAVORS = ("", "_qc")

#: Seed of the cross-validation dealing, for every recommended family.
CV_SEED = 0

#: Seeds searched for the similarity family's held-out clusters, the share of
#: design-cycles the held-out set must reach, and the share the chosen seed is
#: the closest to. Growing to 15% and then choosing the seed nearest 20% is how
#: a hold-out that can only grow in whole clusters lands near a fifth.
GENE_SIMILARITY_SEEDS = range(5)
MIN_TEST_SHARE = 0.15
TARGET_TEST_SHARE = 0.20

#: Share of the strains ``random_cv`` holds out as its test set, and the seed of
#: the deal that picks them. The share is one of :data:`CV_FOLDS` folds, so the
#: test set is chosen by exactly the dealing the folds use.
RANDOM_TEST_FRACTION = 1.0 / CV_FOLDS
RANDOM_TEST_SEED = 0

#: Share of the earlier cycles' designs that validates a LEGACY forward round,
#: and the seed that chooses them.
VAL_FRACTION = 0.2
VAL_SEED = 0

#: Share of the remaining designs that validates a LEGACY leave-gene-out fold.
COMBO_VAL_FRACTION = 0.1

#: A gene gets its own legacy leave-gene-out fold when it carries at least this
#: many combination designs.
MIN_COMBO_DESIGNS = 10

#: A test part under this many design-cycles is reported by :func:`main`, which
#: is all: nothing is dropped for it. A rank correlation over a handful of
#: designs is weak evidence, and the honest way to say so is to print the count
#: beside the split rather than to withhold the split.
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
        A mask over the samples: every culture for the unfiltered flavor, and
        the cultures whose ``passed_crispri_filter`` is true for ``_qc``.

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
            f"{len(missing)} target genes have no protein cluster "
            f"({missing[:5]}); run cluster_kt2440_proteins.py first"
        )
    return {g: cluster[g] for g in genes}


def campaign_genes(samples: pd.DataFrame) -> list[str]:
    """Every gene the campaign knocks down, in any cycle."""
    genes: set[str] = set()
    for tags in samples["locus_tag"].astype(str):
        genes.update(tags.split("|"))
    return sorted(genes)


def deal_folds(groups: np.ndarray, strata: np.ndarray, seed: int) -> np.ndarray:
    """Deal members into :data:`CV_FOLDS` folds: whole groups, a fifth of a stratum.

    Grouped and stratified at once. A group goes to exactly one fold, so no
    construct is in two folds and no replicate is divided; within each stratum
    the groups are shuffled under ``seed`` and each is given to the fold holding
    the FEWEST members of that stratum so far, so each fold ends with about a
    fifth of every cycle. A group spanning two strata is dealt by the first of
    them in sorted order, like :func:`torchcell.tasks.splits.holdout_groups`, and
    its members in the later strata are counted against the fold it went to, so
    the later strata balance around a decision already made.

    THE LEAST-LOADED STEP IS WHY THIS IS NOT ``holdout_groups`` CALLED FIVE
    TIMES. That reading of "a fifth of each cycle" was built and measured first:
    holding out a fifth, then a quarter of the remainder, and so on, overshoots
    each stratum by up to a group and takes a multi-cycle construct's later
    design-cycles without counting them, and both errors run one way. It dealt
    round 4 unfiltered into folds of 77, 70, 56, 46 and 42 design-cycles against
    an even 58.2, so the first fold was 1.8 times the last. Reading the load
    before each choice removes both errors.

    Args:
        groups: The group of each member, one entry per member.
        strata: The stratum of each member, aligned with ``groups``.
        seed: Seed of the shuffle; the same seed gives the same folds.

    Returns:
        The fold index of each member, 0 to ``CV_FOLDS - 1``.

    Raises:
        ValueError: ``groups`` and ``strata`` are different lengths.
    """
    group_labels = np.asarray(groups, dtype=str)
    stratum_labels = np.asarray(strata, dtype=str)
    if len(group_labels) != len(stratum_labels):
        raise ValueError(
            f"{len(group_labels)} groups and {len(stratum_labels)} strata; they "
            "describe the same members and must be the same length"
        )
    size: dict[tuple[str, str], int] = {}
    for group, stratum in zip(group_labels.tolist(), stratum_labels.tolist()):
        size[(group, stratum)] = size.get((group, stratum), 0) + 1
    stratum_names = sorted(set(stratum_labels.tolist()))
    load = {name: np.zeros(CV_FOLDS, dtype=np.int64) for name in stratum_names}
    fold_of: dict[str, int] = {}
    rng = np.random.default_rng(seed)
    for stratum in stratum_names:
        inside = sorted(set(group_labels[stratum_labels == stratum].tolist()))
        for index in rng.permutation(len(inside)):
            group = inside[int(index)]
            if group in fold_of:
                continue
            chosen = int(np.argmin(load[stratum]))
            fold_of[group] = chosen
            for other in stratum_names:
                load[other][chosen] += size.get((group, other), 0)
    return np.array([fold_of[group] for group in group_labels.tolist()], dtype=np.int64)


def cv_columns(
    samples: pd.DataFrame, base: str, flavor: str, pool: np.ndarray, test: np.ndarray
) -> dict[str, np.ndarray]:
    """The five folds of one question in one flavor.

    ``test`` is the same rows in all five columns and ``pool`` is the same rows
    in all five, so the folds share one ``train_and_val`` set and differ only in
    which fifth of it validates. Anything in neither mask is ``unused``.

    Args:
        samples: The task's benchmark samples.
        base: The family name up to the fold number, ``"dbtl_r6_cv"``.
        flavor: What follows the fold number, ``""`` or ``"_qc"``.
        pool: The eligible cultures a fold trains or validates on.
        test: The eligible cultures of the held-out test set.

    Returns:
        Five columns, ``<base>1<flavor>`` to ``<base>5<flavor>``.
    """
    cycle = samples["cycle"].to_numpy(dtype=np.int64)
    constructs = samples["construct"].astype(str).to_numpy()
    fold = deal_folds(constructs[pool], cycle[pool].astype(str), CV_SEED)
    columns: dict[str, np.ndarray] = {}
    for index in range(CV_FOLDS):
        parts = np.full(len(samples), UNUSED, dtype="<U6")
        parts[pool] = np.where(fold == index, VAL, TRAIN)
        parts[test] = TEST
        columns[f"{base}{index + 1}{flavor}"] = parts
    return columns


def design_clusters(
    samples: pd.DataFrame, cluster_of: dict[str, str]
) -> list[set[str]]:
    """The protein clusters each sample's design knocks down."""
    return [
        {cluster_of[gene] for gene in str(tags).split("|")}
        for tags in samples["locus_tag"]
    ]


def held_out_clusters(
    samples: pd.DataFrame, cluster_of: dict[str, str]
) -> tuple[int, list[str], dict[int, int]]:
    """The similarity family's held-out clusters, and how each seed scored.

    A seed's hold-out is grown from its own permutation of the clusters, one
    cluster at a time, until the design-cycles it tests reach
    :data:`MIN_TEST_SHARE`. Because a cluster can carry many designs, where that
    lands is not controllable, so all of :data:`GENE_SIMILARITY_SEEDS` are grown
    and the one whose share is nearest :data:`TARGET_TEST_SHARE` is the one the
    file ships. The search is over the UNFILTERED design-cycles, and the chosen
    clusters are then used in both flavors, so a filtered score and an unfiltered
    score are about the same held-out genes.

    Returns:
        The chosen seed, its held-out clusters sorted, and the tested
        design-cycle count of every seed searched.
    """
    designs = samples.drop_duplicates(["construct", "cycle"])
    per_design = design_clusters(designs, cluster_of)
    names = sorted(set(cluster_of.values()))
    floor = MIN_TEST_SHARE * len(designs)
    scores: dict[int, int] = {}
    chosen: dict[int, list[str]] = {}
    for seed in GENE_SIMILARITY_SEEDS:
        held: set[str] = set()
        tested = 0
        for index in np.random.default_rng(seed).permutation(len(names)):
            if tested >= floor:
                break
            held.add(names[int(index)])
            tested = sum(1 for one in per_design if one & held)
        scores[int(seed)] = tested
        chosen[int(seed)] = sorted(held)
    best = min(scores, key=lambda s: abs(scores[s] / len(designs) - TARGET_TEST_SHARE))
    return best, chosen[best], scores


def similarity_test_mask(
    samples: pd.DataFrame, cluster_of: dict[str, str], held: list[str]
) -> np.ndarray:
    """Every culture whose design knocks down a gene of a held-out cluster."""
    held_set = set(held)
    return np.array(
        [bool(one & held_set) for one in design_clusters(samples, cluster_of)]
    )


def random_test_mask(samples: pd.DataFrame) -> np.ndarray:
    """A fifth of the strains, held out whole and dealt within each cycle.

    One fold of a :func:`deal_folds` deal over every construct, rather than a
    :func:`torchcell.tasks.splits.holdout_groups` hold-out of
    :data:`RANDOM_TEST_FRACTION`. The hold-out was built first and took 116 of
    the 465 design-cycles, 25% rather than the fifth it is meant to be, because
    it overshoots a stratum by up to one group and takes a multi-cycle
    construct's later design-cycles without counting them. A fifth of a balanced
    five-way deal IS a fifth, and it is the same dealing the folds themselves
    use.
    """
    cycle = samples["cycle"].to_numpy(dtype=np.int64)
    fold = deal_folds(
        samples["construct"].astype(str).to_numpy(), cycle.astype(str), RANDOM_TEST_SEED
    )
    return fold == 0


def design_random_split(samples: pd.DataFrame, seed: int) -> np.ndarray:
    """LEGACY. 80/10/10 over constructs, every cycle in every part."""
    return assign_groups(samples["construct"].astype(str).tolist(), seed)


def dbtl_split(samples: pd.DataFrame, round_k: int, variant: str) -> np.ndarray:
    """LEGACY. One forward round: test is cycle ``round_k``, later cycles unused."""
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
    parts[pool] = np.where(held, VAL, TRAIN)
    return parts


def screen_split(samples: pd.DataFrame, by: str, seed: int) -> np.ndarray:
    """LEGACY. 80/10/10 over the cycle-0 screen, by protein cluster or by gene."""
    cycle = samples["cycle"].to_numpy(dtype=np.int64)
    inside = cycle == 0
    genes = samples["locus_tag"].astype(str).to_numpy()
    cluster_of = clusters(sorted(set(genes[inside].tolist())))
    key = [cluster_of[g] if by == "cluster" else g for g in genes[inside]]
    parts = np.full(len(samples), UNUSED, dtype="<U6")
    parts[inside] = assign_groups(key, seed)
    return parts


def combo_split(samples: pd.DataFrame, gene: str) -> np.ndarray:
    """LEGACY. Leave one gene out of every combination design it appears in."""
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
    """LEGACY. Number of distinct combination designs each gene appears in."""
    combination = samples[samples["cycle"] > 0].drop_duplicates("construct")
    counts: dict[str, int] = {}
    for tags in combination["locus_tag"]:
        for gene in set(str(tags).split("|")):
            counts[gene] = counts.get(gene, 0) + 1
    return pd.Series(counts).sort_values(ascending=False)


def legacy_splits(samples: pd.DataFrame) -> dict[str, np.ndarray]:
    """The 43 splits the task shipped before the recommended families.

    Kept byte-identical and over all cultures, so a result already reported
    against one of them still loads. They have no ``_qc`` twin.
    """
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
    return columns


def recommended_splits(
    samples: pd.DataFrame, held: list[str], cluster_of: dict[str, str]
) -> dict[str, np.ndarray]:
    """The three recommended families, both flavors: 80 columns.

    Each question's test SET is chosen once over all cultures and shared by both
    flavors, so a ``_qc`` column tests the eligible subset of exactly the rows
    its unfiltered twin tests.
    """
    cycle = samples["cycle"].to_numpy(dtype=np.int64)
    similarity = similarity_test_mask(samples, cluster_of, held)
    random_held = random_test_mask(samples)
    columns: dict[str, np.ndarray] = {}
    for flavor in FLAVORS:
        keep = eligible(samples, flavor)
        for round_k in ROUNDS:
            columns.update(
                cv_columns(
                    samples,
                    f"dbtl_r{round_k}_cv",
                    flavor,
                    keep & (cycle < round_k),
                    keep & (cycle == round_k),
                )
            )
        columns.update(
            cv_columns(
                samples,
                "gene_similarity_cv",
                flavor,
                keep & ~similarity,
                keep & similarity,
            )
        )
        columns.update(
            cv_columns(
                samples, "random_cv", flavor, keep & ~random_held, keep & random_held
            )
        )
    return columns


def all_splits(
    task: BenchmarkTask, held: list[str], cluster_of: dict[str, str]
) -> pd.DataFrame:
    """Every split of the task: the 43 legacy columns, then the 80 recommended."""
    samples = task.samples
    columns = legacy_splits(samples)
    columns.update(recommended_splits(samples, held, cluster_of))
    return pd.DataFrame(columns)


def cv_failures(
    samples: pd.DataFrame,
    splits: pd.DataFrame,
    base: str,
    flavor: str,
    pool: np.ndarray,
    test: np.ndarray,
) -> list[str]:
    """Everything one cross-validation family has to hold, as failure messages.

    The two equalities that matter most come first. ``split.train_and_val`` is
    the set the ONE reported fit reads, so if the five folds disagreed about it
    there would be five final fits and no single model; and the test part has to
    be the same rows in all five, or the five validation scores would be
    selecting between models judged on different questions.
    """
    names = [f"{base}{fold}{flavor}" for fold in range(1, CV_FOLDS + 1)]
    absent = [name for name in names if name not in splits.columns]
    if absent:
        return [f"{base}*{flavor}: {len(absent)} folds are absent ({absent})"]
    columns = {name: splits[name].to_numpy(dtype=str) for name in names}
    constructs = samples["construct"].astype(str).to_numpy()
    wanted_pool = frozenset(np.flatnonzero(pool).tolist())
    wanted_test = frozenset(np.flatnonzero(test).tolist())
    failures: list[str] = []

    tests = {
        name: frozenset(np.flatnonzero(parts == TEST).tolist())
        for name, parts in columns.items()
    }
    if len(set(tests.values())) != 1:
        failures.append(
            f"{base}*{flavor}: the {CV_FOLDS} folds hold "
            f"{len(set(tests.values()))} different test parts"
        )
    for name, tested in tests.items():
        if tested != wanted_test:
            failures.append(
                f"{name}: the test part is {len(tested)} cultures, not the "
                f"{len(wanted_test)} eligible cultures of this question's test set"
            )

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
        if fit != wanted_pool:
            failures.append(
                f"{name}: train and val together are {len(fit)} cultures, not the "
                f"{len(wanted_pool)} of this question's pool"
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
    if union != wanted_pool:
        failures.append(
            f"{base}*{flavor}: the validation parts cover {len(union)} cultures, "
            f"not the {len(wanted_pool)} of the pool"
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
    return failures


def check(
    task: BenchmarkTask,
    splits: pd.DataFrame,
    held: list[str],
    cluster_of: dict[str, str],
) -> None:
    """Refuse a split file that does not mean what the task card says it means.

    Held of EVERY column: no design within a cycle is in two parts, and at least
    one sample is placed.

    Held of every ``_qc`` column: a culture that fails the proteomics filter is
    in no part but ``unused``.

    Held of every recommended family: the five folds hold one test part and one
    ``train_and_val`` set, those are this question's test set and pool, the five
    validation parts are pairwise disjoint and their union is the pool, no
    construct reaches two folds, and no fold's validation part is empty.

    Held of ``dbtl_r<k>_cv*``: the cycles after *k* are in no part.

    Held of ``gene_similarity_cv*``: no design the family fits on knocks down a
    gene of a held-out cluster, which is the whole point of the question.

    Held of the legacy families: what they were already held to.

    Raises:
        SystemExit: Any of the above fails; the message lists every failure.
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

    passing = eligible(samples, "_qc")
    for name in [c for c in splits.columns if str(c).endswith("_qc")]:
        parts = splits[name].to_numpy(dtype=str)
        if (parts[~passing] != UNUSED).any():
            failures.append(
                f"{name}: {int((parts[~passing] != UNUSED).sum())} cultures that "
                f"fail the proteomics filter are in a part"
            )

    similarity = similarity_test_mask(samples, cluster_of, held)
    random_held = random_test_mask(samples)
    held_genes = {gene for gene, name in cluster_of.items() if name in set(held)}
    for flavor in FLAVORS:
        keep = eligible(samples, flavor)
        for round_k in ROUNDS:
            name = f"dbtl_r{round_k}_cv"
            failures.extend(
                cv_failures(
                    samples,
                    splits,
                    name,
                    flavor,
                    keep & (cycle < round_k),
                    keep & (cycle == round_k),
                )
            )
            for fold in range(1, CV_FOLDS + 1):
                parts = splits[f"{name}{fold}{flavor}"].to_numpy(dtype=str)
                if not (parts[cycle > round_k] == UNUSED).all():
                    failures.append(
                        f"{name}{fold}{flavor}: a culture after cycle {round_k} "
                        f"is in a part"
                    )
        failures.extend(
            cv_failures(
                samples,
                splits,
                "gene_similarity_cv",
                flavor,
                keep & ~similarity,
                keep & similarity,
            )
        )
        for fold in range(1, CV_FOLDS + 1):
            parts = splits[f"gene_similarity_cv{fold}{flavor}"].to_numpy(dtype=str)
            fit = (parts == TRAIN) | (parts == VAL)
            leaked = [
                str(samples["key"].iloc[int(row)])
                for row in np.flatnonzero(fit)
                if targets[int(row)] & held_genes
            ]
            if leaked:
                failures.append(
                    f"gene_similarity_cv{fold}{flavor}: {len(leaked)} fitted "
                    f"designs knock down a held-out gene ({leaked[:3]})"
                )
        failures.extend(
            cv_failures(
                samples,
                splits,
                "random_cv",
                flavor,
                keep & ~random_held,
                keep & random_held,
            )
        )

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

    screen_clusters = clusters(
        sorted(set(samples["locus_tag"].astype(str)[cycle == 0]))
    )
    for seed in SCREEN_SEEDS:
        name = f"screen_gene_similarity_s{seed}"
        parts = splits[name].to_numpy(dtype=str)
        inside = cycle == 0
        frame = pd.DataFrame(
            {
                "cluster": [
                    screen_clusters[g] for g in samples["locus_tag"].astype(str)[inside]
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

    for name in [c for c in splits.columns if str(c).startswith("combo_lgo_")]:
        gene = str(name)[len("combo_lgo_") :]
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
    if bare.startswith("gene_similarity_cv"):
        return "gene_similarity_cv"
    if bare.startswith("random_cv"):
        return "random_cv"
    for suffix in ("temporal", "grouped"):
        if bare.endswith(f"_{suffix}"):
            return f"dbtl_{suffix}"
    if "_cv" in bare:
        return "dbtl_cv"
    raise ValueError(f"{name!r} belongs to no family of this build")


def round_of(name: str) -> int:
    """The forward round of a split name, or 0 when it names no round."""
    if not name.startswith("dbtl_r"):
        return 0
    return int(name[len("dbtl_r")])


def fold_of(name: str) -> int:
    """The cross-validation fold of a split name, or 0 for a legacy split."""
    bare = name[: -len("_qc")] if name.endswith("_qc") else name
    marker = bare.rfind("_cv")
    if marker < 0:
        return 0
    return int(bare[marker + len("_cv") :])


def summary(
    task: BenchmarkTask, splits: pd.DataFrame, held_genes: list[str]
) -> pd.DataFrame:
    """The inventory: every split, what it is, and its sizes in both units.

    Two different units are counted and they are named apart. A
    ``<part>_design_cycles`` count is the number of (construct, cycle) groups,
    which is the unit no split divides. The novel and repeated counts are over
    CONSTRUCTS, because what makes a test design novel is that its guide array
    was never measured, in any cycle the split fits on.

    ``final_fit_cultures`` and ``final_fit_design_cycles`` size
    ``split.train_and_val``, the rows the one reported fit reads; they are equal
    across the five folds of a family by construction, which :func:`cv_failures`
    proves. ``held_out_genes`` is filled for the similarity family only, where
    the question is defined by which genes are held out.
    """
    samples = task.samples
    groups = design_cycle(samples)
    rows = []
    for name in splits.columns:
        parts = splits[name].to_numpy(dtype=str)
        family = family_of(str(name))
        row: dict[str, object] = {
            "task": TASK,
            "splits_revision": SPLITS_REVISION,
            "family": family,
            "flavor": "qc_filtered" if str(name).endswith("_qc") else "unfiltered",
            "recommended": str(name) in RECOMMENDED_SPLITS,
            "round": round_of(str(name)),
            "fold": fold_of(str(name)),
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
        row["held_out_genes"] = (
            "|".join(held_genes) if family == "gene_similarity_cv" else ""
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
    names = [
        f"dbtl_r{k}_{variant}" for k in ROUNDS for variant in ("temporal", "grouped")
    ]
    names += [f"dbtl_r{k}_cv1{flavor}" for flavor in FLAVORS for k in ROUNDS]
    for name in names:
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
    """Build the task, write its split file, its inventory and its sha256."""
    load_dotenv(".env")
    out = results_dir()
    os.makedirs(out, exist_ok=True)
    task = build_task(TASK)
    print(f"{len(task)} benchmark samples, {len(task.excluded)} records set aside")

    cluster_of = clusters(campaign_genes(task.samples))
    seed, held, scores = held_out_clusters(task.samples, cluster_of)
    held_genes = sorted(g for g, name in cluster_of.items() if name in set(held))
    designs = task.samples.drop_duplicates(["construct", "cycle"])
    print(
        f"{len(cluster_of)} target genes in {len(set(cluster_of.values()))} clusters "
        f"at {SEQID_THRESHOLD}% identity"
    )
    print(
        f"similarity hold-out: seed {seed} of {dict(scores)} tested design-cycles "
        f"out of {len(designs)}; {len(held)} clusters, {len(held_genes)} genes"
    )

    splits = all_splits(task, held, cluster_of)
    check(task, splits, held, cluster_of)
    digest = write_splits(osp.join(DATA, f"{TASK}.splits.csv.gz"), task, splits)
    table = summary(task, splits, held_genes)
    table.to_csv(osp.join(out, "splits_summary.csv"), index=False)
    test_strata(task, splits).to_csv(osp.join(out, "dbtl_test_strata.csv"), index=False)
    counts = combination_design_counts(task.samples)
    counts.to_csv(osp.join(out, "combination_design_counts.csv"), header=["designs"])
    with open(osp.join(out, "splits_sha256.json"), "w", encoding="utf-8") as handle:
        json.dump({TASK: digest}, handle, indent=2)
        handle.write("\n")

    passing = eligible(task.samples, "_qc")
    print(
        f"{int(passing.sum())} of {len(task)} cultures and "
        f"{int(designs['passed_crispri_filter'].sum())} of {len(designs)} "
        f"design-cycles pass the proteomics filter"
    )
    print(f"revision {SPLITS_REVISION}, {len(splits.columns)} splits")
    for (family, flavor), size in (
        table.groupby(["family", "flavor"]).size().sort_index().items()
    ):
        print(f"    {family} [{flavor}]: {size}")
    thin = table[table["test_design_cycles"] < MIN_TEST_DESIGNS]
    print(f"{len(thin)} splits test under {MIN_TEST_DESIGNS} design-cycles")
    for _, row in thin.iterrows():
        print(f"    {row['split']}: {row['test_design_cycles']} test design-cycles")
    print(f'    "{TASK}": "{digest}",')
    print(f"results -> {out}")
    print(PPUTIDA_TASKS[TASK].title)


if __name__ == "__main__":
    main()
