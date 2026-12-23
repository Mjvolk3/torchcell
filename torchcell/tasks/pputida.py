# torchcell/tasks/pputida.py
# [[torchcell.tasks.pputida]]
# https://github.com/Mjvolk3/torchcell/tree/main/torchcell/tasks/pputida.py
"""The *P. putida* isoprenol production task, its forward rounds and its splits.

One task: predict the isoprenol titer of a KT2440 CRISPRi strain of the
Carruthers 2025 campaign. A sample is one CULTURE, which is the unit the source
releases, and a design is one CRISPRi construct, which is the unit a split keeps
whole. The task is built in the three steps the *E. coli* tasks use, so a script
that walks through them one at a time and :func:`load_task` run the same code:

1. :func:`match_records` resolves every CRISPRi target of every record against
   the genome the records name and joins the campaign columns no served record
   carries, which are the DBTL cycle, the construct and the authors' own
   pass-filter flag.
2. :func:`build_task` keeps the campaign cultures, reads their titers and
   attaches the genome.
3. :func:`load_task` adds the pinned splits shipped in ``torchcell/tasks/data``
   after checking the file's sha256 and that its sample keys equal the built
   samples.

THE CAMPAIGN IS A DESIGN-BUILD-TEST-LEARN LOOP, SO THE SPLITS ARE FORWARD ONES.
Six rounds of automated CRISPRi design were run on an isoprenol-producing
chassis, each round choosing its constructs from the previous rounds' results.
The question the task asks is the one the campaign itself asked: given every
culture measured up to round *k*, how well is round *k* predicted? That is what
the ``dbtl_r<k>`` splits are, and it is why they carry a fourth part: the cycles
after *k* are not train, not validation and not test, they are data the lab did
not have, and :attr:`torchcell.tasks.task.Split.unused` names them.

TWO FITS, AND NO PART BEYOND THE ONES ABOVE. What this protocol adds to
``train``, ``val`` and ``test`` is a second fit, not another part:

1. the SELECTION FIT, on ``split.train``, choosing the hyperparameters and the
   stopping rule on ``split.val``,
2. the FINAL FIT, the model whose score is reported, on
   ``split.train_and_val``, which is those two parts together and is everything
   measured before the test cycle,
3. one prediction of ``split.unlock_test(...)``.

Reporting the selection fit instead scores a model that was denied the most
recent cycle, which no lab would do. ``split.refit`` is the earlier name of
``split.train_and_val`` and still returns the same rows.

THE TWO VALIDATION VARIANTS ARE BOTH SHIPPED BECAUSE THEY ASK DIFFERENT
QUESTIONS. ``dbtl_r<k>_temporal`` validates on cycle *k - 1*, so selection faces
the same one-cycle extrapolation the test does. ``dbtl_r<k>_grouped`` validates
on a fifth of the designs of every earlier cycle, so selection sees more data and
an easier problem. A configuration chosen under one and scored under the other is
not comparable, so a result names its variant.

THE GENE-GENERALIZATION SPLITS ARE DELIBERATELY NOT PAIRED WITH THE ROUNDS.
Measured on the released campaign: cycle 0 is 121 single-target knockdowns over
121 genes, and rounds 1 to 6 introduce NO further gene. Every later design is a
new combination of genes already screened alone, drawn from 57 genes of which 16
carry ten or more combination designs. A round therefore cannot ask whether a
model generalizes to an unseen gene, and the splits that do ask it are built over
the cycle-0 screen (``screen_gene_similarity``, ``screen_random``) and over the
combination designs of one held-out gene (``combo_lgo_<gene>``).

CAVEATS A RESULT ON THIS TASK HAS TO CARRY.

- **The vector was repaired mid-campaign.** Carruthers et al. report 40% DBTL2
  failure from low dCas9 expression, a repair that removed a redundant linker and
  raised fidelity 25%, and that DBTL3 repeated DBTL2's sgRNA arrays. Cycles 0 to
  2 are therefore pre-repair measurements of the same kind of edit.
- **Round 3 is mostly a repeat.** 51 of its 54 designs are cycle-2 designs on the
  repaired vector, so ``dbtl_r3`` measures reproducibility across a vector
  change far more than design generalization, and its headline is read that way.
- **The combination space is 16 genes wide.** A model that places those 16 genes
  well has not been shown to place the other 5,713 loci of KT2440.
- **The authors' pass filter is a column, not a filter.** ``passed_crispri_filter``
  is carried on every sample and no culture is dropped for it, because the paper
  is explicit that the filter shaped only its own model training. A result reports
  every metric on all cultures and on the passing ones.
"""

from __future__ import annotations

import gzip
import hashlib
import io
import os.path as osp
import re
from importlib import resources
from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd
from pydantic import BaseModel

from torchcell.sequence.genome.base import GeneNameStatus
from torchcell.sequence.genome.standard import genome_for
from torchcell.tasks.ecoli import open_dataset
from torchcell.tasks.task import BenchmarkTask, TaskSpec

#: The CRISPRi target locus tags of a released construct name. ``PP_1607_NT1`` is
#: one target plus a non-targeting filler guide, which perturbs no gene.
LOCUS_TAG_RE = re.compile(r"PP_\d{4}")

#: The perturbation type a CRISPRi guide target carries.
CRISPRI_PERTURBATION_TYPE = "crispr_interference"

#: The one task name, so a caller never spells it out twice.
TASK_NAME = "pputida-isoprenol-titer-carruthers2025"

PPUTIDA_TASKS: dict[str, TaskSpec] = {
    spec.name: spec
    for spec in (
        TaskSpec(
            name=TASK_NAME,
            title="Isoprenol titer of CRISPRi strains (Carruthers 2025)",
            dataset_slug="isoprenol_titer_carruthers2025",
            dataset_module="torchcell.datasets.pputida.carruthers2025",
            dataset_class="IsoprenolTiterCarruthers2025Dataset",
            assembly_set="pputida_KT2440_ASM756v2",
            kind="gene_combination",
            label="titer",
            n_targets_note="1 target: isoprenol titer of one culture, in ug/mL",
        ),
    )
}

#: sha256 of each pinned split file in ``torchcell/tasks/data`` (the gzip bytes).
SPLIT_SHA256: dict[str, str] = {
    TASK_NAME: "698dd3ff388b2ae36c513814ee51d36ae4e73b0047785cbbad6cecc88312a76d"
}

#: The campaign's shape, measured from the released workbook and asserted by
#: :func:`match_records`. Keys are DBTL cycles, values are released cultures.
CYCLE_CULTURES: dict[int, int] = {
    0: 375,
    1: 180,
    2: 177,
    3: 162,
    4: 171,
    5: 174,
    6: 177,
}

#: Statuses under which a stored identifier names exactly one gene of the genome.
_RESOLVED = frozenset({GeneNameStatus.CURRENT, GeneNameStatus.RENAMED})


class CampaignCulture(BaseModel):
    """One released culture of the CRISPRi campaign, as the loader records it.

    The row of ``preprocess/pass_filter.csv`` that a served record is joined to.
    It is a typed record rather than a dict because every field of it ends up in
    the benchmark samples, where a silently absent column would become a silently
    absent sample column.

    Attributes:
        construct_name: The released construct name, ``PP_0528_PP_0815`` say.
            Its ``PP_`` tags are the CRISPRi targets; a ``NT`` token is a
            non-targeting filler guide that perturbs no gene.
        cycle: The DBTL cycle the culture was grown in, 0 to 6.
        replicate_id: The released label of this culture.
        n_targets: How many genes the construct targets.
        passed_crispri_filter: The authors' own QC flag for the strain. It is
            carried, never applied: the paper is explicit that the filter shaped
            only its own model training.
    """

    construct_name: str
    cycle: int
    replicate_id: str
    n_targets: int
    passed_crispri_filter: bool

    @property
    def targets(self) -> list[str]:
        """The construct's CRISPRi target locus tags, sorted."""
        return sorted(LOCUS_TAG_RE.findall(self.construct_name))


def pass_filter_rows(dataset: Any) -> list[CampaignCulture]:
    """The loader's own per-culture campaign table, from the dataset's store.

    ``preprocess/pass_filter.csv`` is written by the loader from the
    sha256-pinned Source Data workbook and ships inside the downloadable store.
    It carries the columns no served record has: the construct name, the DBTL
    cycle, the target count, the non-targeting filler tokens and the authors'
    ``passed_crispri_filter`` flag, keyed by the released ``replicate_id``.

    Raises:
        ValueError: The file is absent, which means the store was unpacked
            without its ``preprocess/`` directory and the cycle cannot be joined.
    """
    path = osp.join(dataset.root, "preprocess", "pass_filter.csv")
    if not osp.exists(path):
        raise ValueError(
            f"{path} is missing, so the DBTL cycle of a culture cannot be "
            "joined. It is written by the loader's build and ships with the "
            "downloaded store; rebuild or re-download the dataset."
        )
    table = pd.read_csv(path)
    return [
        CampaignCulture(
            construct_name=construct,
            cycle=cycle,
            replicate_id=replicate_id,
            n_targets=n_targets,
            passed_crispri_filter=passed,
        )
        for construct, cycle, replicate_id, n_targets, passed in zip(
            table["construct"].astype(str).tolist(),
            table["cycle"].astype(int).tolist(),
            table["replicate_id"].astype(str).tolist(),
            table["n_targets"].astype(int).tolist(),
            table["passed_crispri_filter"].astype(bool).tolist(),
            strict=True,
        )
    ]


def cycle_of_control(dataset: Any) -> dict[str, int]:
    """Cycle of each per-cycle control mean titer, keyed to four decimals.

    The campaign normalized each cycle to its own no-gRNA controls, so a record's
    ``ExperimentReference`` names its cycle through the control mean that
    ``preprocess/cycle_controls.csv`` records. This is used ONLY to tell apart the
    repeated replicate labels of a construct screened in two cycles.
    """
    table = pd.read_csv(osp.join(dataset.root, "preprocess", "cycle_controls.csv"))
    return {
        f"{round(float(mean), 4):.4f}": int(cycle)
        for cycle, mean in zip(table["cycle"], table["mean_titer_ug_per_ml"])
    }


def match_records(dataset: Any, genome: Any) -> pd.DataFrame:
    """Match every record of ``dataset`` to genes, a construct and a DBTL cycle.

    A record is a benchmark sample when its released replicate label and its
    CRISPRi target set match one row of the pass-filter table, which is what makes
    it a campaign culture, and when every one of its targets resolves to a
    protein-coding gene of the genome. Everything else is kept with its reason:
    the 145 Source Data panel and induced cultures match no row, because they are
    deletion, extra-copy or inducer-dose strains outside the CRISPRi campaign.

    The replicate label is not unique on its own, since a construct screened in
    two cycles repeats its own labels, so an ambiguous label is settled by the
    record's own reference control mean. That reference join is checked against
    every unambiguous label, where the label alone names the cycle.

    Args:
        dataset: A loaded ``IsoprenolTiterCarruthers2025Dataset``.
        genome: The genome its records name (``genome_for(dataset)``).

    Returns:
        One row per record: ``record_index``, ``replicate_id``, ``construct``,
        ``cycle``, ``n_targets``, ``passed_crispri_filter``, ``stored`` and
        ``locus_tag`` (the targets, joined by ``|``), ``status``, then
        ``eligible`` and ``exclusion_reason`` (empty when eligible).

    Raises:
        ValueError: The join is not one-to-one onto the released cultures, a
            cycle's culture count differs from :data:`CYCLE_CULTURES`, or an
            unambiguous label and its reference disagree about the cycle.
    """
    filters = pass_filter_rows(dataset)
    by_control = cycle_of_control(dataset)
    rows_by_label: dict[str, list[CampaignCulture]] = {}
    for row in filters:
        rows_by_label.setdefault(row.replicate_id, []).append(row)
    resolution = {name: genome.resolve_gene_name(name) for name in dataset.gene_set}
    has_protein: dict[str, bool] = {}
    used: dict[tuple[str, int], int] = {}

    rows = []
    for index in range(len(dataset)):
        record = dataset[index]
        experiment = record["experiment"]
        phenotype = experiment["phenotype"]
        label = str(phenotype["replicate_id"])
        stored = sorted(
            p["systematic_gene_name"]
            for p in experiment["genotype"]["perturbations"]
            if p["perturbation_type"] == CRISPRI_PERTURBATION_TYPE
        )
        control = float(record["reference"]["phenotype_reference"]["titer"])
        reference_cycle = by_control.get(f"{round(control, 4):.4f}")
        candidates = [
            row for row in rows_by_label.get(label, []) if row.targets == stored
        ]
        ambiguous = len(candidates) > 1
        if ambiguous:
            candidates = [row for row in candidates if row.cycle == reference_cycle]
        matched = candidates[0] if len(candidates) == 1 else None

        resolved = [resolution[name] for name in stored]
        reason = ""
        if matched is None:
            reason = (
                "a Source Data panel or induced culture, not a culture of the "
                "CRISPRi campaign"
            )
        elif any(r.status not in _RESOLVED for r in resolved):
            reason = "a CRISPRi target does not resolve to a gene of the genome"
        else:
            for r in resolved:
                locus = str(r.systematic_name)
                if locus not in has_protein:
                    protein = genome[locus].protein
                    has_protein[locus] = protein is not None and len(protein.seq) > 0
            if not all(has_protein[str(r.systematic_name)] for r in resolved):
                reason = "a CRISPRi target has no protein sequence in the genome"
        if matched is not None:
            cycle = matched.cycle
            if not ambiguous and reference_cycle != cycle:
                raise ValueError(
                    f"record {index} ({label}) is cycle {cycle} by its replicate "
                    f"label and cycle {reference_cycle} by its reference control "
                    f"mean {control}; the two statements of the cycle disagree"
                )
            key = (label, cycle)
            used[key] = used.get(key, 0) + 1
        rows.append(
            {
                "record_index": index,
                "replicate_id": label,
                "construct": "" if matched is None else matched.construct_name,
                "cycle": -1 if matched is None else matched.cycle,
                "n_targets": 0 if matched is None else matched.n_targets,
                "passed_crispri_filter": (
                    False if matched is None else matched.passed_crispri_filter
                ),
                "titer": float(phenotype["titer"]),
                "stored": "|".join(stored),
                "locus_tag": "|".join(str(r.systematic_name or "") for r in resolved),
                "status": "|".join(r.status.value for r in resolved),
                "eligible": reason == "",
                "exclusion_reason": reason,
            }
        )
    table = pd.DataFrame(rows)

    if len(used) != len(filters) or max(used.values()) != 1:
        raise ValueError(
            f"the cycle join used {len(used)} of the {len(filters)} released "
            f"cultures, the most used one {max(used.values())} times; it is not "
            "a one-to-one match onto the campaign"
        )
    campaign = table[table["cycle"] >= 0]
    cultures: dict[int, int] = {}
    for one in campaign["cycle"].astype(int).tolist():
        cultures[one] = cultures.get(one, 0) + 1
    if cultures != CYCLE_CULTURES:
        raise ValueError(
            f"joined per-cycle culture counts {cultures} do not match the "
            f"released campaign {CYCLE_CULTURES}"
        )
    return table


def build_task(name: str, root: str | None = None) -> BenchmarkTask:
    """Build the task from its dataset and genome, without splits.

    Args:
        name: A key of :data:`PPUTIDA_TASKS`.
        root: Dataset root; default ``$DATA_ROOT/data/torchcell/<slug>``.

    Returns:
        The task with ``samples``, ``genes``, ``y``, ``targets``, ``excluded``
        and ``genome`` set and no splits. ``genes`` is ``(n_samples, 4)``, the
        widest construct of the campaign, padded with the empty string;
        ``samples["key"]`` is ``<replicate_id>@<cycle>``, which identifies a
        culture across any rebuild of the store.

    Raises:
        KeyError: ``name`` is not a task; the message lists the task names.
        ValueError: The records name another genome assembly than the task pins.
    """
    if name not in PPUTIDA_TASKS:
        raise KeyError(f"no task {name!r}; the tasks are {sorted(PPUTIDA_TASKS)}")
    spec = PPUTIDA_TASKS[name]
    dataset = open_dataset(spec, root)
    genome = genome_for(dataset)
    if genome.ASSEMBLY_SET != spec.assembly_set:
        raise ValueError(
            f"{name} records name {genome.ASSEMBLY_SET}, the task pins "
            f"{spec.assembly_set}"
        )
    matched = match_records(dataset, genome)
    samples = matched[matched["eligible"]].drop(
        columns=["eligible", "exclusion_reason"]
    )
    samples = samples.reset_index(drop=True)
    samples.insert(
        1,
        "key",
        [
            f"{label}@{cycle}"
            for label, cycle in zip(samples["replicate_id"], samples["cycle"])
        ],
    )
    if samples["key"].nunique() != len(samples):
        raise ValueError(
            "two samples share a key; the replicate label and the cycle do not "
            "identify a culture in this store"
        )
    width = max(len(tags.split("|")) for tags in samples["locus_tag"])
    genes = np.array(
        [
            tags.split("|") + [""] * (width - len(tags.split("|")))
            for tags in samples["locus_tag"]
        ],
        dtype=str,
    )
    y = samples["titer"].to_numpy(dtype=np.float64).reshape(-1, 1)
    excluded = matched[~matched["eligible"]].drop(columns=["eligible"])
    return BenchmarkTask(
        spec, samples, genes, y, [spec.label], excluded.reset_index(drop=True), genome
    )


def read_splits(name: str) -> pd.DataFrame:
    """The pinned split file of a task, verified against :data:`SPLIT_SHA256`."""
    data = (
        resources.files("torchcell.tasks").joinpath(f"data/{name}.splits.csv.gz")
    ).read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    if digest != SPLIT_SHA256[name]:
        raise ValueError(
            f"split file of {name} has sha256 {digest}, pinned {SPLIT_SHA256[name]}"
        )
    return pd.read_csv(io.BytesIO(gzip.decompress(data)), dtype=str)


def load_task(name: str, root: str | None = None) -> BenchmarkTask:
    """The processed benchmark task ``name`` with its pinned splits.

    Opens the dataset (downloading the built store when ``TC_DATA_URL`` is set,
    building it from the publisher's files otherwise), loads the genome its
    records name, joins each culture to its construct and DBTL cycle, reads the
    titers and attaches the pinned splits. The samples built here must equal the
    samples the split file was written for, row for row, or this raises.

    Raises:
        KeyError: ``name`` is not a task.
        ValueError: The pinned split file fails its sha256 check, or the samples
            built here differ from the samples the split file was written for.
    """
    task = build_task(name, root)
    pinned = read_splits(name)
    built = task.samples[["record_index", "key"]].astype(str).reset_index(drop=True)
    if not built.equals(pinned[["record_index", "key"]]):
        raise ValueError(
            f"the samples built for {name} differ from the pinned split file's "
            f"({len(built)} built, {len(pinned)} pinned)"
        )
    task._splits = pinned.drop(columns=["record_index", "key"])
    return task


def design_means(
    task: BenchmarkTask,
    indices: npt.NDArray[np.int64],
    predicted: npt.NDArray[np.float64],
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64], list[str]]:
    """Average the observed and predicted titer of each design within its cycle.

    The headline metric of this task is computed over DESIGNS, not cultures,
    because the campaign measures a design in triplicate and three cultures of
    one construct are three readings of one quantity: scoring cultures weights a
    design by how many times it was plated and lets replicate noise into the rank
    correlation. The per-culture score is reported beside it, never instead.

    A design measured in two cycles is two rows, since the vector repair makes the
    two measurements different quantities.

    Args:
        task: The task the indices come from.
        indices: Row indices of the samples that were predicted.
        predicted: One prediction per index, in the same order.

    Returns:
        ``(observed, predicted, keys)``, one entry per design-cycle, ordered by
        key.
    """
    if len(indices) != len(predicted):
        raise ValueError(
            f"{len(indices)} indices and {len(predicted)} predictions; they "
            "describe the same samples and must be the same length"
        )
    frame = pd.DataFrame(
        {
            "design": [
                f"{c}@{y}"
                for c, y in zip(
                    task.samples["construct"].to_numpy()[indices],
                    task.samples["cycle"].to_numpy()[indices],
                )
            ],
            "observed": task.y[indices, 0],
            "predicted": np.asarray(predicted, dtype=np.float64),
        }
    )
    grouped = frame.groupby("design").mean().sort_index()
    return (
        grouped["observed"].to_numpy(dtype=np.float64),
        grouped["predicted"].to_numpy(dtype=np.float64),
        [str(k) for k in grouped.index],
    )
