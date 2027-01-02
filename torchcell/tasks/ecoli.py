# torchcell/tasks/ecoli.py
# [[torchcell.tasks.ecoli]]
# https://github.com/Mjvolk3/torchcell/tree/main/torchcell/tasks/ecoli.py
"""The *E. coli* benchmark tasks and the helpers that match records to genes.

A task is built in three steps, each a function here, so that a script which walks
through them one at a time and :func:`load_task` run the same code:

1. :func:`match_records` resolves every perturbed gene of every record against the
   genome whose namespace the stored identifiers are in and says whether the record
   is a benchmark sample.
2. :func:`build_task` keeps the samples, reads their labels and attaches the genome.
   For a task that is about one condition of a dataset measured in several,
   :func:`exclude_other_conditions` sets the records of the other conditions aside
   first.
3. :func:`load_task` adds the pinned splits shipped in ``torchcell/tasks/data`` after
   checking the file's sha256 and that its sample keys equal the built samples.

A record is a benchmark sample when it perturbs the number of genes the task is about
(one, or two), each of them resolves to a gene of the genome that has a protein
sequence, and it was measured in the task's condition. Every other record is kept in
``task.excluded`` with its reason; the datasets themselves are never filtered.

Several datasets measured every gene in more than one condition, and a representation
of a gene cannot tell the conditions apart, so each condition is its own task: the
five pooled CRISPRi screens of Wang 2018 and the three medium and time points of the
Keio growth assay of Baba 2006. One task per condition rather than one task with a
column per condition keeps a sample equal to a record of the source dataset, which is
what the pinned split files, the board exports and ``task.excluded`` are written
against.
"""

from __future__ import annotations

import gzip
import hashlib
import importlib
import io
import os
import os.path as osp
from importlib import resources
from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd

from torchcell.sequence.genome.base import GeneNameStatus
from torchcell.sequence.genome.standard import load_genome, reference_assembly_sets
from torchcell.tasks.task import BenchmarkTask, TaskSpec

_ECOLI = "torchcell.datasets.ecoli"
_BW25113 = "ecoli_K12_BW25113_ASM75055v1"
_MG1655 = "ecoli_K12_MG1655_ASM584v2"
_BW25113_LOCUS_TAG = "ecoli_k12_bw25113_locus_tag"
_MG1655_BNUMBER = "ecoli_k12_mg1655_bnumber"

#: The five pooled CRISPRi screens of Wang 2018, each its own task: the screen as the
#: dataset stores it in ``phenotype.screen_id``, the suffix of the task name, and what
#: the screen selected for.
_WANG2018_SCREENS: tuple[tuple[str, str, str], ...] = (
    ("essentiality", "essentiality", "growth in LB for about 9 generations"),
    ("auxotrophy", "auxotrophy", "growth in MOPS minimal medium"),
    (
        "trp_biosynthesis",
        "trp-biosynthesis",
        "growth in MOPS minimal medium with casamino acids, which spares every amino "
        "acid but tryptophan",
    ),
    (
        "furfural_tolerance",
        "furfural-tolerance",
        "growth in MOPS minimal medium with furfural",
    ),
    (
        "isobutanol_tolerance",
        "isobutanol-tolerance",
        "growth in MOPS minimal medium with isobutanol",
    ),
)

#: The three medium and time points of the Baba 2006 Keio growth assay, each its own
#: task: the condition as :func:`condition_of` spells it, the suffix of the task name,
#: and how the condition reads in prose.
_BABA2006_CONDITIONS: tuple[tuple[str, str, str], ...] = (
    ("LB 22.0 h", "lb-22h", "LB after 22 hours"),
    ("MOPS_MINIMAL 24.0 h", "mops-24h", "MOPS glucose minimal medium after 24 hours"),
    ("MOPS_MINIMAL 48.0 h", "mops-48h", "MOPS glucose minimal medium after 48 hours"),
)


def _wang2018_tasks() -> tuple[TaskSpec, ...]:
    """One task per pooled CRISPRi screen of Wang 2018."""
    return tuple(
        TaskSpec(
            name=f"ecoli-crispri-fitness-wang2018-{suffix}",
            title=f"CRISPRi gene fitness, {screen} screen (Wang 2018)",
            dataset_slug="crispri_gene_fitness_wang2018",
            dataset_module=f"{_ECOLI}.wang2018",
            dataset_class="CrispriGeneFitnessWang2018Dataset",
            assembly_set=_MG1655,
            gene_namespace=_MG1655_BNUMBER,
            kind="single_gene",
            label="environment_response",
            condition_from="screen_id",
            condition=screen,
            n_targets_note=(
                "1 target: median sgRNA fitness of the knockdown under "
                f"{selection}, as a log2 ratio of selective to control reads"
            ),
        )
        for screen, suffix, selection in _WANG2018_SCREENS
    )


def _baba2006_growth_tasks() -> tuple[TaskSpec, ...]:
    """One task per medium and time point of the Baba 2006 Keio growth assay."""
    return tuple(
        TaskSpec(
            name=f"ecoli-growth-yield-baba2006-{suffix}",
            title=f"Growth yield of Keio deletions in {prose} (Baba 2006)",
            dataset_slug="growth_yield_baba2006",
            dataset_module=f"{_ECOLI}.baba2006_growth",
            dataset_class="GrowthYieldBaba2006Dataset",
            # The release names each strain by its MG1655 b-number, so the genes
            # resolve against MG1655 although the Keio strains, and the records,
            # name their BW25113 parent.
            assembly_set=_MG1655,
            records_assembly_set=_BW25113,
            gene_namespace=_MG1655_BNUMBER,
            kind="single_gene",
            label="environment_response",
            condition_from="media_base_and_duration",
            condition=condition,
            n_targets_note=(
                f"1 target: OD600 of a 200-ul culture in {prose}, one number per strain"
            ),
        )
        for condition, suffix, prose in _BABA2006_CONDITIONS
    )


ECOLI_TASKS: dict[str, TaskSpec] = {
    spec.name: spec
    for spec in (
        TaskSpec(
            name="ecoli-growth-rate-campos2018",
            title="Growth rate of single-gene deletions (Campos 2018)",
            dataset_slug="ecoli_growth_rate_campos2018",
            dataset_module=f"{_ECOLI}.campos2018",
            dataset_class="GrowthRateCampos2018Dataset",
            assembly_set=_BW25113,
            gene_namespace=_BW25113_LOCUS_TAG,
            kind="single_gene",
            label="fitness",
            n_targets_note="1 target: maximal growth rate relative to the parent strain",
        ),
        TaskSpec(
            name="ecoli-morphology-campos2018",
            title="Cell shape and cell cycle of single-gene deletions (Campos 2018)",
            dataset_slug="ecoli_morphology_campos2018",
            dataset_module=f"{_ECOLI}.campos2018",
            dataset_class="MorphologyCampos2018Dataset",
            assembly_set=_BW25113,
            gene_namespace=_BW25113_LOCUS_TAG,
            kind="single_gene",
            label="morphology",
            n_targets_note="15 targets: feature means; 6 are nan for strains imaged "
            "without a nucleoid channel",
        ),
        TaskSpec(
            name="ecoli-gene-interaction-babu2014",
            title="Genetic interaction score of double mutants (Babu 2014)",
            dataset_slug="gene_interaction_babu2014",
            dataset_module=f"{_ECOLI}.babu2014",
            dataset_class="GeneInteractionBabu2014Dataset",
            assembly_set=_MG1655,
            gene_namespace=_MG1655_BNUMBER,
            kind="gene_pair",
            label="gene_interaction",
            n_targets_note="1 target: eSGA S-score of the pair",
        ),
        TaskSpec(
            name="ecoli-metabolome-fuhrer2017",
            title="Metabolome of single-gene deletions (Fuhrer 2017)",
            dataset_slug="metabolome_fuhrer2017",
            dataset_module=f"{_ECOLI}.fuhrer2017",
            dataset_class="MetabolomeFuhrer2017Dataset",
            assembly_set=_BW25113,
            gene_namespace=_BW25113_LOCUS_TAG,
            kind="single_gene",
            label="metabolite_level",
            n_targets_note="7,534 targets: modified z-score of each detected ion",
        ),
        TaskSpec(
            name="ecoli-metabolome-rapp2026",
            title="Metabolome of CRISPRi knockdowns (Rapp 2026)",
            dataset_slug="metabolome_rapp2026",
            dataset_module=f"{_ECOLI}.rapp2026",
            dataset_class="MetabolomeRapp2026Dataset",
            assembly_set=_MG1655,
            gene_namespace=_MG1655_BNUMBER,
            kind="single_gene",
            label="metabolite_level",
            n_targets_note="1,321 targets: fold change of each flow-injection mass "
            "feature against its batch median",
        ),
        TaskSpec(
            name="ecoli-growth-auc-rapp2026",
            title="Growth of CRISPRi knockdowns (Rapp 2026)",
            dataset_slug="growth_auc_rapp2026",
            dataset_module=f"{_ECOLI}.rapp2026_platforms",
            dataset_class="GrowthAucRapp2026Dataset",
            assembly_set=_MG1655,
            gene_namespace=_MG1655_BNUMBER,
            kind="single_gene",
            label="fitness",
            n_targets_note="1 target: area under the growth curve relative to the "
            "library median",
        ),
        TaskSpec(
            name="ecoli-targeted-metabolome-rapp2026",
            title="Targeted metabolome of CRISPRi knockdowns (Rapp 2026)",
            dataset_slug="targeted_metabolome_rapp2026",
            dataset_module=f"{_ECOLI}.rapp2026_platforms",
            dataset_class="TargetedMetabolomeRapp2026Dataset",
            assembly_set=_MG1655,
            gene_namespace=_MG1655_BNUMBER,
            kind="single_gene",
            label="metabolite_level",
            n_targets_note="339 targets: fold change of a targeted LC-MS/MS "
            "metabolite against the library median; a record measured 1 to 5 of "
            "them, the metabolites of the gene it knocked down, and the rest are nan",
        ),
        *_wang2018_tasks(),
        *_baba2006_growth_tasks(),
        TaskSpec(
            name="ecoli-gene-essentiality-baba2006",
            title="Essentiality of single genes (Baba 2006)",
            dataset_slug="gene_essentiality_baba2006",
            dataset_module=f"{_ECOLI}.baba2006",
            dataset_class="GeneEssentialityBaba2006Dataset",
            assembly_set=_BW25113,
            gene_namespace=_BW25113_LOCUS_TAG,
            kind="single_gene",
            label="is_essential",
            n_targets_note="1 binary target: whether no deletion strain of the gene "
            "could be constructed, so the gene is called essential",
            headline_metric="auroc",
        ),
    )
}

#: sha256 of each pinned split file in ``torchcell/tasks/data`` (the gzip bytes).
SPLIT_SHA256: dict[str, str] = {
    "ecoli-growth-rate-campos2018": "610640d6bcc07d9ae386502c0e8da25c4e38400b29ff8901eba910c12da8f7ae",
    "ecoli-morphology-campos2018": "610640d6bcc07d9ae386502c0e8da25c4e38400b29ff8901eba910c12da8f7ae",
    "ecoli-gene-interaction-babu2014": "57f69cbc513b3b610e4cd620755df221d64ce53a84dee0db314df94279aaaa99",
    "ecoli-metabolome-fuhrer2017": "eb984703fd287706f8160d5e2dc10267368ba018b9a711ac0f4521a4ed0dfe73",
    "ecoli-metabolome-rapp2026": "02d8532eadf04d9f06443d5296b86616f3da4b7511204828241cb80a8ee9c411",
    "ecoli-growth-auc-rapp2026": "958856fb3ea497805af5b180a6e8b29689ab576fe9f52e32f71914e0c7a9d7d2",
    "ecoli-targeted-metabolome-rapp2026": "f0f36fb2964a585e09897cf9b141f2e190ed9822ac4133758c034b33c92e619f",
    "ecoli-crispri-fitness-wang2018-essentiality": "b00d2571d3359c93cf6e51229381376d50a76d224cfcbd31c8005dbae7585176",
    "ecoli-crispri-fitness-wang2018-auxotrophy": "3a1d065e4bc458c60f2450cc9a7e31cdfa20470076a19b22115f2d23ae7a4392",
    "ecoli-crispri-fitness-wang2018-trp-biosynthesis": "ca26c88f5649189d0938bc62d74212907c030f2b11cbf4a49897e29a3e7f38ae",
    "ecoli-crispri-fitness-wang2018-furfural-tolerance": "4a0ee480e1f62e5ad71b829795201e6cb5c8b25c27f22438d8ef402adda91420",
    "ecoli-crispri-fitness-wang2018-isobutanol-tolerance": "c842ef1c7dd39b2f34410444c7f2cf6cb40b5cbe3bdf9defb451e07f4c13c9e2",
    "ecoli-growth-yield-baba2006-lb-22h": "798ed0bca836cd83ed871e39b9ff5d50e39f925ebd50cd96088ed943615b0356",
    "ecoli-growth-yield-baba2006-mops-24h": "774f61b9c7092a921b022bcac06b2c0eab8d857b6cbe2fe0972ce58d4da9d6c5",
    "ecoli-growth-yield-baba2006-mops-48h": "4d686c9ff5f8be5219c8707e8d5143ffa8a4af92510bab7f30a53cbfc3c5a3ef",
    "ecoli-gene-essentiality-baba2006": "8169ab35a0dcf2a87f88ca9c09c510c2b18c225423ede88333f5ee763bec8262",
}

#: Statuses under which a stored identifier names exactly one gene of the genome.
_RESOLVED = frozenset({GeneNameStatus.CURRENT, GeneNameStatus.RENAMED})


def dataset_root(slug: str) -> str:
    """Where the dataset's store is read from: ``$DATA_ROOT/data/torchcell/<slug>``."""
    return osp.join(os.environ.get("DATA_ROOT", "."), "data/torchcell", slug)


def open_dataset(spec: TaskSpec, root: str | None = None) -> Any:
    """Open the task's dataset with its loader.

    With ``TC_DATA_URL`` set the loader downloads the built store. Without it the
    loader builds the store from the publisher's files, which is slow.
    """
    loader = getattr(importlib.import_module(spec.dataset_module), spec.dataset_class)
    return loader(root=root or dataset_root(spec.dataset_slug))


def match_records(dataset: Any, genome: Any, n_genes: int) -> pd.DataFrame:
    """Match every record of ``dataset`` to genes of ``genome``.

    Each perturbed gene is stored under the identifier its source released.
    ``genome.resolve_gene_name`` maps it to a locus tag of the genome and reports how
    (``current``, ``renamed``, ``non_gene_feature``, ``retired``, ``ambiguous``).

    Args:
        dataset: A loaded torchcell dataset.
        genome: The genome its records name (``genome_for(dataset)``).
        n_genes: Number of perturbed genes a benchmark sample has (1 or 2).

    Returns:
        One row per record: ``record_index``, ``n_perturbations``, and joined by ``|``
        in perturbation order ``stored`` (identifiers as released), ``symbol``,
        ``locus_tag`` (resolved), ``status``, ``gene_namespace`` (the namespace each
        stored identifier is in); then ``eligible`` and ``exclusion_reason`` (empty
        when eligible).
    """
    resolution = {name: genome.resolve_gene_name(name) for name in dataset.gene_set}
    has_protein: dict[str, bool] = {}
    rows = []
    for index in range(len(dataset)):
        perturbations = dataset[index]["experiment"]["genotype"]["perturbations"]
        stored = [p["systematic_gene_name"] for p in perturbations]
        resolved = [resolution[name] for name in stored]
        reason = ""
        if len(stored) != n_genes:
            reason = f"perturbs {len(stored)} genes, the task is about {n_genes}"
        elif any(r.status not in _RESOLVED for r in resolved):
            reason = "a gene does not resolve to a gene of the genome"
        else:
            for r in resolved:
                locus = str(r.systematic_name)
                if locus not in has_protein:
                    protein = genome[locus].protein
                    has_protein[locus] = protein is not None and len(protein.seq) > 0
            if not all(has_protein[str(r.systematic_name)] for r in resolved):
                reason = "a gene has no protein sequence in the genome"
            elif len({str(r.systematic_name) for r in resolved}) != n_genes:
                reason = "the perturbed genes resolve to the same gene"
        rows.append(
            {
                "record_index": index,
                "n_perturbations": len(stored),
                "stored": "|".join(stored),
                "symbol": "|".join(
                    str(p["perturbed_gene_name"]) for p in perturbations
                ),
                "locus_tag": "|".join(str(r.systematic_name or "") for r in resolved),
                "status": "|".join(r.status.value for r in resolved),
                "gene_namespace": "|".join(
                    str(p["gene_namespace"]) for p in perturbations
                ),
                "eligible": reason == "",
                "exclusion_reason": reason,
            }
        )
    return pd.DataFrame(rows)


def condition_of(spec: TaskSpec, experiment: dict[str, Any]) -> str:
    """The condition a record was measured in, as the task's ``condition`` spells it.

    ``spec.condition_from`` says where to read it. ``screen_id`` is the phenotype's
    screen, which is how Wang 2018 names its five pooled CRISPRi selections.
    ``media_base_and_duration`` is the base medium and the incubation time of the
    environment, separated by a space and followed by ``h``, which is how the three
    medium and time points of the Baba 2006 growth assay differ (``"LB 22.0 h"``).

    Args:
        spec: A task whose ``condition_from`` is set.
        experiment: The ``experiment`` part of a record.

    Returns:
        The condition label.

    Raises:
        ValueError: ``spec.condition_from`` is ``None``, so the task is not about one
            condition of several.
    """
    if spec.condition_from == "screen_id":
        return str(experiment["phenotype"]["screen_id"])
    if spec.condition_from == "media_base_and_duration":
        environment = experiment["environment"]
        return (
            f"{environment['media']['base_medium']} {environment['duration_hours']} h"
        )
    raise ValueError(
        f"{spec.name} has no condition_from, so its records have no condition to read"
    )


def exclude_other_conditions(
    dataset: Any, spec: TaskSpec, matched: pd.DataFrame
) -> pd.DataFrame:
    """Set the records measured in another condition than the task's aside.

    Reads the condition of every record that :func:`match_records` found eligible and
    adds a ``condition`` column. A record of another condition becomes not eligible
    with a reason naming both conditions; a record that was already excluded keeps the
    reason it has, which is about its genes, and its condition is read too.

    Args:
        dataset: The loaded dataset ``matched`` was built from.
        spec: A task whose ``condition`` is set.
        matched: The frame :func:`match_records` returned.

    Returns:
        A copy of ``matched`` with ``condition`` added and the records of the other
        conditions marked.

    Raises:
        ValueError: No record of the dataset was measured in ``spec.condition``; the
            message lists the conditions the dataset holds.
    """
    conditions = [
        condition_of(spec, dataset[int(index)]["experiment"])
        for index in matched["record_index"]
    ]
    out = matched.copy()
    out["condition"] = conditions
    if spec.condition not in set(conditions):
        held = sorted(set(conditions))
        raise ValueError(
            f"{spec.name} is about condition {spec.condition!r}, which no record of "
            f"{spec.dataset_class} holds; it holds {held}"
        )
    other = out["eligible"] & (out["condition"] != spec.condition)
    out.loc[other, "exclusion_reason"] = [
        f"measured in condition {condition!r}, the task is about {spec.condition!r}"
        for condition in out.loc[other, "condition"]
    ]
    out.loc[other, "eligible"] = False
    return out


def read_labels(
    dataset: Any, spec: TaskSpec, record_index: npt.NDArray[np.int64]
) -> tuple[npt.NDArray[np.float64], list[str]]:
    """Labels of the given records as ``(n, n_targets)`` and the target names.

    A scalar label is one column named after the label. A label that maps names to
    values (morphology features, ion z-scores) is one column per name, in the order of
    first appearance, with ``nan`` where a record does not hold that name.
    """
    values = [
        dataset[int(i)]["experiment"]["phenotype"][spec.label] for i in record_index
    ]
    if not isinstance(values[0], dict):
        return np.asarray(values, dtype=np.float64).reshape(-1, 1), [spec.label]
    targets: dict[str, int] = {}
    for value in values:
        for name in value:
            targets.setdefault(name, len(targets))
    y = np.full((len(values), len(targets)), np.nan, dtype=np.float64)
    for row, value in enumerate(values):
        for name, level in value.items():
            if level is not None:
                y[row, targets[name]] = float(level)
    return y, list(targets)


def build_task(name: str, root: str | None = None) -> BenchmarkTask:
    """Build a task from its dataset and genome, without splits.

    Args:
        name: A key of :data:`ECOLI_TASKS`.
        root: Dataset root; default ``$DATA_ROOT/data/torchcell/<slug>``.

    Returns:
        The task with ``samples``, ``genes``, ``y``, ``targets``, ``excluded`` and
        ``genome`` set and no splits.

    Raises:
        KeyError: ``name`` is not a task; the message lists the task names.
        ValueError: The records name another genome assembly than the task pins, a
            stored identifier is in another namespace than the task pins, or the
            task's condition is not one the dataset holds.
    """
    if name not in ECOLI_TASKS:
        raise KeyError(f"no task {name!r}; the tasks are {sorted(ECOLI_TASKS)}")
    spec = ECOLI_TASKS[name]
    dataset = open_dataset(spec, root)
    named = reference_assembly_sets(dataset)
    expected = spec.records_assembly_set or spec.assembly_set
    if named != [expected]:
        raise ValueError(f"{name} records name {named}, the task pins [{expected!r}]")
    # The genome is the one whose namespace the stored identifiers are in, which is
    # the assembly the records name unless the task says otherwise.
    genome = load_genome(spec.assembly_set)
    n_genes = 1 if spec.kind == "single_gene" else 2
    matched = match_records(dataset, genome, n_genes)
    if spec.gene_namespace is not None:
        # A control record perturbs no gene, so its joined namespace is empty.
        namespaces = {
            namespace
            for joined in matched["gene_namespace"]
            for namespace in str(joined).split("|")
        }
        held = sorted(namespaces - {""})
        if held != [spec.gene_namespace]:
            raise ValueError(
                f"{name} pins gene namespace {spec.gene_namespace!r}, its records "
                f"hold {held}"
            )
    if spec.condition is not None:
        matched = exclude_other_conditions(dataset, spec, matched)
    samples = matched[matched["eligible"]].drop(
        columns=["eligible", "exclusion_reason"]
    )
    samples = samples.reset_index(drop=True)
    samples.insert(1, "key", samples["locus_tag"])
    excluded = matched[~matched["eligible"]].drop(columns=["eligible"])
    genes = np.array([tags.split("|") for tags in samples["locus_tag"]], dtype=str)
    y, targets = read_labels(
        dataset, spec, samples["record_index"].to_numpy(dtype=np.int64)
    )
    return BenchmarkTask(
        spec, samples, genes, y, targets, excluded.reset_index(drop=True), genome
    )


def write_splits(path: str, task: BenchmarkTask, splits: pd.DataFrame) -> str:
    """Write a split file (gzip CSV, byte-stable) and return its sha256.

    The file has ``record_index``, ``key`` and one column per split holding ``train``,
    ``val`` or ``test`` for every sample of ``task``.
    """
    frame = pd.concat([task.samples[["record_index", "key"]], splits], axis=1)
    text = frame.to_csv(index=False, lineterminator="\n").encode("utf-8")
    buffer = io.BytesIO()
    with gzip.GzipFile(fileobj=buffer, mode="wb", mtime=0, filename="") as handle:
        handle.write(text)
    data = buffer.getvalue()
    with open(path, "wb") as out:
        out.write(data)
    return hashlib.sha256(data).hexdigest()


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

    Opens the dataset (downloading the built store when ``TC_DATA_URL`` is set, building
    it from the publisher's files otherwise), loads the genome its records name (fetched
    when absent), matches records to genes, reads
    the labels and attaches the pinned splits. The samples built here must equal the
    samples the split file was written for, row for row, or this raises.

    Args:
        name: A key of :data:`ECOLI_TASKS`.
        root: Dataset root; default ``$DATA_ROOT/data/torchcell/<slug>``.

    Returns:
        The task; ``task.split(split_name)`` gives train and validation indices and a
        locked test part.

    Raises:
        KeyError: ``name`` is not a task.
        ValueError: The pinned split file fails its sha256 check, or the samples built
            here differ from the samples the split file was written for.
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
