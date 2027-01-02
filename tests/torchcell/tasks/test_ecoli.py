# tests/torchcell/tasks/test_ecoli.py
# [[tests.torchcell.tasks.test_ecoli]]
# https://github.com/Mjvolk3/torchcell/tree/main/tests/torchcell/tasks/test_ecoli.py
"""Tests for ``torchcell.tasks.ecoli`` with fake datasets and a fake genome.

No test opens a real dataset, reads ``DATA_ROOT`` or loads a genome. The fake genome
resolves nine stored names:

- ``geneA`` -> ``bA`` and ``geneB`` -> ``bB`` (current, with proteins ``MKV`` and
  ``MAT``); ``oldC`` -> ``bC`` and ``aliasA`` -> ``bA`` (renamed; ``bC`` has ``MQQ``);
- ``geneN`` -> ``bN`` (current, no protein) and ``geneE`` -> ``bE`` (current, empty
  protein sequence);
- ``geneR`` (retired, kept as ``geneR``), ``geneM`` (ambiguous, no systematic name) and
  ``geneF`` (non-gene feature ``featF``).

Every shipped split file is read through ``read_splits``; their row counts, split
columns and the part sizes of ``random_s0`` are pinned to the files whose sha256 is in
``SPLIT_SHA256``.
"""

from __future__ import annotations

import gzip
import hashlib
import io
from importlib import resources
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from torchcell.sequence.genome.base import GeneNameResolution, GeneNameStatus
from torchcell.tasks import TASKS, ecoli
from torchcell.tasks.ecoli import (
    ECOLI_TASKS,
    SPLIT_SHA256,
    build_task,
    condition_of,
    dataset_root,
    exclude_other_conditions,
    load_task,
    match_records,
    open_dataset,
    read_labels,
    read_splits,
    write_splits,
)
from torchcell.tasks.task import BenchmarkTask, TaskSpec, TestSplitLocked

GROWTH = "ecoli-growth-rate-campos2018"
MORPHOLOGY = "ecoli-morphology-campos2018"
BABU = "ecoli-gene-interaction-babu2014"
FUHRER = "ecoli-metabolome-fuhrer2017"
RAPP_METABOLOME = "ecoli-metabolome-rapp2026"
RAPP_GROWTH = "ecoli-growth-auc-rapp2026"
RAPP_TARGETED = "ecoli-targeted-metabolome-rapp2026"
WANG = "ecoli-crispri-fitness-wang2018"
BABA_YIELD = "ecoli-growth-yield-baba2006"
BABA_ESSENTIAL = "ecoli-gene-essentiality-baba2006"
BW25113 = "ecoli_K12_BW25113_ASM75055v1"
MG1655 = "ecoli_K12_MG1655_ASM584v2"
BW25113_LOCUS_TAG = "ecoli_k12_bw25113_locus_tag"
MG1655_BNUMBER = "ecoli_k12_mg1655_bnumber"
SINGLE_COLUMNS = [
    "record_index",
    "key",
    *(f"random_s{s}" for s in range(5)),
    *(f"{kind}_s{s}" for kind in ("seqid30", "seqid50", "position") for s in range(3)),
]
PAIR_COLUMNS = [
    "record_index",
    "key",
    *(f"random_s{s}" for s in range(5)),
    *(
        f"{kind}gene_holdout_s{s}"
        for kind in ("", "seqid30_", "seqid50_", "position_")
        for s in range(3)
    ),
]
#: (rows, columns, part sizes of random_s0) of each shipped split file.
SHIPPED = {
    GROWTH: (3573, SINGLE_COLUMNS, {"train": 2859, "val": 357, "test": 357}),
    MORPHOLOGY: (3573, SINGLE_COLUMNS, {"train": 2859, "val": 357, "test": 357}),
    BABU: (40658, PAIR_COLUMNS, {"train": 32527, "val": 4066, "test": 4065}),
    FUHRER: (3624, SINGLE_COLUMNS, {"train": 2900, "val": 362, "test": 362}),
    RAPP_METABOLOME: (2990, SINGLE_COLUMNS, {"train": 2392, "val": 300, "test": 298}),
    RAPP_GROWTH: (1513, SINGLE_COLUMNS, {"train": 1211, "val": 151, "test": 151}),
    RAPP_TARGETED: (476, SINGLE_COLUMNS, {"train": 381, "val": 48, "test": 47}),
    f"{WANG}-essentiality": (
        4037,
        SINGLE_COLUMNS,
        {"train": 3230, "val": 404, "test": 403},
    ),
    f"{WANG}-auxotrophy": (
        3925,
        SINGLE_COLUMNS,
        {"train": 3140, "val": 393, "test": 392},
    ),
    f"{WANG}-trp-biosynthesis": (
        3925,
        SINGLE_COLUMNS,
        {"train": 3140, "val": 393, "test": 392},
    ),
    f"{WANG}-furfural-tolerance": (
        3925,
        SINGLE_COLUMNS,
        {"train": 3140, "val": 393, "test": 392},
    ),
    f"{WANG}-isobutanol-tolerance": (
        3925,
        SINGLE_COLUMNS,
        {"train": 3140, "val": 393, "test": 392},
    ),
    f"{BABA_YIELD}-lb-22h": (
        3762,
        SINGLE_COLUMNS,
        {"train": 3010, "val": 376, "test": 376},
    ),
    f"{BABA_YIELD}-mops-24h": (
        3762,
        SINGLE_COLUMNS,
        {"train": 3010, "val": 376, "test": 376},
    ),
    f"{BABA_YIELD}-mops-48h": (
        3761,
        SINGLE_COLUMNS,
        {"train": 3009, "val": 376, "test": 376},
    ),
    BABA_ESSENTIAL: (4010, SINGLE_COLUMNS, {"train": 3208, "val": 401, "test": 401}),
}
SINGLE_GENE_TASKS = [name for name in SHIPPED if name != BABU]
#: (first record_index, last record_index, smallest step between two rows) of each
#: shipped split file. A condition task holds one condition's records of a store that
#: holds several, so its span starts where that condition's block starts (Wang 2018
#: stores a screen's records together) and its step is above one where the conditions
#: are interleaved (Baba 2006 stores the three medium and time points side by side).
RECORD_SPAN = {
    GROWTH: (0, 3662, 1),
    MORPHOLOGY: (0, 3662, 1),
    BABU: (0, 42704, 1),
    FUHRER: (0, 3805, 1),
    RAPP_METABOLOME: (0, 2993, 1),
    RAPP_GROWTH: (0, 1514, 1),
    RAPP_TARGETED: (0, 481, 1),
    f"{WANG}-essentiality": (0, 4141, 1),
    f"{WANG}-auxotrophy": (4142, 8145, 1),
    f"{WANG}-trp-biosynthesis": (8146, 12149, 1),
    f"{WANG}-furfural-tolerance": (12150, 16153, 1),
    f"{WANG}-isobutanol-tolerance": (16154, 20157, 1),
    f"{BABA_YIELD}-lb-22h": (0, 11732, 2),
    f"{BABA_YIELD}-mops-24h": (1, 11733, 2),
    f"{BABA_YIELD}-mops-48h": (2, 11734, 3),
    BABA_ESSENTIAL: (0, 4287, 1),
}
#: Number of distinct keys of each shipped split file, where it is below the number of
#: rows: a gene measured twice, a pair measured twice, or two released identifiers
#: that name one gene.
DISTINCT_KEYS = {
    BABU: 40560,
    RAPP_METABOLOME: 1495,
    RAPP_TARGETED: 406,
    f"{BABA_YIELD}-lb-22h": 3758,
    f"{BABA_YIELD}-mops-24h": 3758,
    f"{BABA_YIELD}-mops-48h": 3758,
    BABA_ESSENTIAL: 4004,
}
#: A task whose samples are not one per gene: the two Rapp 2026 metabolome platforms
#: measured some strains twice, the Baba 2006 collection holds a second strain of a
#: few genes, and two Keio JW ids can name one gene of the genome.
#: The first sample of each task added for experiment 052, read from the built store
#: on GilaHyper on 2026-12-29: (samples, targets, key, target name, label value). The
#: ``data``-marked test reads the stores and checks each one.
FIRST_SAMPLE = {
    RAPP_METABOLOME: (2990, 1321, "b3241", "ppal[M+H]+", 0.9670605697322601),
    RAPP_GROWTH: (1513, 1, "b3241", "fitness", 1.0552338313349228),
    RAPP_TARGETED: (476, 339, "b2836", "1agpe161-2agpe161[M-H]-", 6.529079884292374),
    f"{WANG}-essentiality": (
        4037,
        1,
        "b3332",
        "environment_response",
        -0.0972146206381,
    ),
    f"{WANG}-auxotrophy": (3925, 1, "b3332", "environment_response", 0.860732887516),
    f"{WANG}-trp-biosynthesis": (
        3925,
        1,
        "b3332",
        "environment_response",
        0.0623951091796,
    ),
    f"{WANG}-furfural-tolerance": (
        3925,
        1,
        "b3332",
        "environment_response",
        1.25618816832,
    ),
    f"{WANG}-isobutanol-tolerance": (
        3925,
        1,
        "b3332",
        "environment_response",
        0.505128705955,
    ),
    f"{BABA_YIELD}-lb-22h": (3762, 1, "b0001", "environment_response", 0.848),
    f"{BABA_YIELD}-mops-24h": (3762, 1, "b0001", "environment_response", 0.355),
    f"{BABA_YIELD}-mops-48h": (3761, 1, "b0001", "environment_response", 0.542),
    BABA_ESSENTIAL: (4010, 1, "BW25113_0001", "is_essential", 0.0),
}


class FakeProtein:
    """A protein record: only ``seq`` is read."""

    def __init__(self, seq: str) -> None:
        """Hold the sequence."""
        self.seq = seq


class FakeGene:
    """A gene record: only ``protein`` is read."""

    def __init__(self, protein: FakeProtein | None) -> None:
        """Hold the protein, or None for a gene without one."""
        self.protein = protein


def _resolution(
    name: str, status: GeneNameStatus, systematic: str | None
) -> GeneNameResolution:
    return GeneNameResolution(
        input_name=name, status=status, systematic_name=systematic
    )


class FakeGenome:
    """The nine resolutions and five genes listed in the module docstring."""

    ASSEMBLY_SET = BW25113

    def __init__(self, assembly_set: str = BW25113) -> None:
        """Build the fake under ``assembly_set``; ``lookups`` logs gene reads."""
        self.ASSEMBLY_SET = assembly_set
        self.lookups: list[str] = []
        self._resolutions = {
            "geneA": _resolution("geneA", GeneNameStatus.CURRENT, "bA"),
            "geneB": _resolution("geneB", GeneNameStatus.CURRENT, "bB"),
            "oldC": _resolution("oldC", GeneNameStatus.RENAMED, "bC"),
            "aliasA": _resolution("aliasA", GeneNameStatus.RENAMED, "bA"),
            "geneN": _resolution("geneN", GeneNameStatus.CURRENT, "bN"),
            "geneE": _resolution("geneE", GeneNameStatus.CURRENT, "bE"),
            "geneR": _resolution("geneR", GeneNameStatus.RETIRED, "geneR"),
            "geneM": _resolution("geneM", GeneNameStatus.AMBIGUOUS, None),
            "geneF": _resolution("geneF", GeneNameStatus.NON_GENE_FEATURE, "featF"),
        }
        self._genes = {
            "bA": FakeGene(FakeProtein("MKV")),
            "bB": FakeGene(FakeProtein("MAT")),
            "bC": FakeGene(FakeProtein("MQQ")),
            "bN": FakeGene(None),
            "bE": FakeGene(FakeProtein("")),
        }

    def resolve_gene_name(self, name: str) -> GeneNameResolution:
        """The fixed resolution of ``name``."""
        return self._resolutions[name]

    def __getitem__(self, locus: str) -> FakeGene:
        """The gene at ``locus``, logged in ``lookups``."""
        self.lookups.append(locus)
        return self._genes[locus]


class FakeDataset:
    """Records built from (stored names, symbols, phenotype) triples.

    Every perturbation carries ``namespace`` as its ``gene_namespace``, and every
    record the same ``environment``, so a task that pins a namespace or reads a
    condition can be built from one of these.
    """

    def __init__(
        self,
        records: list[tuple[list[str], list[str], dict[str, Any]]],
        namespace: str = BW25113_LOCUS_TAG,
        environments: list[dict[str, Any]] | None = None,
    ) -> None:
        """Wrap each triple as a record with one perturbation per stored name."""
        self._items = [
            {
                "experiment": {
                    "genotype": {
                        "perturbations": [
                            {
                                "systematic_gene_name": name,
                                "perturbed_gene_name": sym,
                                "gene_namespace": namespace,
                            }
                            for name, sym in zip(names, symbols, strict=True)
                        ]
                    },
                    "phenotype": phenotype,
                    "environment": environment,
                }
            }
            for (names, symbols, phenotype), environment in zip(
                records, environments or [{} for _ in records], strict=True
            )
        ]
        self.gene_set = sorted({n for names, _, _ in records for n in names})

    def __len__(self) -> int:
        """Number of records."""
        return len(self._items)

    def __getitem__(self, index: int) -> dict[str, Any]:
        """The record at ``index``."""
        return self._items[index]


def single_gene_dataset() -> FakeDataset:
    return FakeDataset(
        [
            (["geneA"], ["aaaA"], {"fitness": 0.5}),
            (["geneA", "geneB"], ["aaaA", "bbbB"], {"fitness": 0.6}),
            (["geneR"], ["rrrR"], {"fitness": 0.7}),
            (["geneM"], ["mmmM"], {"fitness": 0.8}),
            (["geneN"], ["nnnN"], {"fitness": 0.9}),
            (["geneE"], ["eeeE"], {"fitness": 1.0}),
            (["oldC"], ["cccC"], {"fitness": 1.25}),
            (["geneF"], ["fffF"], {"fitness": 1.5}),
            ([], [], {"fitness": 2.0}),
        ]
    )


NOT_RESOLVED = "a gene does not resolve to a gene of the genome"
NO_PROTEIN = "a gene has no protein sequence in the genome"


def test_match_records_single_gene_exact() -> None:
    genome = FakeGenome()
    out = match_records(single_gene_dataset(), genome, n_genes=1)
    expected = pd.DataFrame(
        {
            "record_index": [0, 1, 2, 3, 4, 5, 6, 7, 8],
            "n_perturbations": [1, 2, 1, 1, 1, 1, 1, 1, 0],
            "stored": [
                "geneA",
                "geneA|geneB",
                "geneR",
                "geneM",
                "geneN",
                "geneE",
                "oldC",
                "geneF",
                "",
            ],
            "symbol": [
                "aaaA",
                "aaaA|bbbB",
                "rrrR",
                "mmmM",
                "nnnN",
                "eeeE",
                "cccC",
                "fffF",
                "",
            ],
            "locus_tag": ["bA", "bA|bB", "geneR", "", "bN", "bE", "bC", "featF", ""],
            "status": [
                "current",
                "current|current",
                "retired",
                "ambiguous",
                "current",
                "current",
                "renamed",
                "non_gene_feature",
                "",
            ],
            "gene_namespace": [
                BW25113_LOCUS_TAG,
                f"{BW25113_LOCUS_TAG}|{BW25113_LOCUS_TAG}",
                BW25113_LOCUS_TAG,
                BW25113_LOCUS_TAG,
                BW25113_LOCUS_TAG,
                BW25113_LOCUS_TAG,
                BW25113_LOCUS_TAG,
                BW25113_LOCUS_TAG,
                "",
            ],
            "eligible": [True, False, False, False, False, False, True, False, False],
            "exclusion_reason": [
                "",
                "perturbs 2 genes, the task is about 1",
                NOT_RESOLVED,
                NOT_RESOLVED,
                NO_PROTEIN,
                NO_PROTEIN,
                "",
                NOT_RESOLVED,
                "perturbs 0 genes, the task is about 1",
            ],
        }
    )
    pd.testing.assert_frame_equal(out, expected)
    # Each resolved locus is looked up in the genome once.
    assert genome.lookups == ["bA", "bN", "bE", "bC"]


def test_match_records_gene_pair_exact() -> None:
    dataset = FakeDataset(
        [
            (["geneA", "geneB"], ["aaaA", "bbbB"], {"gene_interaction": -0.1}),
            (["geneA", "aliasA"], ["aaaA", "aaaA2"], {"gene_interaction": 0.2}),
            (["geneA"], ["aaaA"], {"gene_interaction": 0.3}),
            (["geneA", "geneN"], ["aaaA", "nnnN"], {"gene_interaction": 0.4}),
            (["geneB", "geneR"], ["bbbB", "rrrR"], {"gene_interaction": 0.5}),
            (["oldC", "geneB"], ["cccC", "bbbB"], {"gene_interaction": 0.6}),
        ],
        namespace=MG1655_BNUMBER,
    )
    out = match_records(dataset, FakeGenome(), n_genes=2)
    assert out["gene_namespace"].tolist() == [
        f"{MG1655_BNUMBER}|{MG1655_BNUMBER}",
        f"{MG1655_BNUMBER}|{MG1655_BNUMBER}",
        MG1655_BNUMBER,
        f"{MG1655_BNUMBER}|{MG1655_BNUMBER}",
        f"{MG1655_BNUMBER}|{MG1655_BNUMBER}",
        f"{MG1655_BNUMBER}|{MG1655_BNUMBER}",
    ]
    assert out["locus_tag"].tolist() == [
        "bA|bB",
        "bA|bA",
        "bA",
        "bA|bN",
        "bB|geneR",
        "bC|bB",
    ]
    assert out["status"].tolist() == [
        "current|current",
        "current|renamed",
        "current",
        "current|current",
        "current|retired",
        "renamed|current",
    ]
    assert out["eligible"].tolist() == [True, False, False, False, False, True]
    assert out["exclusion_reason"].tolist() == [
        "",
        "the perturbed genes resolve to the same gene",
        "perturbs 1 genes, the task is about 2",
        NO_PROTEIN,
        NOT_RESOLVED,
        "",
    ]


def test_read_labels_scalar() -> None:
    y, targets = read_labels(
        single_gene_dataset(), ECOLI_TASKS[GROWTH], np.array([6, 0, 2], dtype=np.int64)
    )
    assert targets == ["fitness"]
    assert y.dtype == np.float64
    np.testing.assert_array_equal(y, np.array([[1.25], [0.5], [0.7]]))


def test_read_labels_dict_with_missing_key_gives_nan() -> None:
    dataset = FakeDataset(
        [
            (["geneA"], ["aaaA"], {"morphology": {"length": 2.0, "width": 1.0}}),
            (["geneB"], ["bbbB"], {"morphology": {"width": 0.8, "area": 3.0}}),
            (["oldC"], ["cccC"], {"morphology": {"length": None, "area": 4.5}}),
        ]
    )
    y, targets = read_labels(
        dataset, ECOLI_TASKS[MORPHOLOGY], np.array([0, 1, 2], dtype=np.int64)
    )
    assert targets == ["length", "width", "area"]
    np.testing.assert_array_equal(
        y, np.array([[2.0, 1.0, np.nan], [np.nan, 0.8, 3.0], [np.nan, np.nan, 4.5]])
    )


def test_dataset_root(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DATA_ROOT", "/fake/root")
    assert dataset_root("toy_slug") == "/fake/root/data/torchcell/toy_slug"
    monkeypatch.delenv("DATA_ROOT")
    assert dataset_root("toy_slug") == "./data/torchcell/toy_slug"


def test_open_dataset_calls_loader_with_root(monkeypatch: pytest.MonkeyPatch) -> None:
    spec = ECOLI_TASKS[GROWTH].model_copy(
        update={"dataset_module": "types", "dataset_class": "SimpleNamespace"}
    )
    assert open_dataset(spec, root="/given").root == "/given"
    monkeypatch.setenv("DATA_ROOT", "/fake/root")
    assert (
        open_dataset(spec).root
        == "/fake/root/data/torchcell/ecoli_growth_rate_campos2018"
    )


def _patch_sources(
    monkeypatch: pytest.MonkeyPatch,
    genome: FakeGenome,
    dataset: FakeDataset | None = None,
    named: list[str] | None = None,
) -> None:
    """Make ``build_task`` read a fake dataset and a fake genome.

    ``named`` is what the dataset's records name; by default the genome's own
    assembly set, which is what every task but Baba 2006 growth yield has.
    """
    source = dataset if dataset is not None else single_gene_dataset()
    monkeypatch.setattr(ecoli, "open_dataset", lambda spec, root: source)
    monkeypatch.setattr(ecoli, "load_genome", lambda assembly_set: genome)
    monkeypatch.setattr(
        ecoli,
        "reference_assembly_sets",
        lambda loaded: named if named is not None else [genome.ASSEMBLY_SET],
    )


def test_build_task_exact(monkeypatch: pytest.MonkeyPatch) -> None:
    genome = FakeGenome()
    _patch_sources(monkeypatch, genome)
    task = build_task(GROWTH)
    assert task.spec == ECOLI_TASKS[GROWTH]
    assert task.genome is genome
    assert task.split_names == []
    pd.testing.assert_frame_equal(
        task.samples,
        pd.DataFrame(
            {
                "record_index": [0, 6],
                "key": ["bA", "bC"],
                "n_perturbations": [1, 1],
                "stored": ["geneA", "oldC"],
                "symbol": ["aaaA", "cccC"],
                "locus_tag": ["bA", "bC"],
                "status": ["current", "renamed"],
                "gene_namespace": [BW25113_LOCUS_TAG, BW25113_LOCUS_TAG],
            }
        ),
    )
    np.testing.assert_array_equal(task.genes, np.array([["bA"], ["bC"]]))
    np.testing.assert_array_equal(task.y, np.array([[0.5], [1.25]]))
    assert task.targets == ["fitness"]
    assert task.excluded.columns.tolist() == [
        "record_index",
        "n_perturbations",
        "stored",
        "symbol",
        "locus_tag",
        "status",
        "gene_namespace",
        "exclusion_reason",
    ]
    assert task.excluded["record_index"].tolist() == [1, 2, 3, 4, 5, 7, 8]
    assert task.excluded.index.tolist() == [0, 1, 2, 3, 4, 5, 6]


def test_build_task_rejects_other_assembly(monkeypatch: pytest.MonkeyPatch) -> None:
    _patch_sources(monkeypatch, FakeGenome(), named=["other_set"])
    with pytest.raises(ValueError) as info:
        build_task(GROWTH)
    assert str(info.value) == (
        f"{GROWTH} records name ['other_set'], the task pins ['{BW25113}']"
    )


def test_build_task_takes_the_assembly_the_task_pins_not_the_records(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Baba 2006 growth yield resolves against MG1655, its records name BW25113.

    The genome a task resolves against is the one whose namespace the stored
    identifiers are in, which ``records_assembly_set`` says is not the assembly the
    records name.
    """
    name = f"{BABA_YIELD}-lb-22h"
    spec = ECOLI_TASKS[name]
    assert (spec.assembly_set, spec.records_assembly_set) == (MG1655, BW25113)
    genome = FakeGenome(assembly_set=MG1655)
    dataset = FakeDataset(
        [(["geneA"], ["aaaA"], {"environment_response": 0.5})],
        namespace=MG1655_BNUMBER,
        environments=[{"media": {"base_medium": "LB"}, "duration_hours": 22.0}],
    )
    _patch_sources(monkeypatch, genome, dataset=dataset, named=[BW25113])
    task = build_task(name)
    assert task.genome is genome
    assert len(task) == 1


def test_build_task_rejects_other_gene_namespace(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_sources(
        monkeypatch,
        FakeGenome(),
        dataset=FakeDataset(
            [(["geneA"], ["aaaA"], {"fitness": 0.5})], namespace=MG1655_BNUMBER
        ),
    )
    with pytest.raises(ValueError) as info:
        build_task(GROWTH)
    assert str(info.value) == (
        f"{GROWTH} pins gene namespace '{BW25113_LOCUS_TAG}', its records hold "
        f"['{MG1655_BNUMBER}']"
    )


def _condition_dataset() -> FakeDataset:
    """Two genes measured in two screens each, and one gene that resolves to nothing."""
    return FakeDataset(
        [
            (["geneA"], ["aaaA"], {"environment_response": 0.1, "screen_id": "one"}),
            (["geneA"], ["aaaA"], {"environment_response": 0.2, "screen_id": "two"}),
            (["oldC"], ["cccC"], {"environment_response": 0.3, "screen_id": "one"}),
            (["oldC"], ["cccC"], {"environment_response": 0.4, "screen_id": "two"}),
            (["geneR"], ["rrrR"], {"environment_response": 0.5, "screen_id": "one"}),
        ],
        namespace=MG1655_BNUMBER,
    )


def test_condition_of_reads_the_screen() -> None:
    spec = ECOLI_TASKS[f"{WANG}-auxotrophy"]
    assert spec.condition_from == "screen_id"
    experiment = {"phenotype": {"screen_id": "auxotrophy"}}
    assert condition_of(spec, experiment) == "auxotrophy"


def test_condition_of_reads_the_medium_and_the_time() -> None:
    spec = ECOLI_TASKS[f"{BABA_YIELD}-mops-48h"]
    assert spec.condition_from == "media_base_and_duration"
    assert spec.condition == "MOPS_MINIMAL 48.0 h"
    experiment = {
        "environment": {
            "media": {"base_medium": "MOPS_MINIMAL"},
            "duration_hours": 48.0,
        }
    }
    assert condition_of(spec, experiment) == "MOPS_MINIMAL 48.0 h"


def test_condition_of_refuses_a_task_with_one_condition() -> None:
    with pytest.raises(ValueError) as info:
        condition_of(ECOLI_TASKS[GROWTH], {"phenotype": {}})
    assert str(info.value) == (
        f"{GROWTH} has no condition_from, so its records have no condition to read"
    )


def test_exclude_other_conditions_marks_the_other_screens() -> None:
    dataset = _condition_dataset()
    spec = ECOLI_TASKS[f"{WANG}-essentiality"].model_copy(update={"condition": "one"})
    matched = match_records(dataset, FakeGenome(), n_genes=1)
    out = exclude_other_conditions(dataset, spec, matched)
    assert out["condition"].tolist() == ["one", "two", "one", "two", "one"]
    assert out["eligible"].tolist() == [True, False, True, False, False]
    assert out["exclusion_reason"].tolist() == [
        "",
        "measured in condition 'two', the task is about 'one'",
        "",
        "measured in condition 'two', the task is about 'one'",
        NOT_RESOLVED,
    ]
    # The frame match_records returned is not changed.
    assert "condition" not in matched.columns
    assert matched["eligible"].tolist() == [True, True, True, True, False]


def test_exclude_other_conditions_refuses_a_condition_no_record_holds() -> None:
    dataset = _condition_dataset()
    spec = ECOLI_TASKS[f"{WANG}-essentiality"].model_copy(update={"condition": "three"})
    matched = match_records(dataset, FakeGenome(), n_genes=1)
    with pytest.raises(ValueError) as info:
        exclude_other_conditions(dataset, spec, matched)
    assert str(info.value) == (
        f"{WANG}-essentiality is about condition 'three', which no record of "
        "CrispriGeneFitnessWang2018Dataset holds; it holds ['one', 'two']"
    )


def test_build_task_keeps_one_condition(monkeypatch: pytest.MonkeyPatch) -> None:
    dataset = _condition_dataset()
    monkeypatch.setitem(
        ecoli.ECOLI_TASKS,
        "toy-condition",
        ECOLI_TASKS[f"{WANG}-essentiality"].model_copy(
            update={"name": "toy-condition", "condition": "two"}
        ),
    )
    _patch_sources(
        monkeypatch, FakeGenome(assembly_set=MG1655), dataset=dataset, named=[MG1655]
    )
    task = build_task("toy-condition")
    assert task.samples["record_index"].tolist() == [1, 3]
    assert task.samples["condition"].tolist() == ["two", "two"]
    np.testing.assert_array_equal(task.y, np.array([[0.2], [0.4]]))
    assert task.excluded["record_index"].tolist() == [0, 2, 4]
    assert task.excluded["exclusion_reason"].tolist() == [
        "measured in condition 'one', the task is about 'two'",
        "measured in condition 'one', the task is about 'two'",
        NOT_RESOLVED,
    ]


def test_build_task_unknown_name_raises_key_error() -> None:
    with pytest.raises(KeyError):
        build_task("no-such-task")


def test_load_task_attaches_pinned_splits(monkeypatch: pytest.MonkeyPatch) -> None:
    _patch_sources(monkeypatch, FakeGenome())
    pinned = pd.DataFrame(
        {"record_index": ["0", "6"], "key": ["bA", "bC"], "random_s0": ["val", "test"]}
    )
    monkeypatch.setattr(ecoli, "read_splits", lambda name: pinned)
    task = load_task(GROWTH)
    assert task.split_names == ["random_s0"]
    split = task.split("random_s0")
    np.testing.assert_array_equal(split.train, np.array([], dtype=np.int64))
    np.testing.assert_array_equal(split.val, np.array([0]))
    assert split.sizes() == {"train": 0, "val": 1, "test": 1}


def test_load_task_rejects_mismatched_samples(monkeypatch: pytest.MonkeyPatch) -> None:
    _patch_sources(monkeypatch, FakeGenome())
    pinned = pd.DataFrame(
        {
            "record_index": ["0", "6", "7"],
            "key": ["bA", "bC", "featF"],
            "random_s0": ["train", "val", "test"],
        }
    )
    monkeypatch.setattr(ecoli, "read_splits", lambda name: pinned)
    with pytest.raises(ValueError) as info:
        load_task(GROWTH)
    assert str(info.value) == (
        f"the samples built for {GROWTH} differ from the pinned split file's "
        "(2 built, 3 pinned)"
    )


def _toy_task() -> BenchmarkTask:
    spec = TaskSpec(**{**ECOLI_TASKS[GROWTH].model_dump(), "name": "toy"})
    samples = pd.DataFrame({"record_index": [0, 6, 9], "key": ["bA", "bC", "bB"]})
    return BenchmarkTask(
        spec,
        samples,
        np.array([["bA"], ["bC"], ["bB"]]),
        np.zeros((3, 1)),
        ["fitness"],
        pd.DataFrame(),
        None,
    )


TOY_SPLITS = pd.DataFrame(
    {"random_s0": ["train", "test", "val"], "position_s0": ["val", "train", "test"]}
)
TOY_CSV = (
    "record_index,key,random_s0,position_s0\n"
    "0,bA,train,val\n"
    "6,bC,test,train\n"
    "9,bB,val,test\n"
)


def test_write_splits_is_byte_stable_and_round_trips(tmp_path: Path) -> None:
    first, second = tmp_path / "a.splits.csv.gz", tmp_path / "b.splits.csv.gz"
    digest_a = write_splits(str(first), _toy_task(), TOY_SPLITS)
    digest_b = write_splits(str(second), _toy_task(), TOY_SPLITS)
    data = first.read_bytes()
    assert digest_a == digest_b
    assert data == second.read_bytes()
    assert digest_a == hashlib.sha256(data).hexdigest()
    # gzip header: no FNAME flag (byte 3) and mtime zero (bytes 4-7).
    assert data[:2] == b"\x1f\x8b"
    assert data[3] == 0
    assert data[4:8] == b"\x00\x00\x00\x00"
    assert gzip.decompress(data).decode("utf-8") == TOY_CSV
    frame = pd.read_csv(io.BytesIO(gzip.decompress(data)), dtype=str)
    pd.testing.assert_frame_equal(
        frame,
        pd.DataFrame(
            {
                "record_index": ["0", "6", "9"],
                "key": ["bA", "bC", "bB"],
                "random_s0": ["train", "test", "val"],
                "position_s0": ["val", "train", "test"],
            }
        ),
    )


def test_task_registry_matches_shipped_files() -> None:
    assert list(ECOLI_TASKS) == list(SHIPPED)
    assert sorted(SPLIT_SHA256) == sorted(ECOLI_TASKS)
    assert {
        name for name, spec in ECOLI_TASKS.items() if spec.kind != "single_gene"
    } == {BABU}
    assert {name: spec.kind for name, spec in ECOLI_TASKS.items()}[BABU] == "gene_pair"
    # Only the Baba 2006 essentiality task has a binary label, and only it is scored
    # by AUROC rather than by the Pearson correlation.
    assert {
        name for name, spec in ECOLI_TASKS.items() if spec.headline_metric == "auroc"
    } == {BABA_ESSENTIAL}
    assert ECOLI_TASKS[BABA_ESSENTIAL].label == "is_essential"
    # A task is about one condition exactly when its dataset measured several.
    assert {
        name for name, spec in ECOLI_TASKS.items() if spec.condition is not None
    } == {
        f"{WANG}-{s}"
        for s in (
            "essentiality",
            "auxotrophy",
            "trp-biosynthesis",
            "furfural-tolerance",
            "isobutanol-tolerance",
        )
    } | {f"{BABA_YIELD}-{c}" for c in ("lb-22h", "mops-24h", "mops-48h")}
    for name, spec in ECOLI_TASKS.items():
        assert (spec.condition is None) == (spec.condition_from is None), name
        assert spec.gene_namespace in {BW25113_LOCUS_TAG, MG1655_BNUMBER}, name
        # The namespace of the identifiers names the genome they resolve against.
        assert spec.assembly_set == (
            BW25113 if spec.gene_namespace == BW25113_LOCUS_TAG else MG1655
        ), name
    shipped = sorted(
        entry.name
        for entry in resources.files("torchcell.tasks").joinpath("data").iterdir()
        if entry.name.endswith(".splits.csv.gz")
    )
    # Every task of every organism ships exactly one split file, and the package
    # data directory holds no file that no task names.
    assert shipped == sorted(f"{name}.splits.csv.gz" for name in TASKS)
    # The two Campos 2018 tasks share one sample set, hence one split file.
    assert SPLIT_SHA256[GROWTH] == SPLIT_SHA256[MORPHOLOGY]


@pytest.mark.parametrize("name", list(SHIPPED))
def test_read_splits_shipped_file(name: str) -> None:
    data = (
        resources.files("torchcell.tasks")
        .joinpath(f"data/{name}.splits.csv.gz")
        .read_bytes()
    )
    assert hashlib.sha256(data).hexdigest() == SPLIT_SHA256[name]
    frame = read_splits(name)
    rows, columns, random_s0 = SHIPPED[name]
    assert frame.shape == (rows, len(columns))
    assert frame.columns.tolist() == columns
    indices = frame["record_index"].astype(int)
    first, last, step = RECORD_SPAN[name]
    # Record indices run over the task's span in increasing order, one per row.
    assert (int(indices.iloc[0]), int(indices.iloc[-1])) == (first, last)
    assert int(indices.diff().min()) == step
    parts = frame[columns[2:]]
    assert sorted(pd.unique(parts.to_numpy().ravel()).tolist()) == [
        "test",
        "train",
        "val",
    ]
    counts = frame["random_s0"].value_counts().to_dict()
    assert counts == random_s0


def test_read_splits_rejects_wrong_digest(monkeypatch: pytest.MonkeyPatch) -> None:
    pinned = SPLIT_SHA256[GROWTH]
    monkeypatch.setitem(ecoli.SPLIT_SHA256, GROWTH, "0" * 64)
    with pytest.raises(ValueError) as info:
        read_splits(GROWTH)
    assert str(info.value) == (
        f"split file of {GROWTH} has sha256 {pinned}, pinned {'0' * 64}"
    )


@pytest.mark.parametrize("name", list(SHIPPED))
def test_no_key_in_two_parts_of_any_column(name: str) -> None:
    frame = read_splits(name)
    columns = SHIPPED[name][1][2:]
    parts_per_key = frame.groupby("key")[columns].nunique()
    assert parts_per_key.to_numpy().max() == 1
    # A single-gene task holds each gene once, unless its dataset measured a gene
    # twice or two released identifiers name one gene of the genome.
    expected = DISTINCT_KEYS.get(name, len(frame))
    assert frame["key"].nunique() == expected
    if name in SINGLE_GENE_TASKS:
        assert "|" not in "".join(frame["key"])


def test_gene_holdout_pairs_hold_an_unseen_gene() -> None:
    frame = read_splits(BABU)
    genes = frame["key"].str.split("|", expand=True)
    a, b = genes[0], genes[1]
    holdout = [c for c in PAIR_COLUMNS[2:] if "gene_holdout" in c]
    assert len(holdout) == 12
    for column in holdout:
        part = frame[column]
        seen_train = set(a[part == "train"]) | set(b[part == "train"])
        seen_fit = seen_train | set(a[part == "val"]) | set(b[part == "val"])
        held = part != "train"
        test = part == "test"
        # Every validation or test pair holds a gene no training pair holds, and
        # every test pair holds a gene no training or validation pair holds.
        assert int((a[held].isin(seen_train) & b[held].isin(seen_train)).sum()) == 0
        assert int((a[test].isin(seen_fit) & b[test].isin(seen_fit)).sum()) == 0


@pytest.mark.parametrize("name", list(FIRST_SAMPLE))
def test_shipped_split_file_keys_are_genes_of_the_task_genome(name: str) -> None:
    """A key of a task added for 052 is a locus tag of the genome the task pins.

    MG1655 locus tags are ``b`` and four digits, BW25113 locus tags are
    ``BW25113_`` and four digits, and the two Baba 2006 tasks are the pair that
    differ: the growth yield releases MG1655 b-numbers and the essentiality releases
    Keio JW ids, which resolve to BW25113 locus tags.
    """
    keys = read_splits(name)["key"]
    pattern = (
        r"BW25113_\d{4}" if ECOLI_TASKS[name].assembly_set == BW25113 else r"b\d{4}"
    )
    assert keys.str.fullmatch(pattern).all()


def _built_task(name: str) -> BenchmarkTask:
    """The task from the dev-tree store, skipped when that store is absent."""
    root = dataset_root(ECOLI_TASKS[name].dataset_slug)
    if not Path(root, "processed").is_dir():
        pytest.skip(f"no built store at {root}; run with the real DATA_ROOT")
    return load_task(name)


@pytest.mark.data
@pytest.mark.parametrize("name", list(FIRST_SAMPLE))
def test_built_task_matches_the_pinned_first_sample(name: str) -> None:
    """Load a task from the built store and check its first sample and its counts."""
    samples, targets, key, target, value = FIRST_SAMPLE[name]
    task = _built_task(name)
    assert (len(task), task.y.shape[1]) == (samples, targets)
    assert task.samples["key"].iloc[0] == key
    assert task.targets[task.targets.index(target)] == target
    assert task.y[0, task.targets.index(target)] == value
    assert task.split_names == SHIPPED[name][1][2:]


@pytest.mark.data
@pytest.mark.parametrize("name", list(FIRST_SAMPLE))
def test_built_task_locks_its_test_part(name: str) -> None:
    """Every split of a task added for 052 keeps its test part locked."""
    task = _built_task(name)
    for split_name in task.split_names:
        with pytest.raises(TestSplitLocked):
            task.split(split_name).test
