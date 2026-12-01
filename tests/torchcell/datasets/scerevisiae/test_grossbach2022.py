# tests/torchcell/datasets/scerevisiae/test_grossbach2022.py
# [[tests.torchcell.datasets.scerevisiae.test_grossbach2022]]
# https://github.com/Mjvolk3/torchcell/tree/main/tests/torchcell/datasets/scerevisiae/test_grossbach2022.py
"""Tests for the five Grossbach 2022 loaders (one per trait sheet).

Hermetic part: three hand-sized workbooks shaped like the release (trait sheets,
culture metadata, ``fullGenotype``) are written under ``<root>/raw/`` so PyG skips
``download()``; the genomes-tier parent refs are a stand-in. Fixture, five cultures:

    LG1, LG2 BY4716     LG3 1.1.a (segregant)     LG4 RM11-1a
    LG5 9.9.z           (proteome and phosphopeptides only; no genotype column: held out)

    fullGenotype  chrI 100 200 300 400, chrII 50 60
        BY4716    0 0 0 0 | 0 0      -> 2 blocks, parent 1
        RM11-1a   1 1 1 1 | 1 1      -> 2 blocks, parent 2
        1.1.a     0 NA 0 1 | 1 1     -> chrI 100-300 p1 n2, chrI 400 p2 n1, chrII p2 n2

Every stored record carries each released cell: a number in the value map, an ``NA`` as
a per-key gap. The reference is the mean of the two BY4716 cultures.

Real-data part (``slow`` and ``data``): the five stores built from the pinned raw
mirror: 150, 161, 160, 150 and 150 records, every released cell partitioned into stored
values, stored ``NA`` gaps and the nine held-out cultures, named cells equal to the
workbook, and every quote audited against its source.
"""

from __future__ import annotations

import json
import os
import os.path as osp
import statistics
from pathlib import Path
from typing import Any

import openpyxl
import pytest

import torchcell.datasets.scerevisiae.grossbach2022 as m
from torchcell.datamodels.schema import (
    ArtifactRef,
    MolecularLayer,
    MolecularTraitResidualPhenotype,
    Phosphopeptide,
    PhosphopeptideAbundancePhenotype,
    ProteinAbundancePhenotype,
    RNASeqLogExpressionPhenotype,
    SegregantGenotype,
)
from torchcell.datasets.scerevisiae.bloom2019 import ParentAssemblyRefs
from torchcell.verification.sourced import ProvenanceGapReason

_TAR_SHA = "1" * 64
_S288C_SHA = "2" * 64
_ASSEMBLIES = ParentAssemblyRefs(
    index={"AAA": "1011Assemblies/AAA.re.fa"},
    tarball=ArtifactRef(
        tier="genomes",
        key="peter2018_1011_assemblies",
        path="1011Assemblies.tar.gz",
        sha256=_TAR_SHA,
    ),
    s288c=ArtifactRef(
        tier="genomes",
        key="sgd_S288C_R64-4-1_20230830",
        path="S288C_reference_sequence_R64-4-1_20230830.fsa",
        sha256=_S288C_SHA,
    ),
)

_CULTURES = ["LG1", "LG2", "LG3", "LG4"]
_STRAINS = {
    "LG1": "BY4716",
    "LG2": "BY4716",
    "LG3": "1.1.a",
    "LG4": "RM11-1a",
    "LG5": "9.9.z",
    "LG6": "BY4724",  # in the metadata, in no trait sheet
}
_PEP_A = "FGSDDEEADAEAEK(1P)_1"
_PEP_B = "TSTFC[UniMod:4]GTPEFMAPEILK(2P)_3"
NA = "NA"

#: sheet -> (header, rows)
_SHEETS: dict[str, tuple[list[str], list[list[Any]]]] = {
    "transcriptome": (
        ["gene", *_CULTURES],
        [["YAL001C", 9.5, 9.7, 9.0, 8.0], ["YAL002W", 1.25, 1.75, 2.0, 3.0]],
    ),
    "protein residuals": (
        ["gene", *_CULTURES],
        [["YAL001C", -0.5, 0.5, NA, 1.0], ["YAL002W", 0.25, 0.75, -1.0, -2.0]],
    ),
    "proteome": (
        ["gene", *_CULTURES, "LG5"],
        [["Q0085", 15.0, 16.0, NA, 17.0, 14.0], ["YAL001C", NA, 12.0, 13.0, 11.0, NA]],
    ),
    "phosphoresiduals": (
        ["peptide", "protein", *_CULTURES],
        [
            [_PEP_A, "YAL003W", -0.125, 0.125, 0.5, NA],
            [_PEP_B, "YAL038W", 1.0, 2.0, 3.0, 4.0],
        ],
    ),
    "phosphopeptides": (
        ["peptide", "protein", *_CULTURES, "LG5"],
        [
            [_PEP_A, "YAL003W", 13.0, 14.0, 15.0, NA, 1.0],
            [_PEP_B, "YAL038W", 10.0, 12.0, NA, 9.0, NA],
        ],
    ),
}
_GENOTYPE_HEADER = ["CHROM", "POS", "REF", "ALT", "BY4716", "RM11-1a", "1.1.a"]
_GENOTYPE_ROWS: list[list[Any]] = [
    ["chrI", 100, "A", "G", 0, 1, 0],
    ["chrI", 200, "C", "T", 0, 1, NA],
    ["chrI", 300, "G", "A", 0, 1, 0],
    ["chrI", 400, "T", "C", 0, 1, 1],
    ["chrII", 50, "A", "T", 0, 1, 1],
    ["chrII", 60, "C", "G", 0, 1, 1],
]

#: layer -> (n_traits, n_cultures, NA, held cultures, held measured, held NA)
_COUNTS: dict[m.SheetLayer, tuple[int, int, int, int, int, int]] = {
    m.SheetLayer.transcript: (2, 4, 0, 0, 0, 0),
    m.SheetLayer.protein_residual: (2, 4, 1, 0, 0, 0),
    m.SheetLayer.protein: (2, 5, 3, 1, 1, 1),
    m.SheetLayer.phospho_residual: (2, 4, 1, 0, 0, 0),
    m.SheetLayer.phosphopeptide: (2, 5, 3, 1, 1, 1),
}


def _workbook(path: Path, sheets: dict[str, tuple[list[str], list[list[Any]]]]) -> None:
    book = openpyxl.Workbook()
    book.remove(book.active)
    book.create_sheet("Description").append(["synthetic"])
    for name, (header, rows) in sheets.items():
        sheet = book.create_sheet(name)
        sheet.append(header)
        for row in rows:
            sheet.append(row)
    book.save(path)


def _write_raw(raw: Path) -> None:
    raw.mkdir(parents=True)
    _workbook(raw / m.TRAITS_FILE, _SHEETS)
    _workbook(
        raw / m.METADATA_FILE,
        {
            "metadata": (
                ["culture", "strain", "OD"],
                [[c, s, 0.8] for c, s in _STRAINS.items()],
            )
        },
    )
    _workbook(
        raw / m.GENOTYPE_FILE, {"fullGenotype": (_GENOTYPE_HEADER, _GENOTYPE_ROWS)}
    )


@pytest.fixture
def synthetic(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """The synthetic SHEETS counts, the stand-in parent refs and a shared raw dir."""
    for layer, (traits, cultures, na, held, held_m, held_na) in _COUNTS.items():
        monkeypatch.setitem(
            m.SHEETS,
            layer,
            m.SHEETS[layer].model_copy(
                update={
                    "n_traits": traits,
                    "n_cultures": cultures,
                    "n_na_cells": na,
                    "n_held_out_cultures": held,
                    "n_held_out_measured": held_m,
                    "n_held_out_na": held_na,
                }
            ),
        )
    monkeypatch.setattr(m, "parent_assembly_refs", lambda: _ASSEMBLIES)
    raw = tmp_path / "raw_source"
    _write_raw(raw)
    return raw


def _build(cls: type[m._Grossbach2022Dataset], tmp_path: Path, raw: Path) -> Any:
    root = tmp_path / cls.__name__
    (root / "raw").mkdir(parents=True)
    for name in m.RELEASED_FILES:
        os.symlink(raw / name, root / "raw" / name)
    return cls(root=str(root))


def _record(dataset: Any, culture: str) -> dict[str, Any]:
    for i in range(len(dataset)):
        record = dataset[i]
        if record["experiment"]["phenotype"]["replicate_id"] == culture:
            return dict(record)
    raise KeyError(culture)


def _gap_keys(phenotype: dict[str, Any], field: str) -> list[str]:
    return [
        key
        for gap in phenotype["provenance_gaps"]
        if gap["field"] == field
        for key in gap["keys"]
    ]


# --------------------------------------------------------------------------- #
# Hermetic builds
# --------------------------------------------------------------------------- #
def test_transcriptome_records_genotypes_and_reference(
    synthetic: Path, tmp_path: Path
) -> None:
    """Four records in column order; genotypes are the encoded calls; BY mean reference."""
    dataset = _build(m.TranscriptomeGrossbach2022Dataset, tmp_path, synthetic)
    assert len(dataset) == 4
    record = _record(dataset, "LG3")
    experiment = record["experiment"]
    assert experiment["experiment_type"] == "segregant_rnaseq_log_expression"
    phenotype = RNASeqLogExpressionPhenotype.model_validate(experiment["phenotype"])
    assert phenotype.expression_log2 == {"YAL001C": 9.0, "YAL002W": 2.0}
    assert phenotype.measurement_type == m.MEASUREMENT_TYPE[m.SheetLayer.transcript]
    genotype = SegregantGenotype.model_validate(experiment["genotype"])
    assert genotype.segregant_id == "1.1.a"
    assert genotype.cross == "BY4716 x RM11-1a"
    assert genotype.marker_matrix_sha256 == m.GENOTYPE_SHA256
    assert [
        (b.chromosome, b.start, b.end, b.parent, b.n_markers) for b in genotype.blocks
    ] == [("chrI", 100, 300, 1, 2), ("chrI", 400, 400, 2, 1), ("chrII", 50, 60, 2, 2)]
    assert genotype.parent_1.name == "BY4716"
    assert genotype.parent_1.assembly_ref.sha256 == _S288C_SHA
    assert genotype.parent_2.name == "RM11-1a"
    assert genotype.parent_2.peter_strain_id == "AAA"
    assert genotype.parent_2.assembly_ref.member == "1011Assemblies/AAA.re.fa"
    by = SegregantGenotype.model_validate(
        _record(dataset, "LG1")["experiment"]["genotype"]
    )
    assert [(b.chromosome, b.parent, b.n_markers) for b in by.blocks] == [
        ("chrI", 1, 4),
        ("chrII", 1, 2),
    ]
    reference = RNASeqLogExpressionPhenotype.model_validate(
        record["reference"]["phenotype_reference"]
    )
    assert reference.expression_log2 == {"YAL001C": 9.6, "YAL002W": 1.5}
    assert reference.replicate_id is None
    environment = experiment["environment"]
    assert environment["temperature"]["value"] == 30.0
    assert environment["aerobicity"] is None
    assert [g["field"] for g in environment["provenance_gaps"]] == ["aerobicity"]
    ledger = json.loads(Path(dataset.preprocess_dir, "ledger.json").read_text())
    assert ledger["stored_records"] == 4
    assert ledger["stored_values"] == 8


def test_proteome_holds_out_the_ungenotyped_culture_and_gaps_na(
    synthetic: Path, tmp_path: Path
) -> None:
    """LG5 (no genotype column) is held out with its cells; an NA is a per-key gap."""
    dataset = _build(m.ProteomeGrossbach2022Dataset, tmp_path, synthetic)
    assert len(dataset) == 4
    phenotype = ProteinAbundancePhenotype.model_validate(
        _record(dataset, "LG3")["experiment"]["phenotype"]
    )
    assert phenotype.protein_abundance == {"YAL001C": 13.0}
    assert phenotype.n_replicates == {"YAL001C": 1}
    assert phenotype.protein_abundance_se is None
    gaps = {g.field: g for g in phenotype.provenance_gaps}
    assert gaps["protein_abundance"].keys == ["Q0085"]
    assert (
        gaps["protein_abundance"].reason is ProvenanceGapReason.not_reported_by_primary
    )
    assert (
        gaps["protein_abundance_se"].reason
        is ProvenanceGapReason.not_applicable_single_measurement
    )
    reference = ProteinAbundancePhenotype.model_validate(
        dataset[0]["reference"]["phenotype_reference"]
    )
    assert reference.protein_abundance == {"Q0085": 15.5, "YAL001C": 12.0}
    assert reference.n_replicates == {"Q0085": 2, "YAL001C": 1}
    assert reference.protein_abundance_se == {"Q0085": 0.5}
    se_gap = [g for g in reference.provenance_gaps if g.field == "protein_abundance_se"]
    assert se_gap[0].keys == ["YAL001C"]
    ledger = json.loads(Path(dataset.preprocess_dir, "ledger.json").read_text())
    assert ledger["held_out_cultures"] == [
        {
            "culture": "LG5",
            "strain": "9.9.z",
            "reason": m.HELD_OUT_REASON,
            "measured_cells": 1,
            "na_cells": 1,
        }
    ]
    assert (ledger["released_cells"], ledger["stored_values"]) == (10, 6)
    assert (ledger["stored_na_gaps"], ledger["held_out_measured_cells"]) == (2, 1)
    assert sorted(dataset.gene_set) == ["Q0085", "YAL001C"]


def test_phosphoproteome_keys_peptides_by_their_released_trait(
    synthetic: Path, tmp_path: Path
) -> None:
    """Every released trait is described; the NA of LG3 is a gap; UniMod is kept."""
    dataset = _build(m.PhosphoproteomeGrossbach2022Dataset, tmp_path, synthetic)
    assert len(dataset) == 4
    phenotype = PhosphopeptideAbundancePhenotype.model_validate(
        _record(dataset, "LG3")["experiment"]["phenotype"]
    )
    assert phenotype.phosphopeptide_abundance == {_PEP_A: 15.0}
    assert sorted(phenotype.phosphopeptides) == sorted([_PEP_A, _PEP_B])
    peptide = phenotype.phosphopeptides[_PEP_B]
    assert (peptide.sequence, peptide.n_phosphogroups, peptide.trait_index) == (
        "TSTFC[UniMod:4]GTPEFMAPEILK",
        2,
        3,
    )
    assert peptide.protein == "YAL038W"
    assert _gap_keys(phenotype.model_dump(), "phosphopeptide_abundance") == [_PEP_B]
    assert sorted(dataset.gene_set) == ["YAL003W", "YAL038W"]


def test_residual_sheets_name_their_layers(synthetic: Path, tmp_path: Path) -> None:
    """Protein residuals map a gene to itself; phospho residuals to the protein column."""
    protein = _build(m.ProteinResidualGrossbach2022Dataset, tmp_path, synthetic)
    phenotype = MolecularTraitResidualPhenotype.model_validate(
        _record(protein, "LG3")["experiment"]["phenotype"]
    )
    assert phenotype.residual == {"YAL002W": -1.0}
    assert phenotype.trait_protein == {"YAL001C": "YAL001C", "YAL002W": "YAL002W"}
    assert phenotype.response_layer is MolecularLayer.protein_abundance
    assert phenotype.predictor_layer is MolecularLayer.transcript_abundance
    assert _gap_keys(phenotype.model_dump(), "residual") == ["YAL001C"]
    phospho = _build(m.PhosphoResidualGrossbach2022Dataset, tmp_path, synthetic)
    record = _record(phospho, "LG4")
    phenotype = MolecularTraitResidualPhenotype.model_validate(
        record["experiment"]["phenotype"]
    )
    assert (
        record["experiment"]["experiment_type"] == "segregant_molecular_trait_residual"
    )
    assert phenotype.residual == {_PEP_B: 4.0}
    assert phenotype.trait_protein == {_PEP_A: "YAL003W", _PEP_B: "YAL038W"}
    assert phenotype.response_layer is MolecularLayer.phosphopeptide_abundance
    assert phenotype.predictor_layer is MolecularLayer.protein_abundance
    reference = MolecularTraitResidualPhenotype.model_validate(
        record["reference"]["phenotype_reference"]
    )
    assert reference.residual == {_PEP_A: 0.0, _PEP_B: 1.5}


def test_a_count_off_the_spec_refuses(
    synthetic: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A release whose NA count differs from the spec refuses, naming the sheet."""
    spec = m.SHEETS[m.SheetLayer.transcript]
    monkeypatch.setitem(
        m.SHEETS, m.SheetLayer.transcript, spec.model_copy(update={"n_na_cells": 1})
    )
    with pytest.raises(ValueError, match=r"transcriptome: \(traits, cultures, NA"):
        _build(m.TranscriptomeGrossbach2022Dataset, tmp_path, synthetic)


# --------------------------------------------------------------------------- #
# Parsers
# --------------------------------------------------------------------------- #
def test_cells_are_numbers_or_the_na_token() -> None:
    """A number or 'NA' only: a blank, a bool or another string refuses."""
    assert m._cell_float(1, "x") == 1.0
    assert m._cell_float("NA", "x") is None
    for bad in (None, True, "nan", ""):
        with pytest.raises(ValueError, match="neither a number nor 'NA'"):
            m._cell_float(bad, "x")
    with pytest.raises(ValueError, match="not finite"):
        m._cell_float(float("inf"), "x")


def test_full_genotype_refuses_an_unordered_chromosome(tmp_path: Path) -> None:
    """Positions must strictly increase within a chromosome."""
    rows = [list(r) for r in _GENOTYPE_ROWS]
    rows[1][1] = 50
    path = tmp_path / "g.xlsx"
    _workbook(path, {"fullGenotype": (_GENOTYPE_HEADER, rows)})
    with pytest.raises(ValueError, match="chrI is not in position order"):
        m.read_full_genotype(path)


def test_phosphopeptide_parses_and_recomposes_the_trait() -> None:
    """from_trait and key are inverse; a name outside the pattern refuses."""
    peptide = Phosphopeptide.from_trait(_PEP_B, "YAL038W")
    assert peptide.key() == _PEP_B
    with pytest.raises(ValueError, match="is not a phosphopeptide trait name"):
        Phosphopeptide.from_trait("PEPTIDE_1", "YAL038W")


def test_medium_states_the_recipe() -> None:
    """Eighteen components, every one with a dose; the recipe quote is on the medium."""
    medium = m.grossbach_medium()
    assert len(medium.components) == 18
    assert all(c.concentration is not None for c in medium.components)
    doses = {c.compound.name: c.concentration.value for c in medium.components}  # type: ignore[union-attr]
    assert doses["L-threonine"] == 0.2
    assert doses["ammonium sulfate"] == 5.0
    assert medium.provenance[0].quote == m.MEDIUM_QUOTE


# --------------------------------------------------------------------------- #
# Real data
# --------------------------------------------------------------------------- #
DATA_ROOT = os.environ.get("DATA_ROOT", "")
LIBRARY = osp.join(DATA_ROOT, "torchcell-library", m.CITATION_KEY)
RAW = osp.join(DATA_ROOT, m.RAW_DIR_REL)

#: class -> (records, stored values, stored NA gaps, held-out cultures)
REAL_COUNTS: dict[str, tuple[int, int, int, int]] = {
    "TranscriptomeGrossbach2022Dataset": (150, 814350, 0, 0),
    "ProteomeGrossbach2022Dataset": (161, 295183, 4599, 9),
    "PhosphoproteomeGrossbach2022Dataset": (160, 330590, 7970, 9),
    "ProteinResidualGrossbach2022Dataset": (150, 274207, 4343, 0),
    "PhosphoResidualGrossbach2022Dataset": (150, 127504, 4346, 0),
}


@pytest.fixture(scope="module")
def real(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    """The five stores built from the pinned raw mirror."""
    if not osp.isdir(RAW):
        pytest.skip(f"raw mirror not mounted: {RAW}")
    base = tmp_path_factory.mktemp("grossbach2022")
    return {
        cls.__name__: cls(root=str(base / cls.__name__)) for cls in m.DATASET_CLASSES
    }


@pytest.mark.slow
@pytest.mark.data
def test_real_counts_partition_every_released_cell(real: dict[str, Any]) -> None:
    """Records, stored values, NA gaps and held-out cultures are exactly the release's."""
    for name, (records, values, gaps, held) in REAL_COUNTS.items():
        dataset = real[name]
        ledger = json.loads(Path(dataset.preprocess_dir, "ledger.json").read_text())
        assert len(dataset) == records, name
        assert ledger["stored_values"] == values, name
        assert ledger["stored_na_gaps"] == gaps, name
        assert len(ledger["held_out_cultures"]) == held, name
        assert (
            ledger["stored_values"]
            + ledger["stored_na_gaps"]
            + ledger["held_out_measured_cells"]
            + ledger["held_out_na_cells"]
            == ledger["released_cells"]
        ), name
    held = json.loads(
        Path(
            real["ProteomeGrossbach2022Dataset"].preprocess_dir, "ledger.json"
        ).read_text()
    )["held_out_cultures"]
    assert [(h["culture"], h["strain"]) for h in held] == [
        ("LG35", "7.6.c"),
        ("LG69", "10.4.d"),
        ("LG137", "23.4.d"),
        ("LG170", "2.7.d"),
        ("LG180", "RM11-1b"),
        ("LG183", "BY4724"),
        ("LG195", "RM11-1b"),
        ("LG196", "RM11-1-1"),
        ("LG203", "RM11-1-1"),
    ]


@pytest.mark.slow
@pytest.mark.data
def test_real_named_cells_equal_the_workbook(real: dict[str, Any]) -> None:
    """Named cells of culture LG3 (strain 18.3.d) and LG8, verbatim from Dataset EV1."""
    tx = _record(real["TranscriptomeGrossbach2022Dataset"], "LG3")["experiment"]
    assert tx["phenotype"]["expression_log2"]["YAL001C"] == 9.73996824414511
    assert tx["genotype"]["segregant_id"] == "18.3.d"
    assert len(tx["genotype"]["blocks"]) == 79
    pr = _record(real["ProteomeGrossbach2022Dataset"], "LG3")["experiment"]
    assert pr["phenotype"]["protein_abundance"]["Q0085"] == 15.6860523530086
    lg8 = _record(real["ProteomeGrossbach2022Dataset"], "LG8")["experiment"]
    assert "Q0085" not in lg8["phenotype"]["protein_abundance"]
    assert "Q0085" in _gap_keys(lg8["phenotype"], "protein_abundance")
    ph = _record(real["PhosphoproteomeGrossbach2022Dataset"], "LG3")["experiment"]
    assert ph["phenotype"]["phosphopeptide_abundance"][_PEP_A] == 13.2744829550173
    peptides = ph["phenotype"]["phosphopeptides"]
    assert len(peptides) == 2116
    assert len({p["protein"] for p in peptides.values()}) == 988
    rs = _record(real["ProteinResidualGrossbach2022Dataset"], "LG3")["experiment"]
    assert rs["phenotype"]["residual"]["YAL003W"] == -1.30224061419426
    pres = _record(real["PhosphoResidualGrossbach2022Dataset"], "LG3")["experiment"]
    assert pres["phenotype"]["residual"][_PEP_A] == -0.126358004462028
    lg15 = _record(real["PhosphoResidualGrossbach2022Dataset"], "LG15")["experiment"]
    assert "GSDDEEADAEAEKLK(1P)_1" in _gap_keys(lg15["phenotype"], "residual")


@pytest.mark.slow
@pytest.mark.data
def test_real_parents_and_reference(real: dict[str, Any]) -> None:
    """BY4716 is parent 1 on all 25,590 calls; the reference is the BY4716 mean."""
    dataset = real["TranscriptomeGrossbach2022Dataset"]
    by_cultures: list[str] = []
    for i in range(len(dataset)):
        experiment = dataset[i]["experiment"]
        genotype = experiment["genotype"]
        if genotype["segregant_id"] in ("BY4716", "RM11-1a"):
            parent = 1 if genotype["segregant_id"] == "BY4716" else 2
            assert {b["parent"] for b in genotype["blocks"]} == {parent}
            assert len(genotype["blocks"]) == 16
            assert sum(b["n_markers"] for b in genotype["blocks"]) == 25590
            if parent == 1:
                by_cultures.append(experiment["phenotype"]["replicate_id"])
    assert len(by_cultures) == 6
    book = openpyxl.load_workbook(osp.join(RAW, "data", m.TRAITS_FILE), read_only=True)
    rows = book["transcriptome"].iter_rows(values_only=True)
    header = list(next(rows))
    first = next(rows)
    book.close()
    assert first[0] == "YAL001C"
    expected = statistics.fmean(first[header.index(c)] for c in by_cultures)
    reference = dataset[0]["reference"]["phenotype_reference"]
    assert reference["expression_log2"]["YAL001C"] == expected


@pytest.mark.data
def test_quotes_are_verbatim_in_their_sources() -> None:
    """paper.md quotes in the library mirror; Description quotes in the raw workbooks."""
    if not osp.isdir(LIBRARY) or not osp.isdir(RAW):
        pytest.skip("library or raw mirror not mounted")
    text = Path(LIBRARY, m.PAPER_MD).read_text(encoding="utf-8")
    assert [k for k, v in m.SOURCED.items() if v.quote not in text] == []
    for key, value in m.RELEASE_SOURCED.items():
        book = openpyxl.load_workbook(
            osp.join(RAW, value.provenance.source_uri), read_only=True
        )
        cells = " ".join(
            str(c)
            for row in book["Description"].iter_rows(values_only=True)
            for c in row
        )
        book.close()
        assert value.quote in cells, key
