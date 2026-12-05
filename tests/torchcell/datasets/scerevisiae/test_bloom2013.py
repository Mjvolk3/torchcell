# tests/torchcell/datasets/scerevisiae/test_bloom2013
# [[tests.torchcell.datasets.scerevisiae.test_bloom2013]]
# https://github.com/Mjvolk3/torchcell/tree/main/tests/torchcell/datasets/scerevisiae/test_bloom2013
"""Bloom 2013 loader on a synthetic release, plus the pinned release when it is on disk.

Synthetic release: 3 segregants, 6 markers on 3 chromosomes, all 46 traits.

    marker row            A01_01 A01_02 A01_03
    100_chr01_100_A_G       B      R      B
    200_chr01_200_C_T       R      R      B
    300_chr01_300_G_A       R      R      B
    1050_chr02_50_T_C       R      B      B
    1060_chr02_60_A_C       R      B      B
    2010_chr03_10_G_T       B      B      R

    A01_01  chr01(100,100,BY,1) chr01(200,300,RM,2) chr02(50,60,RM,2) chr03(10,10,BY,1)  4 blocks
    A01_02  chr01(100,300,RM,3) chr02(50,60,BY,2) chr03(10,10,BY,1)                      3 blocks
    A01_03  chr01(100,300,BY,3) chr02(50,60,BY,2) chr03(10,10,RM,1)                      3 blocks

Replicates of trait k (0..45, release order): A01_01 ``[k + 0.5, NA, k + 1.5]``, A01_02
``[100 + k]``, A01_03 ``[NA]`` when k is even and absent from the trait's list when k is
odd. So 23 x 5 + 23 x 4 = 207 slots, 46 x 3 = 138 values, and 46 x 2 = 92 means
(A01_01 ``k + 1``, A01_02 ``100 + k``, A01_03 ``NA``); Supplementary Table 1 counts are
2 segregants with at least one and 1 with at least two replicate measurements. Records
run segregant by segregant, trait by trait, slot by slot: A01_01 gives 92 (replicate ids
"1" and "3"), A01_02 gives 46, A01_03 none.

Stub genes: YAL001C chrI 120-180, YBL001C chrII 55-58 and YCL001W chrIII 5-10 overlap
the marker span of their chromosome; YAL002W chrI 400-500, YDL001W chrIV 490-510 and
Q0045 (chrmt) do not.
"""

from __future__ import annotations

import copy
import hashlib
import json
import os
import pickle
import zipfile
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import lmdb
import numpy as np
import openpyxl
import pandas as pd
import pytest
import rdata

from torchcell.data import RawSha256MismatchError
from torchcell.data.experiment_dataset import verify_raw_files
from torchcell.datamodels.media import YNB, YPD
from torchcell.datamodels.schema import (
    ArtifactRef,
    AssayType,
    Concentration,
    ConcentrationUnit,
    Environment,
    EnvironmentPhysicalPerturbation,
    EnvironmentResponsePhenotype,
    HaplotypeBlock,
    MeasurementType,
    MediaComponentRole,
    PhysicalFactor,
    Publication,
    ReferenceGenome,
    SampleUnit,
    SegregantGenotype,
    SegregantGrowthExperiment,
    SegregantGrowthExperimentReference,
    SegregantParent,
    Temperature,
)
from torchcell.datasets.scerevisiae import bloom2013 as m
from torchcell.datasets.scerevisiae.bloom2019 import (
    Marker,
    ParentAssemblyRefs,
    encode_blocks,
)
from torchcell.literature.manifest import ArtifactRecord
from torchcell.sequence.genome.registry import (
    SGD_S288C_R64,
    SGD_S288C_R64_GENBANK_ACCESSION,
    GenomeManifest,
)
from torchcell.sequence.genome.scerevisiae import SCerevisiaeGenome
from torchcell.verification import runners
from torchcell.verification.report import Provenance, VerificationReport
from torchcell.verification.segregant_growth_replicates import (
    _audit_archive_quote,
    verify_segregant_growth_replicates_streaming,
)
from torchcell.verification.sourced import (
    ProvenanceGap,
    ProvenanceGapReason,
    SourcedValue,
)

_TAR_SHA = "53540d095958ae8c32509c04485f0d2d0948069c7647f828698d611899a9b4da"
_S288C_SHA = "dbf065ffc3f5bbaa7554ef53c6861399eecc597fe058df5f81ba557944e3f86b"
_TAR_BYTES = 1
_S288C_BYTES = 2
_SEGREGANTS = ["A01_01", "A01_02", "A01_03"]
_MARKER_ROWS = [
    ("100_chr01_100_A_G", "B", "R", "B"),
    ("200_chr01_200_C_T", "R", "R", "B"),
    ("300_chr01_300_G_A", "R", "R", "B"),
    ("1050_chr02_50_T_C", "R", "B", "B"),
    ("1060_chr02_60_A_C", "R", "B", "B"),
    ("2010_chr03_10_G_T", "B", "B", "R"),
]
_SHAPE = m.ReleaseShape(
    segregants=3, markers=6, traits=46, replicate_slots=207, records=138, mean_values=92
)
_TRAITS = m.build_traits()
_COLUMNS = list(_TRAITS)
_DEFAULT_GENOME = object()

Replicates = dict[str, dict[str, list[float]]]
TableS1 = list[tuple[str, str, int, int, int]]


class _Feature(SimpleNamespace):
    chrom: str
    start: int
    end: int


class _StubGenome:
    """``db`` (chrom/start/end per gene) and ``gene_set``, all ``compute_gene_set`` reads."""

    gene_set = ["YAL001C", "YAL002W", "YBL001C", "YCL001W", "YDL001W", "Q0045"]
    db = {
        "YAL001C": _Feature(chrom="chrI", start=120, end=180),
        "YAL002W": _Feature(chrom="chrI", start=400, end=500),
        "YBL001C": _Feature(chrom="chrII", start=55, end=58),
        "YCL001W": _Feature(chrom="chrIII", start=5, end=10),
        "YDL001W": _Feature(chrom="chrIV", start=490, end=510),
        "Q0045": _Feature(chrom="chrmt", start=1, end=20),
    }


def _genome() -> SCerevisiaeGenome:
    return cast(SCerevisiaeGenome, _StubGenome())


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _replicates() -> Replicates:
    out: Replicates = {}
    for k, column in enumerate(_COLUMNS):
        out[column] = {"A01_01": [k + 0.5, np.nan, k + 1.5], "A01_02": [100.0 + k]}
        if k % 2 == 0:
            out[column]["A01_03"] = [np.nan]
    return out


def _means() -> pd.DataFrame:
    return pd.DataFrame(
        {column: [k + 1.0, 100.0 + k, np.nan] for k, column in enumerate(_COLUMNS)},
        index=_SEGREGANTS,
    )


def _table_s1() -> TableS1:
    return [(s.table_s1_trait, s.dose, s.batch, 2, 1) for s in _TRAITS.values()]


def _dose_cell(dose: str) -> str | float | None:
    """The workbook cell behind a displayed dose: a percentage is a float, blank is empty."""
    if dose == "":
        return None
    if dose.endswith("%"):
        return float(dose[:-1]) / 100
    return dose


def _write_release(
    directory: Path, marker_rows: list[tuple[str, str, str, str]] | None = None
) -> None:
    """The four raw files under ``directory`` (the xls as an xlsx workbook)."""
    directory.mkdir(parents=True, exist_ok=True)
    rows = _MARKER_ROWS if marker_rows is None else marker_rows
    lines = ["\t".join(["marker", *_SEGREGANTS])] + ["\t".join(r) for r in rows]
    (directory / m.GENO_NAME).write_text("\n".join(lines) + "\n")
    rdata.write_rda(
        str(directory / m.REPLICATES_NAME),
        {
            "pheno_raw": {
                trait: {seg: np.array(values) for seg, values in by_segregant.items()}
                for trait, by_segregant in _replicates().items()
            }
        },
    )
    _means().to_csv(directory / m.MEANS_NAME, sep="\t", na_rep="NA")
    book = openpyxl.Workbook()
    sheet = book.active
    assert sheet is not None
    sheet.append(["Trait", "Dose", "Batch", "at least one", "at least 2"])
    for trait, dose, batch, n_one, n_two in _table_s1():
        sheet.append([trait, _dose_cell(dose), batch, n_one, n_two])
    book.save(directory / m.TABLE_S1_NAME)


def _write_genomes_tier(data_root: Path, *, index_lines: str) -> None:
    tier = data_root / "torchcell-genomes" / "peter2018_1011_assemblies"
    tier.mkdir(parents=True, exist_ok=True)
    index = tier / "1011Assemblies.tar.gz.member_index.tsv"
    index.write_text(index_lines)
    created = "2026-12-05T00:00:00+00:00"
    (tier / "manifest.json").write_text(
        GenomeManifest(
            assembly_set="peter2018_1011_assemblies",
            organism="Saccharomyces cerevisiae",
            strain_or_population="1,011 isolates",
            source="Peter et al. 2018",
            release="2018",
            files=[
                ArtifactRecord(
                    path="1011Assemblies.tar.gz",
                    role="container",
                    bytes=_TAR_BYTES,
                    sha256=_TAR_SHA,
                ),
                ArtifactRecord(
                    path=index.name,
                    role="index",
                    bytes=index.stat().st_size,
                    sha256=_sha256(index),
                ),
            ],
            provenance_complete=True,
            created_at=created,
        ).model_dump_json(indent=2)
    )
    sgd = data_root / "torchcell-genomes" / SGD_S288C_R64
    sgd.mkdir(parents=True, exist_ok=True)
    (sgd / "manifest.json").write_text(
        GenomeManifest(
            assembly_set=SGD_S288C_R64,
            organism="Saccharomyces cerevisiae",
            strain_or_population="S288C",
            source="SGD",
            release="R64-4-1_20230830",
            files=[
                ArtifactRecord(
                    path="S288C_reference_sequence_R64-4-1_20230830.fsa",
                    role="sequence",
                    bytes=_S288C_BYTES,
                    sha256=_S288C_SHA,
                )
            ],
            provenance_complete=True,
            created_at=created,
        ).model_dump_json(indent=2)
    )


def _patch_release(monkeypatch: pytest.MonkeyPatch, data_root: Path) -> None:
    monkeypatch.setattr(m, "RELEASE", _SHAPE)
    monkeypatch.setenv("DATA_ROOT", str(data_root))
    original = pd.read_excel

    def read_excel(*args: Any, **kwargs: Any) -> Any:
        if kwargs.get("engine") == "xlrd":
            kwargs["engine"] = "openpyxl"
        return original(*args, **kwargs)

    monkeypatch.setattr(pd, "read_excel", read_excel)


def _build(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    slug: str = "bloom2013",
    genome: Any = _DEFAULT_GENOME,
    index_lines: str = "AAA\t1011Assemblies/AAA.re.fa\n",
    marker_rows: list[tuple[str, str, str, str]] | None = None,
) -> m.SegregantGrowthBloom2013Dataset:
    """Raw files under ``<root>/raw`` (so ``download()`` is skipped) and the genomes
    tier under a ``tmp_path`` ``DATA_ROOT``.
    """
    data_root = tmp_path / "data_root"
    _patch_release(monkeypatch, data_root)
    root = tmp_path / slug
    _write_release(root / "raw", marker_rows)
    _write_genomes_tier(data_root, index_lines=index_lines)
    return m.SegregantGrowthBloom2013Dataset(
        root=str(root), genome=_genome() if genome is _DEFAULT_GENOME else genome
    )


@pytest.fixture
def dataset(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> m.SegregantGrowthBloom2013Dataset:
    return _build(tmp_path, monkeypatch)


def _block(chrom: str, start: int, end: int, parent: int, n: int) -> HaplotypeBlock:
    return HaplotypeBlock(
        chromosome=chrom,
        start=start,
        end=end,
        parent=cast(Any, parent),
        posterior=1.0,
        n_markers=n,
    )


_BLOCKS = {
    "A01_01": [
        _block("chr01", 100, 100, 1, 1),
        _block("chr01", 200, 300, 2, 2),
        _block("chr02", 50, 60, 2, 2),
        _block("chr03", 10, 10, 1, 1),
    ],
    "A01_02": [
        _block("chr01", 100, 300, 2, 3),
        _block("chr02", 50, 60, 1, 2),
        _block("chr03", 10, 10, 1, 1),
    ],
}


def _parents() -> tuple[SegregantParent, SegregantParent]:
    by = SegregantParent(
        name="BY",
        peter_strain_id=None,
        assembly_ref=ArtifactRef(
            tier="genomes",
            key=SGD_S288C_R64,
            path="S288C_reference_sequence_R64-4-1_20230830.fsa",
            sha256=_S288C_SHA,
            bytes=_S288C_BYTES,
        ),
        engineered_background=m.CROSS_QUOTE,
    )
    rm = SegregantParent(
        name="RM",
        peter_strain_id="AAA",
        assembly_ref=ArtifactRef(
            tier="genomes",
            key="peter2018_1011_assemblies",
            path="1011Assemblies.tar.gz",
            member="1011Assemblies/AAA.re.fa",
            sha256=_TAR_SHA,
            bytes=_TAR_BYTES,
        ),
        engineered_background=m.CROSS_QUOTE,
    )
    return by, rm


def _genotype(segregant: str) -> SegregantGenotype:
    by, rm = _parents()
    return SegregantGenotype(
        cross="BYxRM",
        segregant_id=segregant,
        parent_1=by,
        parent_2=rm,
        blocks=_BLOCKS[segregant],
        call_method=m.CALL_METHOD,
        marker_matrix_sha256=m.GENO_SHA256,
    )


def _single_gap() -> ProvenanceGap:
    return ProvenanceGap(
        field="environment_response_se",
        reason=ProvenanceGapReason.not_applicable_single_measurement,
        note="one released replicate measurement per record",
    )


# --------------------------------------------------------------------------- #
# The trait table
# --------------------------------------------------------------------------- #
def test_trait_table_is_46_traits_in_release_order_44_residual_2_absolute() -> None:
    """The 46 released columns in the release's order; ``YPD`` and ``YNB`` carry the
    absolute colony size, the other 44 a residual; the two ``YNB:`` traits are
    controlled by ``YNB`` and the other 42 residual traits by ``YPD``.
    """
    assert _COLUMNS == [
        "Cadmium_Chloride", "Caffeine", "Calcium_Chloride", "Cisplatin",
        "Cobalt_Chloride", "Congo_red", "Copper", "Cycloheximide", "Diamide",
        "E6_Berbamine", "Ethanol", "Formamide", "Galactose", "Hydrogen_Peroxide",
        "Hydroquinone", "Hydroxyurea", "Indoleacetic_Acid", "Lactate", "Lactose",
        "Lithium_Chloride", "Magnesium_Chloride", "Magnesium_Sulfate", "Maltose",
        "Mannose", "Menadione", "Neomycin", "Paraquat", "Raffinose", "SDS",
        "Sorbitol", "Trehalose", "Tunicamycin", "x4-Hydroxybenzaldehyde", "x4NQO",
        "x5-Fluorocytosine", "x5-Fluorouracil", "x6-Azauracil", "Xylose", "YNB",
        "YNB:ph3", "YNB:ph8", "YPD", "YPD:15C", "YPD:37C", "YPD:4C", "Zeocin",
    ]  # fmt: skip
    absolute = [
        c
        for c, s in _TRAITS.items()
        if s.measurement_type is MeasurementType.colony_size
    ]
    assert absolute == ["YNB", "YPD"]
    assert all(
        s.measurement_type is MeasurementType.control_regression_residual
        for c, s in _TRAITS.items()
        if c not in absolute
    )
    assert [c for c, s in _TRAITS.items() if s.control_column == "YNB"] == [
        "YNB",
        "YNB:ph3",
        "YNB:ph8",
    ]
    assert {s.control_column for s in _TRAITS.values()} == {"YPD", "YNB"}
    assert {s.temperature_c for s in _TRAITS.values()} == {4.0, 15.0, 30.0, 37.0}


def test_named_traits_carry_the_table_s1_dose_and_row() -> None:
    """Exact environments of named traits: the manganese sulfate row behind the
    ``Magnesium_Sulfate`` column, SDS as displayed (10 percent), the ng/ml and mg/ml
    doses in ug/mL, the cold plate, the pH 3 YNB plate and a carbon-source plate.
    """
    mg = _TRAITS["Magnesium_Sulfate"]
    assert mg.table_s1_quote == "Manganese_Sulfate | 10 mM | 3"
    [mn] = mg.perturbations
    assert mn.model_dump() == m._smp("manganese sulfate", 10.0, m._MM).model_dump()
    assert mn.model_dump()["compound"]["name"] == "manganese sulfate"
    assert mg.media == m.YPD_PLATE

    sds = _TRAITS["SDS"]
    assert sds.table_s1_quote == "SDS | 10% | 1"
    assert (
        sds.perturbations[0].model_dump()["concentration"]
        == Concentration(value=10.0, unit=ConcentrationUnit.percent).model_dump()
    )

    doses = {
        column: _TRAITS[column].perturbations[0].model_dump()["concentration"]
        for column in ("Cadmium_Chloride", "Cycloheximide", "Neomycin", "Sorbitol")
    }
    assert [(d["value"], d["unit"]) for d in doses.values()] == [
        (0.125, ConcentrationUnit.ug_per_ml),
        (0.05, ConcentrationUnit.ug_per_ml),
        (5000.0, ConcentrationUnit.ug_per_ml),
        (1.0, ConcentrationUnit.molar),
    ]
    assert _TRAITS["x4NQO"].table_s1_quote == "4NQO | 0.125 ug/ml | 2"

    cold = _TRAITS["YPD:4C"]
    assert (cold.temperature_c, cold.perturbations, cold.media, cold.dose) == (
        4.0,
        [],
        m.YPD_PLATE,
        "",
    )
    assert cold.table_s1_quote == "YPD:4C |  | 6"

    ph3 = _TRAITS["YNB:ph3"]
    assert ph3.media == m.YNB_PLATE
    assert ph3.perturbations == [
        EnvironmentPhysicalPerturbation(
            factor=PhysicalFactor.ph,
            magnitude=Concentration(value=3.0, unit=ConcentrationUnit.ph),
        )
    ]

    galactose = _TRAITS["Galactose"].media
    assert (
        galactose.name == "YP + 2% galactose agar plate (Bloom 2013; base not stated)"
    )
    assert (galactose.state, galactose.is_synthetic, galactose.base_medium) == (
        "solid",
        False,
        "YP",
    )
    assert len(galactose.components) == len(YPD.components)
    carbon = galactose.components[-1]
    assert carbon.role is MediaComponentRole.carbon_source
    assert carbon.compound.name == "galactose"
    assert carbon.concentration == Concentration(
        value=2.0, unit=ConcentrationUnit.percent_w_v
    )
    assert carbon.provenance[0].quote == "Galactose | 2% | 4"
    assert carbon.provenance[0].provenance.sha256 == m.TABLE_S1_SHA256
    assert "D-glucose" not in [c.compound.name for c in galactose.components]
    assert m.YNB_PLATE.components == YNB.components
    assert m.YPD_PLATE.components == YPD.components


def test_trait_count_guard(monkeypatch: pytest.MonkeyPatch) -> None:
    """A release shape that expects another trait count refuses the trait table."""
    monkeypatch.setattr(m, "RELEASE", _SHAPE.model_copy(update={"traits": 45}))
    with pytest.raises(ValueError, match="expected 45 traits, built 46"):
        m.build_traits()


def test_sourced_values_and_pins_are_well_formed() -> None:
    """Four raw files, each with a 64-hex pin and a mirror path; every sourced value
    cites this paper and one of the four pinned sources.
    """
    assert list(m.RAW_FILES) == [
        "BYxRM_GenoData.txt",
        "pheno_raw.Rdata",
        "BYxRM_PhenoData.txt",
        "si3.xls",
    ]
    assert m.RAW_RELPATHS == {
        "BYxRM_GenoData.txt": "data/BYxRM_GenoData.txt",
        "pheno_raw.Rdata": "data/pheno_raw.Rdata",
        "BYxRM_PhenoData.txt": "data/BYxRM_PhenoData.txt",
        "si3.xls": "si/si3.xls",
    }
    assert all(len(sha) == 64 for sha in m.RAW_FILES.values())
    sources = {
        "paper.md": m.PAPER_MD_SHA256,
        "data/data.shtml": m.DATA_PAGE_SHA256,
        "code/R_code.zip": m.CODE_ZIP_SHA256,
    }
    for value in m.SOURCED.values():
        assert value.provenance.citation_key == "bloomFindingSourcesMissing2013"
        assert value.provenance.sha256 == sources[value.provenance.source_uri]
    assert m.SOURCED["temperature_c"].value == 30.0
    assert m.SOURCED["duration_hours"].value == 48.0
    assert m.SOURCED["sample_unit"].value == "biological_replicate"


# --------------------------------------------------------------------------- #
# Readers
# --------------------------------------------------------------------------- #
def test_parse_marker_reads_five_fields_and_refuses_another_shape() -> None:
    """The first field is the genome-wide position, the third the chromosome position."""
    assert m.parse_marker("12054779_chr16_931944_C_T", 7) == Marker(
        chromosome="chr16", position=931944, ref="C", alt="T", index=12054779, column=7
    )
    with pytest.raises(ValueError, match="does not have five '_' fields"):
        m.parse_marker("chr16_931944_C_T", 0)


def test_read_genotypes_returns_the_segregant_by_marker_matrix(tmp_path: Path) -> None:
    """B is parent 1 and R parent 2; rows are segregants in the header's order."""
    _write_release(tmp_path)
    markers, segregants, calls = m.read_genotypes(tmp_path / m.GENO_NAME)
    assert segregants == _SEGREGANTS
    assert [(k.chromosome, k.position, k.index) for k in markers] == [
        ("chr01", 100, 100),
        ("chr01", 200, 200),
        ("chr01", 300, 300),
        ("chr02", 50, 1050),
        ("chr02", 60, 1060),
        ("chr03", 10, 2010),
    ]
    assert calls.dtype == np.int8
    assert calls.tolist() == [
        [1, 2, 2, 2, 2, 1],
        [2, 2, 2, 1, 1, 1],
        [1, 1, 1, 1, 1, 2],
    ]


@pytest.mark.parametrize(
    ("rows", "message"),
    [
        (
            [_MARKER_ROWS[1], _MARKER_ROWS[0], *_MARKER_ROWS[2:]],
            "markers out of order: chr01:200 then chr01:100",
        ),
        (
            [*_MARKER_ROWS[3:], *_MARKER_ROWS[:3]],
            "markers out of order: chr03:10 then chr01:100",
        ),
        (
            [("100_chr01_100_A_G", "B", "H", "B"), *_MARKER_ROWS[1:]],
            r"genotype calls outside \['B', 'R'\]: \['H'\]",
        ),
    ],
)
def test_read_genotypes_refuses_unordered_markers_and_unknown_calls(
    tmp_path: Path, rows: list[tuple[str, str, str, str]], message: str
) -> None:
    _write_release(tmp_path, rows)
    with pytest.raises(ValueError, match=message):
        m.read_genotypes(tmp_path / m.GENO_NAME)


def test_replicate_mean_and_table_readers_round_trip_the_release(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The replicate vectors keep their ``NA`` slots and their order; the mean table
    reads ``NA`` as NaN; a percent cell reads as displayed and a blank dose as ''.
    """
    _patch_release(monkeypatch, tmp_path)
    _write_release(tmp_path)
    replicates = m.read_replicates(tmp_path / m.REPLICATES_NAME)
    assert list(replicates) == _COLUMNS
    assert list(replicates["Cadmium_Chloride"]) == _SEGREGANTS
    assert list(replicates["Caffeine"]) == ["A01_01", "A01_02"]
    first = replicates["Cadmium_Chloride"]
    assert first["A01_01"][0] == 0.5 and first["A01_01"][2] == 1.5
    assert np.isnan(first["A01_01"][1]) and len(first["A01_01"]) == 3
    assert first["A01_02"] == [100.0]
    assert len(first["A01_03"]) == 1 and np.isnan(first["A01_03"][0])
    means = m.read_means(tmp_path / m.MEANS_NAME)
    assert means.shape == (3, 46)
    assert means.at["A01_02", "Zeocin"] == 145.0
    assert means["YPD"].isna().tolist() == [False, False, True]
    table = m.read_table_s1(tmp_path / m.TABLE_S1_NAME)
    assert table == _table_s1()
    assert table[10] == ("Ethanol", "2%", 1, 2, 1)
    assert table[28] == ("SDS", "10%", 1, 2, 1)
    assert table[41] == ("YPD", "", 3, 2, 1)


# --------------------------------------------------------------------------- #
# The count proof
# --------------------------------------------------------------------------- #
def _check(
    monkeypatch: pytest.MonkeyPatch,
    *,
    segregants: list[str] | None = None,
    replicates: Replicates | None = None,
    means: pd.DataFrame | None = None,
    table: TableS1 | None = None,
) -> int:
    monkeypatch.setattr(m, "RELEASE", _SHAPE)
    return m.check_release(
        _TRAITS,
        _SEGREGANTS if segregants is None else segregants,
        _replicates() if replicates is None else replicates,
        _means() if means is None else means,
        _table_s1() if table is None else table,
    )


def test_check_release_counts_138_values_in_207_slots_behind_92_means(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert _check(monkeypatch) == 138


def _swap_traits(r: Replicates) -> Replicates:
    keys = list(r)
    keys[0], keys[1] = keys[1], keys[0]
    return {k: r[k] for k in keys}


def _with(r: Replicates, trait: str, segregant: str, values: list[float]) -> Replicates:
    r[trait] = {**r[trait], segregant: values}
    return r


def _row(table: TableS1, i: int, **change: Any) -> TableS1:
    fields = dict(zip(("trait", "dose", "batch", "n_one", "n_two"), table[i]))
    fields.update(change)
    table[i] = cast(Any, tuple(fields.values()))
    return table


def _mean(
    means: pd.DataFrame, segregant: str, trait: str, value: float
) -> pd.DataFrame:
    means.at[segregant, trait] = value
    return means


_BAD_RELEASES: list[tuple[Callable[[], dict[str, Any]], str]] = [
    (
        lambda: {"replicates": _swap_traits(_replicates())},
        "trait order differs between the release and the trait table",
    ),
    (
        lambda: {"means": _means()[_COLUMNS[::-1]]},
        "trait order differs between the release and the trait table",
    ),
    (
        lambda: {"segregants": ["A01_02", "A01_01", "A01_03"]},
        "segregant order differs between the mean and genotype files",
    ),
    (lambda: {"table": _table_s1()[:45]}, "Supplementary Table 1 has 45 rows"),
    (
        lambda: {"table": _row(_table_s1(), 21, trait="Magnesium_Sulfate")},
        "Magnesium_Sulfate: Supplementary Table 1 row reads "
        r"Magnesium_Sulfate \| 10 mM \| 3, expected Manganese_Sulfate \| 10 mM \| 3",
    ),
    (
        lambda: {"table": _row(_table_s1(), 28, dose="0.1%")},
        r"SDS: Supplementary Table 1 row reads SDS \| 0.1% \| 1, expected "
        r"SDS \| 10% \| 1",
    ),
    (
        lambda: {"replicates": _with(_replicates(), "Caffeine", "B09_09", [1.0])},
        r"Caffeine: no genotype for \['B09_09'\]",
    ),
    (
        lambda: {"table": _row(_table_s1(), 0, n_two=2)},
        r"Cadmium_Chloride: \(2, 1\) segregants with >=1 and >=2 replicates, "
        r"Supplementary Table 1 says \(2, 2\)",
    ),
    (
        lambda: {"means": _mean(_means(), "A01_03", "Caffeine", 1.0)},
        "Caffeine/A01_03: a mean with no replicate",
    ),
    (
        lambda: {"means": _mean(_means(), "A01_01", "Zeocin", 46.001)},
        "Zeocin/A01_01: mean is not the replicate mean",
    ),
    (
        lambda: {"means": _mean(_means(), "A01_02", "YPD", np.nan)},
        "YPD/A01_02: mean is not the replicate mean",
    ),
    (
        lambda: {
            "replicates": _with(_replicates(), "Caffeine", "A01_03", [np.nan, np.nan])
        },
        r"release holds \(slots, values, means\) = \(209, 138, 92\), expected "
        r"\(207, 138, 92\)",
    ),
]


@pytest.mark.parametrize(("change", "message"), _BAD_RELEASES)
def test_check_release_refuses_a_release_that_breaks_the_join_or_the_counts(
    monkeypatch: pytest.MonkeyPatch, change: Callable[[], dict[str, Any]], message: str
) -> None:
    """Each proof names what broke: trait or segregant order, a Supplementary Table 1
    row or count, an ungenotyped segregant, a mean that is not its replicates' mean
    (or exists without one, or is missing with one), and the release totals.
    """
    with pytest.raises(ValueError, match=message):
        _check(monkeypatch, **change())


# --------------------------------------------------------------------------- #
# The built store
# --------------------------------------------------------------------------- #
def test_138_records_segregant_by_trait_by_released_slot(
    dataset: m.SegregantGrowthBloom2013Dataset,
) -> None:
    """A01_01 stores slots 1 and 3 of every trait (the ``NA`` slot 2 is not a record),
    A01_02 its one slot, A01_03 nothing: 92 + 46 = 138 records.
    """
    assert len(dataset) == 138
    seen = []
    for i in range(138):
        experiment = dataset[i]["experiment"]
        seen.append(
            (
                experiment["genotype"]["segregant_id"],
                len(experiment["genotype"]["blocks"]),
                experiment["phenotype"]["environment_response"],
                experiment["phenotype"]["replicate_id"],
            )
        )
    expected: list[tuple[str, int, float, str]] = []
    for k in range(46):
        expected += [("A01_01", 4, k + 0.5, "1"), ("A01_01", 4, k + 1.5, "3")]
    expected += [("A01_02", 3, 100.0 + k, "1") for k in range(46)]
    assert seen == expected


def test_first_record_is_cadmium_chloride_slot_1_of_a01_01(
    dataset: m.SegregantGrowthBloom2013Dataset,
) -> None:
    """Record 0 in full: the mosaic, YPD + 0.125 ug/mL cadmium chloride at 30 C for
    48 h, one biological replicate with a single-measurement gap, the YPD control
    reference at 0, and the paper's DOI.
    """
    record = dataset[0]
    spec = _TRAITS["Cadmium_Chloride"]
    environment = Environment(
        media=m.YPD_PLATE,
        temperature=Temperature(value=30.0),
        perturbations=list(spec.perturbations),
        aerobicity="aerobic",
        duration_hours=48.0,
    )
    phenotype = EnvironmentResponsePhenotype(
        measurement_type=MeasurementType.control_regression_residual,
        assay_type=AssayType.colony_size_array,
        environment_response=0.5,
        n_samples=1,
        sample_unit=SampleUnit.biological_replicate,
        units=(
            "residual of end-point colony size regressed on the same strain's growth "
            "on control media (YPD); released trait column 'Cadmium_Chloride', one "
            "replicate measurement"
        ),
        screen_id="1",
        replicate_id="1",
        provenance_gaps=[_single_gap()],
    )
    assert (
        record["experiment"]
        == SegregantGrowthExperiment(
            dataset_name=dataset.name,
            genotype=_genotype("A01_01"),
            environment=environment,
            phenotype=phenotype,
        ).model_dump()
    )
    assert record["experiment"]["environment"]["perturbations"][0]["compound"][
        "name"
    ] == ("cadmium chloride")
    assert (
        record["reference"]
        == SegregantGrowthExperimentReference(
            dataset_name=dataset.name,
            genome_reference=ReferenceGenome(
                species="Saccharomyces cerevisiae",
                strain="S288C",
                ploidy="haploid",
                assembly_set=SGD_S288C_R64,
                assembly_accession=SGD_S288C_R64_GENBANK_ACCESSION,
            ),
            environment_reference=Environment(
                media=m.YPD_PLATE,
                temperature=Temperature(value=30.0),
                perturbations=[],
                aerobicity="aerobic",
                duration_hours=48.0,
            ),
            phenotype_reference=EnvironmentResponsePhenotype(
                measurement_type=MeasurementType.control_regression_residual,
                assay_type=AssayType.colony_size_array,
                environment_response=0.0,
                units=(
                    "residual reference: a segregant growing exactly as predicted from "
                    "its control-media growth has residual 0"
                ),
            ),
        ).model_dump()
    )
    assert (
        record["publication"]
        == Publication(
            doi="10.1038/nature11867", doi_url="https://doi.org/10.1038/nature11867"
        ).model_dump()
    )


def test_absolute_ypd_the_ph8_plate_and_the_mislabeled_sulfate_column(
    dataset: m.SegregantGrowthBloom2013Dataset,
) -> None:
    """Named records of A01_01 (trait k stores slot 1 at record 2k, slot 3 at 2k + 1)
    and of A01_02 (record 92 + k): ``YPD`` (k = 41) is an absolute colony size whose
    reference is the physical zero with a gap; ``YNB:ph8`` (k = 40) is a residual on
    the YNB control at pH 8; ``Magnesium_Sulfate`` (k = 21) keeps its released name in
    ``units`` and carries manganese sulfate; ``YPD:37C`` (k = 43) is at 37 C.
    """
    ypd = dataset[83]
    phenotype = ypd["experiment"]["phenotype"]
    assert (phenotype["environment_response"], phenotype["replicate_id"]) == (42.5, "3")
    assert phenotype["measurement_type"] == MeasurementType.colony_size
    assert phenotype["screen_id"] == "3"
    assert phenotype["units"] == (
        "end-point colony radius in image pixels, sqrt(pixel count / pi), after the "
        "within-plate locally weighted spatial correction; a control-medium plate, "
        "not regressed; released trait column 'YPD', one replicate measurement"
    )
    assert ypd["experiment"]["environment"]["perturbations"] == []
    reference = ypd["reference"]["phenotype_reference"]
    assert reference["environment_response"] == 0.0
    assert reference["provenance_gaps"] == [
        ProvenanceGap(
            field="environment_response_se",
            reason=ProvenanceGapReason.not_reported_by_primary,
            note=(
                "absolute colony size: the parents' sizes are not released; 0 is the "
                "scale's physical zero (no colony), flagged for review"
            ),
        ).model_dump()
    ]

    ph8 = dataset[92 + 40]
    assert ph8["experiment"]["genotype"]["segregant_id"] == "A01_02"
    assert ph8["experiment"]["phenotype"]["environment_response"] == 140.0
    environment = ph8["experiment"]["environment"]
    assert environment["media"] == m.YNB_PLATE.model_dump()
    assert environment["perturbations"] == [
        EnvironmentPhysicalPerturbation(
            factor=PhysicalFactor.ph,
            magnitude=Concentration(value=8.0, unit=ConcentrationUnit.ph),
        ).model_dump()
    ]
    control = ph8["reference"]["environment_reference"]
    assert control["media"] == m.YNB_PLATE.model_dump()
    assert control["perturbations"] == []

    sulfate = dataset[42]
    assert sulfate["experiment"]["phenotype"]["environment_response"] == 21.5
    assert (
        "released trait column 'Magnesium_Sulfate'"
        in (sulfate["experiment"]["phenotype"]["units"])
    )
    [perturbation] = sulfate["experiment"]["environment"]["perturbations"]
    assert perturbation["compound"]["name"] == "manganese sulfate"
    assert perturbation["concentration"]["value"] == 10.0

    warm = dataset[86]
    assert warm["experiment"]["phenotype"]["environment_response"] == 43.5
    assert warm["experiment"]["environment"]["temperature"] == {
        "value": 37.0,
        "unit": "Celsius",
    }
    assert warm["reference"]["environment_reference"]["temperature"]["value"] == 30.0


def test_genotype_of_the_second_segregant_and_its_parent_pins(
    dataset: m.SegregantGrowthBloom2013Dataset,
) -> None:
    """A01_02's mosaic is three blocks; BY points at the S288C reference sequence and
    RM at the RM11-1a member of the 1011 tarball, both with the tier manifest's sha256.
    """
    genotype = dataset[92]["experiment"]["genotype"]
    assert genotype == _genotype("A01_02").model_dump()
    assert str(ArtifactRef.model_validate(genotype["parent_2"]["assembly_ref"])) == (
        "tc://genomes/peter2018_1011_assemblies/1011Assemblies.tar.gz"
        "#1011Assemblies/AAA.re.fa"
    )
    assert genotype["parent_1"]["assembly_ref"]["sha256"] == _S288C_SHA
    assert genotype["marker_matrix_sha256"] == m.GENO_SHA256


def test_side_files_gene_set_and_one_interned_mosaic_per_segregant(
    dataset: m.SegregantGrowthBloom2013Dataset,
) -> None:
    """The gene set is the three stub genes inside a chromosome's marker span;
    ``data.csv`` lists every genotyped segregant with its block count (A01_03 has a
    mosaic and no record); the raw LMDB rows of one segregant share one genotype
    pointer.
    """
    preprocess = Path(dataset.root) / "preprocess"
    assert json.loads((preprocess / "gene_set.json").read_text()) == [
        "YAL001C",
        "YBL001C",
        "YCL001W",
    ]
    assert (preprocess / "data.csv").read_text() == (
        "segregant_id,n_blocks\nA01_01,4\nA01_02,3\nA01_03,3\n"
    )
    manifest = json.loads((preprocess / "build_manifest.json").read_text())
    assert manifest["loader_class"] == "SegregantGrowthBloom2013Dataset"
    dataset.close_lmdb()
    env = lmdb.open(
        str(Path(dataset.processed_dir) / "lmdb"), readonly=True, lock=False
    )
    with env.begin() as txn:
        assert txn.stat()["entries"] == 138
        values = [txn.get(f"{i}".encode()) for i in range(93)]
    env.close()
    raw = [pickle.loads(value) for value in values if value is not None]
    assert len(raw) == 93
    assert {r["experiment"]["genotype"]["name"] for r in raw[:92]} == {"A01_01"}
    assert len({r["experiment"]["genotype"]["$ref"] for r in raw[:92]}) == 1
    assert raw[92]["experiment"]["genotype"]["name"] == "A01_02"
    assert raw[0]["reference"]["name"] == "SegregantGrowthBloom2013Dataset"


def test_class_declarations_and_the_stubs(
    dataset: m.SegregantGrowthBloom2013Dataset,
) -> None:
    assert m.SegregantGrowthBloom2013Dataset.organism.value == "scerevisiae"
    assert dataset.experiment_class is SegregantGrowthExperiment
    assert dataset.reference_class is SegregantGrowthExperimentReference
    frame = pd.DataFrame({"a": [1]})
    assert dataset.preprocess_raw(frame) is frame
    with pytest.raises(NotImplementedError, match="builds its records in process"):
        dataset.create_experiment()
    with pytest.raises(NotImplementedError, match="carries no gene perturbations"):
        dataset.extract_systematic_gene_names({})


# --------------------------------------------------------------------------- #
# Build guards
# --------------------------------------------------------------------------- #
def test_gene_set_needs_a_genome_and_at_least_one_overlap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class _NoOverlap(_StubGenome):
        gene_set = ["YAL002W", "YDL001W", "Q0045"]

    with pytest.raises(RuntimeError, match="requires a genome to compute its gene set"):
        _build(tmp_path, monkeypatch, slug="none", genome=None)
    with pytest.raises(ValueError, match="no S288C gene overlaps the marker map"):
        _build(tmp_path / "x", monkeypatch, slug="miss", genome=_NoOverlap())


def test_rm_parent_must_be_in_the_assembly_member_index(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with pytest.raises(
        RuntimeError,
        match="RM parent: Peter id AAA is not in the assembly member index",
    ):
        _build(tmp_path, monkeypatch, index_lines="ADR\t1011Assemblies/ADR.re.fa\n")


def test_build_parents_pins_by_and_rm(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("DATA_ROOT", str(tmp_path))
    _write_genomes_tier(tmp_path, index_lines="AAA\t1011Assemblies/AAA.re.fa\n")
    assert m.build_parents(ParentAssemblyRefs.from_tier()) == _parents()


def test_matrix_shape_and_record_count_oracles(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A matrix with a marker fewer than the release shape is refused before any
    record is written; a store that wrote another number of records than the release
    holds is refused after the write.
    """
    with pytest.raises(
        ValueError, match="genotype matrix is 3 segregants x 5 markers, expected 3 x 6"
    ):
        _build(tmp_path, monkeypatch, slug="short", marker_rows=_MARKER_ROWS[:5])
    monkeypatch.setattr(m, "check_release", lambda *args: 137)
    with pytest.raises(ValueError, match="wrote 138 records, expected 137"):
        _build(tmp_path / "x", monkeypatch, slug="oracle")


def test_a_block_round_trip_mismatch_names_the_segregant(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(m, "expand_blocks", lambda blocks, markers: np.zeros(6))
    with pytest.raises(ValueError, match="A01_01: block round trip failed"):
        _build(tmp_path, monkeypatch)


def test_download_links_the_four_files_from_the_verified_mirror(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With ``raw/`` empty, ``download()`` links each file from its mirror path after
    checking its sha256 against the module pin: a file absent from the mirror raises
    naming it, a file off its pin raises ``RawSha256MismatchError``, and a clean mirror
    links all four and builds under the real build-time check.
    """
    monkeypatch.setattr(m, "verify_raw_files", verify_raw_files)
    data_root = tmp_path / "data_root"
    _patch_release(monkeypatch, data_root)
    _write_genomes_tier(data_root, index_lines="AAA\t1011Assemblies/AAA.re.fa\n")
    staged = tmp_path / "staged"
    _write_release(staged)
    mirror = m.raw_mirror_dir()
    assert mirror == data_root / "torchcell-raw" / "bloomFindingSourcesMissing2013"
    with pytest.raises(
        RuntimeError,
        match=f"required raw artifact missing from mirror: {mirror / 'data' / m.GENO_NAME}",
    ):
        m.SegregantGrowthBloom2013Dataset(root=str(tmp_path / "a"), genome=_genome())
    for name, rel in m.RAW_RELPATHS.items():
        (mirror / rel).parent.mkdir(parents=True, exist_ok=True)
        (mirror / rel).write_bytes((staged / name).read_bytes())
    with pytest.raises(RawSha256MismatchError):
        m.SegregantGrowthBloom2013Dataset(root=str(tmp_path / "b"), genome=_genome())
    monkeypatch.setattr(
        m, "RAW_FILES", {name: _sha256(staged / name) for name in m.RAW_FILES}
    )
    built = m.SegregantGrowthBloom2013Dataset(
        root=str(tmp_path / "c"), genome=_genome()
    )
    assert len(built) == 138
    raw = Path(built.raw_dir)
    assert sorted(p.name for p in raw.iterdir()) == sorted(m.RAW_FILES)
    assert all((raw / name).is_symlink() for name in m.RAW_FILES)
    assert os.path.realpath(raw / m.TABLE_S1_NAME) == str(mirror / "si" / "si3.xls")


# --------------------------------------------------------------------------- #
# The pinned release, when the mirrors are on disk
# --------------------------------------------------------------------------- #
def _mirror() -> Path | None:
    data_root = os.environ.get("DATA_ROOT")
    if not data_root:
        return None
    mirror = Path(data_root) / m.RAW_DIR_REL
    return mirror if (mirror / "data" / m.REPLICATES_NAME).exists() else None


@pytest.mark.skipif(_mirror() is None, reason="Bloom 2013 raw mirror not on disk")
def test_release_holds_87456_replicate_values_behind_43946_means() -> None:
    """The pinned files: four digests, 1,008 segregants x 11,623 markers, 96,745
    replicate slots of which 87,456 hold a value, and 43,946 means that each equal
    their replicates' mean; named values of segregant A01_01.
    """
    mirror = _mirror()
    assert mirror is not None
    paths = {name: mirror / rel for name, rel in m.RAW_RELPATHS.items()}
    assert {name: _sha256(path) for name, path in paths.items()} == m.RAW_FILES
    markers, segregants, calls = m.read_genotypes(paths[m.GENO_NAME])
    assert calls.shape == (1008, 11623)
    assert (segregants[0], segregants[-1]) == ("A01_01", "A11_96")
    assert markers[0] == Marker(
        chromosome="chr01", position=27915, ref="T", alt="C", index=27915, column=0
    )
    blocks = encode_blocks(calls[0], markers)
    assert len(blocks) == 73
    assert blocks[0] == _block("chr01", 27915, 67422, 2, 84)
    replicates = m.read_replicates(paths[m.REPLICATES_NAME])
    means = m.read_means(paths[m.MEANS_NAME])
    assert m.RELEASE.records == 87456
    assert (
        m.check_release(
            m.build_traits(),
            segregants,
            replicates,
            means,
            m.read_table_s1(paths[m.TABLE_S1_NAME]),
        )
        == 87456
    )
    ypd = replicates["YPD"]["A01_01"]
    assert len(ypd) == 9 and ypd[1] == 25.611686734784236 and np.isnan(ypd[0])
    assert replicates["Copper"]["A01_04"] == pytest.approx(
        [-0.70802417, -3.86181126, -0.78225161, -3.7203974], abs=1e-8
    )
    assert means.at["A01_04", "Copper"] == -2.26812110951436
    assert len(replicates["Cadmium_Chloride"]) == 822
    assert int(means.notna().sum().sum()) == 43946


@pytest.mark.skipif(_mirror() is None, reason="Bloom 2013 raw mirror not on disk")
def test_every_quote_is_a_substring_of_its_pinned_source() -> None:
    """Each ``SOURCED`` quote, the cross sentence and the media sentence are verbatim
    in the pinned paper OCR, data page or R code; each source is at its pinned digest.
    """
    mirror = _mirror()
    assert mirror is not None
    paper = mirror.parents[1] / "torchcell-library" / m.CITATION_KEY / "paper.md"
    page = mirror / m.DATA_PAGE_REL
    code = mirror / m.CODE_ZIP_REL
    assert _sha256(paper) == m.PAPER_MD_SHA256
    assert _sha256(page) == m.DATA_PAGE_SHA256
    assert _sha256(code) == m.CODE_ZIP_SHA256
    with zipfile.ZipFile(code) as archive:
        scripts = "".join(
            archive.read(name).decode("utf-8", errors="replace")
            for name in archive.namelist()
            if name.endswith(".R")
        )
    text = {
        "paper.md": paper.read_text(),
        "data/data.shtml": page.read_text(errors="replace"),
        "code/R_code.zip": scripts,
    }
    for key, value in m.SOURCED.items():
        assert value.quote in text[value.provenance.source_uri], key
    assert m.CROSS_QUOTE in text["paper.md"]
    assert m.MEDIA_QUOTE in text["paper.md"]
    assert m.INCUBATION_QUOTE in text["paper.md"]


# --------------------------------------------------------------------------- #
# The L0-L4 verifier (torchcell.verification.segregant_growth_replicates)
# --------------------------------------------------------------------------- #
class _Sequence(SimpleNamespace):
    seq: str


class _FastaGenome:
    """S288C stand-in whose bases at the six synthetic marker positions are the
    released reference alleles (chr01 A/C/G at 100/200/300, chr02 T/A at 50/60,
    chr03 G at 10).
    """

    chr_to_nc = {1: "c1", 2: "c2", 3: "c3"}

    def __init__(self, **_: Any) -> None:
        def chromosome(length: int, bases: dict[int, str]) -> _Sequence:
            seq = ["N"] * length
            for position, base in bases.items():
                seq[position - 1] = base
            return _Sequence(seq="".join(seq))

        self.fasta_dna = {
            "c1": chromosome(300, {100: "A", 200: "C", 300: "G"}),
            "c2": chromosome(60, {50: "T", 60: "A"}),
            "c3": chromosome(10, {10: "G"}),
        }


_GENE_SET = {"YAL001C", "YBL001C", "YCL001W"}


def _verify(
    dataset: m.SegregantGrowthBloom2013Dataset,
    records: list[dict[str, Any]] | None = None,
    **overrides: Any,
) -> VerificationReport:
    kwargs: dict[str, Any] = {
        "dataset_name": m.VERIFICATION_NAME,
        "provenance": Provenance(source_uri="synthetic", citation_key=m.CITATION_KEY),
        "expected_count": 138,
        "raw_dir": dataset.raw_dir,
        "library_root": "unused",
        "raw_root": "unused",
        "assembly_index": {"AAA": "1011Assemblies/AAA.re.fa"},
        "genome": _FastaGenome(),
        "sgd_genes": set(_GENE_SET),
        "gene_set": set(_GENE_SET),
        "skip_sourced_values": True,
    }
    kwargs.update(overrides)
    stored = list(runners.stream_records(dataset.root)) if records is None else records
    return verify_segregant_growth_replicates_streaming(stored, **kwargs)


def _outcomes(report: VerificationReport) -> dict[str, bool]:
    return {r.name: r.passed for r in report.results}


def test_verifier_passes_the_synthetic_store_rule_by_rule(
    dataset: m.SegregantGrowthBloom2013Dataset,
) -> None:
    """138 records: 46 traits x (2 values of A01_01 + 1 of A01_02); A01_03 is genotyped
    and has only NA slots, so it has no record and no mean. 92 released means.
    """
    report = _verify(dataset)
    assert report.passed is True
    assert [(r.level.value, r.name, r.finding_class.value) for r in report.results] == [
        (0, "structural", "gate"),
        (1, "count", "gate"),
        (1, "pair_uniqueness", "gate"),
        (1, "trait_counts", "gate"),
        (1, "segregant_coverage", "gate"),
        (1, "provenance_gaps", "gate"),
        (1, "canonical_gene_names", "report"),
        (2, "uncertainty_sanity", "gate"),
        (3, "compound_identity", "gate"),
        (3, "media_compound_identity", "gate"),
        (3, "media_membership", "gate"),
        (2, "value_fidelity", "gate"),
        (2, "replicate_means", "gate"),
        (2, "mosaic_round_trip", "gate"),
        (2, "block_invariants", "gate"),
        (3, "measurement_partition", "gate"),
        (3, "reference_zero", "gate"),
        (3, "conditions_documented", "gate"),
        (4, "parents_pinned", "report"),
        (4, "marker_reference", "report"),
        (4, "gene_containment_sgd", "report"),
    ]
    assert set(_outcomes(report).values()) == {True}
    by_name = {r.name: r for r in report.results}
    assert by_name["count"].details == {"observed": 138, "expected": 138}
    assert by_name["pair_uniqueness"].details == {"n_keys": 138, "n_duplicated": 0}
    counts = by_name["trait_counts"].details
    assert (counts["n_released_values"], counts["n_released_slots"]) == (138, 207)
    assert counts["records_by_trait"] == dict.fromkeys(sorted(_COLUMNS), 3)
    coverage = by_name["segregant_coverage"].details
    assert coverage["n_stored_segregants"] == 2
    assert coverage["n_genotyped_segregants"] == 3
    assert coverage["genotyped_without_a_value"] == ["A01_03"]
    means = by_name["replicate_means"].details
    assert (means["n_means"], means["n_stored_pairs"]) == (92, 92)
    assert means["worst_abs_difference"] == 0.0
    assert by_name["mosaic_round_trip"].details["n_checked"] == 2
    assert by_name["block_invariants"].details["blocks_per_segregant"] == {
        "min": 3,
        "median": 3.5,
        "max": 4,
    }
    partition = by_name["measurement_partition"].details
    assert (partition["n_residual"], partition["n_absolute"]) == (44, 2)
    assert by_name["conditions_documented"].details["no_edit_traits"] == ["YNB", "YPD"]
    marker = by_name["marker_reference"].details
    assert (marker["n_checked"], marker["n_match"], marker["ratio"]) == (6, 6, 1.0)
    assert by_name["parents_pinned"].details == {"member": "1011Assemblies/AAA.re.fa"}


def test_genome_reference_findings_never_fail_the_store(
    dataset: m.SegregantGrowthBloom2013Dataset,
) -> None:
    """An RM id missing from the index, a genome whose bases differ at every marker
    and a gene outside the SGD universe are reported under a passing verdict.
    """
    genome = _FastaGenome()
    for sequence in genome.fasta_dna.values():
        sequence.seq = "N" * len(sequence.seq)
    report = _verify(
        dataset, assembly_index={}, genome=genome, sgd_genes={"YAL001C", "YBL001C"}
    )
    assert report.passed is True
    outcomes = _outcomes(report)
    assert [name for name, ok in outcomes.items() if not ok] == [
        "parents_pinned",
        "marker_reference",
        "gene_containment_sgd",
    ]
    by_name = {r.name: r for r in report.results}
    assert by_name["marker_reference"].details["n_match"] == 0
    assert by_name["gene_containment_sgd"].details["missing_examples"] == ["YCL001W"]
    assert (
        by_name["parents_pinned"].message
        == "Peter id AAA is absent from the assembly member index"
    )
    empty = _verify(dataset, gene_set=set())
    assert _outcomes(empty)["gene_containment_sgd"] is False


def _stored(dataset: m.SegregantGrowthBloom2013Dataset) -> list[dict[str, Any]]:
    return [copy.deepcopy(r) for r in runners.stream_records(dataset.root)]


def _failed(report: VerificationReport) -> list[str]:
    return [name for name, ok in _outcomes(report).items() if not ok]


def test_a_changed_value_fails_value_fidelity_and_its_mean(
    dataset: m.SegregantGrowthBloom2013Dataset,
) -> None:
    records = _stored(dataset)
    # record 0: Cadmium_Chloride, A01_01, slot 1, released 0.5
    records[0]["experiment"]["phenotype"]["environment_response"] = 0.75
    report = _verify(dataset, records)
    assert report.passed is False
    assert _failed(report) == ["value_fidelity", "replicate_means"]
    by_name = {r.name: r for r in report.results}
    assert by_name["value_fidelity"].details["mismatch"] == [
        {
            "segregant": "A01_01",
            "trait": "Cadmium_Chloride",
            "replicate_id": "1",
            "stored": 0.75,
            "released": "0.5",
        }
    ]
    assert by_name["replicate_means"].details["failures"] == [
        "('A01_01', 'Cadmium_Chloride'): replicate mean differs by 0.125"
    ]


def test_a_wrong_slot_a_missing_value_and_a_duplicate_are_each_named(
    dataset: m.SegregantGrowthBloom2013Dataset,
) -> None:
    # slot 2 of A01_01 is NA in the release, so no stored value can equal it
    records = _stored(dataset)
    records[0]["experiment"]["phenotype"]["replicate_id"] = "2"
    assert _failed(_verify(dataset, records)) == ["value_fidelity"]
    # a replicate id that is not a slot number
    records = _stored(dataset)
    records[0]["experiment"]["phenotype"]["replicate_id"] = None
    assert _failed(_verify(dataset, records)) == ["value_fidelity"]
    # a NaN value fails schema-independent finiteness and loses its mean's replicate
    records = _stored(dataset)
    records[0]["experiment"]["phenotype"]["environment_response"] = float("nan")
    report = _verify(dataset, records)
    assert {"value_fidelity", "replicate_means"} <= set(_failed(report))
    # the same record twice
    records = _stored(dataset)
    report = _verify(dataset, [*records, copy.deepcopy(records[0])])
    assert _failed(report) == [
        "count",
        "pair_uniqueness",
        "trait_counts",
        "replicate_means",
    ]
    assert _outcomes(report)["value_fidelity"] is True
    # one record short: the count, the trait, and a released mean with no record
    records = _stored(dataset)
    report = _verify(dataset, records[:-1])
    assert _failed(report) == ["count", "trait_counts", "replicate_means"]
    # the store streams in LMDB key order ("0", "1", "10", ...), so the last record
    # is key "99": A01_02 (records 92-137) on the eighth trait, Cycloheximide
    assert {r.name: r for r in report.results}["replicate_means"].details[
        "failures"
    ] == ["('A01_02', 'Cycloheximide'): a released mean with no record"]
    # a segregant the store never saw
    report = _verify(
        dataset, [r for r in _stored(dataset) if _segregant(r) != "A01_02"]
    )
    assert "segregant_coverage" in _failed(report)
    assert {r.name: r for r in report.results}["segregant_coverage"].details[
        "missing_from_store"
    ] == ["A01_02"]


def _segregant(record: dict[str, Any]) -> str:
    return str(record["experiment"]["genotype"]["segregant_id"])


def test_an_undocumented_environment_a_wrong_type_and_a_nonzero_reference_fail_l3(
    dataset: m.SegregantGrowthBloom2013Dataset,
) -> None:
    records = _stored(dataset)
    records[0]["experiment"]["environment"]["temperature"]["value"] = 31.0
    report = _verify(dataset, records)
    failed = _failed(report)
    assert "conditions_documented" in failed and "trait_counts" in failed
    assert {r.name: r for r in report.results}["conditions_documented"].details[
        "n_unknown"
    ] == 1
    records = _stored(dataset)
    records[0]["experiment"]["phenotype"]["measurement_type"] = "colony_size"
    report = _verify(dataset, records)
    assert _failed(report) == ["measurement_partition"]
    assert {r.name: r for r in report.results}["measurement_partition"].details[
        "mixed"
    ] == {"Cadmium_Chloride": ["colony_size", "control_regression_residual"]}
    records = _stored(dataset)
    records[0]["reference"]["phenotype_reference"]["environment_response"] = 0.5
    report = _verify(dataset, records)
    assert _failed(report) == ["reference_zero"]
    records = _stored(dataset)
    records[0]["experiment"]["phenotype"]["measurement_type"] = "not a type"
    report = _verify(dataset, records)
    assert "structural" in _failed(report)


def test_a_mosaic_that_differs_from_the_marker_row_fails_l2(
    dataset: m.SegregantGrowthBloom2013Dataset,
) -> None:
    # every A01_01 record with parents swapped in its first block: still aligned with
    # the marker list, no longer the released calls
    records = _stored(dataset)
    for record in records:
        if _segregant(record) == "A01_01":
            record["experiment"]["genotype"]["blocks"][0]["parent"] = 2
    report = _verify(dataset, records)
    assert "mosaic_round_trip" in _failed(report)
    assert {r.name: r for r in report.results}["mosaic_round_trip"].details[
        "failures"
    ] == ["A01_01: re-expanded calls differ"]
    # one record of A01_01 carrying another mosaic than the segregant's first record
    records = _stored(dataset)
    records[1]["experiment"]["genotype"]["blocks"][0]["parent"] = 2
    report = _verify(dataset, records)
    assert {r.name: r for r in report.results}["block_invariants"].details[
        "failures"
    ] == ["A01_01: two different mosaics (record 1)"]
    # blocks that no longer cover the marker list
    records = _stored(dataset)
    for record in records:
        if _segregant(record) == "A01_02":
            record["experiment"]["genotype"]["blocks"][0]["n_markers"] = 2
    report = _verify(dataset, records)
    failed = _failed(report)
    assert "mosaic_round_trip" in failed and "block_invariants" in failed
    assert {r.name: r for r in report.results}["block_invariants"].details[
        "failures"
    ] == ["A01_02: n_markers does not sum to 6"]


def _write_sources(
    data_root: Path, monkeypatch: pytest.MonkeyPatch, raw_dir: Path
) -> None:
    """A paper OCR, a data page and an R archive that hold every quote, with
    ``SOURCED`` and the Table S1 pin re-pointed at their digests.
    """
    by_uri: dict[str, list[str]] = {}
    for value in m.SOURCED.values():
        by_uri.setdefault(value.provenance.source_uri, []).append(value.quote)
    paper = data_root / "torchcell-library" / m.CITATION_KEY / "paper.md"
    page = data_root / m.RAW_DIR_REL / m.DATA_PAGE_REL
    archive = data_root / m.RAW_DIR_REL / m.CODE_ZIP_REL
    for path in (paper, page, archive):
        path.parent.mkdir(parents=True, exist_ok=True)
    paper.write_text("\n".join(by_uri["paper.md"]))
    page.write_text("\n".join(by_uri[m.DATA_PAGE_REL]))
    with zipfile.ZipFile(archive, "w") as handle:
        handle.writestr("README.txt", "no quote here")
        handle.writestr("plate_growth/a.R", "\n".join(by_uri[m.CODE_ZIP_REL]))
    digests = {
        "paper.md": _sha256(paper),
        m.DATA_PAGE_REL: _sha256(page),
        m.CODE_ZIP_REL: _sha256(archive),
    }
    monkeypatch.setattr(
        m,
        "SOURCED",
        {
            key: SourcedValue(
                value=value.value,
                provenance=value.provenance.model_copy(
                    update={"sha256": digests[value.provenance.source_uri]}
                ),
                quote=value.quote,
                note=value.note,
            )
            for key, value in m.SOURCED.items()
        },
    )
    monkeypatch.setattr(m, "TABLE_S1_SHA256", _sha256(raw_dir / m.TABLE_S1_NAME))


def test_sourced_values_audit_14_quotes_and_46_table_rows(
    dataset: m.SegregantGrowthBloom2013Dataset,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    data_root = tmp_path / "data_root"
    _write_sources(data_root, monkeypatch, Path(dataset.raw_dir))
    roots: dict[str, Any] = {
        "library_root": str(data_root / "torchcell-library"),
        "raw_root": str(data_root / "torchcell-raw"),
        "skip_sourced_values": False,
    }
    report = _verify(dataset, **roots)
    assert report.passed is True
    audit = {r.name: r for r in report.results}["sourced_values"]
    assert audit.details == {"n_audited": len(m.SOURCED) + 46, "failures": []}
    assert len(m.SOURCED) == 14
    # the paper edited after pinning, the archive without its quote, the workbook
    # at another digest
    paper = data_root / "torchcell-library" / m.CITATION_KEY / "paper.md"
    paper.write_text(paper.read_text() + "\nedited")
    drifted = dict(m.SOURCED)
    drifted["control_medium"] = drifted["control_medium"].model_copy(
        update={"quote": "a line the archive does not hold"}
    )
    monkeypatch.setattr(m, "SOURCED", drifted)
    monkeypatch.setattr(m, "TABLE_S1_SHA256", "0" * 64)
    report = _verify(dataset, **roots)
    assert report.passed is False
    audit = {r.name: r for r in report.results}["sourced_values"]
    n_paper = sum(v.provenance.source_uri == "paper.md" for v in m.SOURCED.values())
    assert audit.message == f"{n_paper + 1 + 46}/60 sourced values failed audit"
    assert audit.details["failures"][0] == (
        "cross: sha256 drift: source re-OCR'd or edited (paper.md)"
    )
    archive = _audit_archive_quote(
        drifted["control_unregressed"].model_copy(
            update={
                "provenance": drifted["control_unregressed"].provenance.model_copy(
                    update={"sha256": "0" * 64}
                )
            }
        ),
        data_root / "torchcell-raw",
    )
    assert (archive.passed, archive.message) == (False, "sha256 drift on R_code.zip")


def test_verify_build_and_the_family_runner_gate_the_store(
    dataset: m.SegregantGrowthBloom2013Dataset,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``verify_build`` reads the runner entry, the genomes tier and the mirrors under
    ``DATA_ROOT``; ``run_segregant_growth`` dispatches to it and writes the report.
    """
    data_root = tmp_path / "data_root"
    _write_sources(data_root, monkeypatch, Path(dataset.raw_dir))
    monkeypatch.setattr(m, "SCerevisiaeGenome", _FastaGenome)
    monkeypatch.setattr(runners, "_sgd_gene_set", lambda root: set(_GENE_SET))
    monkeypatch.setattr(
        "torchcell.sequence.genome.scerevisiae.SCerevisiaeGenome", _FastaGenome
    )
    entry = runners.SEGREGANT_GROWTH_DATASETS[m.VERIFICATION_NAME]
    assert entry["expected_count"] == 87456
    assert entry["verify_build_module"] == m.__name__
    assert entry["provenance"].sha256 == m.REPLICATES_SHA256
    monkeypatch.setattr(
        runners,
        "SEGREGANT_GROWTH_DATASETS",
        {
            m.VERIFICATION_NAME: {
                **entry,
                "root": os.path.relpath(dataset.root, data_root),
                "expected_count": 138,
            }
        },
    )
    report = m.verify_build(dataset.root)
    assert report.passed is True
    assert report.dataset_name == "segregant_growth_bloom2013"
    assert len(report.results) == 22
    assert set(_outcomes(report).values()) == {True}
    assert runners.run_segregant_growth(str(data_root)) is True
    written = json.loads(
        (Path(dataset.preprocess_dir) / "verification_report.json").read_text()
    )
    assert written["dataset_name"] == "segregant_growth_bloom2013"
    assert [r["name"] for r in written["results"]][:2] == ["structural", "count"]
