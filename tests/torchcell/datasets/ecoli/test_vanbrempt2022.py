# tests/torchcell/datasets/ecoli/test_vanbrempt2022.py
# [[tests.torchcell.datasets.ecoli.test_vanbrempt2022]]
# https://github.com/Mjvolk3/torchcell/tree/main/tests/torchcell/datasets/ecoli/test_vanbrempt2022.py
"""The Van Brempt 2022 naringenin pathway-library loader.

The release is one table of a Word Additional file, so the tests carry it twice: the
``@pytest.mark.data`` tests re-read the real sha256-pinned ``si/si1.docx`` and assert
the pins, the 35 strains and named values; the end-to-end tests build both stores on a
SYNTHETIC mirror written in a tmp ``DATA_ROOT``, whose ``.docx`` is generated from
:data:`RELEASED_ROWS` with the same ``mc:AlternateContent`` duplication the real file
has and whose ``paper.md`` carries every real quote verbatim.

Derived expectations for the pinned bytes: 35 released strains, 34 records per store,
1 held out (strain 232, whose CHS coding sequence reads ``NA``).
"""

from __future__ import annotations

import hashlib
import json
import os
import zipfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Final

import pandas as pd
import pytest

import torchcell.datasets.ecoli.vanbrempt2022 as vb
from torchcell.datamodels.schema import (
    BiosensorFluorescenceExperiment,
    BiosensorFluorescenceExperimentReference,
    ConcentrationUnit,
    Genotype,
    HeterologousPathwayPerturbation,
    Localization,
    ProductTiterExperiment,
    ProductTiterExperimentReference,
    ReporterReadout,
    SampleUnit,
)
from torchcell.literature.manifest import ROLE_RAW_DATA, ArtifactRecord, Manifest

DATA_ROOT = os.environ.get("DATA_ROOT", "")
_MIRROR = Path(DATA_ROOT, "torchcell-raw", vb.CITATION_KEY) if DATA_ROOT else None
_LIBRARY = Path(DATA_ROOT, "torchcell-library", vb.CITATION_KEY) if DATA_ROOT else None
needs_mirror = pytest.mark.skipif(
    _MIRROR is None or not (_MIRROR / vb.SI_DOCX).exists(),
    reason="the Van Brempt 2022 raw mirror is not present under $DATA_ROOT",
)
needs_library = pytest.mark.skipif(
    _LIBRARY is None or not (_LIBRARY / vb.PAPER_MD).exists(),
    reason="the Van Brempt 2022 OCR mirror is not present under $DATA_ROOT",
)

#: Table S1 verbatim: (strain id, four promoters, four CDS, titer cell, Fluo/OD600).
RELEASED_ROWS: Final[
    tuple[tuple[str, tuple[str, ...], tuple[str, ...], str, str], ...]
] = (
    (
        "135",
        ("B5", "B3", "B10", "B1"),
        ("FjTAL", "Pc4CL", "GhCHS", "MsCHI"),
        "27.0 a",
        "1737",
    ),
    (
        "220",
        ("B4", "B1", "B10", "B6"),
        ("FjTAL", "Pc4CL", "GhCHS", "MsCHI"),
        "16.3",
        "672",
    ),
    (
        "133",
        ("B4", "B1", "B6", "B7"),
        ("FjTAL", "Pc4CL", "GhCHS", "PhCHI"),
        "16.1",
        "1535",
    ),
    (
        "195",
        ("B6", "B2", "B5", "B4"),
        ("FjTAL", "Pc4CL", "GhCHS", "MsCHI"),
        "15.7",
        "1524",
    ),
    (
        "32",
        ("B4", "B1", "B9", "B8"),
        ("FjTAL", "Pc4CL", "GhCHS", "PhCHI"),
        "15.6",
        "945",
    ),
    (
        "70",
        ("B3", "B3", "B6", "B3"),
        ("FjTAL", "Pc4CL", "GhCHS", "MsCHI"),
        "14.2",
        "1715",
    ),
    (
        "232",
        ("B7", "B3", "B10", "B8"),
        ("FjTAL", "Pc4CL", "NA", "MsCHI"),
        "13.7",
        "1979",
    ),
    (
        "104",
        ("B10", "B3", "B7", "B3"),
        ("RgTAL", "Pc4CL", "GhCHS", "MsCHI"),
        "12.2",
        "1495",
    ),
    (
        "196",
        ("B4", "B2", "B10", "B6"),
        ("FjTAL", "Pc4CL", "GhCHS", "MsCHI"),
        "11.9",
        "935",
    ),
    (
        "215",
        ("B6", "B3", "B6", "B5"),
        ("FjTAL", "Pc4CL", "GhCHS", "MsCHI"),
        "11.4",
        "4146",
    ),
    (
        "203",
        ("B4", "B4", "B10", "B4"),
        ("FjTAL", "Pc4CL", "GhCHS", "MsCHI"),
        "11.2",
        "2124",
    ),
    (
        "117",
        ("B5", "B4", "B10", "B2"),
        ("FjTAL", "Pc4CL", "GhCHS", "PhCHI"),
        "11.2",
        "2152",
    ),
    (
        "231",
        ("B8", "B5", "B9", "B1"),
        ("RgTAL", "Pc4CL", "GhCHS", "MsCHI"),
        "11.0",
        "3860",
    ),
    (
        "114",
        ("B5", "B5", "B4", "B3"),
        ("RgTAL", "Pc4CL", "PhCHS", "MsCHI"),
        "10.7",
        "1463",
    ),
    (
        "17",
        ("B4", "B6", "B10", "B4"),
        ("FjTAL", "Pc4CL", "GhCHS", "MsCHI"),
        "9.5",
        "1248",
    ),
    (
        "42",
        ("B6", "B2", "B6", "B2"),
        ("RgTAL", "Pc4CL", "GhCHS", "MsCHI"),
        "9.2",
        "347",
    ),
    (
        "155",
        ("B4", "B6", "B10", "B2"),
        ("RgTAL", "Pc4CL", "GhCHS", "PhCHI"),
        "8.1",
        "4055",
    ),
    (
        "148",
        ("B8", "B3", "B5", "B4"),
        ("RgTAL", "Pc4CL", "GhCHS", "MsCHI"),
        "7.8",
        "1847",
    ),
    (
        "88",
        ("B5", "B6", "B10", "B7"),
        ("FjTAL", "Pc4CL", "GhCHS", "MsCHI"),
        "7.6",
        "1659",
    ),
    (
        "43",
        ("B9", "B3", "B6", "B7"),
        ("RgTAL", "Pc4CL", "GhCHS", "PhCHI"),
        "7.5",
        "1140",
    ),
    (
        "110",
        ("B4", "B8", "B8", "B6"),
        ("RgTAL", "Pc4CL", "PhCHS", "MsCHI"),
        "7.1",
        "507",
    ),
    (
        "84",
        ("B10", "B3", "B4", "B4"),
        ("RgTAL", "Pc4CL", "GhCHS", "PhCHI"),
        "7.1",
        "2090",
    ),
    (
        "193",
        ("B4", "B5", "B5", "B2"),
        ("RgTAL", "Pc4CL", "GhCHS", "MsCHI"),
        "6.7",
        "1380",
    ),
    (
        "63",
        ("B5", "B8", "B9", "B6"),
        ("RgTAL", "Pc4CL", "GhCHS", "PhCHI"),
        "6.5",
        "3494",
    ),
    (
        "81",
        ("B5", "B6", "B7", "B2"),
        ("RgTAL", "Pc4CL", "GhCHS", "MsCHI"),
        "6.4",
        "2393",
    ),
    (
        "93",
        ("B4", "B6", "B10", "B4"),
        ("RgTAL", "Pc4CL", "GhCHS", "MsCHI"),
        "5.8",
        "2542",
    ),
    (
        "22",
        ("B4", "B1", "B4", "B3"),
        ("RgTAL", "Pc4CL", "GhCHS", "MsCHI"),
        "5.4",
        "178",
    ),
    (
        "80",
        ("B3", "B6", "B5", "B2"),
        ("FjTAL", "Pc4CL", "GhCHS", "PhCHI"),
        "5.4",
        "1261",
    ),
    (
        "125",
        ("B2", "B1", "B2", "B7"),
        ("FjTAL", "Pc4CL", "GhCHS", "PhCHI"),
        "5.3",
        "5479",
    ),
    (
        "30",
        ("B3", "B3", "B9", "B5"),
        ("RgTAL", "Pc4CL", "GhCHS", "MsCHI"),
        "4.5",
        "221",
    ),
    (
        "66",
        ("B3", "B6", "B9", "B7"),
        ("RgTAL", "Pc4CL", "GhCHS", "PhCHI"),
        "4.1",
        "1005",
    ),
    (
        "77",
        ("B3", "B5", "B4", "B4"),
        ("RgTAL", "Pc4CL", "GhCHS", "MsCHI"),
        "3.8",
        "825",
    ),
    (
        "127",
        ("B3", "B1", "B7", "B4"),
        ("RgTAL", "Pc4CL", "PhCHS", "MsCHI"),
        "3.4",
        "573",
    ),
    (
        "74",
        ("B3", "B4", "B7", "B10"),
        ("RgTAL", "At4CL", "GhCHS", "PhCHI"),
        "3.2",
        "1042",
    ),
    ("60", ("B1", "B7", "B4", "B5"), ("RgTAL", "Pc4CL", "GhCHS", "PhCHI"), "1.4", "72"),
)

#: The one strain the release carries that no record holds.
HELD_OUT_STRAIN: Final = "232"
STORED_RECORDS: Final = 34


# --------------------------------------------------------------------------- #
# A synthetic Additional file with the real file's Choice/Fallback duplication
# --------------------------------------------------------------------------- #
_W = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
_MC = "http://schemas.openxmlformats.org/markup-compatibility/2006"


def _cell(text: str) -> str:
    return f"<w:tc><w:p><w:r><w:t>{text}</w:t></w:r></w:p></w:tc>"


def _row(cells: tuple[str, ...]) -> str:
    return "<w:tr>" + "".join(_cell(cell) for cell in cells) + "</w:tr>"


def _strain_rows(row: tuple[str, tuple[str, ...], tuple[str, ...], str, str]) -> str:
    strain, promoters, coding, titer, fluorescence = row
    promoter_cells: tuple[str, ...] = (
        strain,
        "Promoter",
        promoters[0],
        "",
        promoters[1],
        "",
        promoters[2],
        "",
        promoters[3],
        "",
        titer,
        fluorescence,
    )
    cds_cells: tuple[str, ...] = (
        "",
        "CDS",
        "",
        coding[0],
        "",
        coding[1],
        "",
        coding[2],
        "",
        coding[3],
        "",
        "",
    )
    return _row(promoter_cells) + _row(cds_cells)


def _fragment(
    rows: tuple[tuple[str, tuple[str, ...], tuple[str, ...], str, str], ...],
    *,
    header: bool,
) -> str:
    """One text box of Table S1, written into both AlternateContent branches."""
    body = "".join(_strain_rows(row) for row in rows)
    if header:
        body = _row(vb.TABLE_S1_HEADER) + body
    table = f"<w:tbl>{body}</w:tbl>"
    return (
        f"<mc:AlternateContent><mc:Choice Requires='wps'>{table}</mc:Choice>"
        f"<mc:Fallback>{table}</mc:Fallback></mc:AlternateContent>"
    )


def _paragraph(text: str) -> str:
    return f"<w:p><w:r><w:t>{text}</w:t></w:r></w:p>"


def write_synthetic_docx(
    path: Path,
    rows: tuple[tuple[str, tuple[str, ...], tuple[str, ...], str, str], ...]
    | None = None,
    *,
    break_fallback: bool = False,
) -> Path:
    """Write a ``.docx`` carrying Table S1 the way the real Additional file does."""
    rows = RELEASED_ROWS if rows is None else rows
    fragments = (
        _fragment(rows[:11], header=True)
        + _fragment(rows[11:25], header=False)
        + _fragment(rows[25:], header=True)
    )
    if break_fallback:
        fragments = fragments.replace("<mc:Fallback><w:tbl>", "<mc:Fallback><w:tbl>", 1)
        fragments = fragments.replace(
            "<mc:Fallback>"
            + fragments.split("<mc:Fallback>")[1].split("</mc:Fallback>")[0],
            "<mc:Fallback><w:tbl>" + _row(("drifted",)) + "</w:tbl>",
            1,
        )
    paragraphs = "".join(
        _paragraph(text)
        for text in (vb._Q_SI_CAPTION, vb._Q_SI_LEGEND_NA, vb._Q_SI_FOOTNOTE_OUTLIER)
    )
    document = (
        f"<?xml version='1.0' encoding='UTF-8' standalone='yes'?>"
        f"<w:document xmlns:w='{_W}' xmlns:mc='{_MC}'><w:body>"
        f"{paragraphs}{fragments}</w:body></w:document>"
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("word/document.xml", document)
    return path


def _sha256_of(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_mirrors(data_root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A synthetic mirror: every real quote verbatim, plus the pipeline's manifest."""
    library = data_root / "torchcell-library" / vb.CITATION_KEY
    paper = library / vb.PAPER_MD
    paper.parent.mkdir(parents=True, exist_ok=True)
    paper.write_text("\n\n".join(vb.PAPER_QUOTES), encoding="utf-8")
    raw = data_root / "torchcell-raw" / vb.CITATION_KEY
    docx = write_synthetic_docx(raw / vb.SI_DOCX)
    monkeypatch.setattr(vb, "PAPER_MD_SHA256", _sha256_of(paper))
    monkeypatch.setattr(vb, "SI_DOCX_SHA256", _sha256_of(docx))
    monkeypatch.setattr(
        vb,
        "RAW_PINS",
        (
            (vb.PAPER_MD, "paper.md", _sha256_of(paper)),
            (vb.SI_DOCX, "si1.docx", _sha256_of(docx)),
        ),
    )
    manifest = Manifest(
        citation_key=vb.CITATION_KEY,
        doi=vb.DOI,
        title=vb.TITLE,
        files=[
            ArtifactRecord(
                path=vb.SI_DOCX,
                role=ROLE_RAW_DATA,
                bytes=docx.stat().st_size,
                sha256=_sha256_of(docx),
                source=vb.SI_DOCX_URL,
            )
        ],
        provenance_complete=True,
        created_at=datetime.now(UTC).isoformat(),
    )
    (raw / "manifest.json").write_text(manifest.model_dump_json(indent=2))


_ASSEMBLY_REPORT_MEMBER = "GCA_000005845.2_ASM584v2_assembly_report.txt"
_ASSEMBLY_REPORT = (
    "# Assembly name:  ASM584v2\n"
    "# Organism name:  Escherichia coli str. K-12 substr. MG1655 (E. coli)\n"
    "# Infraspecific name:  strain=K-12 substr. MG1655\n"
    "# Taxid:          511145\n"
    "# GenBank assembly accession: GCA_000005845.2\n"
    "# RefSeq assembly accession: GCF_000005845.2\n"
    "#\n"
    "## Assembly-Units:\n"
)


def serve_assembly_report(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Serve the MG1655 assembly report so ``assembly_reference`` can pin it."""
    report = tmp_path / "tier" / _ASSEMBLY_REPORT_MEMBER
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(_ASSEMBLY_REPORT)

    def serve(assembly_set: str, filename: str, **_: Any) -> str:
        if filename != _ASSEMBLY_REPORT_MEMBER:
            raise FileNotFoundError(f"{assembly_set}/{filename} is not in the fixture")
        return str(report)

    import torchcell.datasets.bacteria_common as bacteria_common

    monkeypatch.setattr(bacteria_common, "resolve", serve)


@pytest.fixture
def mirror(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A tmp ``DATA_ROOT`` holding the synthetic mirror and the assembly report."""
    data_root = tmp_path / "root"
    monkeypatch.setenv("DATA_ROOT", str(data_root))
    write_mirrors(data_root, monkeypatch)
    serve_assembly_report(tmp_path, monkeypatch)
    return data_root


# --------------------------------------------------------------------------- #
# The parser
# --------------------------------------------------------------------------- #
def test_the_synthetic_table_reads_back_every_released_row(tmp_path: Path) -> None:
    """The reader returns the 35 released strains, in order, with their own values."""
    docx = write_synthetic_docx(tmp_path / "si1.docx")
    rows = vb.read_table_s1(docx)
    assert len(rows) == vb.RELEASED_STRAINS == 35
    assert [row.strain_id for row in rows] == [row[0] for row in RELEASED_ROWS]
    first = rows[0]
    assert first.strain_id == "135"
    assert first.promoters == {"TAL": "B5", "4CL": "B3", "CHS": "B10", "CHI": "B1"}
    assert first.coding_sequences == {
        "TAL": "FjTAL",
        "4CL": "Pc4CL",
        "CHS": "GhCHS",
        "CHI": "MsCHI",
    }
    assert first.titer_cell == "27.0 a"
    assert first.titer_mg_per_l == 27.0
    assert first.fluorescence_per_od600 == 1737.0
    assert first.storable is True
    last = rows[-1]
    assert (last.strain_id, last.titer_mg_per_l, last.fluorescence_per_od600) == (
        "60",
        1.4,
        72.0,
    )


def test_the_failed_sequencing_row_is_the_only_unstorable_one(tmp_path: Path) -> None:
    """Strain 232's CHS cell reads NA, so its genotype cannot be written."""
    rows = vb.read_table_s1(write_synthetic_docx(tmp_path / "si1.docx"))
    unstorable = [row for row in rows if not row.storable]
    assert [row.strain_id for row in unstorable] == [HELD_OUT_STRAIN]
    assert unstorable[0].coding_sequences["CHS"] == vb.FAILED_SEQUENCING
    assert unstorable[0].titer_mg_per_l == 13.7
    with pytest.raises(ValueError, match="no writable genotype"):
        vb.genotype(unstorable[0])
    held = vb.held_out_rows(rows)
    assert [row.strain_id for row in held] == [HELD_OUT_STRAIN]
    assert vb._Q_SEQ_FAILED in held[0].quote


def test_a_drifted_fallback_copy_stops_the_read(tmp_path: Path) -> None:
    """The Choice/Fallback duplication is asserted, never assumed."""
    docx = write_synthetic_docx(tmp_path / "si1.docx", break_fallback=True)
    with pytest.raises(RuntimeError, match="Choice and Fallback"):
        vb.read_table_s1(docx)


def test_a_missing_strain_stops_the_read(tmp_path: Path) -> None:
    """A table whose strain count moved is a changed supplement, not rows to skip."""
    docx = write_synthetic_docx(tmp_path / "si1.docx", RELEASED_ROWS[:-1])
    with pytest.raises(RuntimeError, match="expected 35"):
        vb.read_table_s1(docx)


def test_an_unlisted_enzyme_variant_stops_the_read(tmp_path: Path) -> None:
    """A CDS Table 2 does not list has no organism of origin, so it refuses."""
    rows = (
        (RELEASED_ROWS[0][0], RELEASED_ROWS[0][1], ("XxTAL",) + RELEASED_ROWS[0][2][1:])
        + RELEASED_ROWS[0][3:],
    ) + RELEASED_ROWS[1:]
    docx = write_synthetic_docx(tmp_path / "si1.docx", rows)
    with pytest.raises(RuntimeError, match="Table 2 does not"):
        vb.read_table_s1(docx)


def test_a_non_numeric_value_cell_stops_the_read(tmp_path: Path) -> None:
    """A titer cell that is not a number is a changed table, not a missing value."""
    rows = (RELEASED_ROWS[0][:3] + ("n.d.", RELEASED_ROWS[0][4]),) + RELEASED_ROWS[1:]
    docx = write_synthetic_docx(tmp_path / "si1.docx", rows)
    with pytest.raises(RuntimeError, match="not a number"):
        vb.read_table_s1(docx)


# --------------------------------------------------------------------------- #
# The builders
# --------------------------------------------------------------------------- #
def test_the_genotype_is_four_cassettes_keyed_by_the_released_strain(
    tmp_path: Path,
) -> None:
    """Four heterologous leaves, their promoters, organisms and the strain label."""
    rows = vb.read_table_s1(write_synthetic_docx(tmp_path / "si1.docx"))
    genotype = vb.genotype(rows[0])
    assert len(genotype.perturbations) == 4
    leaves = {
        p.systematic_gene_name: p
        for p in genotype.perturbations
        if isinstance(p, HeterologousPathwayPerturbation)
    }
    assert set(leaves) == {"FjTAL", "Pc4CL", "GhCHS", "MsCHI"}
    tal = leaves["FjTAL"]
    assert tal.source_organism == "Flavobacterium johnsoniae"
    assert tal.promoter_name == "P_B5"
    assert tal.strain_id == "135"
    assert tal.pathway_name == vb.PATHWAY_NAME
    assert tal.construct_name == vb.EXPRESSION_VECTOR
    assert tal.copy_number == 15.0
    assert tal.localization == Localization.episomal_replicon
    assert tal.is_heterologous is True
    assert tal.placement is None
    assert [gap.field for gap in tal.provenance_gaps] == ["placement"]
    assert leaves["GhCHS"].promoter_name == "P_B10"
    assert leaves["MsCHI"].source_organism == "Medicago sativa"


def test_the_titer_phenotype_stores_the_released_number_in_ug_per_ml() -> None:
    """1 mg/L IS 1 ug/mL, so no arithmetic touches a released value."""
    phenotype = vb.titer_phenotype(27.0)
    assert phenotype.titer == 27.0
    assert phenotype.titer_unit == ConcentrationUnit.ug_per_ml
    assert phenotype.n_samples == 1
    assert phenotype.sample_unit == SampleUnit.biological_replicate
    assert phenotype.titer_uncertainty is None
    assert {gap.field for gap in phenotype.provenance_gaps} == {
        "titer_uncertainty",
        "titer_uncertainty_type",
        "product_yield",
        "product_yield_unit",
        "productivity",
        "productivity_unit",
    }
    assert phenotype.product.name == "naringenin"


def test_the_titer_reference_states_an_absence_rather_than_a_zero() -> None:
    """No UPLC titer was released for the platform strain."""
    reference = vb.titer_reference_phenotype()
    assert reference.titer is None
    gaps = {gap.field for gap in reference.provenance_gaps}
    assert {"titer", "n_samples", "sample_unit"} <= gaps


def test_the_biosensor_phenotype_stores_the_released_signal() -> None:
    """The Fluo/OD600 value, its sensor, its reporter and its instrument."""
    phenotype = vb.biosensor_phenotype(1737.0)
    assert phenotype.biosensor_signal == 1737.0
    assert phenotype.sensor_name == "pSynSens1.100"
    assert phenotype.reporter_gene == "mKate2"
    assert phenotype.readout == ReporterReadout.plate_reader_fluorescence
    assert phenotype.sensed_metabolite.name == "naringenin"
    assert phenotype.n_samples == 1
    assert phenotype.biosensor_signal_se is None
    assert {gap.field for gap in phenotype.provenance_gaps} == {
        "biosensor_signal_uncertainty",
        "biosensor_signal_uncertainty_type",
    }


def test_the_biosensor_reference_states_an_absence_rather_than_a_zero() -> None:
    """The platform strain's basal signal is released only as a figure."""
    reference = vb.biosensor_reference_phenotype()
    assert reference.biosensor_signal is None
    assert "biosensor_signal" in {gap.field for gap in reference.provenance_gaps}


def test_the_environment_is_the_one_screening_culture() -> None:
    """853 medium, 30 C, 24 h, and the plate format on the titer pair's narrowed slot."""
    culture = vb.titer_environment()
    assert culture.media.name is not None
    assert culture.media.name.startswith("853 complex medium")
    assert culture.temperature is not None
    assert culture.temperature.value == 30.0
    assert culture.duration_hours == 24.0
    assert culture.culture_format is not None
    assert culture.culture_format.working_volume_ul == 150.0
    assert culture.culture_format.shaking_rpm == 800.0
    assert [component.compound.name for component in culture.media.components] == [
        "bacto-tryptone",
        "yeast extract",
        "D-glucose",
        "sodium chloride",
        "dipotassium hydrogen phosphate",
        "potassium dihydrogen phosphate",
    ]
    assert all(
        component.role.value != "selection_agent"
        for component in culture.media.components
    )
    plain = vb.biosensor_environment()
    assert plain.media == culture.media
    assert plain.duration_hours == 24.0


def test_the_background_is_the_platform_strain_with_its_quotes() -> None:
    """MG1655 plus the genomic sigma B and the biosensor plasmid, each sourced."""
    background = vb.strain_background()
    assert background.reference_strain == "MG1655"
    assert background.assembly_set == "ecoli_K12_MG1655_ASM584v2"
    assert background.alleles == []
    assert background.provenance is not None
    assert len(background.provenance) == 3
    assert "pSynSens1.100" in str(background.construction)


def test_the_accounting_refuses_arithmetic_that_does_not_add_up() -> None:
    """Kept plus held out must equal the released row count."""
    accounting = vb.BuildAccounting(
        dataset="x", released_rows=35, candidate_records=35, kept_records=34
    )
    with pytest.raises(RuntimeError, match="held out"):
        accounting.check()


# --------------------------------------------------------------------------- #
# End to end on the synthetic mirror
# --------------------------------------------------------------------------- #
@pytest.fixture
def built_stores(mirror: Path) -> tuple[Any, Any]:
    """Both stores, built end to end against the synthetic mirror."""
    titer = vb.NaringeninTiterVanBrempt2022Dataset(
        root=str(mirror / "data/torchcell/naringenin_titer_vanbrempt2022")
    )
    biosensor = vb.NaringeninBiosensorVanBrempt2022Dataset(
        root=str(mirror / "data/torchcell/naringenin_biosensor_vanbrempt2022")
    )
    return titer, biosensor


def test_both_stores_hold_one_record_per_sequenced_strain(
    built_stores: tuple[Any, Any],
) -> None:
    """34 of the 35 released strains, in both columns, with their own values."""
    titer, biosensor = built_stores
    assert len(titer) == len(biosensor) == STORED_RECORDS
    assert titer.organism.value == "ecoli"
    assert biosensor.organism.value == "ecoli"
    first = titer[0]
    experiment = ProductTiterExperiment.model_validate(first["experiment"])
    reference = ProductTiterExperimentReference.model_validate(first["reference"])
    assert experiment.phenotype.titer == 27.0
    assert experiment.phenotype.titer_unit == ConcentrationUnit.ug_per_ml
    genotype = experiment.genotype
    assert isinstance(genotype, Genotype)
    assert {
        p.strain_id
        for p in genotype.perturbations
        if isinstance(p, HeterologousPathwayPerturbation)
    } == {"135"}
    assert reference.phenotype_reference.titer is None
    assert reference.genome_reference.assembly_accession == "GCA_000005845.2"
    assert reference.genome_reference.strain == vb.STRAIN_BACKGROUND_NAME
    signal = biosensor[0]
    signal_experiment = BiosensorFluorescenceExperiment.model_validate(
        signal["experiment"]
    )
    signal_reference = BiosensorFluorescenceExperimentReference.model_validate(
        signal["reference"]
    )
    assert signal_experiment.phenotype.biosensor_signal == 1737.0
    assert signal_experiment.phenotype.readout == (
        ReporterReadout.plate_reader_fluorescence
    )
    assert signal_reference.phenotype_reference.biosensor_signal is None


def test_the_held_out_strain_is_in_no_store_and_in_both_ledgers(
    built_stores: tuple[Any, Any],
) -> None:
    """Strain 232 is counted, quoted and absent from both stores."""
    for dataset in built_stores:
        accounting = json.loads(
            Path(dataset.preprocess_dir, "build_accounting.json").read_text()
        )
        assert accounting["released_rows"] == 35
        assert accounting["kept_records"] == STORED_RECORDS
        assert [row["strain_id"] for row in accounting["held_out"]] == [HELD_OUT_STRAIN]
        assert accounting["quotes_verified"] == {
            "paper": len(vb.PAPER_QUOTES),
            "si": len(vb.SI_QUOTES),
        }
        released = pd.read_csv(
            Path(dataset.preprocess_dir, "released_rows.csv"),
            dtype=str,
            keep_default_na=False,
        )
        assert len(released) == 35
        assert set(released["stored"]) == {"True", "False"}
        held = released[released["strain_id"] == HELD_OUT_STRAIN]
        assert held["CDS_CHS"].tolist() == ["NA"]
        stored_strains = {
            perturbation["strain_id"]
            for index in range(len(dataset))
            for perturbation in dataset[index]["experiment"]["genotype"][
                "perturbations"
            ]
        }
        assert HELD_OUT_STRAIN not in stored_strains
        assert len(stored_strains) == STORED_RECORDS


def test_every_released_titer_is_stored_exactly_once(
    built_stores: tuple[Any, Any],
) -> None:
    """The stored values are the released ones, including the footnoted outlier."""
    titer, biosensor = built_stores
    stored = sorted(
        titer[i]["experiment"]["phenotype"]["titer"] for i in range(len(titer))
    )
    expected = sorted(
        float(row[3].split()[0]) for row in RELEASED_ROWS if row[0] != HELD_OUT_STRAIN
    )
    assert stored == expected
    signals = sorted(
        biosensor[i]["experiment"]["phenotype"]["biosensor_signal"]
        for i in range(len(biosensor))
    )
    assert signals == sorted(
        float(row[4]) for row in RELEASED_ROWS if row[0] != HELD_OUT_STRAIN
    )


def test_the_deposit_adds_the_ocr_and_keeps_the_pipeline_record(mirror: Path) -> None:
    """``deposit_raw_mirror`` copies paper.md in and preserves the docx record."""
    root = vb.deposit_raw_mirror(str(mirror))
    manifest = Manifest.model_validate_json((root / "manifest.json").read_text())
    paths = [record.path for record in manifest.files]
    assert paths == [vb.SI_DOCX, vb.PAPER_MD]
    assert (root / vb.PAPER_MD).exists()
    vb.deposit_raw_mirror(str(mirror))
    again = Manifest.model_validate_json((root / "manifest.json").read_text())
    assert [record.path for record in again.files] == paths


def test_a_differing_deposited_ocr_is_refused(mirror: Path) -> None:
    """The deposit never overwrites bytes that do not match the pin."""
    root = vb.raw_mirror_dir(str(mirror))
    (root / vb.PAPER_MD).write_text("not the OCR")
    with pytest.raises(RuntimeError, match="different sha256"):
        vb.deposit_raw_mirror(str(mirror))


# --------------------------------------------------------------------------- #
# The real pinned bytes
# --------------------------------------------------------------------------- #
@pytest.mark.data
@needs_mirror
def test_the_mirror_files_hash_to_their_pins() -> None:
    """Every raw file this loader reads is the pinned artifact."""
    assert _MIRROR is not None
    assert _sha256_of(_MIRROR / vb.SI_DOCX) == (
        "30d54b762d26b70a300ebead64f897455b67a48de0587c36ee8d7463820a31be"
    )
    assert vb.SI_DOCX_SHA256 == _sha256_of(_MIRROR / vb.SI_DOCX)
    manifest = Manifest.model_validate_json((_MIRROR / "manifest.json").read_text())
    assert vb.manifest_sha256(manifest, vb.SI_DOCX) == vb.SI_DOCX_SHA256


@pytest.mark.data
@needs_library
def test_the_paper_ocr_hashes_to_its_pin_and_holds_every_quote() -> None:
    """The article OCR the quotes cite is the pinned one, and carries them verbatim."""
    assert _LIBRARY is not None
    assert _sha256_of(_LIBRARY / vb.PAPER_MD) == (
        "971ac4b89902d46f38abf1a104b46f9a6823f7a69fc62f51c056c91bfc9f4c26"
    )
    assert vb.PAPER_MD_SHA256 == _sha256_of(_LIBRARY / vb.PAPER_MD)
    text = (_LIBRARY / vb.PAPER_MD).read_text()
    assert all(quote in text for quote in vb.PAPER_QUOTES)


@pytest.mark.data
@needs_mirror
def test_the_real_table_reads_the_released_rows_verbatim() -> None:
    """The pinned Additional file holds exactly the rows the tests pin."""
    assert _MIRROR is not None
    rows = vb.read_table_s1(_MIRROR / vb.SI_DOCX)
    assert len(rows) == 35
    observed = tuple(
        (
            row.strain_id,
            tuple(row.promoters[step] for step in vb.PATHWAY_STEPS),
            tuple(row.coding_sequences[step] for step in vb.PATHWAY_STEPS),
            row.titer_cell,
            f"{row.fluorescence_per_od600:g}",
        )
        for row in rows
    )
    assert observed == RELEASED_ROWS
    paragraphs = vb.read_si_paragraphs(_MIRROR / vb.SI_DOCX)
    blob = "\n".join(paragraphs)
    assert all(quote in blob for quote in vb.SI_QUOTES)


# --------------------------------------------------------------------------- #
# Verification
# --------------------------------------------------------------------------- #
def test_verify_build_passes_on_both_built_stores(
    mirror: Path, built_stores: tuple[Any, Any]
) -> None:
    """L0 to L4 pass on each store, and L4 rejoins every value to Table S1."""
    titer, biosensor = built_stores
    families: tuple[tuple[Any, vb.VerificationFamily], ...] = (
        (titer, "titer"),
        (biosensor, "biosensor"),
    )
    for dataset, family in families:
        report = vb.verify_build(dataset.root, str(mirror), family=family)
        assert report.passed, report.summary()
        assert report.dataset_name == type(dataset).__name__
        names = [result.name for result in report.results]
        assert "every_value_rejoins_its_table_s1_row" in names
        assert "the_platform_strain_reference_is_a_declared_absence" in names
        written = Path(dataset.preprocess_dir, "verification_report.json")
        assert json.loads(written.read_text())["dataset_name"] == report.dataset_name


def test_a_wrong_record_count_fails_the_count_rule(
    mirror: Path, built_stores: tuple[Any, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    """L1 is an oracle on the released rows, not a restatement of the store."""
    titer, _ = built_stores
    monkeypatch.setattr(vb, "EXPECTED_RECORDS", STORED_RECORDS + 1)
    report = vb.verify_build(titer.root, str(mirror), family="titer")
    assert not report.passed
    assert [r.name for r in report.results if not r.passed] == ["count"]


def test_a_record_whose_cassettes_disagree_on_the_strain_stops_verification() -> None:
    """One record is one library strain, so two labels is a broken build."""
    experiment = {
        "genotype": {"perturbations": [{"strain_id": "135"}, {"strain_id": "220"}]}
    }
    with pytest.raises(AssertionError, match="one record is one library strain"):
        vb._stored_strain_id(experiment)


def test_the_family_specs_pin_each_column_to_its_own_class_and_unit() -> None:
    """The titer and the biosensor column are two measurements, not two views."""
    titer = vb.family_spec("titer")
    biosensor = vb.family_spec("biosensor")
    assert titer.experiment is ProductTiterExperiment
    assert titer.value_field == "titer"
    assert titer.unit == ConcentrationUnit.ug_per_ml.value
    assert titer.released_column == "titer_mg_per_l"
    assert biosensor.experiment is BiosensorFluorescenceExperiment
    assert biosensor.value_field == "biosensor_signal"
    assert biosensor.unit == vb.SIGNAL_UNITS
    assert biosensor.released_column == "fluorescence_per_od600"


def test_the_pathway_library_registry_holds_both_stores_with_their_counts() -> None:
    """The family runner reaches each store by name, with the loader's own gate."""
    from torchcell.verification import runners

    registry = runners.PATHWAY_LIBRARY_DATASETS
    assert {name: spec["root"] for name, spec in registry.items()} == {
        "naringenin_titer_vanbrempt2022": (
            "data/torchcell/naringenin_titer_vanbrempt2022"
        ),
        "naringenin_biosensor_vanbrempt2022": (
            "data/torchcell/naringenin_biosensor_vanbrempt2022"
        ),
    }
    assert {name: spec["expected_count"] for name, spec in registry.items()} == {
        "naringenin_titer_vanbrempt2022": STORED_RECORDS,
        "naringenin_biosensor_vanbrempt2022": STORED_RECORDS,
    }
    assert {spec["verify_build_module"] for spec in registry.values()} == {vb.__name__}
    assert {spec["verify_build_family"] for spec in registry.values()} == {
        "titer",
        "biosensor",
    }
    assert {spec["provenance"].sha256 for spec in registry.values()} == {
        vb.SI_DOCX_SHA256
    }


def test_the_family_dispatch_passes_each_entrys_own_family(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Each store's gate is called on its own root with its own column."""
    from torchcell.verification import runners
    from torchcell.verification.report import Level, LevelResult, VerificationReport

    seen: list[tuple[str, str]] = []

    def fake(dataset_root: str, data_root: str, *, family: str) -> VerificationReport:
        seen.append((dataset_root, family))
        report = VerificationReport(
            dataset_name=f"dispatched-{family}",
            provenance=runners.PATHWAY_LIBRARY_DATASETS[
                f"naringenin_{family}_vanbrempt2022"
            ]["provenance"],
        )
        return report.add(
            LevelResult(level=Level.L0, name="stub", passed=True, message="ok")
        )

    monkeypatch.setattr(vb, "verify_build", fake)
    returned = [
        runners.verify_pathway_library_dataset(name, "/root").dataset_name
        for name in runners.PATHWAY_LIBRARY_DATASETS
    ]
    assert returned == ["dispatched-titer", "dispatched-biosensor"]
    assert seen == [
        ("/root/data/torchcell/naringenin_titer_vanbrempt2022", "titer"),
        ("/root/data/torchcell/naringenin_biosensor_vanbrempt2022", "biosensor"),
    ]


def test_the_family_runner_writes_a_report_for_each_store(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``run_pathway_library`` runs every entry and writes its report under the root."""
    from torchcell.verification import runners
    from torchcell.verification.report import Level, LevelResult, VerificationReport

    def fake(dataset_root: str, data_root: str, *, family: str) -> VerificationReport:
        report = VerificationReport(
            dataset_name=f"fake-{family}",
            provenance=runners.PATHWAY_LIBRARY_DATASETS[
                f"naringenin_{family}_vanbrempt2022"
            ]["provenance"],
        )
        return report.add(
            LevelResult(level=Level.L0, name="stub", passed=True, message="ok")
        )

    monkeypatch.setattr(vb, "verify_build", fake)
    assert runners.run_pathway_library(str(tmp_path)) is True
    for name, spec in runners.PATHWAY_LIBRARY_DATASETS.items():
        written = tmp_path / spec["root"] / "preprocess" / "verification_report.json"
        assert json.loads(written.read_text())["dataset_name"] == (
            "fake-titer" if "titer" in name else "fake-biosensor"
        )
