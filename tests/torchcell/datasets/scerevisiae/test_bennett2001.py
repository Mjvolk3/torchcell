# tests/torchcell/datasets/scerevisiae/test_bennett2001.py
# [[tests.torchcell.datasets.scerevisiae.test_bennett2001]]
# https://github.com/Mjvolk3/torchcell/tree/main/tests/torchcell/datasets/scerevisiae/test_bennett2001.py
"""Bennett 2001 loader: Web Table A parsed from its OCR and checked against itself.

The synthetic table has the released shape (two header rows, group headings, 11-cell
strain rows, a blank spacer row, the ``Totals, n=`` block) with five strains:

    label                  g-ray Bleo MMS HU Camp UV   G2/M
    RAD1                   SS    =    S   =  =    SSS  =  >>
    YNR068C                SS    SSS  =   =  =    =    =  >>
    RUD3                   S/R   SS   =   =  =    =    ND ND
    YCL016C(DCC1)          SSS   SS   SSS SS SS   S    >> >
    YDL151C(FYV3)-5'RPC53  S     SS   =   S  S    S    =  =

5 rows x 6 agents = 30 records in agent-then-row order, so record ``5 * a + r`` is
agent ``a`` of row ``r``; 10 G2/M calls are counted and not stored. The ``data`` tests
read the real pinned files: 138 rows, 828 records, the four printed totals that are not
the sum of the rows, and every sourced quote verbatim.
"""

from __future__ import annotations

import hashlib
import json
import os
from collections import Counter
from pathlib import Path
from typing import Any, cast

import pytest

from torchcell.datamodels.media import YPD_AGAR
from torchcell.datamodels.schema import (
    AssayType,
    ConcentrationUnit,
    EnvironmentPhysicalPerturbation,
    KanMxDeletionPerturbation,
    MeasurementType,
    PhysicalExposurePerturbation,
    PhysicalFactor,
    ReleasedIdentifierPerturbation,
    ReleasedKind,
    ResponseCategory,
    SmallMoleculePerturbation,
)
from torchcell.datasets.scerevisiae import bennett2001 as m
from torchcell.literature.manifest import ROLE_SI_OCR, Manifest
from torchcell.sequence.genome.registry import SGD_S288C_R64
from torchcell.verification.sourced import ProvenanceGapReason

_ROWS: list[tuple[str, str, list[str]]] = [
    ("Repair", "RAD1", ["SS", "=", "S", "=", "=", "SSS", "=", ">>"]),
    ("Repair", "YNR068C", ["SS", "SSS", "=", "=", "=", "=", "=", ">>"]),
    ("Golgi", "RUD3", ["S/R", "SS", "=", "=", "=", "=", "ND", "ND"]),
    ("Unknown ORFs", "YCL016C(DCC1)", ["SSS", "SS", "SSS", "SS", "SS", "S", ">>", ">"]),
    (
        "Unknown ORFs",
        "YDL151C(FYV3)-5'RPC53",
        ["S", "SS", "=", "S", "S", "S", "=", "="],
    ),
]
_TOTALS: dict[str, list[int]] = {
    "SSS": [1, 1, 1, 0, 0, 1],
    "SS": [2, 3, 0, 1, 1, 0],
    "S": [1, 0, 1, 1, 1, 2],
    "= (or S/R)": [1, 1, 3, 3, 3, 2],
}


def _tr(cells: list[str]) -> str:
    return "<tr>" + "".join(f"<td>{c}</td>" for c in cells) + "</tr>"


def _table(
    rows: list[tuple[str, str, list[str]]] | None = None,
    totals: dict[str, list[int]] | None = None,
    n: int | None = None,
    extra: str = "",
) -> str:
    """Web Table A in the OCR's HTML shape, from rows and a totals block."""
    rows = _ROWS if rows is None else rows
    totals = _TOTALS if totals is None else totals
    out = [
        "Web Table A. Synthetic\n\n<table><tbody>",
        '<tr><td rowspan="2">Yeast gene/ORF<sup>a</sup></td><td colspan="2">Human'
        "</td><td>g</td><td>b</td><td>m</td><td>h</td><td>c</td><td>u</td>"
        '<td colspan="2">G2/M</td></tr>',
        "<tr><td>Gene</td><td>P value</td><td>Unirradiated</td><td>Irradiated</td></tr>",
    ]
    group = None
    for heading, label, calls in rows:
        if heading != group:
            out.append(f'<tr><td colspan="11">{heading}</td></tr>')
            group = heading
        out.append(_tr([label, "ERCC4", "-111", *calls]))
    out.append(_tr([""] * 11))
    out.append(extra)
    out.append(
        f'<tr><td colspan="11">Totals, n={len(rows) if n is None else n}</td></tr>'
    )
    for label, counts in totals.items():
        out.append(_tr([label, "", "", *[str(c) for c in counts], "-", "-"]))
    out.append("</tbody></table>\n\nd The dose is 80 Krads.\n")
    return "\n".join(out)


@pytest.fixture
def built(tmp_path: Path) -> m.DnaDamageSensitivityBennett2001Dataset:
    """An end-to-end build over the synthetic table."""
    raw = tmp_path / "raw"
    raw.mkdir()
    (raw / m.SI_MD).write_text(_table(), encoding="utf-8")
    (raw / m.SI_PDF).write_bytes(b"%PDF-synthetic")
    return m.DnaDamageSensitivityBennett2001Dataset(root=str(tmp_path))


def _record(
    dataset: m.DnaDamageSensitivityBennett2001Dataset, i: int
) -> dict[str, Any]:
    return cast(dict[str, Any], dataset[i])


# --------------------------------------------------------------------------- #
# the parser
# --------------------------------------------------------------------------- #
def test_parse_reads_every_row_and_the_totals_block() -> None:
    table = m.parse_web_table_a(_table())
    assert table.declared_n == 5
    assert [row.label for row in table.rows] == [label for _, label, _ in _ROWS]
    assert table.rows[0].functional_group == "Repair"
    assert table.rows[3].functional_group == "Unknown ORFs"
    assert table.rows[0].calls == {
        "gamma_ray": "SS",
        "bleomycin": "=",
        "mms": "S",
        "hydroxyurea": "=",
        "camptothecin": "=",
        "uv": "SSS",
    }
    assert (table.rows[0].g2m_unirradiated, table.rows[0].g2m_irradiated) == ("=", ">>")
    assert (table.rows[2].g2m_unirradiated, table.rows[2].g2m_irradiated) == (
        "ND",
        "ND",
    )
    assert table.declared_totals["gamma_ray"] == {
        "SSS": 1,
        "SS": 2,
        "S": 1,
        "= (or S/R)": 1,
    }
    assert table.declared_totals["uv"]["S"] == 2
    assert table.totals_discrepancies == []


def test_parse_decodes_html_entities_in_the_g2m_cells() -> None:
    rows = [("Repair", "RAD9", ["SSS", "=", "=", "=", "=", "=", "&lt;", "&lt;&lt;"])]
    totals = {
        "SSS": [1, 0, 0, 0, 0, 0],
        "SS": [0] * 6,
        "S": [0] * 6,
        "= (or S/R)": [0, 1, 1, 1, 1, 1],
    }
    table = m.parse_web_table_a(_table(rows, totals))
    assert (table.rows[0].g2m_unirradiated, table.rows[0].g2m_irradiated) == ("<", "<<")


def test_parse_refuses_a_row_count_that_is_not_the_printed_n() -> None:
    with pytest.raises(m.TableIntegrityError, match="parsed 5 strain rows.*n=6"):
        m.parse_web_table_a(_table(n=6))


def test_parse_refuses_a_total_the_rows_do_not_reproduce() -> None:
    totals = {**_TOTALS, "SS": [1, 3, 0, 1, 1, 0]}
    with pytest.raises(
        m.TableIntegrityError, match="γ-ray 'SS': 2 rows carry the grade.*prints 1"
    ):
        m.parse_web_table_a(_table(totals=totals))


def test_parse_reports_a_pinned_author_discrepancy_and_keeps_the_rows(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(m, "AUTHOR_TOTALS_DISCREPANCIES", {("gamma_ray", "SS"): (2, 1)})
    totals = {**_TOTALS, "SS": [1, 3, 0, 1, 1, 0]}
    table = m.parse_web_table_a(_table(totals=totals))
    assert len(table.rows) == 5
    assert table.totals_discrepancies == [
        m.TotalsDiscrepancy(agent="gamma_ray", label="SS", n_rows=2, n_printed=1)
    ]


def test_parse_refuses_a_symbol_outside_the_scale() -> None:
    rows = [*_ROWS[:4], ("Unknown ORFs", "YPL071C", ["SSSS", *_ROWS[4][2][1:]])]
    with pytest.raises(m.TableIntegrityError, match="YPL071C.*'gamma_ray': 'SSSS'"):
        m.parse_web_table_a(_table(rows))
    rows = [*_ROWS[:4], ("Unknown ORFs", "YPL071C", [*_ROWS[4][2][:7], "?"])]
    with pytest.raises(m.TableIntegrityError, match=r"G2/M \['=', '\?'\]"):
        m.parse_web_table_a(_table(rows))


def test_parse_refuses_a_malformed_table() -> None:
    with pytest.raises(m.TableIntegrityError, match="no 'Totals, n=' heading"):
        m.parse_web_table_a("<table><tr><td>Repair</td></tr></table>")
    with pytest.raises(m.TableIntegrityError, match="row with 3 cells"):
        m.parse_web_table_a(_table(extra=_tr(["a", "b", "c"])))
    with pytest.raises(m.TableIntegrityError, match="before any heading"):
        m.parse_web_table_a(
            "<table>" + _tr(["RAD1", "", "", *_ROWS[0][2]]) + "</table>"
        )
    totals = {**_TOTALS, "SSSS": [0] * 6}
    with pytest.raises(m.TableIntegrityError, match="unexpected totals row 'SSSS'"):
        m.parse_web_table_a(_table(totals=totals))
    short = {k: v for k, v in _TOTALS.items() if k != "S"}
    with pytest.raises(m.TableIntegrityError, match="totals block carries rows"):
        m.parse_web_table_a(_table(totals=short))


# --------------------------------------------------------------------------- #
# genotype placement by the released label
# --------------------------------------------------------------------------- #
def test_a_systematic_cell_is_a_placed_kanmx_deletion() -> None:
    deletion = m.released_deletion("YNR068C")
    assert type(deletion) is KanMxDeletionPerturbation
    assert deletion.systematic_gene_name == "YNR068C"
    assert deletion.perturbed_gene_name == "YNR068C"


@pytest.mark.parametrize(
    ("label", "head", "name", "kind", "strain_label"),
    [
        ("RAD1", "RAD1", "RAD1", "gene name, as Web Table A lists it", None),
        (
            "YCL016C(DCC1)",
            "YCL016C",
            "DCC1",
            "ORF, as Web Table A lists it",
            "YCL016C(DCC1)",
        ),
        (
            "YDL151C(FYV3)-5'RPC53",
            "YDL151C",
            "FYV3",
            "ORF, as Web Table A lists it",
            "YDL151C(FYV3)-5'RPC53",
        ),
        (
            "YML010C-B-3'SPT5",
            "YML010C-B",
            "YML010C-B",
            "ORF, as Web Table A lists it",
            "YML010C-B-3'SPT5",
        ),
        (
            "VPH2-YKL118W",
            "VPH2",
            "VPH2",
            "gene name, as Web Table A lists it",
            "VPH2-YKL118W",
        ),
    ],
)
def test_any_other_cell_is_stored_under_its_released_label(
    label: str, head: str, name: str, kind: str, strain_label: str | None
) -> None:
    deletion = m.released_deletion(label)
    assert type(deletion) is ReleasedIdentifierPerturbation
    assert deletion.systematic_gene_name == head
    assert deletion.perturbed_gene_name == name
    assert deletion.identifier_kind == kind
    assert deletion.strain_label == strain_label
    assert deletion.released_kind is ReleasedKind.deletion
    assert deletion.collection == "Research Genetics, Release I"
    assert deletion.cassette is None


def test_a_label_with_no_leading_name_refuses() -> None:
    with pytest.raises(m.TableIntegrityError, match="no leading gene or ORF"):
        m.released_deletion("(DCC1)")


# --------------------------------------------------------------------------- #
# environments
# --------------------------------------------------------------------------- #
def test_gamma_is_a_timed_exposure_with_the_stated_incubation() -> None:
    environment = m.agent_environment("gamma_ray")
    assert environment.media is YPD_AGAR
    assert environment.temperature is not None
    assert environment.temperature.value == 30.0
    assert environment.duration_hours == 48.0
    assert environment.aerobicity is None
    assert environment.gapped_fields() == {"aerobicity"}
    (exposure,) = environment.perturbations
    assert type(exposure) is PhysicalExposurePerturbation
    assert exposure.factor is PhysicalFactor.radiation
    assert exposure.exposure_duration_seconds == 1920.0 == 80.0 / 2.5 * 60.0
    assert exposure.fluence_j_per_m2 is None
    assert exposure.source_description == (
        "gamma rays, 80 Krads; 137Cs source at a dose rate of 2.5 Krad/min"
    )


def test_uv_is_a_fluence_and_its_incubation_is_a_typed_gap() -> None:
    environment = m.agent_environment("uv")
    assert environment.temperature is None
    assert environment.duration_hours is None
    assert environment.gapped_fields() == {"aerobicity", "temperature"}
    assert {gap.reason for gap in environment.provenance_gaps} == {
        ProvenanceGapReason.not_reported_by_primary
    }
    (exposure,) = environment.perturbations
    assert type(exposure) is PhysicalExposurePerturbation
    assert exposure.fluence_j_per_m2 == 60.0
    assert exposure.exposure_duration_seconds is None
    assert exposure.source_description == "ultraviolet light"


@pytest.mark.parametrize(
    ("agent", "compound", "value", "unit"),
    [
        ("bleomycin", "bleomycin", 4.0, ConcentrationUnit.ug_per_ml),
        ("mms", "methyl methanesulfonate", 2.0, ConcentrationUnit.millimolar),
        ("hydroxyurea", "hydroxyurea", 100.0, ConcentrationUnit.millimolar),
        ("camptothecin", "camptothecin", 10.0, ConcentrationUnit.ug_per_ml),
    ],
)
def test_each_compound_carries_its_footnote_dose(
    agent: str, compound: str, value: float, unit: ConcentrationUnit
) -> None:
    drug = m.agent_perturbations(agent)[0]
    assert type(drug) is SmallMoleculePerturbation
    assert drug.compound.name == compound
    assert drug.compound.inchikey is not None
    assert (drug.concentration.value, drug.concentration.unit) == (value, unit)


def test_camptothecin_plates_carry_the_hepes_ph_and_the_buffer() -> None:
    perturbations = m.agent_perturbations("camptothecin")
    assert len(perturbations) == 3
    ph = perturbations[1]
    assert type(ph) is EnvironmentPhysicalPerturbation
    assert ph.factor is PhysicalFactor.ph
    assert ph.magnitude is not None
    assert (ph.magnitude.value, ph.magnitude.unit) == (7.2, ConcentrationUnit.ph)
    assert ph.agent is not None
    assert ph.agent.name == "HEPES"
    buffer = perturbations[2]
    assert type(buffer) is SmallMoleculePerturbation
    assert buffer.compound.name == "HEPES"
    assert (buffer.concentration.value, buffer.concentration.unit) == (
        25.0,
        ConcentrationUnit.millimolar,
    )
    assert [len(m.agent_perturbations(s["agent"])) for s in m.AGENT_SPECS] == [
        1,
        1,
        1,
        1,
        3,
        1,
    ]


def test_an_unknown_agent_is_a_key_error() -> None:
    with pytest.raises(KeyError, match="x_ray"):
        m.agent_perturbations("x_ray")


# --------------------------------------------------------------------------- #
# the build
# --------------------------------------------------------------------------- #
def test_build_stores_one_record_per_row_and_agent(
    built: m.DnaDamageSensitivityBennett2001Dataset,
) -> None:
    assert built.organism.value == "scerevisiae"
    assert len(built) == 30
    labels = Counter(
        _record(built, i)["experiment"]["phenotype"]["category_label"]
        for i in range(30)
    )
    assert labels == {"=": 12, "S": 6, "SS": 7, "SSS": 4, "S/R": 1}


def test_named_records_carry_the_released_grade(
    built: m.DnaDamageSensitivityBennett2001Dataset,
) -> None:
    # record 0: RAD1 x gamma-ray = SS
    experiment = _record(built, 0)["experiment"]
    (deletion,) = experiment["genotype"]["perturbations"]
    assert deletion["perturbation_type"] == "released_identifier"
    assert deletion["systematic_gene_name"] == "RAD1"
    phenotype = experiment["phenotype"]
    assert phenotype["measurement_type"] is MeasurementType.ordinal
    assert phenotype["assay_type"] is AssayType.spot_dilution
    assert phenotype["environment_response"] == 2.0
    assert phenotype["category"] is ResponseCategory.reduced
    assert phenotype["category_label"] == "SS"
    assert phenotype["units"] == m.MEASUREMENT_UNITS
    assert phenotype["n_samples"] is None
    assert [gap["field"] for gap in phenotype["provenance_gaps"]] == [
        "n_samples",
        "sample_unit",
    ]
    (exposure,) = experiment["environment"]["perturbations"]
    assert exposure["exposure_duration_seconds"] == 1920.0

    # record 2: RUD3 x gamma-ray = S/R, a call with no rank
    phenotype = _record(built, 2)["experiment"]["phenotype"]
    assert phenotype["category_label"] == "S/R"
    assert phenotype["environment_response"] is None
    assert phenotype["category"] is ResponseCategory.mildly_reduced

    # record 5 * 5 + 0 = 25: RAD1 x UV = SSS
    experiment = _record(built, 25)["experiment"]
    assert experiment["genotype"]["perturbations"][0]["systematic_gene_name"] == "RAD1"
    assert experiment["phenotype"]["environment_response"] == 3.0
    assert experiment["phenotype"]["category"] is ResponseCategory.severely_reduced
    assert experiment["environment"]["perturbations"][0]["fluence_j_per_m2"] == 60.0

    # record 5 * 1 + 1 = 6: YNR068C x bleomycin = SSS, on the placed KanMX leaf
    experiment = _record(built, 6)["experiment"]
    (deletion,) = experiment["genotype"]["perturbations"]
    assert deletion["perturbation_type"] == "kanmx_deletion"
    assert deletion["systematic_gene_name"] == "YNR068C"
    assert experiment["phenotype"]["category_label"] == "SSS"
    drug = experiment["environment"]["perturbations"][0]
    assert drug["compound"]["name"] == "bleomycin"
    assert drug["concentration"]["value"] == 4.0

    # record 5 * 2 + 4 = 14: the composite label x MMS = '=', a stored wild-type call
    experiment = _record(built, 14)["experiment"]
    (deletion,) = experiment["genotype"]["perturbations"]
    assert deletion["strain_label"] == "YDL151C(FYV3)-5'RPC53"
    assert deletion["perturbed_gene_name"] == "FYV3"
    assert experiment["phenotype"]["environment_response"] == 0.0
    assert experiment["phenotype"]["category"] is ResponseCategory.no_change
    assert experiment["phenotype"]["category_label"] == "="


def test_the_reference_is_the_wild_type_diploid_on_the_same_plate(
    built: m.DnaDamageSensitivityBennett2001Dataset,
) -> None:
    for i in (0, 14, 29):
        record = _record(built, i)
        reference = record["reference"]
        genome = reference["genome_reference"]
        assert genome["strain"] == "BY4741 x BY4742 diploid"
        assert genome["ploidy"] == "diploid"
        assert genome["assembly_set"] == SGD_S288C_R64
        assert reference["environment_reference"] == record["experiment"]["environment"]
        phenotype = reference["phenotype_reference"]
        assert phenotype["environment_response"] == 0.0
        assert phenotype["category"] is ResponseCategory.no_change
        assert phenotype["category_label"] == "="
        assert record["publication"]["doi"] == "10.1038/ng778"
    assert _record(built, 0)["reference"] != _record(built, 29)["reference"]


def test_the_ledger_counts_what_is_released_and_what_is_not_stored(
    built: m.DnaDamageSensitivityBennett2001Dataset, tmp_path: Path
) -> None:
    ledger = m.DropLog.model_validate_json(
        (tmp_path / "dropped_records.json").read_text()
    )
    assert ledger.dataset == "DnaDamageSensitivityBennett2001Dataset"
    assert ledger.rule == m.RETENTION_RULE
    assert ledger.n_released_rows == 5
    assert ledger.n_released_calls == 40
    assert ledger.n_kept_records == 30
    assert ledger.n_dropped_records == 0
    assert ledger.n_under_systematic_name == 6
    assert ledger.n_under_released_label == 24
    (held,) = ledger.held_out
    assert held.n == 10
    assert held.what.startswith("G2/M cells (checkpoint)")
    assert "cell-cycle readout" in held.rule
    assert ledger.author_totals_discrepancies == []


def test_a_refused_table_leaves_no_store(tmp_path: Path) -> None:
    raw = tmp_path / "raw"
    raw.mkdir()
    (raw / m.SI_MD).write_text(_table(n=6), encoding="utf-8")
    (raw / m.SI_PDF).write_bytes(b"%PDF-synthetic")
    with pytest.raises(m.TableIntegrityError):
        m.DnaDamageSensitivityBennett2001Dataset(root=str(tmp_path))
    assert not (tmp_path / "processed" / "lmdb").exists()


def test_class_contract(built: m.DnaDamageSensitivityBennett2001Dataset) -> None:
    assert built.raw_file_names == ["si1.pdf", "si1.md"]
    assert built.experiment_class.__name__ == "EnvironmentResponseExperiment"
    assert built.reference_class.__name__ == "EnvironmentResponseExperimentReference"
    assert built.preprocess_raw("frame") == "frame"
    with pytest.raises(NotImplementedError):
        built.create_experiment()


# --------------------------------------------------------------------------- #
# mirrors
# --------------------------------------------------------------------------- #
def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _mirrors(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, bytes]:
    """A data root with a library mirror and a raw mirror holding the PDF only."""
    data_root = tmp_path / "data_root"
    md = _table().encode("utf-8")
    pdf = b"%PDF-synthetic"
    library = data_root / m.LIBRARY_MIRROR_REL
    (library / "si").mkdir(parents=True)
    (library / m.SI_MD_REL).write_bytes(md)
    (library / m.SI_OCR_PROVENANCE_REL).write_text(
        json.dumps(
            {
                "processor": "torchcell.literature.ocr.ocr_pdf",
                "tool": "mineru",
                "version": "4.2.3",
                "params": {"dpi": 200},
                "input_sha256": [_sha(pdf)],
            }
        )
    )
    raw = data_root / m.RAW_MIRROR_REL
    (raw / "si").mkdir(parents=True)
    (raw / m.SI_PDF_REL).write_bytes(pdf)
    (raw / "manifest.json").write_text(
        Manifest(citation_key=m.CITATION_KEY, doi=m.DOI).model_dump_json()
    )
    monkeypatch.setattr(m, "SI_MD_SHA256", _sha(md))
    monkeypatch.setattr(m, "SI_PDF_SHA256", _sha(pdf))
    monkeypatch.setenv("DATA_ROOT", str(data_root))
    return data_root, md


def test_deposit_adds_the_ocr_to_the_raw_mirror_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data_root, md = _mirrors(tmp_path, monkeypatch)
    root = m.deposit_raw_mirror()
    assert root == data_root / "torchcell-raw" / "bennettGenesRequiredIonizing2001"
    assert (root / "si" / "si1.md").read_bytes() == md
    manifest = Manifest.model_validate_json((root / "manifest.json").read_text())
    (record,) = manifest.files
    assert record.path == "si/si1.md"
    assert record.role == ROLE_SI_OCR
    assert record.bytes == len(md)
    assert record.sha256 == _sha(md)
    assert record.source == (
        "torchcell-library/bennettGenesRequiredIonizing2001/si/si1.md"
    )
    assert record.processing is not None
    assert (record.processing.tool, record.processing.version) == ("mineru", "4.2.3")
    assert record.processing.input_sha256 == [_sha(b"%PDF-synthetic")]

    # a second deposit changes nothing
    m.deposit_raw_mirror(str(data_root))
    again = Manifest.model_validate_json((root / "manifest.json").read_text())
    assert again == manifest

    # a different file already sitting at the destination refuses
    (root / "si" / "si1.md").write_text("tampered")
    with pytest.raises(RuntimeError, match="exists with a different sha256"):
        m.deposit_raw_mirror()


def test_download_copies_both_pinned_files_from_the_raw_mirror(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, md = _mirrors(tmp_path, monkeypatch)
    root = tmp_path / "build"
    with pytest.raises(RuntimeError, match=r"missing from mirror: .*si/si1\.md"):
        m.DnaDamageSensitivityBennett2001Dataset(root=str(root))
    m.deposit_raw_mirror()
    dataset = m.DnaDamageSensitivityBennett2001Dataset(root=str(root))
    assert (root / "raw" / "si1.md").read_bytes() == md
    assert (root / "raw" / "si1.pdf").read_bytes() == b"%PDF-synthetic"
    assert len(dataset) == 30


def test_verify_quotes_needs_every_quote_verbatim(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data_root, _ = _mirrors(tmp_path, monkeypatch)
    library = data_root / m.LIBRARY_MIRROR_REL
    by_file: dict[str, list[str]] = {m.PAPER_MD: [], m.SI_MD_REL: []}
    for sourced in m.SOURCED_VALUES.values():
        assert sourced.provenance.citation_key == m.CITATION_KEY
        by_file[sourced.provenance.source_uri].append(sourced.quote)
    assert (len(by_file[m.PAPER_MD]), len(by_file[m.SI_MD_REL])) == (6, 9)
    paper = "\n".join(by_file[m.PAPER_MD]).encode("utf-8")
    si = "\n".join(by_file[m.SI_MD_REL]).encode("utf-8")
    (library / m.PAPER_MD).write_bytes(paper)
    (library / m.SI_MD_REL).write_bytes(si)
    monkeypatch.setattr(m, "PAPER_MD_SHA256", _sha(paper))
    monkeypatch.setattr(m, "SI_MD_SHA256", _sha(si))
    assert m.verify_quotes() == 15

    truncated = "\n".join(by_file[m.PAPER_MD][1:]).encode("utf-8")
    (library / m.PAPER_MD).write_bytes(truncated)
    monkeypatch.setattr(m, "PAPER_MD_SHA256", _sha(truncated))
    with pytest.raises(ValueError, match="quote of 'strains' is not verbatim"):
        m.verify_quotes(str(data_root))


def test_the_scale_and_the_pins_are_what_the_module_states() -> None:
    assert m.RANK == {"=": 0.0, "S": 1.0, "SS": 2.0, "SSS": 3.0, "S/R": None}
    assert m._SCALE.value == {
        "=": ResponseCategory.no_change,
        "S": ResponseCategory.mildly_reduced,
        "SS": ResponseCategory.reduced,
        "SSS": ResponseCategory.severely_reduced,
        "S/R": ResponseCategory.mildly_reduced,
    }
    assert [(s["agent"], s["column"]) for s in m.AGENT_SPECS] == [
        ("gamma_ray", 3),
        ("bleomycin", 4),
        ("mms", 5),
        ("hydroxyurea", 6),
        ("camptothecin", 7),
        ("uv", 8),
    ]
    assert m.SI_PDF_SHA256 == (
        "c50662a3f2f761d0cb46324b663c877e645b95884e9af1259780752e93e8bd48"
    )
    assert m.SI_MD_SHA256 == (
        "38e151f139500bd6476ea8da0aad59e7c046fd859358cb3a97d22459441d0907"
    )
    assert m.AUTHOR_TOTALS_DISCREPANCIES == {
        ("gamma_ray", "SS"): (40, 39),
        ("gamma_ray", "S"): (59, 60),
        ("mms", "S"): (24, 26),
        ("mms", "= (or S/R)"): (65, 63),
    }


# --------------------------------------------------------------------------- #
# the real pinned files
# --------------------------------------------------------------------------- #
def _real_table() -> m.ParsedTable:
    data_root = os.environ.get("DATA_ROOT")
    if data_root is None:
        pytest.skip("DATA_ROOT is not set")
    path = Path(data_root, m.LIBRARY_MIRROR_REL, m.SI_MD_REL)
    if not path.is_file():
        pytest.skip(f"{path} is not mirrored")
    assert _sha(path.read_bytes()) == m.SI_MD_SHA256
    return m.parse_web_table_a(path.read_text(encoding="utf-8"))


@pytest.mark.data
def test_the_released_table_has_138_rows_and_828_agent_calls() -> None:
    table = _real_table()
    assert table.declared_n == 138
    assert len(table.rows) == 138
    assert len({row.label for row in table.rows}) == 138
    assert len(table.rows) * len(m.AGENT_SPECS) == 828
    gamma = Counter(row.calls["gamma_ray"] for row in table.rows)
    assert gamma == {"SSS": 31, "SS": 40, "S": 59, "S/R": 8}
    mms = Counter(row.calls["mms"] for row in table.rows)
    assert mms == {"SSS": 35, "SS": 14, "S": 24, "=": 65}
    uv = Counter(row.calls["uv"] for row in table.rows)
    assert uv == {"SSS": 5, "SS": 20, "S": 43, "=": 70}
    assert [
        (d.agent, d.label, d.n_rows, d.n_printed) for d in table.totals_discrepancies
    ] == [
        ("gamma_ray", "SS", 40, 39),
        ("gamma_ray", "S", 59, 60),
        ("mms", "S", 24, 26),
        ("mms", "= (or S/R)", 65, 63),
    ]
    nd = sum(
        (row.g2m_unirradiated == "ND") + (row.g2m_irradiated == "ND")
        for row in table.rows
    )
    assert nd == 14
    kinds = Counter(type(m.released_deletion(row.label)).__name__ for row in table.rows)
    assert kinds == {
        "ReleasedIdentifierPerturbation": 123,
        "KanMxDeletionPerturbation": 15,
    }


@pytest.mark.data
def test_named_rows_of_the_released_table_match_the_paper() -> None:
    """Rows the article's text describes, so a shifted join would be caught."""
    by_label = {row.label: row for row in _real_table().rows}
    # Fig. 1 legend: "RAD10 was classified as S"; RAD52 group sensitive to all agents.
    assert by_label["RAD10"].calls["gamma_ray"] == "S"
    assert by_label["RAD10"].calls["uv"] == "SSS"
    assert set(by_label["RAD52"].calls.values()) == {"SSS", "SS"}
    assert by_label["RAD9"].calls == {
        "gamma_ray": "SSS",
        "bleomycin": "=",
        "mms": "=",
        "hydroxyurea": "=",
        "camptothecin": "=",
        "uv": "=",
    }
    assert (by_label["RAD9"].g2m_unirradiated, by_label["RAD9"].g2m_irradiated) == (
        "<",
        "<<",
    )
    # "the ERG3 deletion mutant" is one of the eight S/R strains.
    assert by_label["ERG3"].calls["gamma_ray"] == "S/R"
    assert by_label["ERG3"].functional_group == "Sterol metabolism"
    # YLR320W was named MMS22 for its MMS and HU sensitivity.
    mms22 = by_label["YLR320W(MMS22)"]
    assert (mms22.calls["mms"], mms22.calls["hydroxyurea"]) == ("SSS", "SS")
    assert by_label["YPL071C"].functional_group == "Unknown ORFs"


@pytest.mark.data
def test_the_three_table2_disagreements_are_stored_as_web_table_a_prints_them() -> None:
    """Table 2 puts these three genes on the sensitive side; Web Table A prints '='."""
    by_label = {row.label: row for row in _real_table().rows}
    assert {
        (label, agent): by_label[label].calls[agent]
        for label, agent in m.TABLE2_DISAGREEMENTS
    } == m.TABLE2_DISAGREEMENTS
    assert m.TABLE2_DISAGREEMENTS == {
        ("RAD9", "uv"): "=",
        ("RAD17", "mms"): "=",
        ("NUP188", "mms"): "=",
    }
    # Counted as 'S', the two MMS cells give exactly the printed MMS totals.
    mms = Counter(row.calls["mms"] for row in _real_table().rows)
    assert (mms["S"] + 2, mms["="] - 2) == (26, 63)


@pytest.mark.data
def test_every_sourced_quote_is_verbatim_in_the_pinned_ocr() -> None:
    data_root = os.environ.get("DATA_ROOT")
    if data_root is None:
        pytest.skip("DATA_ROOT is not set")
    if not Path(data_root, m.LIBRARY_MIRROR_REL, m.PAPER_MD).is_file():
        pytest.skip("the library mirror is not present")
    assert m.verify_quotes(data_root) == 15
