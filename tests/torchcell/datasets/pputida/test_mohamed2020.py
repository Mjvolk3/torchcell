# tests/torchcell/datasets/pputida/test_mohamed2020
# [[tests.torchcell.datasets.pputida.test_mohamed2020]]
# https://github.com/Mjvolk3/torchcell/tree/main/tests/torchcell/datasets/pputida/test_mohamed2020
"""Tests of the Mohamed 2020 hydroxycinnamic-acid TALE loader.

The parsers, the perturbation builders and both dataset builds run on a synthetic
mirror written under ``tmp_path`` (a small workbook, a Table S1 carrying the released
values, and texts made of the module's own quotes), so they need no ``$DATA_ROOT``.
The ``data``-marked tests read the real mirrors and pin the released bytes and counts.
"""

from __future__ import annotations

import hashlib
import json
import os
import os.path as osp
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import openpyxl
import pytest

import torchcell.datasets.pputida.mohamed2020 as m20
from torchcell.data import Organism
from torchcell.datamodels.schema import (
    DeletionStrainPerturbation,
    LocusVariantCallPerturbation,
    MeasurementType,
    ReferenceGenome,
    SiteVariantCallPerturbation,
    SpanDeletionCallPerturbation,
    VariantCallMode,
    VariantSiteKind,
)
from torchcell.literature.manifest import ArtifactRecord, Manifest

DATA_ROOT = os.environ.get("DATA_ROOT")

# --------------------------------------------------------------------------- #
# Table S1 as released (Supplementary Information, page 2)
# --------------------------------------------------------------------------- #
#: ``{condition: (starting cell, initial-rate cell, lineage rows)}``; an aromatic row is
#: (ALE, ending conc., final rate, fold change, flasks, CCD, generations).
_AROMATIC: dict[str, tuple[str, str, list[tuple[str, ...]]]] = {
    "pCA TALE": (
        "8",
        "0.12 ±0.01",
        [
            ("1", "25.6", "0.08", "3.20", "62", "2.15", "311"),
            ("3", "27.2", "0.17", "3.40", "69", "2.28", "347.5"),
            ("5", "25.6", "0.09", "3.20", "73", "2.47", "369.5"),
            ("7", "27.2", "0.08", "3.40", "70", "2.35", "352.6"),
            ("9", "27.2", "0.09", "3.40", "76", "2.43", "381.2"),
            ("11", "25.6", "0.12", "3.20", "66", "2.18", "336"),
        ],
    ),
    "FA TALE": (
        "10",
        "0.13 ± 0.01",
        [
            ("13", "40", "0.26", "4.00", "104", "3.09", "574.3"),
            ("15", "40", "0.29", "4.00", "115", "3.49", "622.5"),
            ("17", "40", "0.34", "4.00", "108", "3.42", "594.8"),
            ("19", "40", "0.34", "4.00", "120", "3.39", "658.4"),
            ("21", "40", "0.34", "4.00", "114", "3.33", "622.8"),
            ("23", "40", "0.31", "4.00", "115", "3.49", "632.5"),
        ],
    ),
    "pCA+FA TALE": (
        "6",
        "0.18 ± 0.01",
        [
            ("25", "20.4", "0.12", "3.40", "98", "3.42", "602.4"),
            ("27", "20.4", "0.11", "3.40", "104", "3.63", "538.6"),
            ("29", "20.4", "0.08", "3.40", "104", "3.44", "535"),
            ("31", "20.4", "0.12", "3.40", "103", "3.51", "531.5"),
            ("33", "17.5", "0.18", "2.92", "109", "3.69", "558.7"),
            ("35", "19.8", "0.18", "3.30", "97", "3.16", "493.3"),
        ],
    ),
}
#: Glucose rows: (ALE, final rate, flasks, CCD, generations).
_GLUCOSE: list[tuple[str, ...]] = [
    ("37", "0.83", "141", "6.36", "917.8"),
    ("38", "0.85", "143", "6.53", "934.9"),
    ("39", "0.87", "141", "6.37", "919.5"),
    ("40", "0.83", "140", "6.43", "913.5"),
]
_HEADER = (
    "Condition",
    "ALE #",
    "Starting conc. (g/L)",
    "Initial growth rate with starting conc. ( $h^{-1}$ )",
    "Average ending conc. (g/L)",
    "Final growth rate with ending conc. ( $h^{-1}$ )*",
    "Fold-change in carbon source",
    "Total number of flasks passaged",
    "Cumulative cell division (CCD),  $x10^{12}$ ",
    "No. of cell generations",
)


def _tr(cells: list[str]) -> str:
    return "<tr>" + "".join(cells) + "</tr>"


def _td(text: str, span: int = 1) -> str:
    return f'<td rowspan="{span}">{text}</td>' if span > 1 else f"<td>{text}</td>"


def table_s1_html(
    *, drop_ale: str | None = None, edit: dict[str, str] | None = None
) -> str:
    """Table S1 as the OCR writes it: one ``<table>`` line with ``rowspan`` cells."""
    edit = edit or {}
    rows = [_tr([_td(cell) for cell in _HEADER])]
    for condition, (start, initial, lineages) in _AROMATIC.items():
        kept = [row for row in lineages if row[0] != drop_ale]
        span = len(kept) + 2
        for index, row in enumerate(kept):
            cells = [_td(edit.get(cell, cell)) for cell in row]
            if index == 0:
                cells = [
                    _td(edit.get(condition, condition), span),
                    cells[0],
                    _td(edit.get(start, start), span),
                    _td(edit.get(initial, initial), span),
                    *cells[1:],
                ]
            rows.append(_tr(cells))
        for label in ("AVG", "STDEV"):
            rows.append(_tr([_td(label)] + [_td("1.00")] * 6))
    for index, row in enumerate(_GLUCOSE):
        cells = [_td(cell) for cell in row]
        if index == 0:
            cells = [
                _td("Glucose ALE", 6),
                cells[0],
                _td("10 (constant)", 6),
                _td("0.50 ± 0.01", 6),
                _td("10 (constant)", 6),
                cells[1],
                _td("0", 6),
                *cells[2:],
            ]
        rows.append(_tr(cells))
    for label in ("AVG", "STDEV"):
        rows.append(_tr([_td(label)] + [_td("1.00")] * 4))
    return "<table>" + "".join(rows) + "</table>"


def si_text(table: str | None = None) -> str:
    """A synthetic ``si/si2.md``: the SI quotes, with Table S1 after its caption."""
    quotes = {
        key: value.quote
        for key, value in m20.SOURCED_VALUES.items()
        if value.provenance.source_uri == "si/si2.md"
    }
    caption = quotes.pop("table_s1_caption")
    return "\n\n".join([caption, table or table_s1_html(), *quotes.values()]) + "\n"


def paper_text() -> str:
    """A synthetic ``paper.md`` holding every quote the module cites from it."""
    return "\n\n".join(
        value.quote
        for value in m20.SOURCED_VALUES.values()
        if value.provenance.source_uri == "paper.md"
    )


# --------------------------------------------------------------------------- #
# A synthetic workbook
# --------------------------------------------------------------------------- #
_HEAD = ["Position", "Mutation Type", "Sequence Change", "Gene", "Product", "Details"]
#: ``{sheet: [(the six released cells, {sample column: frequency})]}``.
_SHEET_ROWS: dict[str, list[tuple[tuple[Any, ...], dict[str, Any]]]] = {
    "Coumaric acid TALE": [
        (
            (1581266, "SNP", "G→T", "ttgB", "efflux pump", "A44D (GCC→GAC)"),
            {"A1 F9 I0 R1": 1, "A3 F9 I0 R1": 0.6, "A1 F5 I1 R1": 1},
        ),
        (
            (
                5986841,
                "SNP",
                "T→A",
                "PP_5245, kefB-III",
                "regulator/antiporter",
                "intergenic (+121/‑78)",
            ),
            {"A1 F9 I0 R1": 1},
        ),
        ((1096059, "DEL", "Δ11 bp", "rpoN", "sigma-54", None), {"A3 F9 I0 R1": 1}),
        (
            (4961850, "DEL", "Δ2,866 bp", "atoC, fleS, fleQ", "three genes", None),
            {"A5 F9 I0 R1": 0.7},
        ),
        ((100, "INS", "+C", "xyzQ", "unknown", "coding (1/9 nt)"), {"A7 F9 I0 R1": 1}),
    ],
    "Ferulic acid TALE ": [
        (
            (
                3788529,
                "DEL",
                "Δ1 bp",
                "PP_3350",
                "hypothetical",
                "coding (106/1392 nt)",
            ),
            {"A23 F9 I0 R1": 1, "A13 F5 I1 R1": 1},
        )
    ],
    "Coumaric and ferulic mix TALE": [
        (
            (1580995, "SNP", "C→A", "ttgB", "efflux pump", "K134N (AAG→AAT)"),
            {"A25 F9 I0 R1": 1, "A27 F9 I0 R1": 1, "A31 F9 I0 R1": 0.9},
        )
    ],
    "Putida ALE glucose ": [
        (
            (4965196, "SNP", "G→T", "fleQ", "regulator", "C54* (TGC→TGA)"),
            {"A37 F9 I0 R1": 0.55},
        )
    ],
}
_SYMBOLS = {
    "ttgB": "PP_1385",
    "kefB-III": "PP_5246",
    "rpoN": "PP_0952",
    "atoC": "PP_4371",
    "fleS": "PP_4372",
    "fleQ": "PP_4373",
}


def write_workbook(
    path: Path,
    *,
    header: list[str] | None = None,
    dash_value: Any = None,
    second_population: bool = False,
) -> None:
    """Write a small ``mmc1.xlsx`` with every sheet and row shape the loader reads."""
    workbook = openpyxl.Workbook()
    workbook.remove(workbook.active)
    for sheet, condition in m20.MUTATION_SHEETS.items():
        ws = workbook.create_sheet(sheet)
        columns = [
            f"A{ale} F{flask} I{isolate} R1"
            for ale in m20.CONDITION_ALES[condition]
            for flask, isolate in ((5, 1), (9, 0))
        ]
        if second_population and condition == "pCA TALE":
            columns.append("A1 F12 I0 R1")
        extra = ["-"] if condition == "Glucose ALE" else []
        ws.append([*(header or _HEAD), *columns, *extra])
        for cells, calls in _SHEET_ROWS[sheet]:
            row = [*cells, *(calls.get(column) for column in columns)]
            ws.append([*row, dash_value] if extra else row)
    ws = workbook.create_sheet(m20.SHEET_STARTING_STRAIN)
    ws.append(["postion", "mutation change", "sequence change", "gene", "Details"])
    ws.append([307866, "INS", "+C", "hslO, PP_0254", "intergenic (+881/‑988)"])
    ws.append([336125, "INS", "+T", "PP_0278", "coding (210/237 nt)"])
    ws = workbook.create_sheet(m20.SHEET_FILTERED)
    ws.append([None, "genes/region with 3+ mutations annotated as incorrect mapping"])
    ws.append([None, "Position", "Mutation Type", "Sequence Change", "Gene"])
    ws.append([None, 353067, "SNP", "A→G", "hisF, cbcV"])
    workbook.save(path)


class StubGenome:
    """The two things the loader reads off the KT2440 genome."""

    ASSEMBLY_SET = "pputida_KT2440_ASM756v2"

    def resolve_gene_name(self, name: str) -> Any:
        """A locus tag resolves to itself, a known symbol to its tag, else nothing."""
        if name.startswith("PP_"):
            return SimpleNamespace(systematic_name=name)
        return SimpleNamespace(systematic_name=_SYMBOLS.get(name))


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_manifest(root: Path, relpaths: list[str]) -> None:
    records = [
        ArtifactRecord(
            path=relpath,
            role="raw_data",
            bytes=(root / relpath).stat().st_size,
            sha256=_sha256(root / relpath),
        )
        for relpath in relpaths
    ]
    manifest = Manifest(citation_key=m20.CITATION_KEY, files=records)
    (root / "manifest.json").write_text(manifest.model_dump_json(indent=2))


@pytest.fixture
def synthetic_mirror(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Both mirrors under ``tmp_path``, with the module's pins moved onto their bytes."""
    data_root = tmp_path / "data_root"
    raw = data_root / m20.RAW_DIR_REL
    library = data_root / m20.LIBRARY_DIR_REL
    (raw / "data").mkdir(parents=True)
    (library / "si").mkdir(parents=True)
    write_workbook(raw / "data" / m20.MMC1_XLSX)
    (library / "si" / m20.SI2_MD).write_text(si_text(), encoding="utf-8")
    (library / m20.PAPER_MD).write_text(paper_text(), encoding="utf-8")
    _write_manifest(raw, [f"data/{m20.MMC1_XLSX}"])
    _write_manifest(library, [f"si/{m20.SI2_MD}", m20.PAPER_MD])
    trees = {"raw": raw, "library": library}
    raw_files = tuple(
        item.model_copy(update={"sha256": _sha256(trees[item.tree] / item.relpath)})
        for item in m20.RAW_FILES
    )
    monkeypatch.setattr(m20, "RAW_FILES", raw_files)
    monkeypatch.setattr(m20, "DATA_SHA256", {f.name: f.sha256 for f in raw_files})
    monkeypatch.setenv("DATA_ROOT", str(data_root))
    monkeypatch.setattr(
        m20,
        "assembly_reference",
        lambda strain: ReferenceGenome(
            species="Pseudomonas putida",
            strain=strain,
            assembly_set="pputida_KT2440_ASM756v2",
            assembly_accession="GCA_000007565.2",
        ),
    )
    return data_root


@pytest.fixture
def built_tale(synthetic_mirror: Path, tmp_path: Path) -> Any:
    """The Table S1 class built from the synthetic mirror."""
    return m20.TaleGrowthRateMohamed2020Dataset(
        root=str(tmp_path / "build" / "tale"), pputida_genome=StubGenome()
    )


@pytest.fixture
def built_relative(synthetic_mirror: Path, tmp_path: Path) -> Any:
    """The relative-rate class built from the synthetic mirror."""
    return m20.RelativeGrowthRateMohamed2020Dataset(
        root=str(tmp_path / "build" / "relative"), pputida_genome=StubGenome()
    )


def _records(built: Any) -> list[dict[str, Any]]:
    return [built[index] for index in range(len(built))]


# --------------------------------------------------------------------------- #
# Pins and declarations
# --------------------------------------------------------------------------- #
def test_the_three_consumed_files_are_pinned_by_sha256() -> None:
    """The workbook comes from the raw mirror, the two OCR texts from the library."""
    assert m20.DATA_SHA256 == {
        "mmc1.xlsx": "ba596e63c9b0bd004d3a53964427b1f37008567dd8378b156f3f81efe737659e",
        "si2.md": "e203f182e6ec8d980b88ad58a45beaa55ad3de37ed4c35eed1e1a203c58889a2",
        "paper.md": "b42f4af6a544c4f65c004610bf2e075aa78c0b301b2f7de295eda74af0d8d36e",
    }
    assert [(raw.tree, raw.relpath) for raw in m20.RAW_FILES] == [
        ("raw", "data/mmc1.xlsx"),
        ("library", "si/si2.md"),
        ("library", "paper.md"),
    ]


def test_both_classes_declare_pputida_and_the_citation_key() -> None:
    """Every dataset class declares its organism."""
    assert m20.CITATION_KEY == "mohamedAdaptiveLaboratoryEvolution2020"
    assert m20.TaleGrowthRateMohamed2020Dataset.organism is Organism.pputida
    assert m20.RelativeGrowthRateMohamed2020Dataset.organism is Organism.pputida


def test_every_sourced_value_cites_a_pinned_text() -> None:
    """A quote names paper.md or si/si2.md with that file's pinned hash."""
    pins = {"paper.md": m20.PAPER_MD_SHA256, "si/si2.md": m20.SI2_MD_SHA256}
    for value in m20.SOURCED_VALUES.values():
        assert value.provenance.sha256 == pins[value.provenance.source_uri]
        assert value.provenance.citation_key == m20.CITATION_KEY


# --------------------------------------------------------------------------- #
# Table S1
# --------------------------------------------------------------------------- #
def test_a_rowspan_cell_is_repeated_down_its_rows() -> None:
    """The OCR's ``rowspan`` cells become full rows."""
    html = (
        '<table><tr><td rowspan="2">a</td><td>1</td><td rowspan="2">x</td></tr>'
        "<tr><td>2</td></tr><tr><td>b</td><td>3</td><td>y</td></tr></table>"
    )
    assert m20.html_table_rows(html) == [
        ["a", "1", "x"],
        ["a", "2", "x"],
        ["b", "3", "y"],
    ]


def test_table_s1_parses_to_twenty_two_lineages_with_the_released_values() -> None:
    """Every lineage row keeps its cells; the AVG and STDEV rows are set aside."""
    table = m20.parse_table_s1(si_text())
    assert len(table.lineages) == 22
    assert len(table.summary_rows) == 8
    by_ale = {lineage.ale_number: lineage for lineage in table.lineages}
    first = by_ale[1]
    assert (first.condition, first.starting_conc_g_per_l) == ("pCA TALE", 8.0)
    assert (first.initial_growth_rate, first.initial_spread) == (0.12, 0.01)
    assert (first.ending_conc_g_per_l, first.final_growth_rate) == (25.6, 0.08)
    assert (first.flasks_passaged, first.ccd_e12, first.generations) == (62, 2.15, 311)
    assert by_ale[33].ending_conc_g_per_l == 17.5
    assert by_ale[33].fold_change_statement == "2.92"
    glucose = by_ale[39]
    assert glucose.starting_conc_statement == "10 (constant)"
    assert glucose.ending_conc_g_per_l == glucose.starting_conc_g_per_l == 10.0
    assert (glucose.initial_growth_rate, glucose.final_growth_rate) == (0.50, 0.87)
    assert [
        x.final_growth_rate for x in table.lineages if x.condition == "FA TALE"
    ] == [0.26, 0.29, 0.34, 0.34, 0.34, 0.31]


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("no caption here", "0 Table S1 captions"),
        (si_text().replace("<table>", "<p>", 1), "is no table"),
        (si_text(table_s1_html().replace("ALE #", "Lineage")), "header is"),
        (si_text(table_s1_html().replace("<td>311</td>", "")), "has 9 cells"),
        (si_text(table_s1_html(edit={"pCA TALE": "XYZ TALE"})), "unknown condition"),
        (si_text(table_s1_html(edit={"0.12 ±0.01": "0.12"})), "initial rate"),
        (si_text(table_s1_html(edit={"25.6": "about 25"})), "unparsed cell"),
        (si_text(table_s1_html(drop_ale="7")), "lineages are"),
    ],
    ids=[
        "no-caption",
        "no-table",
        "header",
        "cell-count",
        "condition",
        "initial",
        "concentration",
        "lineage",
    ],
)
def test_a_table_s1_off_its_pinned_shape_stops_the_build(
    text: str, message: str
) -> None:
    """Each departure from the pinned table shape is refused with its reason."""
    with pytest.raises(m20.TableExtractionError, match=message):
        m20.parse_table_s1(text)


def test_a_missing_summary_row_is_refused() -> None:
    """Eight AVG / STDEV rows are part of the pinned shape."""
    html = table_s1_html()
    cut = html.rindex("<tr><td>STDEV</td>")
    with pytest.raises(m20.TableExtractionError, match="7 AVG / STDEV rows"):
        m20.parse_table_s1(si_text(html[:cut] + "</table>"))


# --------------------------------------------------------------------------- #
# The mutation workbook
# --------------------------------------------------------------------------- #
def test_the_row_shape_decides_the_leaf() -> None:
    """Intergenic is a site, a multi-locus deletion a span, the rest a locus call."""
    rep = m20.released_row_representation
    assert rep(mutation_type="SNP", detail="intergenic (+1/‑2)", n_loci=2) == (
        "site_variant_call"
    )
    assert rep(mutation_type="DEL", detail="", n_loci=3) == "span_deletion_call"
    assert rep(mutation_type="DEL", detail="", n_loci=1) == "locus_variant_call"
    assert rep(mutation_type="SNP", detail="A44D (GCC→GAC)", n_loci=1) == (
        "locus_variant_call"
    )
    with pytest.raises(m20.SheetExtractionError, match="names 2 loci"):
        rep(mutation_type="SNP", detail="A1B", n_loci=2)


def test_the_matrix_keeps_every_row_and_every_sample_column(tmp_path: Path) -> None:
    """Eight rows, 13 calls, 44 sample columns; the ``-`` column is no sample."""
    path = tmp_path / "mmc1.xlsx"
    write_workbook(path)
    matrix = m20.read_mutation_matrix(path)
    assert len(matrix.calls) == 8
    assert matrix.n_calls == 13
    assert len(matrix.samples) == 44
    assert sum(sample.is_population for sample in matrix.samples) == 22
    assert matrix.unnamed_columns == {"Putida ALE glucose ": ["-"]}
    first = matrix.calls[0]
    assert (first.position, first.gene_field, first.loci) == (
        1581266,
        "ttgB",
        ("ttgB",),
    )
    assert first.samples == {
        "A1 F5 I1 R1": "1",
        "A1 F9 I0 R1": "1",
        "A3 F9 I0 R1": "0.6",
    }
    span = matrix.calls[3]
    assert span.loci == ("atoC", "fleS", "fleQ")
    assert (span.detail, span.representation) == ("", "span_deletion_call")
    sample = matrix.endpoint_population(1)
    assert (sample.column, sample.flask, sample.n_calls) == ("A1 F9 I0 R1", 9, 2)


def test_a_workbook_off_its_pinned_shape_is_refused(tmp_path: Path) -> None:
    """A changed header, a valued non-sample column and two populations all stop."""
    bad_header = tmp_path / "header.xlsx"
    write_workbook(bad_header, header=["Pos", *_HEAD[1:]])
    with pytest.raises(m20.SheetExtractionError, match="header is"):
        m20.read_mutation_matrix(bad_header)
    valued = tmp_path / "valued.xlsx"
    write_workbook(valued, dash_value=1)
    with pytest.raises(m20.SheetExtractionError, match="is no sample but holds"):
        m20.read_mutation_matrix(valued)
    twice = tmp_path / "twice.xlsx"
    write_workbook(twice, second_population=True)
    with pytest.raises(m20.SheetExtractionError, match="2 population columns"):
        m20.read_mutation_matrix(twice).endpoint_population(1)


def test_the_side_sheets_are_read_verbatim_and_counted(tmp_path: Path) -> None:
    """Starting-strain and filtered rows are counted by their numeric position cell."""
    path = tmp_path / "mmc1.xlsx"
    write_workbook(path)
    sheets = m20.read_side_sheets(path)
    assert sheets[m20.SHEET_STARTING_STRAIN][1][:3] == ["307866", "INS", "+C"]
    assert m20.side_sheet_counts(sheets) == {
        m20.SHEET_STARTING_STRAIN: 2,
        m20.SHEET_FILTERED: 1,
    }


# --------------------------------------------------------------------------- #
# Perturbations
# --------------------------------------------------------------------------- #
def _genotypes(tmp_path: Path) -> tuple[dict[int, Any], list[Any]]:
    path = tmp_path / "mmc1.xlsx"
    write_workbook(path)
    matrix = m20.read_mutation_matrix(path)
    return m20.population_genotypes(
        matrix, StubGenome().resolve_gene_name, [1, 3, 5, 7, 9]
    )


def test_a_symbol_resolves_to_its_tag_and_an_unknown_name_to_none() -> None:
    """The released token decides nothing but the leaf."""
    resolved = m20.resolve_tokens(
        StubGenome().resolve_gene_name, ["ttgB", "PP_3350", "xyzQ", "ttgB"]
    )
    assert resolved == {"ttgB": "PP_1385", "PP_3350": "PP_3350", "xyzQ": None}


def test_a_population_call_keeps_its_frequency_as_a_population_fraction(
    tmp_path: Path,
) -> None:
    """ALE 1 and ALE 3 carry the same ttgB row at their own released frequencies."""
    genotypes, accounting = _genotypes(tmp_path)
    (locus,) = (
        p
        for p in genotypes[1].perturbations
        if isinstance(p, LocusVariantCallPerturbation)
    )
    assert (locus.systematic_gene_name, locus.perturbed_gene_name) == (
        "PP_1385",
        "ttgB",
    )
    assert locus.identifier_mapping is not None
    assert locus.identifier_mapping.route == "gene_symbol"
    assert locus.call.call_mode is VariantCallMode.population
    assert (locus.call.frequency, locus.call.frequency_statement) == (1.0, "1")
    assert locus.call.reference_sequence == "NC_002947.4"
    assert locus.call.position_start == locus.call.position_end == 1581266
    assert locus.call.annotation == "A44D (GCC→GAC)"
    other = {p.systematic_gene_name: p for p in genotypes[3].perturbations}
    assert other["PP_1385"].call.frequency == 0.6
    assert other["PP_0952"].call.annotation is None
    assert accounting[0].model_dump() == {
        "column": "A1 F9 I0 R1",
        "ale_number": 1,
        "flask": 9,
        "n_called_rows": 2,
        "n_perturbations": 2,
        "n_locus_variants": 1,
        "n_site_variants": 1,
        "n_span_deletion_loci": 0,
        "n_unresolved_tokens": 0,
    }


def test_an_intergenic_call_is_keyed_on_its_site_with_resolved_flanks(
    tmp_path: Path,
) -> None:
    """The site id is the replicon and position; the Gene cell stays verbatim."""
    genotypes, _ = _genotypes(tmp_path)
    (site,) = (
        p
        for p in genotypes[1].perturbations
        if isinstance(p, SiteVariantCallPerturbation)
    )
    assert site.systematic_gene_name == "NC_002947.4:5986841"
    assert site.site_kind is VariantSiteKind.intergenic
    assert site.flanking_systematic_gene_names == ("PP_5245", "PP_5246")
    assert site.flanking_gene_statement == "PP_5245, kefB-III"


def test_a_multi_locus_deletion_is_one_span_perturbation_per_locus(
    tmp_path: Path,
) -> None:
    """Three named loci, three perturbations sharing one designation."""
    genotypes, accounting = _genotypes(tmp_path)
    spans = genotypes[5].perturbations
    assert all(isinstance(p, SpanDeletionCallPerturbation) for p in spans)
    assert sorted(p.systematic_gene_name for p in spans) == [
        "PP_4371",
        "PP_4372",
        "PP_4373",
    ]
    assert len({p.span_designation for p in spans}) == 1
    assert spans[0].call.frequency == 0.7
    assert accounting[2].n_span_deletion_loci == 3


def test_a_name_with_no_locus_tag_is_stored_on_its_site_with_the_name_verbatim(
    tmp_path: Path,
) -> None:
    """Nothing is dropped for failing to resolve; an empty population is empty."""
    genotypes, accounting = _genotypes(tmp_path)
    (site,) = genotypes[7].perturbations
    assert isinstance(site, SiteVariantCallPerturbation)
    assert site.site_kind is VariantSiteKind.locus_not_in_assembly
    assert site.released_locus_statement == "xyzQ"
    assert site.systematic_gene_name == "NC_002947.4:100"
    assert accounting[3].n_unresolved_tokens == 1
    assert genotypes[9].perturbations == []


def test_a_span_naming_an_unresolved_locus_is_refused(tmp_path: Path) -> None:
    """The span leaf is keyed on a tag, so a span without one stops the build."""
    path = tmp_path / "mmc1.xlsx"
    write_workbook(path)
    matrix = m20.read_mutation_matrix(path)
    sample = matrix.endpoint_population(5)
    loci: dict[str, str | None] = {"atoC": "PP_4371", "fleS": None, "fleQ": "PP_4373"}
    with pytest.raises(m20.SheetExtractionError, match="span deletion names a locus"):
        m20.population_perturbations(sample, matrix.calls, loci)


def test_the_two_deletion_strains_are_designed_deletions() -> None:
    """CJ782 deletes PP_3350 and MJD1 deletes ttgB (PP_1385)."""
    (cj782,) = m20.deletion_genotype("CJ782").perturbations
    assert isinstance(cj782, DeletionStrainPerturbation)
    assert (cj782.systematic_gene_name, cj782.perturbed_gene_name) == (
        "PP_3350",
        "PP_3350",
    )
    (mjd1,) = m20.deletion_genotype("MJD1").perturbations
    assert isinstance(mjd1, DeletionStrainPerturbation)
    assert (mjd1.systematic_gene_name, mjd1.perturbed_gene_name) == ("PP_1385", "ttgB")
    assert mjd1.construction is not None
    assert mjd1.construction.strain_accession == "MJD1"
    with pytest.raises(ValueError, match="not a deletion strain"):
        m20.deletion_genotype("MJD3")


# --------------------------------------------------------------------------- #
# Environment and phenotypes
# --------------------------------------------------------------------------- #
def test_the_medium_states_the_one_fold_salts_and_no_carbon_source() -> None:
    """A tenth of the 10X stock, ammonium sulfate in place of ammonium chloride."""
    media = m20.MOHAMED2020_M9_NO_CARBON
    amounts = {
        c.compound.name: (c.concentration.value, str(c.concentration.unit))
        for c in media.components
        if c.concentration is not None
    }
    assert amounts["ammonium sulfate"] == (2.0, "g/L")
    assert amounts["disodium hydrogen phosphate"] == (6.8, "g/L")
    assert amounts["potassium dihydrogen phosphate"] == (3.0, "g/L")
    assert amounts["sodium chloride"] == (0.5, "g/L")
    assert amounts["magnesium sulfate"][0] == 2.0
    assert amounts["calcium chloride"][0] == 0.1
    assert len(media.components) == 7
    assert [d.name for d in media.dropouts] == ["ammonium chloride"]


def test_a_mixture_splits_its_total_by_equal_mass() -> None:
    """20.4 g/L pCA + FA is 10.2 g/L of each at 30 C."""
    environment = m20.carbon_environment(m20.CONDITION_CARBONS["pCA+FA TALE"], 20.4)
    assert environment.temperature is not None
    assert environment.temperature.value == 30.0
    carbons = [(p.agent.name, p.magnitude.value) for p in environment.perturbations]  # type: ignore[union-attr]
    assert carbons == [("p-coumaric acid", 10.2), ("ferulic acid", 10.2)]
    assert [gap.field for gap in environment.provenance_gaps] == ["duration_hours"]
    single = m20.carbon_environment(("D-glucose",), 10.0)
    assert single.perturbations[0].magnitude.value == 10.0  # type: ignore[union-attr]


def test_the_phenotypes_state_what_is_released_and_gap_the_rest() -> None:
    """A final rate is n = 1; the initial rate's spread and n are not reported."""
    lineage = m20.parse_table_s1(si_text()).lineages[1]
    final = m20.final_phenotype(lineage)
    assert final.measurement_type is MeasurementType.growth_rate
    assert (final.environment_response, final.n_samples) == (0.17, 1)
    assert final.replicate_id == "ALE 3"
    initial = m20.initial_phenotype(lineage)
    assert (initial.environment_response, initial.n_samples) == (0.12, None)
    assert initial.environment_response_uncertainty is None
    assert {gap.reason.value for gap in initial.provenance_gaps} == {
        "not_reported_by_primary"
    }
    assert {gap.resolve_with for gap in initial.provenance_gaps} == {None}
    assert {gap.looked_in.source_uri for gap in initial.provenance_gaps} == {  # type: ignore[union-attr]
        "si/si2.pdf"
    }
    assert sorted(gap.field for gap in initial.provenance_gaps) == [
        "environment_response_uncertainty",
        "environment_response_uncertainty_type",
        "n_samples",
    ]
    missing = m20.missing_reference_phenotype()
    assert missing.environment_response is None
    assert missing.gapped_fields() == {"environment_response"}
    relative = m20.relative_phenotype(1.8, 2)
    assert relative.measurement_type is MeasurementType.relative_growth_rate
    assert (relative.environment_response, relative.n_samples) == (1.8, 2)


def test_the_ten_stated_ratios_are_the_values_of_their_sentences() -> None:
    """Strain, condition, total concentration and ratio, in the Results' order."""
    assert [
        (r.strain, r.condition, r.total_g_per_l, r.value) for r in m20.RELATIVE_RATES
    ] == [
        ("TALE#31", "pCA TALE", 10.0, 1.37),
        ("TALE#19", "pCA TALE", 20.0, 1.72),
        ("CJ782", "pCA TALE", 20.0, 1.8),
        ("TALE#7", "pCA TALE", 20.0, 2.1),
        ("TALE#23", "pCA TALE", 20.0, 1.7),
        ("TALE#25", "pCA TALE", 20.0, 2.3),
        ("TALE#23", "FA TALE", 30.0, 2.2),
        ("MJD1", "pCA+FA TALE", 10.0, 0.80),
        ("MJD1", "pCA+FA TALE", 20.0, 1.04),
        ("TALE#27", "pCA+FA TALE", 20.0, 2.09),
    ]
    for rate in m20.RELATIVE_RATES:
        assert m20.SOURCED_VALUES[rate.source].provenance.source_uri == "paper.md"
    assert [
        (rate.n_source, m20.SOURCED_VALUES[rate.n_source].value)
        for rate in m20.RELATIVE_RATES
    ] == [("n_fig2", 2)] * 2 + [("n_fig4", 2)] * 5 + [("n_fig5", 3)] * 3
    assert m20.SOURCED_VALUES["n_fig2"].quote == (
        "Error bars represent the absolute difference between biological duplicates."
    )


def test_six_stated_numbers_are_held_out_with_their_rule() -> None:
    """Five lag ratios and the MJD3 ratio are counted, never silent."""
    assert [(item.rule, item.n_items) for item in m20.HELD_OUT] == [
        ("lag_phase_ratio_has_no_measurement_type", 5),
        ("genotype_not_stated_by_the_release", 1),
    ]
    assert all(len(item.items) == item.n_items for item in m20.HELD_OUT)


def test_an_account_that_does_not_add_up_is_refused(built_relative: Any) -> None:
    """Kept plus held out must equal released."""
    path = Path(built_relative.preprocess_dir, "release_account.json")
    account = m20.ReleaseAccount.model_validate_json(path.read_text())
    account.check()
    broken = account.model_copy(update={"kept_records": 9})
    with pytest.raises(RuntimeError, match="9 kept \\+ 6 held out != 16 released"):
        broken.check()


# --------------------------------------------------------------------------- #
# Builds on the synthetic mirror
# --------------------------------------------------------------------------- #
def test_the_table_s1_class_builds_twenty_six_records(built_tale: Any) -> None:
    """Per condition: the wild-type initial rate, then one record per lineage."""
    records = _records(built_tale)
    assert len(records) == 26
    kinds = [len(r["experiment"]["genotype"]["perturbations"]) for r in records]
    assert kinds[0] == 0 and kinds[7] == 0 and kinds[14] == 0 and kinds[21] == 0
    values = [r["experiment"]["phenotype"]["environment_response"] for r in records]
    assert values[:7] == [0.12, 0.08, 0.17, 0.09, 0.08, 0.09, 0.12]
    assert values[21:] == [0.50, 0.83, 0.85, 0.87, 0.83]
    assert {r["experiment"]["phenotype"]["measurement_type"] for r in records} == {
        "growth_rate"
    }
    ids = [r["experiment"]["phenotype"]["replicate_id"] for r in records]
    assert ids[:3] == [None, "ALE 1", "ALE 3"]
    assert ids[25] == "ALE 40"


def test_a_final_rate_sits_on_its_population_at_its_ending_concentration(
    built_tale: Any,
) -> None:
    """ALE 1: 0.08 h^-1 at 25.6 g/L pCA on the two calls of its population column."""
    record = _records(built_tale)[1]
    experiment = record["experiment"]
    perturbations = experiment["genotype"]["perturbations"]
    assert sorted(p["systematic_gene_name"] for p in perturbations) == [
        "NC_002947.4:5986841",
        "PP_1385",
    ]
    assert {p["call"]["call_mode"] for p in perturbations} == {"population"}
    environment = experiment["environment"]
    assert environment["temperature"]["value"] == 30.0
    (carbon,) = environment["perturbations"]
    assert carbon["agent"]["name"] == "p-coumaric acid"
    assert carbon["magnitude"]["value"] == 25.6
    assert experiment["phenotype"]["n_samples"] == 1
    reference = record["reference"]
    assert reference["genome_reference"]["assembly_set"] == "pputida_KT2440_ASM756v2"
    assert reference["phenotype_reference"]["environment_response"] is None
    assert [
        g["field"] for g in reference["phenotype_reference"]["provenance_gaps"]
    ] == ["environment_response"]


def test_the_wild_type_and_glucose_references_state_the_initial_rate(
    built_tale: Any,
) -> None:
    """An initial record is its own reference; glucose lineages reference 0.50."""
    records = _records(built_tale)
    initial = records[0]
    assert (
        initial["experiment"]["environment"]["perturbations"][0]["magnitude"]["value"]
        == 8.0
    )
    assert initial["reference"]["phenotype_reference"]["environment_response"] == 0.12
    mix = records[14]["experiment"]["environment"]["perturbations"]
    assert [p["magnitude"]["value"] for p in mix] == [3.0, 3.0]
    glucose = records[23]
    assert glucose["experiment"]["phenotype"]["environment_response"] == 0.85
    assert glucose["reference"]["phenotype_reference"]["environment_response"] == 0.50
    assert glucose["experiment"]["environment"]["perturbations"][0]["agent"][
        "name"
    ] == ("D-glucose")


def test_the_table_s1_build_writes_its_ledgers(built_tale: Any) -> None:
    """The account counts the whole workbook against the 26 records."""
    out = Path(built_tale.preprocess_dir)
    account = json.loads((out / "release_account.json").read_text())
    assert account["released_measurements"] == account["kept_records"] == 26
    assert (account["mutation_rows"], account["mutation_calls"]) == (8, 13)
    assert (account["population_columns"], account["clone_columns"]) == (22, 22)
    assert account["calls_on_population_columns"] == 11
    assert account["calls_on_clone_columns"] == 2
    assert account["population_columns_on_records"] == 22
    assert account["side_sheet_rows"] == {
        "Starting Strain mutations": 2,
        "Filtered mutations": 1,
    }
    assert len(json.loads((out / "called_variants.json").read_text())) == 8
    assert len(json.loads((out / "table_s1.json").read_text())["lineages"]) == 22
    rows = (out / "records.csv").read_text().splitlines()
    assert len(rows) == 27
    assert built_tale.preprocess_raw("df") == "df"
    with pytest.raises(NotImplementedError):
        built_tale.create_experiment()


def test_the_relative_class_builds_one_record_per_stated_ratio(
    built_relative: Any,
) -> None:
    """Ten records; the reference is the wild type at 1.0 with the same n."""
    records = _records(built_relative)
    assert len(records) == 10
    assert [r["experiment"]["phenotype"]["environment_response"] for r in records] == [
        rate.value for rate in m20.RELATIVE_RATES
    ]
    assert [r["experiment"]["phenotype"]["n_samples"] for r in records] == [
        2,
        2,
        2,
        2,
        2,
        2,
        2,
        3,
        3,
        3,
    ]
    for record in records:
        assert record["experiment"]["phenotype"]["measurement_type"] == (
            "relative_growth_rate"
        )
        assert record["reference"]["phenotype_reference"]["environment_response"] == 1.0
    cj782 = records[2]["experiment"]
    (deletion,) = cj782["genotype"]["perturbations"]
    assert deletion["systematic_gene_name"] == "PP_3350"
    assert deletion["perturbation_type"] == "deletion_strain"
    assert cj782["environment"]["perturbations"][0]["magnitude"]["value"] == 20.0
    mjd1 = records[7]["experiment"]
    assert mjd1["genotype"]["perturbations"][0]["systematic_gene_name"] == "PP_1385"
    assert [p["magnitude"]["value"] for p in mjd1["environment"]["perturbations"]] == [
        5.0,
        5.0,
    ]
    tale27 = records[9]["experiment"]["genotype"]["perturbations"]
    assert [p["systematic_gene_name"] for p in tale27] == ["PP_1385"]
    assert tale27[0]["call"]["call_mode"] == "population"
    account = json.loads(
        Path(built_relative.preprocess_dir, "release_account.json").read_text()
    )
    assert (account["released_measurements"], account["kept_records"]) == (16, 10)
    assert account["population_columns_on_records"] == 6


def test_a_quote_missing_from_its_text_stops_the_build(
    synthetic_mirror: Path, tmp_path: Path
) -> None:
    """Every sourced quote is re-read in the pinned text before a record is built."""
    raw_dir = tmp_path / "raw"
    m20.link_mirror_files(str(raw_dir), str(synthetic_mirror))
    assert m20.verify_quotes(str(raw_dir)) == len(m20.SOURCED_VALUES)
    other = tmp_path / "other"
    other.mkdir()
    (other / m20.PAPER_MD).write_text("nothing")
    (other / m20.SI2_MD).write_text(si_text())
    with pytest.raises(m20.QuoteMissingError, match="quote not found in paper.md"):
        m20.verify_quotes(str(other))


def test_a_file_absent_from_a_manifest_is_refused(synthetic_mirror: Path) -> None:
    """The manifest is the pin's second witness."""
    assert m20.manifest_sha256("raw", "data/mmc1.xlsx") == m20.DATA_SHA256["mmc1.xlsx"]
    with pytest.raises(KeyError, match="not in the raw mirror manifest"):
        m20.manifest_sha256("raw", "data/absent.xlsx")


def test_the_genome_must_be_the_pinned_kt2440_assembly(
    synthetic_mirror: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Another assembly is refused; with none injected the pinned one is opened."""
    wrong = StubGenome()
    wrong.ASSEMBLY_SET = "ecoli_K12_MG1655"
    with pytest.raises(ValueError, match="needs the pputida_KT2440_ASM756v2 genome"):
        m20.RelativeGrowthRateMohamed2020Dataset(
            root=str(tmp_path / "wrong"), pputida_genome=wrong
        )
    monkeypatch.setattr(m20, "bacterial_genome", lambda host, strain: StubGenome())
    built = m20.RelativeGrowthRateMohamed2020Dataset(root=str(tmp_path / "default"))
    assert len(built) == 10


# --------------------------------------------------------------------------- #
# The real mirrors
# --------------------------------------------------------------------------- #
MIRROR_PRESENT = bool(DATA_ROOT) and all(
    osp.isfile(osp.join(DATA_ROOT or "", rel, "manifest.json"))
    for rel in (m20.RAW_DIR_REL, m20.LIBRARY_DIR_REL)
)
_needs_mirror = pytest.mark.skipif(
    not MIRROR_PRESENT, reason="the Mohamed 2020 mirrors are not mounted"
)


@pytest.mark.data
@_needs_mirror
def test_each_mirror_file_hashes_to_its_pin_and_its_manifest_agrees() -> None:
    """The released bytes are the ones the loader pins."""
    for raw in m20.RAW_FILES:
        path = m20.mirror_dir(raw.tree, DATA_ROOT) / raw.relpath
        assert _sha256(path) == raw.sha256
        assert m20.manifest_sha256(raw.tree, raw.relpath, DATA_ROOT) == raw.sha256


@pytest.mark.data
@_needs_mirror
def test_every_quote_is_in_the_real_pinned_text() -> None:
    """Each sourced value's quote is a verbatim substring of its file."""
    library = m20.mirror_dir("library", DATA_ROOT)
    for key, value in m20.SOURCED_VALUES.items():
        text = (library / value.provenance.source_uri).read_text(encoding="utf-8")
        assert value.quote in text, key


@pytest.mark.data
@_needs_mirror
def test_the_real_table_s1_is_the_table_these_tests_carry() -> None:
    """The OCR text parses to exactly the 22 released rows written above."""
    library = m20.mirror_dir("library", DATA_ROOT)
    real = m20.parse_table_s1((library / "si" / m20.SI2_MD).read_text("utf-8"))
    assert real.lineages == m20.parse_table_s1(si_text()).lineages
    assert real.summary_rows[0] == (
        "pCA TALE",
        "AVG",
        "8",
        "0.12 ±0.01",
        "26.40",
        "0.11",
        "3.30",
        "69.33",
        "2.31",
        "349.63",
    )


@pytest.mark.data
@_needs_mirror
def test_the_real_workbook_holds_257_rows_370_calls_and_79_samples() -> None:
    """Released counts of Supplementary data file 1, per sheet and per column kind."""
    path = m20.mirror_dir("raw", DATA_ROOT) / "data" / m20.MMC1_XLSX
    matrix = m20.read_mutation_matrix(path)
    per_sheet: dict[str, int] = {}
    for call in matrix.calls:
        per_sheet[call.condition] = per_sheet.get(call.condition, 0) + 1
    assert per_sheet == {
        "pCA TALE": 47,
        "FA TALE": 111,
        "pCA+FA TALE": 75,
        "Glucose ALE": 24,
    }
    assert (len(matrix.calls), matrix.n_calls, len(matrix.samples)) == (257, 370, 79)
    shapes: dict[str, int] = {}
    for call in matrix.calls:
        shapes[call.representation] = shapes.get(call.representation, 0) + 1
    assert shapes == {
        "locus_variant_call": 219,
        "site_variant_call": 34,
        "span_deletion_call": 4,
    }
    population = [s for s in matrix.samples if s.is_population]
    assert (len(population), sum(s.n_calls for s in population)) == (22, 190)
    assert sorted(s.ale_number for s in population) == sorted(
        ale for ales in m20.CONDITION_ALES.values() for ale in ales
    )
    assert matrix.endpoint_population(15).column == "A15 F112 I0 R1"
    assert matrix.endpoint_population(37).column == "A37 F126 I0 R1"
    ttgb = next(
        call
        for call in matrix.calls
        if call.position == 1580995 and call.condition == "pCA+FA TALE"
    )
    assert (ttgb.gene_field, ttgb.detail) == ("ttgB", "K134N (AAG→AAT)")
    assert ttgb.samples == {"A25 F97 I0 R1": "1", "A25 F97 I2 R1": "1"}
    assert m20.side_sheet_counts(m20.read_side_sheets(path)) == {
        "Starting Strain mutations": 49,
        "Filtered mutations": 13,
    }


def test_verify_build_runs_the_registry_entry_named_by_the_store_root(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from torchcell.verification import runners

    calls: list[tuple[str, str]] = []

    def entry(name: str, data_root: str) -> str:
        calls.append((name, data_root))
        return f"report:{name}"

    monkeypatch.setattr(runners, "verify_environment_response_entry", entry)
    for root_rel in (m20.TALE_GROWTH_RATE_ROOT_REL, m20.RELATIVE_GROWTH_RATE_ROOT_REL):
        name = root_rel.rsplit("/", 1)[1]
        assert name in runners.ENVIRONMENT_RESPONSE_DATASETS
        assert runners.ENVIRONMENT_RESPONSE_DATASETS[name]["root"] == root_rel
        assert m20.verify_build(f"/dr/{root_rel}/", data_root="/dr") == f"report:{name}"
    assert calls == [
        ("tale_growth_rate_mohamed2020", "/dr"),
        ("relative_growth_rate_mohamed2020", "/dr"),
    ]


def test_verify_build_refuses_a_root_that_is_not_one_of_its_stores() -> None:
    with pytest.raises(ValueError, match="is not a Mohamed 2020 store"):
        m20.verify_build("/dr/data/torchcell/proteome_lim2025", data_root="/dr")
