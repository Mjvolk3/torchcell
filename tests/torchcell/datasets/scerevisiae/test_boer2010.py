# tests/torchcell/datasets/scerevisiae/test_boer2010.py
# [[tests.torchcell.datasets.scerevisiae.test_boer2010]]
# https://github.com/Mjvolk3/torchcell/tree/main/tests/torchcell/datasets/scerevisiae/test_boer2010.py
"""Unit and build tests for the Boer 2010 chemostat-metabolome loader.

The synthetic Data Set 2 (``_TABLE``) has three metabolite columns (one header quoted
because it holds a comma, as in the release), CRLF line ends like the release, and
twelve rows: every row is a record, experimental and reference alike.

    idx  label                  Month Which Gr     Nutr Exp/Ref Method  ATP     1,3-..  leucine
    0    NH4_0.055_filter_b     6     b     0.055  NH4  exp     filter  1000.5  300     2000.25
    1    NH4_0.055_pellet_a     6     a     0.055  NH4  exp     pellet  1100.5  310     2100.25
    2    R_PO4_0.053_filter_b   6     b     0.053  R    ref     filter  400     300     800
    3    R_PO4_0.057_filter_b   6     b     0.057  R    ref     filter  600     300     1000
    4    R_PO4_0.053_pellet_a   6     a     0.053  R    ref     pellet  500     350     900
    5    R_PO4_0.057_pellet_a   6     a     0.057  R    ref     pellet  700     450     1300
    6    LEU_0.110_filter_a     12    a     0.11   LEU  exp     filter  1200.5  320     300
    7    URA_0.220_filter_a     12    a     0.22   URA  exp     filter  1300.5  330     2300.25
    8    GLU_0.238_filter_a     12    a     0.238  GLU  exp     filter  1400.5  340     2400.25
    9    PO4_0.300_2filter_a    12    a     0.3    PO4  exp     filter  1500.5  345     2500.25
    10   R3_PO4_0.054_filter_a  12    a     0.054  R3   ref     filter  200     300     400
    11   R3_PO4_0.057_filter_a  12    a     0.057  R3   ref     filter  300     300     800

A sample's reference is the two ``ref`` rows sharing its (Month, Which, Method), so the
three reference summaries are (mean, SD / sqrt(2) = half the difference):

    (6, b, filter)   rows 2, 3    ATP 500 +- 100, 1,3-.. 300 +- 0,  leucine 900 +- 100
    (6, a, pellet)   rows 4, 5    ATP 600 +- 100, 1,3-.. 400 +- 50, leucine 1100 +- 200
    (12, a, filter)  rows 10, 11  ATP 250 +- 50,  1,3-.. 300 +- 0,  leucine 600 +- 200

and the reference index is [[0, 2, 3], [1, 4, 5], [6, 7, 8, 9, 10, 11]].
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
from pathlib import Path
from typing import Any

import pytest

from torchcell.data import RawSha256MismatchError
from torchcell.datamodels.schema import (
    ComponentDefinition,
    ConcentrationUnit,
    MediaComponentRole,
    MetaboliteExperiment,
    MetaboliteExperimentReference,
    Publication,
    ReleasedIdentifierPerturbation,
)
from torchcell.datasets.scerevisiae import boer2010 as module
from torchcell.datasets.scerevisiae.boer2010 import (
    MEDIA,
    SOURCED_VALUES,
    MetabolomeBoer2010Dataset,
    ReferenceSummary,
    SampleRow,
    build_environment,
    build_genotype,
    read_dataset2,
    reference_summaries,
)
from torchcell.sequence.genome.registry import (
    SGD_S288C_R64,
    SGD_S288C_R64_GENBANK_ACCESSION,
)
from torchcell.verification.sourced import ProvenanceGapReason

_HEADER = (
    "\tMonth\tWhich\tGr\tNutr\tExp/Ref\tMethod\tATP\t"
    '"1,3-diphopshateglycerate"\tleucine'
)
_ROWS: tuple[str, ...] = (
    "NH4_0.055_filter_b\t6\tb\t0.055\tNH4\texp\tfilter\t1000.5\t300\t2000.25",
    "NH4_0.055_pellet_a\t6\ta\t0.055\tNH4\texp\tpellet\t1100.5\t310\t2100.25",
    "R_PO4_0.053_filter_b\t6\tb\t0.053\tR\tref\tfilter\t400\t300\t800",
    "R_PO4_0.057_filter_b\t6\tb\t0.057\tR\tref\tfilter\t600\t300\t1000",
    "R_PO4_0.053_pellet_a\t6\ta\t0.053\tR\tref\tpellet\t500\t350\t900",
    "R_PO4_0.057_pellet_a\t6\ta\t0.057\tR\tref\tpellet\t700\t450\t1300",
    "LEU_0.110_filter_a\t12\ta\t0.11\tLEU\texp\tfilter\t1200.5\t320\t300",
    "URA_0.220_filter_a\t12\ta\t0.22\tURA\texp\tfilter\t1300.5\t330\t2300.25",
    "GLU_0.238_filter_a\t12\ta\t0.238\tGLU\texp\tfilter\t1400.5\t340\t2400.25",
    "PO4_0.300_2filter_a\t12\ta\t0.3\tPO4\texp\tfilter\t1500.5\t345\t2500.25",
    "R3_PO4_0.054_filter_a\t12\ta\t0.054\tR3\tref\tfilter\t200\t300\t400",
    "R3_PO4_0.057_filter_a\t12\ta\t0.057\tR3\tref\tfilter\t300\t300\t800",
)
_KEYS = ["ATP", "1,3-diphopshateglycerate", "leucine"]
_FILTER = "lcms_ms_normalized_ion_count_floor_300_vacuum_filtration"
_PELLET = "lcms_ms_normalized_ion_count_floor_300_methanol_quench_pellet"


def _text(rows: tuple[str, ...] = _ROWS, header: str = _HEADER) -> bytes:
    return ("\r\n".join([header, *rows]) + "\r\n").encode("ascii")


def _write(
    tmp_path: Path, rows: tuple[str, ...] = _ROWS, header: str = _HEADER
) -> Path:
    path = tmp_path / "si7.txt"
    path.write_bytes(_text(rows, header))
    return path


def _replace(index: int, old: str, new: str) -> tuple[str, ...]:
    rows = list(_ROWS)
    assert old in rows[index]
    rows[index] = rows[index].replace(old, new)
    return tuple(rows)


# ---- parsing --------------------------------------------------------------------- #
def test_every_row_is_parsed_with_its_cells_as_released(tmp_path: Path) -> None:
    rows = read_dataset2(_write(tmp_path))
    assert len(rows) == 12
    assert rows[0] == SampleRow(
        row_index=0,
        label="NH4_0.055_filter_b",
        month=6,
        which="b",
        growth_rate=0.055,
        nutrient_code="NH4",
        role="exp",
        method="filter",
        levels={"ATP": 1000.5, "1,3-diphopshateglycerate": 300.0, "leucine": 2000.25},
    )
    assert [row.label for row in rows] == [line.split("\t")[0] for line in _ROWS]
    assert [row.limitation for row in rows] == [
        "ammonium",
        "ammonium",
        "phosphate",
        "phosphate",
        "phosphate",
        "phosphate",
        "leucine",
        "uracil",
        "glucose",
        "phosphate",
        "phosphate",
        "phosphate",
    ]
    assert [row.strain for row in rows] == [
        "DBY11069",
        "DBY11069",
        "DBY11069",
        "DBY11069",
        "DBY11069",
        "DBY11069",
        "DBY11167",
        "DBY7284",
        "DBY11069",
        "DBY11069",
        "DBY11069",
        "DBY11069",
    ]
    assert [row.is_reference for row in rows] == [
        False,
        False,
        True,
        True,
        True,
        True,
        False,
        False,
        False,
        False,
        True,
        True,
    ]
    assert rows[9].pairing_key == (12, "a", "filter")
    assert list(rows[11].levels) == _KEYS


@pytest.mark.parametrize(
    ("rows", "header", "message"),
    [
        (_ROWS, _HEADER.replace("Month", "Date"), "unexpected Data Set 2 header"),
        (_ROWS, "x" + _HEADER, "unexpected Data Set 2 header"),
        (
            _ROWS,
            _HEADER.replace("leucine", "ATP"),
            "metabolite column headers are empty or repeat",
        ),
        (
            _ROWS,
            "\tMonth\tWhich\tGr\tNutr\tExp/Ref\tMethod",
            "metabolite column headers are empty or repeat",
        ),
        ((*_ROWS[:11], _ROWS[11] + "\t5"), _HEADER, "row 11 has 11 fields"),
        (
            _replace(1, "NH4_0.055_pellet_a", "NH4_0.055_filter_b"),
            _HEADER,
            "row label 'NH4_0.055_filter_b' is blank or repeats",
        ),
        (
            _replace(0, "NH4_0.055_filter_b", ""),
            _HEADER,
            "row label '' is blank or repeats",
        ),
        (
            _replace(0, "\tfilter\t", "\tspin\t"),
            _HEADER,
            "unknown Exp/Ref 'exp' or Method 'spin'",
        ),
        (
            _replace(0, "\texp\t", "\tblank\t"),
            _HEADER,
            "unknown Exp/Ref 'blank' or Method 'filter'",
        ),
        (
            _replace(0, "\texp\t", "\tref\t"),
            _HEADER,
            "Nutr 'NH4' disagrees with Exp/Ref 'ref'",
        ),
        (
            _replace(2, "\tref\t", "\texp\t"),
            _HEADER,
            "Nutr 'R' disagrees with Exp/Ref 'exp'",
        ),
        (
            _replace(0, "\tNH4\t", "\tSUL\t"),
            _HEADER,
            "Nutr 'SUL' disagrees with Exp/Ref 'exp'",
        ),
        (_replace(0, "1000.5", "nan"), _HEADER, "non-finite cells ['ATP']"),
    ],
)
def test_a_malformed_release_stops_the_parse(
    tmp_path: Path, rows: tuple[str, ...], header: str, message: str
) -> None:
    with pytest.raises(ValueError) as excinfo:
        read_dataset2(_write(tmp_path, rows, header))
    assert message in str(excinfo.value)


def test_a_blank_cell_is_never_read_as_a_value(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="could not convert string to float"):
        read_dataset2(_write(tmp_path, _replace(0, "\t300\t", "\t\t")))


# ---- the reference --------------------------------------------------------------- #
def test_reference_summaries_pair_by_month_which_and_method(tmp_path: Path) -> None:
    summaries = reference_summaries(read_dataset2(_write(tmp_path)))
    assert sorted(summaries) == [
        (6, "a", "pellet"),
        (6, "b", "filter"),
        (12, "a", "filter"),
    ]
    first = summaries[(6, "b", "filter")]
    assert first.labels == ("R_PO4_0.053_filter_b", "R_PO4_0.057_filter_b")
    assert first.method == "filter"
    assert first.n == 2
    assert first.dilution_rate_per_hour == pytest.approx(0.055)
    assert first.mean == {
        "ATP": 500.0,
        "1,3-diphopshateglycerate": 300.0,
        "leucine": 900.0,
    }
    assert first.se == pytest.approx(
        {"ATP": 100.0, "1,3-diphopshateglycerate": 0.0, "leucine": 100.0}
    )
    pellet = summaries[(6, "a", "pellet")]
    assert pellet.mean == {
        "ATP": 600.0,
        "1,3-diphopshateglycerate": 400.0,
        "leucine": 1100.0,
    }
    assert pellet.se == pytest.approx(
        {"ATP": 100.0, "1,3-diphopshateglycerate": 50.0, "leucine": 200.0}
    )
    last = summaries[(12, "a", "filter")]
    assert last.labels == ("R3_PO4_0.054_filter_a", "R3_PO4_0.057_filter_a")
    assert last.dilution_rate_per_hour == pytest.approx(0.0555)
    assert last.mean == {
        "ATP": 250.0,
        "1,3-diphopshateglycerate": 300.0,
        "leucine": 600.0,
    }


def test_a_reference_key_without_exactly_two_rows_raises(tmp_path: Path) -> None:
    rows = read_dataset2(_write(tmp_path, _ROWS[:11]))
    with pytest.raises(ValueError) as excinfo:
        reference_summaries(rows)
    assert str(excinfo.value) == (
        "reference key (12, 'a', 'filter') has 1 rows "
        "(['R3_PO4_0.054_filter_a']), expected 2"
    )


# ---- genotype -------------------------------------------------------------------- #
def test_the_prototroph_has_an_empty_genotype() -> None:
    assert build_genotype("DBY11069").perturbations == []


@pytest.mark.parametrize(
    ("strain", "gene", "kind", "reason", "note_part"),
    [
        (
            "DBY11167",
            "leu2",
            "gene symbol of the allele designation 'leu2Δ1' (Materials and Methods)",
            ProvenanceGapReason.not_reported_by_primary,
            "names the allele leu2Δ1; the delta marks a deletion allele",
        ),
        (
            "DBY7284",
            "ura3",
            "gene symbol of the allele designation 'ura3-52' (Materials and Methods)",
            ProvenanceGapReason.not_reported_by_primary,
            "names the allele ura3-52",
        ),
    ],
)
def test_an_auxotroph_carries_the_gene_symbol_the_paper_writes(
    strain: str, gene: str, kind: str, reason: ProvenanceGapReason, note_part: str
) -> None:
    (perturbation,) = build_genotype(strain).perturbations
    assert isinstance(perturbation, ReleasedIdentifierPerturbation)
    assert perturbation.systematic_gene_name == gene
    assert perturbation.perturbed_gene_name == gene
    assert perturbation.gene_namespace == "scerevisiae_s288c_sgd_systematic"
    assert perturbation.identifier_kind == kind
    assert perturbation.strain_label == strain
    assert perturbation.released_kind is None
    (gap,) = perturbation.provenance_gaps
    assert gap.field == "released_kind"
    assert gap.reason is reason
    assert gap.note is not None and note_part in gap.note


def test_the_leu2_allele_is_quoted_from_the_reocr_and_nothing_else_is() -> None:
    """Owner ruling: the DBY11167 allele alone is pinned to the 300 DPI re-OCR."""
    assert "(MATa leu2\x081)" in module.STRAIN_QUOTE
    assert SOURCED_VALUES["strains"].quote == module.STRAIN_QUOTE
    assert SOURCED_VALUES["strains"].provenance.source_uri == "paper.md"
    allele = SOURCED_VALUES["leu2_allele"]
    assert allele.value == "leu2Δ1"
    assert allele.quote == (
        "for leucine limitation, the leucine auxotroph DBY11167 (MATa leu2 $\\Delta$ 1)"
    )
    assert (
        allele.provenance.source_uri == "ocr/mineru-4.2.3-standard-ocr-dpi300/paper.md"
    )
    assert allele.provenance.sha256 == (
        "23d2e419fec2eb7e2a03d4a66bb88586ac66f14ec6813380985a47c52bccb0b6"
    )
    reocr = [
        key
        for key, value in SOURCED_VALUES.items()
        if value.provenance.source_uri == module.PAPER_REOCR_MD
    ]
    assert reocr == ["leu2_allele"]
    (perturbation,) = build_genotype("DBY11167").perturbations
    assert isinstance(perturbation, ReleasedIdentifierPerturbation)
    assert perturbation.systematic_gene_name == "leu2"
    assert perturbation.released_kind is None
    gap = module._RELEASED_KIND_GAPS["leu2"]
    assert gap.resolve_with is None
    assert gap.looked_in is not None
    assert gap.looked_in.source_uri == module.PAPER_REOCR_MD
    assert gap.looked_in.sha256 == module.PAPER_REOCR_MD_SHA256


def test_table_s2_is_held_out_with_its_count_and_legend() -> None:
    held = SOURCED_VALUES["table_s2_held_out"]
    assert held.value == 12
    assert held.provenance.source_uri == "si/si2.md"
    assert "using yeast growing exponentially in glucose minimal media" in held.quote
    assert held.note is not None and "names no strain" in held.note


# ---- environment ----------------------------------------------------------------- #
def _recipe(limitation: str) -> dict[str, float | None]:
    return {
        component.compound.name: (
            None if component.concentration is None else component.concentration.value
        )
        for component in MEDIA[limitation].components
    }


def test_each_medium_is_its_table_s4_column_in_grams_per_liter() -> None:
    mix = "vitamins and minerals (Saldanha et al. 2004)"
    base = {
        "calcium chloride dihydrate": 0.10,
        "sodium chloride": 0.10,
        "magnesium sulfate heptahydrate": 0.50,
    }
    assert _recipe("ammonium") == {
        **base,
        "potassium dihydrogen phosphate": 1.0,
        "ammonium sulfate": 0.050,
        "D-glucose": 21.0,
        mix: None,
    }
    assert _recipe("phosphate") == {
        **base,
        "potassium dihydrogen phosphate": 0.010,
        "potassium chloride": 1.0,
        "ammonium sulfate": 5.0,
        "D-glucose": 22.0,
        mix: None,
    }
    assert _recipe("glucose") == {
        **base,
        "potassium dihydrogen phosphate": 1.0,
        "ammonium sulfate": 5.0,
        "D-glucose": 0.8,
        mix: None,
    }
    assert _recipe("leucine") == {
        **base,
        "potassium dihydrogen phosphate": 1.0,
        "ammonium sulfate": 5.0,
        "D-glucose": 22.0,
        "L-leucine": 0.011,
        mix: None,
    }
    assert _recipe("uracil") == {
        **base,
        "potassium dihydrogen phosphate": 1.0,
        "ammonium sulfate": 5.0,
        "D-glucose": 22.0,
        "uracil": 0.0026,
        mix: None,
    }
    assert sorted(MEDIA) == ["ammonium", "glucose", "leucine", "phosphate", "uracil"]


def test_media_components_are_typed_and_sourced() -> None:
    medium = MEDIA["leucine"]
    assert medium.name == "Boer 2010 leucine-limited chemostat medium (SI Table S4)"
    assert medium.state == "liquid" and medium.is_synthetic is True
    by_name = {component.compound.name: component for component in medium.components}
    glucose = by_name["D-glucose"]
    assert glucose.role is MediaComponentRole.carbon_source
    assert glucose.concentration is not None
    assert glucose.concentration.unit is ConcentrationUnit.g_per_l
    assert glucose.compound.inchikey == "WQZGKKKJIJFFOK-GASJEMHNSA-N"
    assert glucose.provenance[0].value == 22.0
    assert glucose.provenance[0].quote == (
        "<tr><td>Glucose</td><td>21</td><td>22</td><td>0.8</td><td>22</td>"
        "<td>22</td></tr>"
    )
    assert glucose.provenance[1].quote == (
        "Table S4. Media composition (in grams per liter)"
    )
    assert by_name["L-leucine"].role is MediaComponentRole.amino_acid
    assert by_name["ammonium sulfate"].role is MediaComponentRole.nitrogen_source
    assert MEDIA["uracil"].components[-2].role is MediaComponentRole.nucleobase
    mix = medium.components[-1]
    assert mix.definition is ComponentDefinition.composition_deferred
    assert mix.role is MediaComponentRole.other
    assert mix.concentration is None
    assert mix.provenance[0].quote == module.VITAMINS_QUOTE
    assert all(
        sourced.provenance.sha256 == module.SI_MD_SHA256
        for component in medium.components
        for sourced in component.provenance
    )


def test_environment_is_a_ph5_aerobic_chemostat_with_a_temperature_gap() -> None:
    environment = build_environment("glucose", 0.238)
    assert environment.media == MEDIA["glucose"]
    assert environment.dilution_rate_per_hour == 0.238
    assert environment.aerobicity == "aerobic"
    assert environment.temperature is None
    (gap,) = environment.provenance_gaps
    assert gap.field == "temperature"
    assert gap.reason is ProvenanceGapReason.not_reported_by_primary
    (ph,) = environment.perturbations
    assert ph.perturbation_type == "environment_physical"
    assert ph.factor == "pH"
    assert ph.magnitude is not None
    assert ph.magnitude.value == 5.0
    assert ph.magnitude.unit is ConcentrationUnit.ph


# ---- provenance ------------------------------------------------------------------ #
def _all_sourced() -> list[Any]:
    sourced = list(SOURCED_VALUES.values())
    for medium in MEDIA.values():
        sourced.extend(medium.provenance)
        for component in medium.components:
            sourced.extend(component.provenance)
    return sourced


def test_every_sourced_value_names_a_pinned_mirror_file() -> None:
    pins = {
        module.PAPER_MD: module.PAPER_MD_SHA256,
        module.SI_MD: module.SI_MD_SHA256,
        module.PAPER_REOCR_MD: module.PAPER_REOCR_MD_SHA256,
    }
    sourced = _all_sourced()
    assert len(sourced) == 89
    for value in sourced:
        assert value.provenance.citation_key == module.CITATION_KEY
        assert value.provenance.sha256 == pins[value.provenance.source_uri]
    assert SOURCED_VALUES["floor"].value == 300
    assert SOURCED_VALUES["reference_pairing"].value == 2
    assert SOURCED_VALUES["sampling"].value == 4


def test_every_quote_is_verbatim_in_the_mirrored_ocr_text() -> None:
    """The audit anchor is only real if the quote is in the sha256-pinned file."""
    data_root = os.environ.get("DATA_ROOT")
    if data_root is None:
        pytest.skip("DATA_ROOT is not set")
    library = Path(data_root) / "torchcell-library" / module.CITATION_KEY
    if not (library / module.PAPER_MD).exists():
        pytest.skip("the literature mirror is not mounted on this machine")
    texts: dict[str, str] = {}
    for name, pin in (
        (module.PAPER_MD, module.PAPER_MD_SHA256),
        (module.SI_MD, module.SI_MD_SHA256),
        (module.PAPER_REOCR_MD, module.PAPER_REOCR_MD_SHA256),
    ):
        raw = (library / name).read_bytes()
        assert hashlib.sha256(raw).hexdigest() == pin
        texts[name] = raw.decode("utf-8")
    for value in _all_sourced():
        assert value.quote in texts[value.provenance.source_uri], value.quote


def test_the_released_file_holds_136_rows_and_these_named_values() -> None:
    """Counted on the pinned raw-mirror bytes: 136 rows, 106 columns, 14,416 cells."""
    data_root = os.environ.get("DATA_ROOT")
    if data_root is None:
        pytest.skip("DATA_ROOT is not set")
    path = (
        Path(data_root)
        / "torchcell-raw"
        / module.CITATION_KEY
        / module.DATASET2_RELPATH
    )
    if not path.exists():
        pytest.skip("the raw mirror is not deposited on this machine")
    assert hashlib.sha256(path.read_bytes()).hexdigest() == module.DATASET2_SHA256
    rows = read_dataset2(path)
    assert len(rows) == 136
    assert sum(row.is_reference for row in rows) == 32
    assert {len(row.levels) for row in rows} == {106}
    assert sum(len(row.levels) for row in rows) == 14416
    assert sum(v == 300.0 for row in rows for v in row.levels.values()) == 2401
    by_limitation: dict[str, int] = {}
    by_strain: dict[str, int] = {}
    for row in rows:
        by_limitation[row.limitation] = by_limitation.get(row.limitation, 0) + 1
        by_strain[row.strain] = by_strain.get(row.strain, 0) + 1
    assert by_limitation == {
        "ammonium": 20,
        "uracil": 20,
        "phosphate": 56,
        "glucose": 20,
        "leucine": 20,
    }
    assert by_strain == {"DBY11069": 96, "DBY7284": 20, "DBY11167": 20}
    first = rows[0]
    assert first.label == "NH4_0.055_filter_b"
    assert (first.month, first.which, first.growth_rate) == (6, "b", 0.055)
    assert first.levels["Ribose-P"] == 34466.22251
    assert first.levels["OMP"] == 300.0
    assert first.levels["1,3-diphopshateglycerate"] == 2246.476669
    assert first.levels["ATP"] == 97077.75973
    by_label = {row.label: row for row in rows}
    assert by_label["PO4_0.056_filter_a"].levels["Ribose-P"] == 1729.52724
    assert by_label["R_PO4_0.056_filter_a"].levels["Ribose-P"] == 1729.52724
    assert "PO4_0.300_2filter_c" in by_label and "LEU_0.286_pellet_d" in by_label
    summaries = reference_summaries(rows)
    assert len(summaries) == 16
    assert {row.pairing_key for row in rows} == set(summaries)
    assert summaries[first.pairing_key].labels == (
        "R_PO4_0.053_filter_b",
        "R_PO4_0.057_filter_b",
    )


# ---- end-to-end build ------------------------------------------------------------ #
def _root(tmp_path: Path, rows: tuple[str, ...] = _ROWS) -> Path:
    root = tmp_path / "metabolome_boer2010"
    (root / "raw").mkdir(parents=True)
    (root / "raw" / module.DATASET2_NAME).write_bytes(_text(rows))
    return root


@pytest.fixture
def built(tmp_path: Path) -> MetabolomeBoer2010Dataset:
    return MetabolomeBoer2010Dataset(root=str(_root(tmp_path)))


def _reference(
    dataset: MetabolomeBoer2010Dataset, summary: ReferenceSummary
) -> MetaboliteExperimentReference:
    row = SampleRow(
        row_index=0,
        label="x",
        month=1,
        which="a",
        growth_rate=0.1,
        nutrient_code="GLU",
        role="exp",
        method=summary.method,
        levels=dict(summary.mean),
    )
    return dataset.create_experiment(row, summary)[1]


def test_build_stores_every_row_as_a_record_in_file_order(
    built: MetabolomeBoer2010Dataset,
) -> None:
    assert len(built) == 12
    assert built.organism.value == "scerevisiae"
    assert built.experiment_class is MetaboliteExperiment
    assert built.reference_class is MetaboliteExperimentReference
    assert built.raw_file_names == ["si7.txt"]
    experiments = [
        MetaboliteExperiment.model_validate(built[i]["experiment"]) for i in range(12)
    ]
    assert [e.phenotype.replicate_id for e in experiments] == [
        line.split("\t")[0] for line in _ROWS
    ]
    assert {e.dataset_name for e in experiments} == {"MetabolomeBoer2010Dataset"}

    first = experiments[0]
    assert first.phenotype.metabolite_level == {
        "ATP": 1000.5,
        "1,3-diphopshateglycerate": 300.0,
        "leucine": 2000.25,
    }
    assert first.phenotype.n_replicates == dict.fromkeys(_KEYS, 1)
    assert first.phenotype.metabolite_level_se is None
    assert first.phenotype.target_metabolite_ids is None
    assert first.phenotype.measurement_type == _FILTER
    assert [(g.field, g.reason) for g in first.phenotype.provenance_gaps] == [
        ("metabolite_level_se", ProvenanceGapReason.not_applicable_single_measurement),
        ("target_metabolite_ids", ProvenanceGapReason.deferred_pending_source_review),
    ]
    assert first.environment == build_environment("ammonium", 0.055)
    assert first.genotype == build_genotype("DBY11069")
    assert experiments[1].phenotype.measurement_type == _PELLET

    # A reference-chemostat row is a record like any other.
    reference_row = experiments[3]
    assert reference_row.phenotype.metabolite_level == {
        "ATP": 600.0,
        "1,3-diphopshateglycerate": 300.0,
        "leucine": 1000.0,
    }
    assert reference_row.environment == build_environment("phosphate", 0.057)
    assert reference_row.genotype == build_genotype("DBY11069")

    assert experiments[6].genotype == build_genotype("DBY11167")
    assert experiments[6].environment == build_environment("leucine", 0.11)
    assert experiments[7].genotype == build_genotype("DBY7284")
    assert experiments[7].environment == build_environment("uracil", 0.22)
    assert experiments[8].environment == build_environment("glucose", 0.238)
    assert experiments[9].environment == build_environment("phosphate", 0.3)
    assert experiments[9].phenotype.metabolite_level["ATP"] == 1500.5


def test_each_record_carries_the_summary_of_its_two_reference_rows(
    built: MetabolomeBoer2010Dataset, tmp_path: Path
) -> None:
    summaries = reference_summaries(read_dataset2(_write(tmp_path)))
    keys = [
        (6, "b", "filter"),
        (6, "a", "pellet"),
        (6, "b", "filter"),
        (6, "b", "filter"),
        (6, "a", "pellet"),
        (6, "a", "pellet"),
        *[(12, "a", "filter")] * 6,
    ]
    for index, key in enumerate(keys):
        stored = MetaboliteExperimentReference.model_validate(built[index]["reference"])
        assert stored == _reference(built, summaries[key]), index
    reference = MetaboliteExperimentReference.model_validate(built[1]["reference"])
    assert reference.dataset_name == "MetabolomeBoer2010Dataset"
    assert reference.genome_reference.strain == "DBY11069"
    assert reference.genome_reference.species == "Saccharomyces cerevisiae"
    assert reference.genome_reference.assembly_set == SGD_S288C_R64
    assert (
        reference.genome_reference.assembly_accession == SGD_S288C_R64_GENBANK_ACCESSION
    )
    assert reference.environment_reference == build_environment(
        "phosphate", (0.053 + 0.057) / 2
    )
    phenotype = reference.phenotype_reference
    assert phenotype.metabolite_level == {
        "ATP": 600.0,
        "1,3-diphopshateglycerate": 400.0,
        "leucine": 1100.0,
    }
    assert phenotype.metabolite_level_se == pytest.approx(
        {"ATP": 100.0, "1,3-diphopshateglycerate": 50.0, "leucine": 200.0}
    )
    assert phenotype.n_replicates == dict.fromkeys(_KEYS, 2)
    assert phenotype.measurement_type == _PELLET
    assert phenotype.replicate_id is None
    assert [g.field for g in phenotype.provenance_gaps] == ["target_metabolite_ids"]
    assert [sorted(group) for group in _reference_groups(built)] == [
        [0, 2, 3],
        [1, 4, 5],
        [6, 7, 8, 9, 10, 11],
    ]


def _reference_groups(dataset: MetabolomeBoer2010Dataset) -> list[list[int]]:
    groups: dict[str, list[int]] = {}
    for index in range(len(dataset)):
        key = json.dumps(dataset[index]["reference"], sort_keys=True, default=str)
        groups.setdefault(key, []).append(index)
    return sorted(groups.values())


def test_the_publication_is_the_paper_doi(built: MetabolomeBoer2010Dataset) -> None:
    publication = Publication.model_validate(built[5]["publication"])
    assert publication.doi == "10.1091/mbc.e09-07-0597"
    assert publication.doi_url == "https://doi.org/10.1091/mbc.e09-07-0597"
    assert publication.pubmed_id is None


def test_build_writes_the_csv_the_accounting_and_the_quotes(
    built: MetabolomeBoer2010Dataset,
) -> None:
    preprocess = Path(built.preprocess_dir)
    with open(preprocess / "data.csv", newline="") as handle:
        table = list(csv.reader(handle))
    assert table[0] == [
        "row_index",
        "label",
        "Month",
        "Which",
        "Gr",
        "Nutr",
        "Exp/Ref",
        "Method",
        "limitation",
        "strain",
        "reference_rows",
        *_KEYS,
    ]
    assert len(table) == 13
    assert table[7] == [
        "6",
        "LEU_0.110_filter_a",
        "12",
        "a",
        "0.11",
        "LEU",
        "exp",
        "filter",
        "leucine",
        "DBY11167",
        "R3_PO4_0.054_filter_a;R3_PO4_0.057_filter_a",
        "1200.5",
        "320.0",
        "300.0",
    ]
    accounting = json.loads((preprocess / "release_accounting.json").read_text())
    assert accounting == {
        "released_rows": 12,
        "stored_records": 12,
        "experimental_rows": 6,
        "reference_rows": 6,
        "metabolite_columns": 3,
        "released_cells": 36,
        "cells_at_floor": 7,
        "rows_by_limitation": {
            "ammonium": 2,
            "phosphate": 7,
            "glucose": 1,
            "leucine": 1,
            "uracil": 1,
        },
        "rows_by_strain": {"DBY11069": 10, "DBY11167": 1, "DBY7284": 1},
        "dropped_rows": 0,
        "held_out": {
            "table_s2_si4_xls": {
                "released_profiles": 12,
                "stored_records": 0,
                "reason": "the legend names no strain (constitution principle 2: "
                "an identity the release does not state)",
                "quote": SOURCED_VALUES["table_s2_held_out"].quote,
            }
        },
    }
    quotes = json.loads((preprocess / "sourced_values.json").read_text())
    assert sorted(quotes) == sorted(SOURCED_VALUES)
    assert quotes["strains"]["quote"] == module.STRAIN_QUOTE
    assert quotes["floor"]["value"] == 300


def test_a_sample_with_no_reference_rows_stops_the_build(tmp_path: Path) -> None:
    """Without rows 10 and 11 the month-12 samples have nothing to be paired to."""
    with pytest.raises(ValueError) as excinfo:
        MetabolomeBoer2010Dataset(root=str(_root(tmp_path, _ROWS[:10])))
    assert str(excinfo.value) == (
        "LEU_0.110_filter_a: no reference rows share its (Month, Which, Method) "
        "(12, 'a', 'filter')"
    )
    assert not (tmp_path / "metabolome_boer2010" / "processed" / "lmdb").exists()


def test_preprocess_raw_returns_its_input(built: MetabolomeBoer2010Dataset) -> None:
    marker = object()
    assert built.preprocess_raw(marker) is marker


# ---- retrieval ------------------------------------------------------------------- #
def _mirror(data_root: Path) -> Path:
    source = data_root / "torchcell-raw" / module.CITATION_KEY / "si" / "si7.txt"
    source.parent.mkdir(parents=True)
    source.write_bytes(_text())
    return source


def test_download_without_a_mirror_raises_with_the_source(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data_root = tmp_path / "data_root"
    monkeypatch.setenv("DATA_ROOT", str(data_root))
    source = data_root / "torchcell-raw" / module.CITATION_KEY / "si" / "si7.txt"
    with pytest.raises(FileNotFoundError) as excinfo:
        MetabolomeBoer2010Dataset(root=str(tmp_path / "ds"))
    assert str(excinfo.value) == (
        f"raw mirror file {source} is absent; it was retrieved from "
        "https://pmc-oa-opendata.s3.amazonaws.com/PMC2801714.1/"
        "E09-07-0597_Data_Set_2.txt (sha256 "
        "9104f7fa0a24d3bd34f58f542ec9151009ff3e1d1ab6e0723b0b25cbbd478e6c)"
    )


def test_download_refuses_a_mirror_file_with_the_wrong_sha256(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data_root = tmp_path / "data_root"
    monkeypatch.setenv("DATA_ROOT", str(data_root))
    source = _mirror(data_root)
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    with pytest.raises(RawSha256MismatchError) as excinfo:
        MetabolomeBoer2010Dataset(root=str(tmp_path / "ds"))
    assert str(excinfo.value) == (
        f"sha256 mismatch for {source}: expected {module.DATASET2_SHA256}, "
        f"observed {digest}"
    )
    assert os.listdir(tmp_path / "ds" / "raw") == []


def test_download_links_the_verified_mirror_file_and_builds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data_root = tmp_path / "data_root"
    monkeypatch.setenv("DATA_ROOT", str(data_root))
    source = _mirror(data_root)
    monkeypatch.setattr(
        module, "DATASET2_SHA256", hashlib.sha256(source.read_bytes()).hexdigest()
    )
    dataset = MetabolomeBoer2010Dataset(root=str(tmp_path / "ds"))
    linked = tmp_path / "ds" / "raw" / "si7.txt"
    assert linked.is_symlink() and linked.resolve() == source.resolve()
    assert len(dataset) == 12
    # A second download() finds the file and leaves it alone.
    dataset.download()
    assert linked.is_symlink()


def test_main_builds_under_the_dev_data_tree(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    import dotenv

    calls: list[str] = []

    class Fake:
        def __init__(self, root: str) -> None:
            calls.append(root)

        def __len__(self) -> int:
            return 136

        def __getitem__(self, index: int) -> str:
            return f"record {index}"

    monkeypatch.setenv("DATA_ROOT", str(tmp_path))
    monkeypatch.setattr(dotenv, "load_dotenv", lambda *args, **kwargs: True)
    monkeypatch.setattr(module, "MetabolomeBoer2010Dataset", Fake)
    module.main()
    assert calls == [str(tmp_path / "data/torchcell/metabolome_boer2010")]
    assert capsys.readouterr().out == "len = 136\nrecord 0\n"
