# tests/torchcell/datasets/scerevisiae/test_mira2010.py
# [[tests.torchcell.datasets.scerevisiae.test_mira2010]]
# https://github.com/Mjvolk3/torchcell/tree/main/tests/torchcell/datasets/scerevisiae/test_mira2010.py
"""Mira 2010 loader: one record per released gene row, graded or not.

No ``.xls`` writer is installed, so the synthetic tests serve Table S1 through a fake
``xlrd.open_workbook`` that carries the cell values and the bold flag of the ``Gene``
cell. The synthetic sheet (rows below the header, in order):

    kind      Gene       grade   bold   stored as
    blank
    heading   Lipid metabolism
    gene      CHO2       +       no     released symbol, reduced, rank 1
    gene      ERG2       ++      yes    released symbol, severely_reduced, rank 2
    gene      YBR204C    (none)  no     systematic name, ungraded sensitive, rank gap
    blank
    heading   Unknown
    gene      YJR096w    +       no     released symbol (lower-case strand kept)
    gene      SEC22      +       no     released symbol
    gene      SEC22      ++      no     a second record for the same token
    gene      YPR197C    +       yes    systematic name

Seven gene rows give seven records, 0 dropped (the SEC22 repeat changes the grade, so it
is a second call; a repeat of token AND grade is exercised by its own sheet below); the ledger counts 11 rows below the
header, 2 blank, 2 headings, 4 ``+``, 2 ``++`` and 1 ungraded, and no genome is read.
The ``data`` test at the end reads the pinned release and asserts its exact counts and
named rows.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any, cast

import pytest
import xlrd

from torchcell.data import RawSha256MismatchError
from torchcell.datamodels.media import MEDIA_LIBRARY
from torchcell.datamodels.schema import (
    AssayType,
    EnvironmentPhysicalPerturbation,
    EnvironmentResponseExperiment,
    EnvironmentResponseExperimentReference,
    Genotype,
    KanMxDeletionPerturbation,
    MeasurementType,
    PhysicalFactor,
    ReleasedIdentifierPerturbation,
    ReleasedKind,
    ResponseCategory,
    SmallMoleculePerturbation,
)
from torchcell.datasets.scerevisiae import mira2010 as m
from torchcell.verification.sourced import (
    ProvenanceGap,
    ProvenanceGapReason,
    SourcedValue,
)

#: (Gene, Function, grade, bold) for each row below the header.
Row = tuple[str, str, str, bool]

_PREAMBLE: list[Row] = [
    ("", "", "", False),
    ("1 Biological function is based on SGD", "", "", False),
    ("2 Two levels of susceptibility", "", "", False),
    ("", "", "", False),
    ("Gene", "Function1", "Susceptibility to acetic acid2", True),
]

_ROWS: list[Row] = [
    ("", "", "", False),
    ("Lipid metabolism", "", "", True),
    ("CHO2", "Phosphatidylethanolamine methyltransferase", "+", False),
    ("ERG2", "C-8 sterol isomerase", "++", True),
    ("YBR204C", "Serine hydrolase;", "", False),
    ("", "", "", False),
    ("Unknown", "", "", True),
    (" YJR096w ", "Putative xylose and arabinose reductase", "+", False),
    ("SEC22", "R-SNARE protein", "+", False),
    ("SEC22", "R-SNARE protein", "++", False),
    ("YPR197C", "Dubious open reading frame", "+", True),
]


class _Font:
    def __init__(self, bold: bool) -> None:
        self.bold = int(bold)


class _Xf:
    def __init__(self, font_index: int) -> None:
        self.font_index = font_index


class FakeSheet:
    """The members of ``xlrd.sheet.Sheet`` the loader reads."""

    def __init__(self, rows: list[Row]) -> None:
        """Hold the rows; ``nrows`` as xlrd reports it."""
        self.rows = rows
        self.nrows = len(rows)

    def cell_value(self, r: int, c: int) -> str:
        """One cell's text."""
        return str(self.rows[r][:3][c])

    def cell_xf_index(self, r: int, c: int) -> int:
        """The format index of a ``Gene`` cell: 1 when the row is bold."""
        assert c == 0
        return int(self.rows[r][3])


class FakeBook:
    """A one-sheet workbook; xf 0 is a regular font, xf 1 a bold one."""

    def __init__(self, rows: list[Row], names: list[str] | None = None) -> None:
        """Hold the sheet, its name and the two fonts."""
        self.sheet = FakeSheet(rows)
        self.names = names if names is not None else [m.TABLE_S1_SHEET]
        self.font_list = [_Font(False), _Font(True)]
        self.xf_list = [_Xf(0), _Xf(1)]

    def sheet_by_index(self, i: int) -> FakeSheet:
        """The only sheet."""
        assert i == 0
        return self.sheet

    def sheet_names(self) -> list[str]:
        """The sheet names."""
        return self.names


BOOKS: dict[str, FakeBook] = {}


@pytest.fixture
def fake_xlrd(monkeypatch: pytest.MonkeyPatch) -> None:
    """``xlrd.open_workbook`` serves the registered fake books by resolved path."""
    BOOKS.clear()

    def open_workbook(path: str, formatting_info: bool = False) -> FakeBook:
        assert formatting_info is True
        return BOOKS[str(Path(path).resolve())]

    monkeypatch.setattr(xlrd, "open_workbook", open_workbook)


def _register(path: Path, rows: list[Row], names: list[str] | None = None) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"xls placeholder")
    BOOKS[str(path.resolve())] = FakeBook(rows, names)
    return str(path)


@pytest.fixture
def built(tmp_path: Path, fake_xlrd: None) -> m.EnvChemgenMira2010Dataset:
    """A tiny end-to-end build over the synthetic sheet."""
    _register(tmp_path / "raw" / m.TABLE_S1_FILENAME, _PREAMBLE + _ROWS)
    return m.EnvChemgenMira2010Dataset(root=str(tmp_path))


def _bare() -> m.EnvChemgenMira2010Dataset:
    return m.EnvChemgenMira2010Dataset.__new__(m.EnvChemgenMira2010Dataset)


def _stored(dataset: m.EnvChemgenMira2010Dataset, i: int) -> dict[str, Any]:
    return cast(dict[str, Any], dataset[i]["experiment"])


# ---- parsing ---------------------------------------------------------------------- #
def test_read_table_s1_sorts_rows_into_blank_heading_and_gene(
    tmp_path: Path, fake_xlrd: None
) -> None:
    table = m.read_table_s1(_register(tmp_path / "t.xls", _PREAMBLE + _ROWS))
    assert table.n_rows_below_header == 11
    assert table.n_blank_rows == 2
    assert table.headings == ["Lipid metabolism", "Unknown"]
    assert [(g.sheet_row, g.token, g.grade, g.bold) for g in table.genes] == [
        (8, "CHO2", "+", False),
        (9, "ERG2", "++", True),
        (10, "YBR204C", "", False),
        (13, "YJR096w", "+", False),
        (14, "SEC22", "+", False),
        (15, "SEC22", "++", False),
        (16, "YPR197C", "+", True),
    ]
    assert [g.heading for g in table.genes] == ["Lipid metabolism"] * 3 + [
        "Unknown"
    ] * 4


def test_an_unexpected_sheet_name_refuses(tmp_path: Path, fake_xlrd: None) -> None:
    path = _register(tmp_path / "t.xls", _PREAMBLE + _ROWS, ["Sheet1", "Sheet2"])
    with pytest.raises(m.TableFormatError) as info:
        m.read_table_s1(path)
    assert str(info.value) == "Table S1 sheets ['Sheet1', 'Sheet2']"


def test_an_unexpected_header_refuses(tmp_path: Path, fake_xlrd: None) -> None:
    rows = [*_PREAMBLE[:4], ("Gene", "Function", "Grade", True), *_ROWS]
    with pytest.raises(m.TableFormatError) as info:
        m.read_table_s1(_register(tmp_path / "t.xls", rows))
    assert str(info.value) == "Table S1 header ('Gene', 'Function', 'Grade')"


@pytest.mark.parametrize(
    ("row", "message"),
    [
        (
            ("CHO2", "a function", "+++", False),
            "Table S1 sheet row 6: grade '+++' for 'CHO2' is not one of "
            "['+', '++'] or empty",
        ),
        (
            ("", "a function", "+", False),
            "Table S1 sheet row 6: cells without a 'Gene' token",
        ),
        (
            ("CHO2", "", "+", False),
            "Table S1 sheet row 6: 'CHO2' has grade '+' and no function text",
        ),
        (
            ("CHO2", "a function", "+", False),
            "Table S1 sheet row 6: 'CHO2' sits under no heading row",
        ),
    ],
)
def test_a_row_outside_the_three_kinds_refuses_naming_the_row(
    tmp_path: Path, fake_xlrd: None, row: Row, message: str
) -> None:
    with pytest.raises(m.TableFormatError) as info:
        m.read_table_s1(_register(tmp_path / "t.xls", [*_PREAMBLE, row]))
    assert str(info.value) == message


def test_a_refused_sheet_leaves_no_store(tmp_path: Path, fake_xlrd: None) -> None:
    rows = [*_PREAMBLE, ("CHO2", "a function", "+++", False)]
    _register(tmp_path / "raw" / m.TABLE_S1_FILENAME, rows)
    with pytest.raises(m.TableFormatError):
        m.EnvChemgenMira2010Dataset(root=str(tmp_path))
    assert not (tmp_path / "processed" / "lmdb").exists()
    assert not (tmp_path / m.LEDGER_FILENAME).exists()


# ---- the build -------------------------------------------------------------------- #
def test_every_gene_row_is_one_record_in_sheet_order(
    built: m.EnvChemgenMira2010Dataset,
) -> None:
    assert len(built) == 7
    stored = [_stored(built, i) for i in range(7)]
    assert [
        (
            e["genotype"]["perturbations"][0]["systematic_gene_name"],
            e["genotype"]["perturbations"][0]["perturbation_type"],
            e["phenotype"]["category_label"],
            e["phenotype"]["environment_response"],
            e["phenotype"]["category"],
        )
        for e in stored
    ] == [
        ("CHO2", "released_identifier", "+", 1.0, ResponseCategory.reduced),
        ("ERG2", "released_identifier", "++", 2.0, ResponseCategory.severely_reduced),
        ("YBR204C", "kanmx_deletion", None, None, ResponseCategory.sensitive),
        ("YJR096w", "released_identifier", "+", 1.0, ResponseCategory.reduced),
        ("SEC22", "released_identifier", "+", 1.0, ResponseCategory.reduced),
        ("SEC22", "released_identifier", "++", 2.0, ResponseCategory.severely_reduced),
        ("YPR197C", "kanmx_deletion", "+", 1.0, ResponseCategory.reduced),
    ]


def test_a_call_printed_twice_is_stored_once_and_the_repeat_is_ledgered(
    tmp_path: Path, fake_xlrd: None
) -> None:
    """Same token and grade again: the first row's record, the later row ledgered.

    A repeat with a different grade (SEC22 here) stays a record of its own, and the
    rule is read from the cells, so a third repeat names the FIRST row it repeats.
    """
    rows: list[Row] = [
        ("Chromatin remodelling", "", "", True),
        ("CBF1", "Helix-loop-helix protein; targets Isw1p to DNA", "++", False),
        ("SEC22", "R-SNARE protein", "+", False),
        ("Transcription factors", "", "", True),
        ("CBF1", "Helix-loop-helix protein;", "++", False),
        ("SEC22", "R-SNARE protein", "++", False),
        ("CBF1", "Helix-loop-helix protein", "++", False),
    ]
    _register(tmp_path / "raw" / m.TABLE_S1_FILENAME, _PREAMBLE + rows)
    dataset = m.EnvChemgenMira2010Dataset(root=str(tmp_path))
    assert len(dataset) == 3
    assert [
        (
            _stored(dataset, i)["genotype"]["perturbations"][0]["systematic_gene_name"],
            _stored(dataset, i)["phenotype"]["category_label"],
        )
        for i in range(3)
    ] == [("CBF1", "++"), ("SEC22", "+"), ("SEC22", "++")]
    dropped = json.loads(
        (tmp_path / "preprocess" / m.DROPPED_RECORDS_FILENAME).read_text()
    )
    assert dropped == {
        "dataset": "EnvChemgenMira2010Dataset",
        "rule": m.RETENTION_RULE,
        "source_records": 5,
        "kept_records": 3,
        "dropped_records": 2,
        "printed_twice": [
            {
                "sheet_row": 10,
                "token": "CBF1",
                "grade": "++",
                "heading": "Transcription factors",
                "duplicates_sheet_row": 7,
                "reason": m.PRINTED_TWICE_REASON,
            },
            {
                "sheet_row": 12,
                "token": "CBF1",
                "grade": "++",
                "heading": "Transcription factors",
                "duplicates_sheet_row": 7,
                "reason": m.PRINTED_TWICE_REASON,
            },
        ],
    }
    ledger = json.loads((tmp_path / m.LEDGER_FILENAME).read_text())
    assert (
        ledger["n_gene_rows"],
        ledger["n_records"],
        ledger["n_dropped_records"],
    ) == (5, 3, 2)
    assert ledger["repeated"] == [
        {"token": "CBF1", "grades": ["++", "++", "++"]},
        {"token": "SEC22", "grades": ["+", "++"]},
    ]


def test_a_graded_record_equals_the_hand_built_experiment(
    built: m.EnvChemgenMira2010Dataset,
) -> None:
    environment = _bare()._environment()
    expected = EnvironmentResponseExperiment(
        dataset_name="EnvChemgenMira2010Dataset",
        genotype=Genotype(
            perturbations=[
                ReleasedIdentifierPerturbation(
                    systematic_gene_name="ERG2",
                    gene_namespace="scerevisiae_s288c_sgd_systematic",
                    perturbed_gene_name="ERG2",
                    identifier_kind="gene name, as the table lists it",
                    released_kind=ReleasedKind.deletion,
                    cassette="KanMX",
                )
            ]
        ),
        environment=environment,
        phenotype=built._phenotype("++"),
    )
    assert _stored(built, 1) == expected.model_dump()
    phenotype = _stored(built, 1)["phenotype"]
    assert phenotype["measurement_type"] == MeasurementType.ordinal
    assert phenotype["assay_type"] == AssayType.spot_dilution
    assert phenotype["units"] == m.MEASUREMENT_UNITS
    assert phenotype["n_samples"] is None
    assert phenotype["sample_unit"] is None
    assert [(g["field"], g["reason"]) for g in phenotype["provenance_gaps"]] == [
        ("n_samples", ProvenanceGapReason.not_reported_by_primary),
        ("sample_unit", ProvenanceGapReason.not_reported_by_primary),
    ]


def test_an_ungraded_row_is_an_ungraded_hit_with_a_typed_gap_on_its_rank(
    built: m.EnvChemgenMira2010Dataset,
) -> None:
    experiment = _stored(built, 2)
    assert experiment["genotype"]["perturbations"][0] == (
        KanMxDeletionPerturbation(
            systematic_gene_name="YBR204C", perturbed_gene_name="YBR204C"
        ).model_dump()
    )
    phenotype = experiment["phenotype"]
    assert phenotype["category"] == ResponseCategory.sensitive
    assert phenotype["category_label"] is None
    assert phenotype["environment_response"] is None
    assert phenotype["measurement_type"] == MeasurementType.ordinal
    assert phenotype["provenance_gaps"][2] == (
        ProvenanceGap(
            field="environment_response",
            reason=ProvenanceGapReason.not_reported_by_primary,
            note="Table S1 lists the gene among the susceptible mutants and leaves "
            "its grade cell empty",
        ).model_dump()
    )
    assert [g["field"] for g in phenotype["provenance_gaps"]] == [
        "n_samples",
        "sample_unit",
        "environment_response",
    ]


def test_the_reference_is_the_parental_strain_on_the_same_plate(
    built: m.EnvChemgenMira2010Dataset,
) -> None:
    reference = built[0]["reference"]
    experiment = _stored(built, 0)
    assert reference["dataset_name"] == "EnvChemgenMira2010Dataset"
    assert reference == built._reference(built._environment()).model_dump()
    assert reference["environment_reference"] == experiment["environment"]
    assert reference["genome_reference"]["strain"] == "BY4741"
    phenotype = reference["phenotype_reference"]
    assert phenotype["environment_response"] == 0.0
    assert phenotype["category"] == ResponseCategory.no_change
    assert phenotype["category_label"] is None
    assert isinstance(
        built._reference(built._environment()), EnvironmentResponseExperimentReference
    )
    publication = built[6]["publication"]
    assert publication["doi"] == "10.1186/1475-2859-9-79"
    assert publication["doi_url"] == "https://doi.org/10.1186/1475-2859-9-79"


def test_the_ledger_accounts_for_every_row(built: m.EnvChemgenMira2010Dataset) -> None:
    ledger = json.loads((Path(built.root) / m.LEDGER_FILENAME).read_text())
    assert ledger == {
        "dataset": "EnvChemgenMira2010Dataset",
        "rule": m.RETENTION_RULE,
        "n_rows_below_header": 11,
        "n_blank_rows": 2,
        "n_heading_rows": 2,
        "n_gene_rows": 7,
        "n_graded": {"+": 4, "++": 2},
        "n_ungraded": 1,
        "n_records": 7,
        "n_dropped_records": 0,
        "n_under_systematic_name": 2,
        "n_under_released_symbol": 5,
        "ungraded_tokens": ["YBR204C"],
        "repeated": [{"token": "SEC22", "grades": ["+", "++"]}],
        "control_growth_slightly_reduced": ["ERG2", "YPR197C"],
        "headings": ["Lipid metabolism", "Unknown"],
    }


def test_dataset_schema_classes_and_raw_file(
    built: m.EnvChemgenMira2010Dataset,
) -> None:
    assert built.experiment_class is EnvironmentResponseExperiment
    assert built.reference_class is EnvironmentResponseExperimentReference
    assert built.raw_file_names == ["si1.xls"]
    assert m.EnvChemgenMira2010Dataset.organism.value == "scerevisiae"


# ---- environment ------------------------------------------------------------------ #
def test_environment_is_mm4_agar_with_typed_acid_and_ph() -> None:
    environment = _bare()._environment()
    assert environment.media is m.MM4_AGAR
    assert environment.temperature is not None
    assert environment.temperature.value == 30.0
    assert environment.aerobicity == "aerobic"
    assert environment.duration_hours is None
    acid = cast(SmallMoleculePerturbation, environment.perturbations[0])
    ph = cast(EnvironmentPhysicalPerturbation, environment.perturbations[1])
    assert acid.compound.name == "acetic acid"
    assert acid.compound.inchikey == "QTBSBXVTEAMEQO-UHFFFAOYSA-N"
    assert acid.concentration.unit is not None
    assert (acid.concentration.value, acid.concentration.unit.value) == (70.0, "mM")
    assert ph.factor is PhysicalFactor.ph
    assert ph.magnitude is not None and ph.magnitude.unit is not None
    assert (ph.magnitude.value, ph.magnitude.unit.value) == (4.5, "pH")
    assert ph.agent is not None and ph.agent.name == "hydrochloric acid"


def test_mm4_agar_states_the_recipe_per_liter() -> None:
    medium = m.MM4_AGAR
    assert (medium.state, medium.is_synthetic, medium.base_medium) == (
        "solid",
        True,
        "SD",
    )
    # the base label is a shared library key, so the medium joins the SD family
    assert medium.base_medium in MEDIA_LIBRARY
    assert medium.name is not None and "pH" not in medium.name
    rows = []
    for component in medium.components:
        assert component.concentration is not None
        assert component.concentration.unit is not None
        rows.append(
            (
                component.compound.name,
                component.role.value,
                component.concentration.value,
                component.concentration.unit.value,
            )
        )
    assert rows == [
        (
            "yeast nitrogen base (w/o amino acids and ammonium sulfate)",
            "other",
            1.7,
            "g/L",
        ),
        ("D-glucose", "carbon_source", 20.0, "g/L"),
        ("ammonium sulfate", "nitrogen_source", 2.65, "g/L"),
        ("L-methionine", "amino_acid", 0.02, "g/L"),
        ("L-histidine", "amino_acid", 0.02, "g/L"),
        ("L-leucine", "amino_acid", 0.06, "g/L"),
        ("uracil", "nucleobase", 0.02, "g/L"),
        ("L-tryptophan", "amino_acid", 0.04, "g/L"),
        ("L-lysine", "amino_acid", 0.03, "g/L"),
        ("agar", "gelling_agent", 2.0, "percent_w/v"),
    ]


def test_sourced_constants_carry_their_values_and_pins() -> None:
    assert m._BACKGROUND.value == "BY4741"
    assert m._DOSES.value == (70.0, 90.0, 110.0)
    assert m.RECORD_DOSE_MM == m._DOSES.value[0]
    assert m._DURATION.value == (48.0, 72.0)
    assert m._SCORING.value == {
        "+": ResponseCategory.reduced,
        "++": ResponseCategory.severely_reduced,
    }
    assert m._LISTING.value is ResponseCategory.sensitive
    sourced = [v for v in vars(m).values() if isinstance(v, SourcedValue)]
    assert len(sourced) == 12
    assert {(v.provenance.source_uri, v.provenance.sha256) for v in sourced} == {
        ("paper.md", m.PAPER_MD_SHA256),
        ("si/si1.xls", m.TABLE_S1_SHA256),
    }
    assert m._SCORING.provenance.source_uri == "si/si1.xls"
    assert m._SCREEN_DESIGN.value.startswith("mutant against the parental strain")
    assert m._CONTROL_FILTER.value.startswith("bold = ")


def test_token_placement_keeps_the_released_spelling() -> None:
    placed = m._released_deletion("YPR197C")
    assert isinstance(placed, KanMxDeletionPerturbation)
    assert placed.systematic_gene_name == "YPR197C"
    for token in ("YJR096w", "CHO2"):
        released = m._released_deletion(token)
        assert isinstance(released, ReleasedIdentifierPerturbation)
        assert released.systematic_gene_name == token
        assert released.perturbed_gene_name == token


def test_inline_construction_hooks_are_inert() -> None:
    dataset = _bare()
    frame = object()
    assert dataset.preprocess_raw(frame) is frame
    with pytest.raises(NotImplementedError):
        dataset.create_experiment()


# ---- download and the raw mirror -------------------------------------------------- #
_PAYLOAD = b"table s1 bytes"
_PAYLOAD_SHA = hashlib.sha256(_PAYLOAD).hexdigest()


class _Response:
    def __init__(self, payload: bytes) -> None:
        self.payload = payload

    def __enter__(self) -> _Response:
        return self

    def __exit__(self, *exc: object) -> None:
        return None

    def read(self) -> bytes:
        return self.payload


def _for_download(tmp_path: Path) -> m.EnvChemgenMira2010Dataset:
    dataset = _bare()
    dataset.root = str(tmp_path / "ds")
    return dataset


def test_raw_mirror_dir_prefers_the_argument_then_the_environment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("DATA_ROOT", "/env/root")
    key = "miraGenomewideIdentificationSaccharomyces2010"
    assert m.raw_mirror_dir() == f"/env/root/torchcell-raw/{key}"
    assert m.raw_mirror_dir("/arg/root") == f"/arg/root/torchcell-raw/{key}"


def test_download_copies_from_the_mirror_without_a_request(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(m, "TABLE_S1_SHA256", _PAYLOAD_SHA)
    monkeypatch.setenv("DATA_ROOT", str(tmp_path / "data_root"))
    mirror = Path(m.raw_mirror_dir()) / "si" / "si1.xls"
    mirror.parent.mkdir(parents=True)
    mirror.write_bytes(_PAYLOAD)

    def urlopen(url: str, timeout: int) -> _Response:
        raise AssertionError("the mirror holds the file; no request is made")

    monkeypatch.setattr("urllib.request.urlopen", urlopen)
    dataset = _for_download(tmp_path)
    dataset.download()
    raw = tmp_path / "ds" / "raw" / "si1.xls"
    assert raw.read_bytes() == _PAYLOAD
    # A second call finds the file in raw/ and touches nothing.
    mirror.unlink()
    dataset.download()
    assert raw.read_bytes() == _PAYLOAD


def test_download_fetches_the_pmc_bucket_when_the_mirror_lacks_the_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(m, "TABLE_S1_SHA256", _PAYLOAD_SHA)
    monkeypatch.setenv("DATA_ROOT", str(tmp_path / "data_root"))
    calls: list[tuple[str, int]] = []

    def urlopen(url: str, timeout: int) -> _Response:
        calls.append((url, timeout))
        return _Response(_PAYLOAD)

    monkeypatch.setattr("urllib.request.urlopen", urlopen)
    _for_download(tmp_path).download()
    assert calls == [
        (
            "https://pmc-oa-opendata.s3.amazonaws.com/PMC2972246.1/"
            "1475-2859-9-79-S1.XLS",
            180,
        )
    ]
    assert (tmp_path / "ds" / "raw" / "si1.xls").read_bytes() == _PAYLOAD


def test_download_refuses_a_bucket_payload_off_the_pin(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("DATA_ROOT", str(tmp_path / "data_root"))
    monkeypatch.setattr(
        "urllib.request.urlopen", lambda url, timeout: _Response(b"a changed upload")
    )
    with pytest.raises(RawSha256MismatchError) as info:
        _for_download(tmp_path).download()
    assert str(info.value) == (
        f"sha256 mismatch for {m.TABLE_S1_URL}: expected "
        "8588198e77fb2367e324bdf170fce214a9ed2d0270de8d0fb319a4ae1b0a88b1, "
        f"observed {hashlib.sha256(b'a changed upload').hexdigest()}"
    )
    assert list((tmp_path / "ds" / "raw").iterdir()) == []


def test_download_refuses_a_mirror_file_with_the_wrong_digest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("DATA_ROOT", str(tmp_path / "data_root"))
    mirror = Path(m.raw_mirror_dir()) / "si" / "si1.xls"
    mirror.parent.mkdir(parents=True)
    mirror.write_bytes(b"not the SI")
    with pytest.raises(RawSha256MismatchError) as info:
        _for_download(tmp_path).download()
    assert str(info.value) == (
        f"sha256 mismatch for {mirror}: expected "
        "8588198e77fb2367e324bdf170fce214a9ed2d0270de8d0fb319a4ae1b0a88b1, "
        f"observed {hashlib.sha256(b'not the SI').hexdigest()}"
    )
    assert list((tmp_path / "ds" / "raw").iterdir()) == []


def test_a_raw_file_off_the_pin_is_refused_at_build_time(
    off_pin_raw: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("TC_DATA_URL", raising=False)
    staged = off_pin_raw(m, [m.TABLE_S1_FILENAME])
    raw = staged.root / "raw" / "si1.xls"
    with pytest.raises(RawSha256MismatchError) as info:
        m.EnvChemgenMira2010Dataset(root=str(staged.root))
    assert str(info.value) == (
        f"sha256 mismatch for {raw}: expected "
        "8588198e77fb2367e324bdf170fce214a9ed2d0270de8d0fb319a4ae1b0a88b1, "
        f"observed {staged.observed}"
    )
    assert list((staged.root / "processed").iterdir()) == []


# ---- the pinned release ----------------------------------------------------------- #
@pytest.mark.data
def test_the_pinned_release_counts_and_named_rows() -> None:
    """Table S1 as mirrored: 692 rows below the header, 636 gene rows, 629 records."""
    path = Path(m.raw_mirror_dir()) / m.TABLE_S1_RELPATH
    if not path.exists():
        pytest.skip(f"raw mirror not present: {path}")
    assert hashlib.sha256(path.read_bytes()).hexdigest() == m.TABLE_S1_SHA256
    table = m.read_table_s1(str(path))
    ledger = m.build_ledger("EnvChemgenMira2010Dataset", table)
    assert ledger.n_rows_below_header == 692
    assert (ledger.n_blank_rows, ledger.n_heading_rows, ledger.n_gene_rows) == (
        32,
        24,
        636,
    )
    assert ledger.n_graded == {"+": 311, "++": 318}
    assert ledger.n_ungraded == 7
    assert (ledger.n_records, ledger.n_dropped_records) == (629, 7)
    assert (ledger.n_under_systematic_name, ledger.n_under_released_symbol) == (81, 548)
    assert ledger.ungraded_tokens == [
        "ATP4",
        "PDC1",
        "VPS36",
        "ECM31",
        "YBR204C",
        "VPS66",
        "YPR087W",
    ]
    assert {r.token: r.grades for r in ledger.repeated} == {
        "ATP11": ["++", "++"],
        "CBF1": ["++", "++"],
        "SEC22": ["+", "++"],
        "VPS5": ["++", "++"],
        "VPS52": ["+", "++"],
        "MRPL36": ["+", "++"],
        "MRPL49": ["+", "+", "++"],
        "MRPL8": ["+", "+"],
        "RPS1B": ["+", "+"],
        "YBR197C": ["+", "+"],
    }
    assert len(ledger.control_growth_slightly_reduced) == 25
    assert ledger.control_growth_slightly_reduced[:3] == ["ERG2", "ERG28", "SUR1"]
    assert ledger.headings[0] == "Lipid metabolism"
    assert ledger.headings[-1] == "Unknown"
    by_row = {g.sheet_row: (g.token, g.grade) for g in table.genes}
    assert by_row[9] == ("CHO2", "+")
    assert by_row[10] == ("CRD1", "++")
    assert by_row[43] == ("ATP4", "")
    assert by_row[697] == ("YPR197C", "+")
    assert {g.token for g in table.genes if g.token != g.token.upper()} == {
        "YJR096w",
        "YGL262w",
        "YNL208w",
    }
    # A record is a function of (token, grade): seven pairs repeat both, so 636 rows
    # are 629 calls, and the later row of each pair is the one the loader skips.
    by_record: dict[tuple[str, str], list[int]] = {}
    for g in table.genes:
        by_record.setdefault((g.token, g.grade), []).append(g.sheet_row)
    repeated_records = {k: v for k, v in by_record.items() if len(v) > 1}
    assert repeated_records == {
        ("ATP11", "++"): [40, 41],
        ("CBF1", "++"): [88, 190],
        ("VPS5", "++"): [409, 410],
        ("MRPL49", "+"): [451, 452],
        ("MRPL8", "+"): [455, 456],
        ("RPS1B", "+"): [478, 479],
        ("YBR197C", "+"): [624, 625],
    }
    assert len(by_record) == 629
    assert sum(len(v) - 1 for v in repeated_records.values()) == 7
    assert not any(
        by_row[r][1] == "" for rows in repeated_records.values() for r in rows
    )
    assert not any(
        g.bold for g in table.genes if (g.token, g.grade) in repeated_records
    )
    # Cell by cell: the fourth (formatted, unnamed) column is empty on every row, and
    # the pairs differ only in the SGD ``Function`` text (CBF1, VPS5, YBR197C) and the
    # heading (CBF1). ``formatting_info`` keeps the formatted empty column in ``ncols``.
    sheet = xlrd.open_workbook(str(path), formatting_info=True).sheet_by_index(0)
    assert sheet.ncols == 4
    assert all(sheet.cell_value(r, 3) == "" for r in range(sheet.nrows))

    def heading_of(row: int) -> str:
        r = row - 1
        while str(sheet.cell_value(r, 1)).strip() or not sheet.cell_value(r, 0):
            r -= 1
        return str(sheet.cell_value(r, 0))

    differing: dict[str, list[int]] = {}
    for (token, _), (a, b) in repeated_records.items():
        cells = [[sheet.cell_value(r - 1, c) for c in range(4)] for r in (a, b)]
        differing[token] = [c for c in range(4) if cells[0][c] != cells[1][c]]
        assert (heading_of(a) == heading_of(b)) is (token != "CBF1")
    assert differing == {
        "ATP11": [],
        "CBF1": [1],
        "VPS5": [1],
        "MRPL49": [],
        "MRPL8": [],
        "RPS1B": [],
        "YBR197C": [1],
    }
    assert heading_of(88) == (
        "Chromatin remodelling, nucleic acid metabolism and transcription"
    )
    assert heading_of(190) == "Transcription factors"
    kept, skipped = m.split_printed_twice(table.genes)
    assert len(kept) == 629
    assert len({(g.token, g.grade) for g in kept}) == 629
    assert [
        (s.sheet_row, s.token, s.grade, s.heading, s.duplicates_sheet_row)
        for s in skipped
    ] == [
        (41, "ATP11", "++", "Mitochondrial function", 40),
        (190, "CBF1", "++", "Transcription factors", 88),
        (410, "VPS5", "++", "Intracellular traficking and protein sorting", 409),
        (452, "MRPL49", "+", "Protein synthesis", 451),
        (456, "MRPL8", "+", "Protein synthesis", 455),
        (479, "RPS1B", "+", "Protein synthesis", 478),
        (625, "YBR197C", "+", "Unknown", 624),
    ]
    assert all(s.heading == heading_of(s.sheet_row) for s in skipped)
    # Every quote is a verbatim substring of the artifact its provenance pins.
    library = Path(os.environ["DATA_ROOT"]) / "torchcell-library" / m.CITATION_KEY
    paper = library / m.PAPER_MD
    assert hashlib.sha256(paper.read_bytes()).hexdigest() == m.PAPER_MD_SHA256
    footnote = xlrd.open_workbook(str(path)).sheet_by_index(0).cell_value(2, 0)
    for value in vars(m).values():
        if isinstance(value, SourcedValue):
            source = (
                footnote
                if value.provenance.source_uri == m.TABLE_S1_RELPATH
                else paper.read_text()
            )
            assert value.quote is not None and value.quote in source
