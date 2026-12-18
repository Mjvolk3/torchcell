# tests/torchcell/datasets/scerevisiae/test_sousa2013b.py
# [[tests.torchcell.datasets.scerevisiae.test_sousa2013b]]
# https://github.com/Mjvolk3/torchcell/tree/main/tests/torchcell/datasets/scerevisiae/test_sousa2013b.py
"""Sousa 2013 loader: the categorical call, its time point, and what is held out.

The sheet is written synthetically with openpyxl in the released layout (legend, the
two section titles, category headings, the ``Gene | ORF name | Screening result |
Individual Test`` header), so the parser, the placement by ORF spelling and the
accounting run for real without the raw mirror and without a genome.

    row  Gene       ORF name     screen  individual  stored as
    9    ACS1       YAL054C      +                   KanMX deletion, 350 min
    10   SET3<nbsp> YKR029C      +       +           screen record; '+' test HELD OUT
    11   TIM11      YDR322c-A    +                   released identifier, 350 min
    13   CAF 20     YOR276W      +                   KanMX deletion
    14   CAF20      YOR276W<sp>  +                   second row of the same ORF
    15   SNA3       YJL151C      +                   KanMX deletion
    20   SNA3<sp>   YJL151C      -                   same ORF, opposite call, 100 min
    21   MAP1<sp>   YLR244C      -       -           screen record + individual record

8 strain rows carry 8 screening calls and 2 individual-test calls (10 released); 9
records are stored and 1 call is held out. The ``data``-marked tests build from the
pinned release and assert its exact counts and named records.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import zipfile
from pathlib import Path
from typing import Any

import openpyxl
import pytest

from torchcell.data import RawSha256MismatchError
from torchcell.datamodels.compound_identity import resolved_compound
from torchcell.datamodels.media import YPD_LIQUID
from torchcell.datamodels.schema import (
    AssayType,
    Concentration,
    ConcentrationUnit,
    Environment,
    EnvironmentPhysicalPerturbation,
    EnvironmentResponseExperiment,
    EnvironmentResponseExperimentReference,
    EnvironmentResponsePhenotype,
    Genotype,
    KanMxDeletionPerturbation,
    MeasurementType,
    PhysicalFactor,
    ReferenceGenome,
    ReleasedIdentifierPerturbation,
    ReleasedKind,
    ResponseCategory,
    SampleUnit,
    SmallMoleculePerturbation,
    Temperature,
)
from torchcell.datasets.scerevisiae import sousa2013b as m
from torchcell.sequence.genome.registry import (
    SGD_S288C_R64,
    SGD_S288C_R64_GENBANK_ACCESSION,
)
from torchcell.verification.sourced import (
    ProvenanceGap,
    ProvenanceGapReason,
    SourcedValue,
)

_NAME = "EnvChemgenSousa2013bDataset"
_HEADER: list[str | None] = ["Gene", "ORF name", "Screening result", "Individual Test"]
_SHEET: list[list[str | None]] = [
    ["Legend"],
    ["+", "resistant"],
    ["-", "sensitive"],
    [],
    ["Resistant mutants"],
    [],
    _HEADER,
    ["Acetylation"],
    ["ACS1", "YAL054C", "+"],
    ["SET3\xa0", "YKR029C", "+", "+"],
    ["TIM11", "YDR322c-A", "+"],
    ["Transport"],
    ["CAF 20", "YOR276W", "+"],
    ["CAF20", "YOR276W ", "+"],
    ["SNA3", "YJL151C", "+"],
    [],
    ["Sensitive mutants"],
    [],
    ["Transport\n"],
    ["SNA3 ", "YJL151C", "-"],
    ["MAP1 ", "YLR244C", "-", "-"],
]


def _write_sheet(raw: Path, rows: list[list[str | None]]) -> Path:
    workbook = openpyxl.Workbook()
    sheet = workbook.active
    assert sheet is not None
    for row in rows:
        sheet.append(row)
    raw.mkdir(parents=True, exist_ok=True)
    path = raw / m.XLSX_FILENAME
    workbook.save(path)
    return path


def _row(
    number: int,
    section: str,
    category: str,
    gene: str,
    orf: str,
    screening: str,
    individual: str | None = None,
) -> m.SheetRow:
    return m.SheetRow(
        sheet_row=number,
        section=section,
        functional_category=category,
        gene=gene,
        orf=orf,
        screening_result=screening,
        individual_test=individual,
    )


_RES, _SENS = "Resistant mutants", "Sensitive mutants"
_ROWS = [
    _row(9, _RES, "Acetylation", "ACS1", "YAL054C", "+"),
    _row(10, _RES, "Acetylation", "SET3", "YKR029C", "+", "+"),
    _row(11, _RES, "Acetylation", "TIM11", "YDR322c-A", "+"),
    _row(13, _RES, "Transport", "CAF 20", "YOR276W", "+"),
    _row(14, _RES, "Transport", "CAF20", "YOR276W", "+"),
    _row(15, _RES, "Transport", "SNA3", "YJL151C", "+"),
    _row(20, _SENS, "Transport", "SNA3", "YJL151C", "-"),
    _row(21, _SENS, "Transport", "MAP1", "YLR244C", "-", "-"),
]


@pytest.fixture
def built(tmp_path: Path) -> m.EnvChemgenSousa2013bDataset:
    """A tiny end-to-end build over the synthetic sheet."""
    _write_sheet(tmp_path / "raw", _SHEET)
    return m.EnvChemgenSousa2013bDataset(root=str(tmp_path))


# ---- hand-built expectations ------------------------------------------------------ #
def _perturbations(millimolar: float) -> list[Any]:
    return [
        SmallMoleculePerturbation(
            compound=resolved_compound("acetic acid"),
            concentration=Concentration(
                value=millimolar, unit=ConcentrationUnit.millimolar
            ),
        ),
        EnvironmentPhysicalPerturbation(
            factor=PhysicalFactor.ph,
            magnitude=Concentration(value=3.0, unit=ConcentrationUnit.ph),
            agent=resolved_compound("hydrochloric acid"),
        ),
    ]


def _screen_env(minutes: float) -> Environment:
    return Environment(
        media=YPD_LIQUID,
        temperature=None,
        perturbations=_perturbations(400.0),
        aerobicity="microaerobic",
        duration_hours=minutes / 60.0,
        provenance_gaps=[
            ProvenanceGap(
                field="temperature",
                reason=ProvenanceGapReason.not_reported_by_primary,
                note="30 C is stated for the inoculum and for the acid-free recovery "
                "plates, never for the acetic acid treatment plate",
            )
        ],
    )


def _cfu_env() -> Environment:
    return Environment(
        media=YPD_LIQUID,
        temperature=Temperature(value=30.0),
        perturbations=_perturbations(100.0),
        aerobicity="aerobic",
        duration_hours=100.0 / 60.0,
    )


def _screen_call(
    category: ResponseCategory, label: str
) -> EnvironmentResponsePhenotype:
    return EnvironmentResponsePhenotype(
        measurement_type=MeasurementType.categorical,
        assay_type=AssayType.other,
        category=category,
        category_label=label,
        units=m.SCREEN_UNITS,
        screen_id="Screening result",
        provenance_gaps=[
            ProvenanceGap(
                field="n_samples", reason=ProvenanceGapReason.not_reported_by_primary
            ),
            ProvenanceGap(
                field="sample_unit", reason=ProvenanceGapReason.not_reported_by_primary
            ),
        ],
    )


def _cfu_call(
    category: ResponseCategory, label: str | None
) -> EnvironmentResponsePhenotype:
    return EnvironmentResponsePhenotype(
        measurement_type=MeasurementType.categorical,
        assay_type=AssayType.other,
        category=category,
        category_label=label,
        n_samples=3,
        sample_unit=SampleUnit.biological_replicate,
        units=m.INDIVIDUAL_UNITS,
        screen_id="Individual Test",
    )


def _record(
    perturbation: Any,
    environment: Environment,
    phenotype: EnvironmentResponsePhenotype,
    reference: EnvironmentResponsePhenotype,
) -> dict[str, Any]:
    experiment = EnvironmentResponseExperiment(
        dataset_name=_NAME,
        genotype=Genotype(perturbations=[perturbation]),
        environment=environment,
        phenotype=phenotype,
    )
    ref = EnvironmentResponseExperimentReference(
        dataset_name=_NAME,
        genome_reference=ReferenceGenome(
            species="Saccharomyces cerevisiae",
            strain="BY4741",
            assembly_set=SGD_S288C_R64,
            assembly_accession=SGD_S288C_R64_GENBANK_ACCESSION,
        ),
        environment_reference=environment,
        phenotype_reference=reference,
    )
    return {"experiment": experiment.model_dump(), "reference": ref.model_dump()}


def _kanmx(orf: str, gene: str) -> KanMxDeletionPerturbation:
    return KanMxDeletionPerturbation(systematic_gene_name=orf, perturbed_gene_name=gene)


def _resistant(perturbation: Any) -> dict[str, Any]:
    return _record(
        perturbation,
        _screen_env(350.0),
        _screen_call(ResponseCategory.resistant, "+"),
        _screen_call(ResponseCategory.no_change, "no longer viable"),
    )


def _sensitive(perturbation: Any) -> dict[str, Any]:
    return _record(
        perturbation,
        _screen_env(100.0),
        _screen_call(ResponseCategory.sensitive, "-"),
        _screen_call(ResponseCategory.no_change, "viable"),
    )


def _stored(dataset: m.EnvChemgenSousa2013bDataset, idx: int) -> dict[str, Any]:
    item = dataset[idx]
    return {"experiment": item["experiment"], "reference": item["reference"]}


# ---- parsing ---------------------------------------------------------------------- #
def test_parse_sheet_returns_every_strain_row_with_its_headings(tmp_path: Path) -> None:
    """Headings are tracked, not stored; whitespace around a cell is stripped (the
    non-breaking space after SET3, the space after YOR276W, the newline in a category
    heading) and inner whitespace is kept (``CAF 20``).
    """
    path = _write_sheet(tmp_path, _SHEET)
    assert m.parse_sheet(str(path)) == _ROWS


def test_a_sheet_without_the_header_row_refuses_naming_the_file(tmp_path: Path) -> None:
    path = _write_sheet(tmp_path, [row for row in _SHEET if row != _HEADER])
    with pytest.raises(RuntimeError) as info:
        m.parse_sheet(str(path))
    assert str(info.value) == (
        "12864_2013_5541_MOESM3_ESM.xlsx: no row reads ('Gene', 'ORF name', "
        "'Screening result', 'Individual Test') in the first sheet"
    )


@pytest.mark.parametrize(
    ("bad_row", "message"),
    [
        (
            ["ACS1", "YAL054C", "++"],
            "12864_2013_5541_MOESM3_ESM.xlsx row 9: not a strain row with a screening "
            "call in ['+', '-']: ('ACS1', 'YAL054C', '++', None)",
        ),
        (
            ["ACS1", "YAL054C"],
            "12864_2013_5541_MOESM3_ESM.xlsx row 9: not a strain row with a screening "
            "call in ['+', '-']: ('ACS1', 'YAL054C', None, None)",
        ),
        (
            [None, "YAL054C", "+"],
            "12864_2013_5541_MOESM3_ESM.xlsx row 9: not a strain row with a screening "
            "call in ['+', '-']: (None, 'YAL054C', '+', None)",
        ),
        (
            ["ACS1", "YAL054C", "+", "?"],
            "12864_2013_5541_MOESM3_ESM.xlsx row 9: individual-test call '?' for "
            "'YAL054C' is not one of ['+', '-']",
        ),
    ],
    ids=["unknown-symbol", "no-call", "no-gene", "unknown-individual"],
)
def test_a_row_that_is_not_a_called_strain_refuses_and_leaves_no_store(
    bad_row: list[str | None], message: str, tmp_path: Path
) -> None:
    """A row the parser cannot place refuses the build with its row number and cells,
    twice in a row: the refusal happens before ``processed/lmdb`` exists, so a retry
    cannot serve an empty store.
    """
    rows = [bad_row if row == ["ACS1", "YAL054C", "+"] else row for row in _SHEET]
    _write_sheet(tmp_path / "raw", rows)
    for _ in range(2):
        with pytest.raises(RuntimeError) as info:
            m.EnvChemgenSousa2013bDataset(root=str(tmp_path))
        assert str(info.value) == message
        assert not (tmp_path / "processed" / "lmdb").exists()
        assert not (tmp_path / "dropped_records.json").exists()


# ---- the stored records ----------------------------------------------------------- #
def test_record_order_is_screen_rows_then_stored_individual_tests(
    built: m.EnvChemgenSousa2013bDataset,
) -> None:
    assert len(built) == 9
    keys = [
        (
            item["experiment"]["genotype"]["perturbations"][0]["systematic_gene_name"],
            item["experiment"]["genotype"]["perturbations"][0]["perturbed_gene_name"],
            item["experiment"]["phenotype"]["screen_id"],
            item["experiment"]["phenotype"]["category_label"],
        )
        for item in (built[i] for i in range(len(built)))
    ]
    assert keys == [
        ("YAL054C", "ACS1", "Screening result", "+"),
        ("YKR029C", "SET3", "Screening result", "+"),
        ("YDR322c-A", "TIM11", "Screening result", "+"),
        ("YOR276W", "CAF 20", "Screening result", "+"),
        ("YOR276W", "CAF20", "Screening result", "+"),
        ("YJL151C", "SNA3", "Screening result", "+"),
        ("YJL151C", "SNA3", "Screening result", "-"),
        ("YLR244C", "MAP1", "Screening result", "-"),
        ("YLR244C", "MAP1", "Individual Test", "-"),
    ]
    assert built.experiment_class is EnvironmentResponseExperiment
    assert built.reference_class is EnvironmentResponseExperimentReference
    assert built.raw_file_names == ["12864_2013_5541_MOESM3_ESM.xlsx"]
    assert m.EnvChemgenSousa2013bDataset.organism.value == "scerevisiae"


def test_a_resistant_call_is_read_at_350_min_against_a_dead_wild_type(
    built: m.EnvChemgenSousa2013bDataset,
) -> None:
    """ACS1: ``+`` -> ``resistant`` at 350/60 h in 400 mM acetic acid, pH 3.0 by HCl,
    microaerobic, temperature a typed gap; the reference is the wild type, ``no longer
    viable``. No number is stored and the replicate design is a typed gap.
    """
    assert _stored(built, 0) == _resistant(_kanmx("YAL054C", "ACS1"))
    phenotype = built[0]["experiment"]["phenotype"]
    assert phenotype["environment_response"] is None
    assert phenotype["n_samples"] is None
    assert built[0]["experiment"]["environment"]["duration_hours"] == 350.0 / 60.0
    assert built[0]["publication"]["doi"] == "10.1186/1471-2164-14-838"


def test_a_sensitive_call_is_read_at_100_min_against_a_viable_wild_type(
    built: m.EnvChemgenSousa2013bDataset,
) -> None:
    assert _stored(built, 6) == _sensitive(_kanmx("YJL151C", "SNA3"))
    assert built[6]["experiment"]["environment"]["duration_hours"] == 100.0 / 60.0


def test_an_orf_spelled_off_the_systematic_form_is_stored_as_printed(
    built: m.EnvChemgenSousa2013bDataset,
) -> None:
    """``YDR322c-A`` is not rewritten to ``YDR322C-A``: it goes on the released leaf."""
    released = ReleasedIdentifierPerturbation(
        systematic_gene_name="YDR322c-A",
        gene_namespace="scerevisiae_s288c_sgd_systematic",
        perturbed_gene_name="TIM11",
        identifier_kind="ORF name, as Additional file 3 lists it",
        released_kind=ReleasedKind.deletion,
        cassette="KanMX",
    )
    assert _stored(built, 2) == _resistant(released)


def test_an_orf_listed_twice_is_two_records(
    built: m.EnvChemgenSousa2013bDataset,
) -> None:
    """YOR276W twice as ``+`` under two gene spellings; YJL151C once ``+``, once ``-``."""
    assert _stored(built, 3) == _resistant(_kanmx("YOR276W", "CAF 20"))
    assert _stored(built, 4) == _resistant(_kanmx("YOR276W", "CAF20"))
    assert _stored(built, 5) == _resistant(_kanmx("YJL151C", "SNA3"))


def test_a_row_printed_again_under_another_heading_is_stored_once(
    tmp_path: Path,
) -> None:
    """The GIS4 / AIM29 layout: AIM29 is printed, cell for cell, under two category
    headings, so its later row is the same call printed again: the first printed row
    is the record and the later row is listed in ``printed_twice`` with the row it
    repeats and both headings. CAF 20 / CAF20 differ in the ``Gene`` cell and stay two
    records. Nothing synthetic is added to any record.
    """
    sheet: list[list[str | None]] = [
        ["Resistant mutants"],
        _HEADER,
        ["Response to stress"],
        ["AIM29", "YKR074W", "+"],
        ["CAF 20", "YOR276W", "+"],
        ["Function unknown"],
        ["AIM29", "YKR074W", "+"],
        ["CAF20", "YOR276W", "+"],
    ]
    _write_sheet(tmp_path / "raw", sheet)
    dataset = m.EnvChemgenSousa2013bDataset(root=str(tmp_path))
    assert len(dataset) == 3
    assert _stored(dataset, 0) == _resistant(_kanmx("YKR074W", "AIM29"))
    assert _stored(dataset, 1) == _resistant(_kanmx("YOR276W", "CAF 20"))
    assert _stored(dataset, 2) == _resistant(_kanmx("YOR276W", "CAF20"))
    ledger = json.loads((tmp_path / "dropped_records.json").read_text())
    assert (
        ledger["n_sheet_rows"],
        ledger["n_released_calls"],
        ledger["n_kept_records"],
        ledger["n_dropped_records"],
        ledger["n_reprinted_calls"],
    ) == (4, 4, 3, 1, 1)
    assert ledger["printed_twice"] == [
        {
            "row": _row(
                7, _RES, "Function unknown", "AIM29", "YKR074W", "+"
            ).model_dump(),
            "repeats_sheet_row": 4,
            "repeats_functional_category": "Response to stress",
            "reason": m.PRINTED_TWICE_REASON,
        }
    ]
    assert [entry["orf"] for entry in ledger["repeated"]] == ["YKR074W", "YOR276W"]


def test_printed_twice_compares_every_call_cell_and_ignores_the_headings() -> None:
    """A row is a reprint only when Gene, ORF name and both calls equal an earlier
    row's; a third printing repeats the FIRST row; the headings never count.
    """
    rows = [
        _row(4, _RES, "Cell cycle", "GIS4", "YML006C", "+"),
        _row(5, _RES, "Transport", "GIS4", "YML006C", "+", "-"),
        _row(6, _SENS, "Transport", "GIS4", "YML006C", "-"),
        _row(7, _RES, "Signal transduction", "GIS4", "YML006C", "+"),
        _row(8, _RES, "Function unknown", "GIS4", "YML006C", "+"),
        _row(9, _RES, "Function unknown", "YML006C", "YML006C", "+"),
    ]
    assert [
        (reprint.row.sheet_row, reprint.repeats_sheet_row)
        for reprint in m.printed_twice(rows)
    ] == [(7, 4), (8, 4)]
    assert m.printed_twice(_ROWS) == []


def test_a_sensitive_individual_test_is_its_own_record_at_the_figure_2_dose(
    built: m.EnvChemgenSousa2013bDataset,
) -> None:
    """MAP1's ``-`` individual test: 100 mM, 100 min, 30 C, aerobic, n = 3; the screen
    record of the same strain stays beside it.
    """
    assert _stored(built, 7) == _sensitive(_kanmx("YLR244C", "MAP1"))
    assert _stored(built, 8) == _record(
        _kanmx("YLR244C", "MAP1"),
        _cfu_env(),
        _cfu_call(ResponseCategory.sensitive, "-"),
        _cfu_call(ResponseCategory.no_change, None),
    )


def test_the_ledger_accounts_for_every_released_call(
    built: m.EnvChemgenSousa2013bDataset, tmp_path: Path
) -> None:
    """10 released calls = 9 stored + 1 held out; the held-out call and both repeated
    ORFs are listed with their rows, and the two figure captions are quoted.
    """
    ledger = json.loads((tmp_path / "dropped_records.json").read_text())
    quotes = ledger.pop("held_out_quotes")
    assert ledger == {
        "dataset": _NAME,
        "rule": m.RETENTION_RULE,
        "n_sheet_rows": 8,
        "n_screening_calls": 8,
        "n_individual_test_calls": 2,
        "n_released_calls": 10,
        "n_screening_records": 8,
        "n_individual_test_records": 1,
        "n_kept_records": 9,
        "n_held_out_calls": 1,
        "n_dropped_records": 0,
        "n_reprinted_calls": 0,
        "n_under_systematic_name": 7,
        "n_under_released_identifier": 1,
        "held_out": [
            {
                "row": _ROWS[1].model_dump(),
                "column": "Individual Test",
                "call": "+",
                "reason": m.HOLD_OUT_REASON,
            }
        ],
        "repeated": [
            {"orf": "YOR276W", "rows": [_ROWS[3].model_dump(), _ROWS[4].model_dump()]},
            {"orf": "YJL151C", "rows": [_ROWS[5].model_dump(), _ROWS[6].model_dump()]},
        ],
        "printed_twice": [],
    }
    assert [q["value"] for q in quotes] == [
        {"acetic_acid_mM": 100.0, "minutes": 100.0, "n_samples": 3},
        {"acetic_acid_mM": 120.0, "minutes": 120.0, "n_strains": 8},
    ]


def test_a_store_that_does_not_account_for_every_call_refuses(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _write_sheet(tmp_path / "raw", _SHEET)
    full = m.EnvChemgenSousa2013bDataset._records
    monkeypatch.setattr(
        m.EnvChemgenSousa2013bDataset,
        "_records",
        lambda self, rows: full(self, rows)[:-1],
    )
    with pytest.raises(RuntimeError) as info:
        m.EnvChemgenSousa2013bDataset(root=str(tmp_path))
    assert str(info.value) == (
        "10 released calls != 8 stored + 1 held out + 0 on reprinted rows"
    )
    assert not (tmp_path / "processed" / "lmdb").exists()


def test_inline_construction_hooks_are_inert() -> None:
    dataset = m.EnvChemgenSousa2013bDataset.__new__(m.EnvChemgenSousa2013bDataset)
    frame = object()
    assert dataset.preprocess_raw(frame) is frame
    with pytest.raises(NotImplementedError):
        dataset.create_experiment()


def test_main_builds_under_data_root_and_prints_length_and_first_record(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    roots: list[str] = []

    class Fake:
        def __init__(self, root: str) -> None:
            roots.append(root)

        def __len__(self) -> int:
            return 2

        def __getitem__(self, idx: int) -> str:
            return f"record {idx}"

    monkeypatch.setattr("dotenv.load_dotenv", lambda: None)
    monkeypatch.setenv("DATA_ROOT", str(tmp_path))
    monkeypatch.setattr(m, "EnvChemgenSousa2013bDataset", Fake)
    m.main()
    assert roots == [str(tmp_path / "data/torchcell/env_chemgen_sousa2013b")]
    assert capsys.readouterr().out == "len = 2\nrecord 0\n"


# ---- download and the raw mirror -------------------------------------------------- #
_PAYLOAD = b"additional file 3"


class _Response:
    def __enter__(self) -> _Response:
        return self

    def __exit__(self, *exc: object) -> None:
        return None

    def read(self) -> bytes:
        return _PAYLOAD


def _unbuilt(root: Path) -> m.EnvChemgenSousa2013bDataset:
    dataset = m.EnvChemgenSousa2013bDataset.__new__(m.EnvChemgenSousa2013bDataset)
    dataset.root = str(root)
    return dataset


def test_download_takes_the_mirror_then_the_pmc_object_and_keeps_a_present_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With ``si/si3.xlsx`` in the mirror it is copied and no request is made; without
    it the PMC open-access object is fetched with a 180 s timeout; a file already in
    ``raw/`` is left alone. Each path verifies against the module pin.
    """
    monkeypatch.setattr(m, "XLSX_SHA256", hashlib.sha256(_PAYLOAD).hexdigest())
    data_root = tmp_path / "data_root"
    monkeypatch.setenv("DATA_ROOT", str(data_root))
    assert m.raw_mirror_dir() == str(
        data_root / "torchcell-raw" / "sousaGenomewideIdentificationGenes2013"
    )
    assert m.raw_mirror_dir("/x") == (
        "/x/torchcell-raw/sousaGenomewideIdentificationGenes2013"
    )
    calls: list[tuple[str, int]] = []

    def urlopen(url: str, timeout: int) -> _Response:
        calls.append((url, timeout))
        return _Response()

    monkeypatch.setattr("urllib.request.urlopen", urlopen)

    fetched = tmp_path / "fetched"
    _unbuilt(fetched).download()
    assert calls == [
        (
            "https://pmc-oa-opendata.s3.amazonaws.com/PMC4046756.1/"
            "12864_2013_5541_MOESM3_ESM.xlsx",
            180,
        )
    ]
    assert (fetched / "raw" / m.XLSX_FILENAME).read_bytes() == _PAYLOAD

    mirror = data_root / "torchcell-raw" / m.CITATION_KEY / "si" / "si3.xlsx"
    mirror.parent.mkdir(parents=True)
    mirror.write_bytes(_PAYLOAD)
    copied = tmp_path / "copied"
    _unbuilt(copied).download()
    assert (copied / "raw" / m.XLSX_FILENAME).read_bytes() == _PAYLOAD

    present = tmp_path / "present"
    (present / "raw").mkdir(parents=True)
    (present / "raw" / m.XLSX_FILENAME).write_bytes(b"already here")
    _unbuilt(present).download()
    assert (present / "raw" / m.XLSX_FILENAME).read_bytes() == b"already here"
    assert len(calls) == 1


def test_download_refuses_a_mirror_file_off_the_pin(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("DATA_ROOT", str(tmp_path / "data_root"))
    mirror = tmp_path / "data_root" / m.RAW_MIRROR_REL / m.XLSX_RAW_RELPATH
    mirror.parent.mkdir(parents=True)
    mirror.write_bytes(_PAYLOAD)
    with pytest.raises(RawSha256MismatchError):
        _unbuilt(tmp_path / "ds").download()
    assert list((tmp_path / "ds" / "raw").iterdir()) == []


def test_a_raw_file_off_the_pin_is_refused_at_build_time(
    off_pin_raw: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With the sheet already in ``raw/`` PyG skips ``download()``, so ``process()``
    verifies it against the pin before a row is read; no store is written.
    """
    monkeypatch.delenv("TC_DATA_URL", raising=False)
    staged = off_pin_raw(m, [m.XLSX_FILENAME])
    raw = staged.root / "raw" / m.XLSX_FILENAME
    with pytest.raises(RawSha256MismatchError) as info:
        m.EnvChemgenSousa2013bDataset(root=str(staged.root))
    assert str(info.value) == (
        f"sha256 mismatch for {raw}: expected "
        "3ae3ddc24cc7a11d5c35eeb40933a5263a7f097cc47a55322abc58bbd88a6f16, "
        f"observed {staged.observed}"
    )
    assert list((staged.root / "processed").iterdir()) == []
    assert not (staged.root / "dropped_records.json").exists()


# ---- the pinned release ----------------------------------------------------------- #
def _data_root() -> Path:
    data_root = os.environ.get("DATA_ROOT")
    if data_root is None:
        pytest.skip("DATA_ROOT is not set")
    return Path(data_root)


@pytest.mark.data
def test_every_quote_is_verbatim_in_its_pinned_mirror_file() -> None:
    """Each ``SourcedValue`` quote is a substring of the file its sha256 pins."""
    library = _data_root() / "torchcell-library" / m.CITATION_KEY
    paper = library / "paper.md"
    docx = library / "si" / "si2.docx"
    if not paper.is_file() or not docx.is_file():
        pytest.skip(f"{library} is not mirrored")
    assert hashlib.sha256(paper.read_bytes()).hexdigest() == m._PAPER_MD_SHA256
    assert hashlib.sha256(docx.read_bytes()).hexdigest() == m._SI2_DOCX_SHA256
    text = paper.read_text(encoding="utf-8")
    xml = zipfile.ZipFile(docx).read("word/document.xml").decode("utf-8")
    runs = "".join(re.findall(r"<w:t[^>]*>([^<]*)</w:t>", xml))
    sourced = {
        name: value
        for name, value in vars(m).items()
        if isinstance(value, SourcedValue)
    }
    assert sorted(sourced) == [
        "_BACKGROUND",
        "_CALL_RULE",
        "_CFU_CONDITIONS",
        "_CFU_FIGURE_2",
        "_CFU_FIGURE_S2C",
        "_CLUSTERING",
        "_HIT_COUNTS",
        "_MEDIUM",
        "_SCREEN_AEROBICITY",
        "_SCREEN_READOUT",
        "_SCREEN_TREATMENT",
    ]
    for name, value in sourced.items():
        assert value.provenance is not None
        source = runs if value.provenance.source_uri == "si/si2.docx" else text
        assert value.quote in source, name


@pytest.mark.data
def test_the_pinned_release_builds_2587_records_and_holds_out_32(
    tmp_path: Path,
) -> None:
    """Additional file 3 from the raw mirror: 2,583 strain rows (2,170 ``+``, 413
    ``-``) and 38 individual-test calls (32 ``+``, 6 ``-``) = 2,621 released calls;
    sheet rows 1444 and 1711 reprint rows 422 and 1420 and are stored once, so
    2,581 + 6 = 2,587 records stored, 32 held out, 2 reprinted rows not stored twice.
    """
    mirror = _data_root() / m.RAW_MIRROR_REL / m.XLSX_RAW_RELPATH
    if not mirror.is_file():
        pytest.skip(f"{mirror} is not mirrored")
    dataset = m.EnvChemgenSousa2013bDataset(root=str(tmp_path))
    assert len(dataset) == 2587
    items = [dataset[i]["experiment"] for i in range(len(dataset))]

    def key(item: dict[str, Any]) -> tuple[str, str, str, str, str]:
        perturbation = item["genotype"]["perturbations"][0]
        return (
            perturbation["perturbation_type"],
            perturbation["systematic_gene_name"],
            perturbation["perturbed_gene_name"],
            item["phenotype"]["screen_id"],
            item["phenotype"]["category_label"],
        )

    keys = [key(item) for item in items]
    counts: dict[tuple[str, str], int] = {}
    for _, _, _, column, label in keys:
        counts[(column, label)] = counts.get((column, label), 0) + 1
    assert counts == {
        ("Screening result", "+"): 2168,
        ("Screening result", "-"): 413,
        ("Individual Test", "-"): 6,
    }
    assert keys[0] == ("kanmx_deletion", "YAL054C", "ACS1", "Screening result", "+")
    assert keys[2580] == (
        "kanmx_deletion",
        "YPR099C",
        "YPR099C",
        "Screening result",
        "-",
    )
    # Sheet row 182 prints GLC3's ORF as 'YL011W'; row 1862 prints gene 'YDL177c'
    # beside ORF 'YDL178'. Both are stored as printed.
    assert ("released_identifier", "YL011W", "GLC3", "Screening result", "+") in keys
    assert ("released_identifier", "YDL178", "YDL177c", "Screening result", "+") in keys
    assert keys[2581:] == [
        ("kanmx_deletion", "YLR244C", "MAP1", "Individual Test", "-"),
        ("kanmx_deletion", "YDL021W", "GPM2", "Individual Test", "-"),
        ("kanmx_deletion", "YGR089W", "NNF2", "Individual Test", "-"),
        ("released_identifier", "YHR091c", "MSR1", "Individual Test", "-"),
        ("kanmx_deletion", "YJR122W", "IBA57", "Individual Test", "-"),
        ("kanmx_deletion", "YKR099W", "BAS1", "Individual Test", "-"),
    ]
    assert items[0] == _resistant(_kanmx("YAL054C", "ACS1"))["experiment"]
    assert items[2580] == _sensitive(_kanmx("YPR099C", "YPR099C"))["experiment"]

    ledger = json.loads((tmp_path / "dropped_records.json").read_text())
    assert {k: v for k, v in ledger.items() if k.startswith("n_")} == {
        "n_sheet_rows": 2583,
        "n_screening_calls": 2583,
        "n_individual_test_calls": 38,
        "n_released_calls": 2621,
        "n_screening_records": 2581,
        "n_individual_test_records": 6,
        "n_kept_records": 2587,
        "n_held_out_calls": 32,
        "n_dropped_records": 2,
        "n_reprinted_calls": 2,
        "n_under_systematic_name": 2505,
        "n_under_released_identifier": 76,
    }
    assert [entry["row"]["orf"] for entry in ledger["held_out"]][:3] == [
        "YKR029C",
        "YDR022C",
        "YLR174W",
    ]
    assert {entry["call"] for entry in ledger["held_out"]} == {"+"}
    assert [
        (entry["orf"], [row["sheet_row"] for row in entry["rows"]])
        for entry in ledger["repeated"]
    ] == [
        ("YOR276W", [390, 1587]),
        ("YML006C", [422, 1444]),
        ("YNL200C", [447, 514]),
        ("YJL151C", [651, 2604]),
        ("YMR282C", [846, 2412]),
        ("YKR074W", [1420, 1711]),
        ("YHR126C", [1715, 2006]),
        ("YMR124W", [1733, 2120]),
        ("YGL168W", [1743, 1961]),
        ("YDR475C", [1756, 1912]),
        ("YDR348C", [1773, 1901]),
        ("YDR294C", [2252, 2520]),
    ]
    assert [
        (
            entry["row"]["sheet_row"],
            entry["row"]["orf"],
            entry["row"]["gene"],
            entry["row"]["screening_result"],
            entry["row"]["functional_category"],
            entry["repeats_sheet_row"],
            entry["repeats_functional_category"],
        )
        for entry in ledger["printed_twice"]
    ] == [
        (
            1444,
            "YML006C",
            "GIS4",
            "+",
            "Signal transduction",
            422,
            "Chromatin remodelling, nucleic acid metabolism and transcription",
        ),
        (1711, "YKR074W", "AIM29", "+", "Function unknown", 1420, "Response to stress"),
    ]
    assert {entry["reason"] for entry in ledger["printed_twice"]} == {
        m.PRINTED_TWICE_REASON
    }


@pytest.mark.data
def test_the_pinned_release_stores_each_reprinted_call_once(tmp_path: Path) -> None:
    """Measured the way the rebuild preflight measures it (``walk_store``): 2,587
    records, 2,587 distinct experiment dumps, no content-id collision. YML006C and
    YKR074W are each stored once, as their first printed row (keys 399 and 1375).
    """
    from torchcell.provenance.build_manifest import walk_store

    mirror = _data_root() / m.RAW_MIRROR_REL / m.XLSX_RAW_RELPATH
    if not mirror.is_file():
        pytest.skip(f"{mirror} is not mirrored")
    dataset = m.EnvChemgenSousa2013bDataset(root=str(tmp_path))
    collisions = walk_store(tmp_path).content_id_collisions
    assert (
        collisions.n_records,
        collisions.n_distinct,
        collisions.n_groups,
        collisions.n_records_lost,
        collisions.example_groups,
    ) == (2587, 2587, 0, 0, [])
    orfs = [
        dataset[i]["experiment"]["genotype"]["perturbations"][0]["systematic_gene_name"]
        for i in range(len(dataset))
    ]
    assert [i for i, orf in enumerate(orfs) if orf == "YML006C"] == [399]
    assert [i for i, orf in enumerate(orfs) if orf == "YKR074W"] == [1375]
    assert (
        dataset[399]["experiment"]
        == _resistant(_kanmx("YML006C", "GIS4"))["experiment"]
    )
    assert (
        dataset[1375]["experiment"]
        == _resistant(_kanmx("YKR074W", "AIM29"))["experiment"]
    )


@pytest.mark.data
def test_the_two_pairs_are_equal_in_every_released_column() -> None:
    """The pinned sheet's own cells, which is where the verdict comes from.

    ``Folha3`` is empty, so every row is on ``Folha2`` (42 columns, ``A1:AP2682``).
    Sheet rows 422 / 1444 (GIS4, YML006C) and 1420 / 1711 (AIM29, YKR074W) are equal
    in all 42 columns, and they are the only strain rows equal in every column. Each
    pair differs only in the category heading above it (the authors' clustering,
    "without repetitions") and in the alignment of A1420; no merged range, comment or
    hyperlink touches the four rows.
    """
    path = _data_root() / m.RAW_MIRROR_REL / m.XLSX_RAW_RELPATH
    if not path.is_file():
        pytest.skip(f"{path} is not mirrored")
    workbook = openpyxl.load_workbook(path)
    assert workbook.sheetnames == ["Folha2", "Folha3"]
    empty = workbook["Folha3"]
    assert (empty.dimensions, empty["A1"].value) == ("A1:A1", None)
    sheet = workbook["Folha2"]
    assert sheet.dimensions == "A1:AP2682"
    cells = list(sheet.iter_rows(values_only=True))
    assert {len(row) for row in cells} == {42}

    strain_rows = m.parse_sheet(str(path))
    by_cells: dict[tuple[Any, ...], list[int]] = {}
    for row in strain_rows:
        by_cells.setdefault(cells[row.sheet_row - 1], []).append(row.sheet_row)
    identical = sorted(rows for rows in by_cells.values() if len(rows) > 1)
    assert identical == [[422, 1444], [1420, 1711]]
    assert cells[421][:4] == ("GIS4", "YML006C", "+", None)
    assert cells[1419][:4] == ("AIM29", "YKR074W", "+", None)
    assert all(value is None for value in cells[421][4:] + cells[1419][4:])

    category = {row.sheet_row: row.functional_category for row in strain_rows}
    assert (category[422], category[1444]) == (
        "Chromatin remodelling, nucleic acid metabolism and transcription",
        "Signal transduction",
    )
    assert (category[1420], category[1711]) == (
        "Response to stress",
        "Function unknown",
    )

    four = (422, 1444, 1420, 1711)
    assert not [
        merged
        for merged in sheet.merged_cells.ranges
        if any(merged.min_row <= number <= merged.max_row for number in four)
    ]
    for number in four:
        for cell in sheet[number]:
            assert cell.comment is None and cell.hyperlink is None
    assert sheet["A1420"].alignment.horizontal == "left"
    assert sheet["A1711"].alignment.horizontal is None
