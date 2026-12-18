# tests/torchcell/verification/test_sharifpoor2012_gene_interaction.py
# [[tests.torchcell.verification.test_sharifpoor2012_gene_interaction]]
# https://github.com/Mjvolk3/torchcell/tree/main/tests/torchcell/verification/test_sharifpoor2012_gene_interaction.py
"""The gene-interaction verifier options the Sharifpoor 2012 stores need.

Three things the Costanzo and Kuzmin stores never exercised:

- a release read from one named sheet of a workbook that prints a title block above
  its header and, on some rows, a citation where a value would be
  (``interaction_values_from_sheet``);
- a release that prints a pair on more than one row with no replicate identity
  (``released_repeated_rows``): the store must hold exactly that many repeats;
- a release of aggravating scores only (``one_sided``).

The registry entries are pinned against the loader's own constants, and
``run_gene_interaction`` is run over a two-record store with no companion.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import openpyxl
import pytest

import torchcell.datasets.scerevisiae.sharifpoor2012 as loader
from tests.torchcell.verification.test_gene_interaction import (
    PAIRS,
    _record,
    _released,
    _result,
    _verify,
)
from tests.torchcell.verification.test_runners import (
    GENES,
    PROV,
    _interaction_record,
    _read_report,
    _root,
    _sha256,
    _stub_genome,
    _stub_sgd,
    _write_lmdb,
)
from tests.torchcell.verification.test_runners import _names as _report_names
from tests.torchcell.verification.test_runners import _result as _report_result
from torchcell.verification import runners
from torchcell.verification.released import ReleasedFile, interaction_values_from_sheet

HEADER = ("Kinase (ORF)", "SDL (ORF)", "score", "p")
NO_VALUE = "Sopko et al, 2006"


def _workbook(path: Path, rows: list[tuple[Any, ...]], sheet: str = "Table") -> None:
    workbook = openpyxl.Workbook()
    worksheet = workbook.active
    assert worksheet is not None
    worksheet.title = sheet
    for row in rows:
        worksheet.append(row)
    workbook.save(path)


def _sheet_values(tmp_path: Path, rows: list[tuple[Any, ...]], **kwargs: Any) -> Any:
    _workbook(tmp_path / "si.xlsx", rows)
    arguments: dict[str, Any] = {
        "sheet": "Table",
        "header": HEADER,
        "score_column": "score",
        "p_value_column": "p",
    }
    arguments.update(kwargs)
    return interaction_values_from_sheet(
        str(tmp_path), ReleasedFile(name="si.xlsx", sha256="0" * 64), **arguments
    )


def test_sheet_reader_starts_under_the_header_and_skips_blank_rows(
    tmp_path: Path,
) -> None:
    values = _sheet_values(
        tmp_path,
        [
            ("Table S3. A title above the table",),
            HEADER,
            ("YAL001C", "YBR085W", -0.3, 0.01),
            (None, None, None, None),
            ("YAL001C", "YJR155W", 1, 0.5),
        ],
    )
    assert values.scores.tolist() == [-0.3, 1.0]
    assert values.p_values.tolist() == [0.01, 0.5]


def test_sheet_reader_leaves_out_no_value_rows_and_reads_no_p_value_column(
    tmp_path: Path,
) -> None:
    values = _sheet_values(
        tmp_path,
        [
            HEADER,
            ("YAL001C", "YBR085W", -0.3, "High"),
            ("YAL001C", "YJR155W", NO_VALUE, NO_VALUE),
        ],
        p_value_column=None,
        no_value_cells=(NO_VALUE,),
    )
    assert values.scores.tolist() == [-0.3]
    assert math.isnan(values.p_values[0]) and values.n_rows == 1


def test_sheet_reader_skips_a_row_repeating_an_earlier_one(tmp_path: Path) -> None:
    rows: list[tuple[Any, ...]] = [
        HEADER,
        ("YDL101C", "YJL095W", 0.098, 0.00414, "Q"),
        ("YDL101C", "YBR274W", -0.462, 1.18e-24, "Q"),
        ("YDL101C", "YJL095W", 0.098, 0.00414, "QA"),
        ("YDL101C", "YBR274W", -0.4624, 1.1816e-24, "A"),
    ]
    # a cell after the header (the block flag) does not make a row distinct
    values = _sheet_values(tmp_path, rows, skip_repeated_rows=True)
    assert values.scores.tolist() == [0.098, -0.462, -0.4624]
    assert values.p_values.tolist() == [0.00414, 1.18e-24, 1.1816e-24]
    assert _sheet_values(tmp_path, rows).n_rows == 4


def test_sheet_reader_refuses_other_text_scores_and_a_missing_header(
    tmp_path: Path,
) -> None:
    with pytest.raises(ValueError, match="score cell is not a number: 'n/a'"):
        _sheet_values(tmp_path, [HEADER, ("YAL001C", "YBR085W", "n/a", 0.1)])
    with pytest.raises(ValueError, match="expected one header row .* found 0"):
        _sheet_values(tmp_path, [("YAL001C", "YBR085W", -0.3, 0.1)])
    with pytest.raises(ValueError, match="score cell is not a number: True"):
        _sheet_values(tmp_path, [HEADER, ("YAL001C", "YBR085W", True, 0.1)])


def test_released_repeats_must_equal_the_stored_repeats() -> None:
    twice = [_record(PAIRS[0], -0.2, 0.01), _record(PAIRS[0], -0.1, 0.02)]
    released = _released([-0.2, -0.1], [0.01, 0.02])
    report = _verify(twice, released=released, released_repeated_rows=1)
    unique = _result(report, "pair_uniqueness")
    assert unique.passed is True
    assert unique.message == (
        "1 (strain, environment) pairs appear in multiple records, 1 records beyond "
        "the first of a pair against 1 repeated rows in the release"
    )
    assert unique.details == {
        "n_pairs": 1,
        "n_duplicated": 1,
        "n_extra_records": 1,
        "n_released_repeated_rows": 1,
    }
    # a store that lost the repeat, or gained one, fails
    assert (
        _result(
            _verify(twice, released=released, released_repeated_rows=2),
            "pair_uniqueness",
        ).passed
        is False
    )
    single = [_record(PAIRS[0], -0.2, 0.01)]
    lost = _verify(single, released=_released([-0.2], [0.01]), released_repeated_rows=1)
    assert _result(lost, "pair_uniqueness").passed is False


def test_one_sided_release_requires_negative_scores_and_no_positive_one() -> None:
    negative = [_record(PAIRS[0], -0.2, 0.01), _record(PAIRS[1], -0.4, 0.02)]
    released = _released([-0.2, -0.4], [0.01, 0.02])
    assert (
        _result(_verify(negative, released=released), "signed_unclamped").passed
        is False
    )
    sign = _result(
        _verify(negative, released=released, one_sided=True), "signed_unclamped"
    )
    assert sign.passed is True
    assert sign.message == (
        "2 aggravating and 0 alleviating scores, 0 at exactly zero (the release holds "
        "aggravating scores only)"
    )
    assert sign.details == {
        "n_negative": 2,
        "n_positive": 0,
        "n_zero": 0,
        "one_sided": True,
    }
    mixed = [_record(PAIRS[0], -0.2, 0.01), _record(PAIRS[1], 0.4, 0.02)]
    report = _verify(
        mixed, released=_released([-0.2, 0.4], [0.01, 0.02]), one_sided=True
    )
    assert _result(report, "signed_unclamped").passed is False


def test_registry_entries_are_the_loaders_own_sheets_headers_and_pins() -> None:
    entries = {
        "sdl_sharifpoor2012": (loader.SHEET_SDL, loader.SDL_HEADER, 4, 5),
        "sdl_spot_assay_sharifpoor2012": (
            loader.SHEET_SPOT,
            loader.SPOT_HEADER,
            4,
            None,
        ),
        "dmi_sharifpoor2012": (loader.SHEET_SGA, loader.SGA_HEADER, 4, 5),
    }
    for name, (sheet, header, score_at, p_at) in entries.items():
        spec = runners.GENE_INTERACTION_DATASETS[name]
        assert spec["root"] == f"data/torchcell/{name}"
        assert (spec["order"], spec["companion"]) == (2, None)
        assert spec["released_files"] == [
            ReleasedFile(name=loader.XLSX_NAME, sha256=loader.XLSX_SHA256)
        ]
        assert spec["provenance"].sha256 == loader.XLSX_SHA256
        assert spec["provenance"].citation_key == loader.CITATION_KEY
        assert spec["sheet"]["sheet"] == sheet
        assert spec["sheet"]["header"] == header
        assert spec["sheet"]["score_column"] == header[score_at]
        assert spec["sheet"]["p_value_column"] == (
            None if p_at is None else header[p_at]
        )
        for quote in spec["quotes"]:
            assert quote.provenance.source_uri == loader.PAPER_MD
            assert quote.provenance.sha256 == loader.PAPER_MD_SHA256
            assert quote.provenance.citation_key == loader.CITATION_KEY
    spot = runners.GENE_INTERACTION_DATASETS["sdl_spot_assay_sharifpoor2012"]
    assert spot["sheet"]["no_value_cells"] == (loader.SPOT_NO_VALUE_CELL,)
    assert {
        name: (
            runners.GENE_INTERACTION_DATASETS[name].get("released_repeated_rows", 0),
            runners.GENE_INTERACTION_DATASETS[name].get("one_sided", False),
        )
        for name in entries
    } == {
        "sdl_sharifpoor2012": (0, True),
        "sdl_spot_assay_sharifpoor2012": (2, True),
        "dmi_sharifpoor2012": (11, False),
    }
    quoted = {
        quote.quote
        for name in entries
        for quote in runners.GENE_INTERACTION_DATASETS[name]["quotes"]
    }
    assert quoted == {
        loader.SOURCED_VALUES[key].quote
        for key in ("sdl_cutoff", "sdl_n_samples", "spot_quantification", "sga_sources")
    }


def test_run_gene_interaction_reads_a_sheet_and_needs_no_companion(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = _root(tmp_path, "sdl")
    _write_lmdb(
        root,
        [
            _interaction_record([GENES[0], GENES[1]], -0.2, 0.01),
            _interaction_record([GENES[0], GENES[2]], -0.5, 0.03),
        ],
    )
    raw = root / "raw"
    raw.mkdir()
    _workbook(
        raw / "si.xlsx",
        [
            ("a title",),
            HEADER,
            (GENES[0], GENES[1], -0.2, 0.01),
            (GENES[0], GENES[2], -0.5, 0.03),
        ],
    )
    _stub_sgd(monkeypatch, set(GENES))
    _stub_genome(monkeypatch)
    spec = {
        "root": "data/torchcell/sdl",
        "expected_count": 2,
        "order": 2,
        "released_files": [
            ReleasedFile(name="si.xlsx", sha256=_sha256(raw / "si.xlsx"))
        ],
        "sheet": {
            "sheet": "Table",
            "header": HEADER,
            "score_column": "score",
            "p_value_column": "p",
        },
        "selection": "every row",
        "companion": None,
        "one_sided": True,
        "quotes": [],
        "provenance": PROV,
    }
    monkeypatch.setattr(runners, "GENE_INTERACTION_DATASETS", {"sdl": spec})
    assert runners.run_gene_interaction(str(tmp_path)) is True
    report = _read_report(root)
    assert _report_result(report, "released_values")["details"]["n_released"] == 2
    assert _report_result(report, "signed_unclamped")["passed"] is True
    assert "fitness_companion_containment" not in _report_names(report)

    spec["one_sided"] = False
    assert runners.run_gene_interaction(str(tmp_path)) is False
    failed = [r["name"] for r in _read_report(root)["results"] if not r["passed"]]
    assert failed == ["signed_unclamped"]
