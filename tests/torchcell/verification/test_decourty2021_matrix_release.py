# tests/torchcell/verification/test_decourty2021_matrix_release.py
# [[tests.torchcell.verification.test_decourty2021_matrix_release]]
# https://github.com/Mjvolk3/torchcell/tree/main/tests/torchcell/verification/test_decourty2021_matrix_release.py
"""The zipped-matrix release reader and the gene-interaction runner's use of it.

Decourty 2021 releases a (target x screen) matrix per workbook inside one zip, with no
p-value and no companion fitness table. These tests build a three-row workbook, read it
back cell by cell, and run ``run_gene_interaction`` over an entry with a ``matrix`` and
``companion`` None to pin what the runner hands the family verifier.
"""

from __future__ import annotations

import hashlib
import io
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from torchcell.verification import runners
from torchcell.verification.released import (
    ReleasedFile,
    interaction_values_from_zipped_matrix,
)
from torchcell.verification.report import Provenance

ZIP_NAME = "release.zip"
MEMBER = "S3_Table.xlsx"
SHEET = "raw_results"


def _write_release(raw: Path, cells: list[list[Any]]) -> ReleasedFile:
    """A zip holding one workbook: 2 annotation columns, then 2 screen columns."""
    frame = pd.DataFrame(cells, columns=["Name", "Gene", "A_DEL_mean", "B_DEL_mean"])
    payload = io.BytesIO()
    with pd.ExcelWriter(payload, engine="openpyxl") as writer:
        frame.to_excel(writer, sheet_name=SHEET, index=False)
    raw.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(raw / ZIP_NAME, "w") as container:
        container.writestr(MEMBER, payload.getvalue())
    digest = hashlib.sha256((raw / ZIP_NAME).read_bytes()).hexdigest()
    return ReleasedFile(name=ZIP_NAME, sha256=digest)


def _read(raw: Path, released: ReleasedFile) -> Any:
    return interaction_values_from_zipped_matrix(
        str(raw),
        released,
        member=MEMBER,
        sheet=SHEET,
        n_annotation_columns=2,
        missing_marker="NA",
    )


def test_matrix_reader_returns_every_numeric_cell_and_no_p_value(
    tmp_path: Path,
) -> None:
    """Six cells, two of them ``NA``: four scores in row order (an integer cell is a
    score too), the annotation columns are not read, and every p-value is NaN.
    """
    released = _write_release(
        tmp_path,
        [
            ["YAL001C", "TFC3", -1.5, "NA"],
            ["YAL002W", "VPS8", 2, 0.25],
            ["YAL003W", "EFB1", "NA", -0.125],
        ],
    )
    values = _read(tmp_path, released)
    assert values.scores.tolist() == [-1.5, 2.0, 0.25, -0.125]
    assert values.n_rows == 4
    assert np.isnan(values.p_values).all()
    assert values.p_values.shape == (4,)


@pytest.mark.parametrize(
    ("cell", "message"),
    [
        ("n/a", "holds the non-numeric cell 'n/a', which is not the missing marker"),
        (True, "holds the unreadable cell True"),
    ],
    ids=["other-string", "boolean"],
)
def test_matrix_reader_refuses_a_cell_it_cannot_name(
    tmp_path: Path, cell: Any, message: str
) -> None:
    released = _write_release(tmp_path, [["YAL001C", "TFC3", cell, 0.5]])
    with pytest.raises(ValueError, match=message):
        _read(tmp_path, released)


def _spec(released: ReleasedFile) -> dict[str, Any]:
    return {
        "root": "data/torchcell/dmi",
        "expected_count": 4,
        "order": 2,
        "released_files": [released],
        "matrix": {
            "member": MEMBER,
            "sheet": SHEET,
            "n_annotation_columns": 2,
            "missing_marker": "NA",
        },
        "selection": "every numeric cell",
        "companion": None,
        "quotes": [],
        "provenance": Provenance(source_uri="x", citation_key="k"),
    }


class _Report:
    passed = True

    def summary(self) -> str:
        return "ok"


def _stub_runner(monkeypatch: pytest.MonkeyPatch, seen: dict[str, Any]) -> None:
    host = runners._Host(
        universe={"YAL001C"}, label="stub", resolve_gene_name=lambda name: name
    )
    monkeypatch.setattr(runners, "_first_genome_reference", lambda root: {})
    monkeypatch.setattr(runners, "_reference_assembly_set", lambda reference: "set")
    monkeypatch.setattr(runners, "_host_for_dataset", lambda *args: host)
    monkeypatch.setattr(runners, "stream_records", lambda root: iter(()))
    monkeypatch.setattr(runners, "_write_report", lambda report, out: "report.json")

    def companion(root: str) -> set[bytes]:
        raise AssertionError("an entry with no companion reads no fitness store")

    def verify(records: Any, **kwargs: Any) -> _Report:
        seen.update(kwargs)
        return _Report()

    monkeypatch.setattr(runners, "companion_pair_keys", companion)
    monkeypatch.setattr(runners, "verify_gene_interaction_dataset", verify)


def test_runner_reads_the_matrix_and_omits_the_companion(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The runner hands the verifier the matrix's numeric cells as the release, no
    companion keys and no companion name, and the entry's own count and order.
    """
    raw = tmp_path / "data/torchcell/dmi/raw"
    released = _write_release(
        raw, [["YAL001C", "TFC3", -1.5, "NA"], ["YAL002W", "VPS8", 2, 0.25]]
    )
    seen: dict[str, Any] = {}
    _stub_runner(monkeypatch, seen)
    monkeypatch.setattr(runners, "GENE_INTERACTION_DATASETS", {"dmi": _spec(released)})
    assert runners.run_gene_interaction(str(tmp_path)) is True
    assert seen["released"].values.scores.tolist() == [-1.5, 2.0, 0.25]
    assert seen["released"].drift == {}
    assert seen["released"].files == [ZIP_NAME]
    assert (seen["companion_keys"], seen["companion_name"]) == (None, None)
    assert (seen["expected_count"], seen["order"]) == (4, 2)


def test_runner_does_not_read_a_drifted_matrix(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    raw = tmp_path / "data/torchcell/dmi/raw"
    released = _write_release(raw, [["YAL001C", "TFC3", -1.5, 0.5]])
    spec = _spec(ReleasedFile(name=ZIP_NAME, sha256="0" * 64))
    seen: dict[str, Any] = {}
    _stub_runner(monkeypatch, seen)
    monkeypatch.setattr(runners, "GENE_INTERACTION_DATASETS", {"dmi": spec})
    assert runners.run_gene_interaction(str(tmp_path)) is True
    assert seen["released"].values is None
    assert seen["released"].drift == {ZIP_NAME: released.sha256}


def test_the_two_decourty_entries_pin_their_own_table() -> None:
    """Each store re-reads its own worksheet of the one pinned zip, counts the
    release's 730,139 numeric cells, and names no companion fitness store.
    """
    entries = {
        name: runners.GENE_INTERACTION_DATASETS[name]
        for name in ("dmi_decourty2021", "dmi_pleiotropy_corrected_decourty2021")
    }
    assert {
        name: (spec["matrix"]["member"], spec["matrix"]["sheet"])
        for name, spec in entries.items()
    } == {
        "dmi_decourty2021": ("S3_Table.xlsx", "raw_results"),
        "dmi_pleiotropy_corrected_decourty2021": ("S5_Table.xlsx", "table"),
    }
    for name, spec in entries.items():
        assert spec["root"] == f"data/torchcell/{name}"
        assert (spec["expected_count"], spec["order"]) == (730139, 2)
        assert spec["companion"] is None
        assert spec["matrix"]["n_annotation_columns"] == 4
        assert spec["matrix"]["missing_marker"] == "NA"
        (released,) = spec["released_files"]
        assert released.name == "gkab680_supplemental_files.zip"
        assert released.sha256 == (
            "77f975276afb6d82be2e282c90eec89c0d2f2308a7bf3d785b2401110e09f613"
        )
    assert len(entries["dmi_decourty2021"]["quotes"]) == 3
    assert len(entries["dmi_pleiotropy_corrected_decourty2021"]["quotes"]) == 4
