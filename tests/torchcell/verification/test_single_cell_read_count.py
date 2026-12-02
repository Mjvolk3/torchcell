# tests/torchcell/verification/test_single_cell_read_count.py
# [[tests.torchcell.verification.test_single_cell_read_count]]
# https://github.com/Mjvolk3/torchcell/tree/main/tests/torchcell/verification/test_single_cell_read_count.py
"""``torchcell.verification.single_cell_read_count`` on a miniature Wang 2022 store.

The store is built by the loader from the miniature release of
``tests/torchcell/datasets/scerevisiae/test_wang2022.py`` (five released cells, one
filtered cell, four genes), then streamed through the verifier. A clean store passes
every gate; each corruption below fails exactly the rules that name it.
"""

from __future__ import annotations

import copy
import hashlib
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import pytest

from tests.torchcell.datasets.scerevisiae import test_wang2022 as fx
from torchcell.datasets.scerevisiae import wang2022 as w
from torchcell.verification import runners
from torchcell.verification import single_cell_read_count as v
from torchcell.verification.report import FindingClass, Provenance, VerificationReport

Record = dict[str, Any]
PROV = Provenance(source_uri="s", citation_key=w.CITATION_KEY, sha256="0" * 64)
SGD = {"YAL001C", "YAL002W", "YAL003W"}
OWN_RULES = [
    "structural",
    "count",
    "cell_uniqueness",
    "release_fidelity",
    "reference_fidelity",
    "release_totals",
    "measurement_type_consistent",
    "normalization_reproduced",
    "sourced_values",
]


@pytest.fixture
def store(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A built miniature store and a library mirror whose paper holds every quote."""
    root = fx.install(tmp_path, monkeypatch)
    fx._build(root)
    paper = tmp_path / "torchcell-library" / w.CITATION_KEY / w.PAPER_MD
    paper.parent.mkdir(parents=True)
    paper.write_text("\n\n".join(w.PAPER_QUOTES), encoding="utf-8")
    monkeypatch.setattr(
        w, "PAPER_MD_SHA256", hashlib.sha256(paper.read_bytes()).hexdigest()
    )
    return root


def _records(root: Path) -> list[Record]:
    return [copy.deepcopy(r) for r in runners.stream_records(str(root))]


def _verify(
    root: Path, records: list[Record], expected_count: int = 5
) -> VerificationReport:
    return v.verify_single_cell_read_count_streaming(
        records,
        dataset_name="mini",
        provenance=PROV,
        expected_count=expected_count,
        raw_dir=root / "raw",
        library_root=root.parent / "torchcell-library",
        sgd_genes=SGD,
    )


def _failed(report: VerificationReport) -> set[str]:
    return {r.name for r in report.results if not r.passed}


def _rule(report: VerificationReport, name: str) -> Any:
    return next(r for r in report.results if r.name == name)


def test_a_clean_store_passes_every_gate(store: Path) -> None:
    report = _verify(store, _records(store))
    names = [r.name for r in report.results]
    assert names[:9] == OWN_RULES
    assert names[-1] == "gene_containment_sgd"
    assert _failed(report) == set()
    assert report.passed is True
    assert _rule(report, "structural").message == (
        "5 records and 1 references validated"
    )
    assert _rule(report, "count").details == {"observed": 5, "expected": 5}
    fidelity = _rule(report, "release_fidelity")
    assert (
        fidelity.details["n_read_count_features"],
        fidelity.details["n_normalized_features"],
    ) == (4, 3)
    assert _rule(report, "reference_fidelity").details["n_reference_cells"] == 2
    totals = _rule(report, "release_totals").details
    assert (
        totals["n_summary_cells"],
        totals["n_filtered_cells"],
        totals["filtered_cells"],
        totals["n_stored_cells"],
    ) == (6, 1, ["A3"], 5)
    assert (
        totals["reads_stored"]
        == totals["reads_released"]
        == sum(sum(row) for row in fx.COUNTS)
    )
    normalization = _rule(report, "normalization_reproduced").details
    assert (normalization["n_values"], normalization["unknown_features"]) == (15, [])
    assert _rule(report, "sourced_values").details["n_audited"] == len(w.PAPER_QUOTES)


def test_feature_containment_is_a_finding_with_its_statistic(store: Path) -> None:
    """Q0045 is outside the fake SGD set: reported, and the store still passes."""
    containment = _rule(_verify(store, _records(store)), "gene_containment_sgd")
    assert containment.finding_class is FindingClass.report
    assert containment.passed is True
    assert containment.details == {
        "n_features": 4,
        "n_outside": 1,
        "outside": ["Q0045"],
    }
    assert "0.75000 of the 4 released feature ids" in containment.message


def test_a_miscounted_store_fails_count_only(store: Path) -> None:
    report = _verify(store, _records(store), expected_count=6)
    assert _failed(report) == {"count"}
    assert _rule(report, "count").message == "observed 5, expected 6"


def test_a_changed_count_fails_fidelity_and_the_read_total(store: Path) -> None:
    records = _records(store)
    records[2]["experiment"]["phenotype"]["read_count"]["YAL003W"] += 1
    report = _verify(store, records)
    assert _failed(report) == {"release_fidelity", "release_totals"}
    assert _rule(report, "release_fidelity").details["mismatches"] == [
        "B1: ['read_count']"
    ]


@pytest.mark.parametrize(
    ("field", "value", "label"),
    [
        ("duration_hours", 16.0, "duration_hours"),
        ("duration_generations", 3.0, "duration_generations"),
    ],
)
def test_a_cell_on_another_age_fails_fidelity(
    store: Path, field: str, value: float, label: str
) -> None:
    records = _records(store)
    records[4]["experiment"]["environment"][field] = value
    report = _verify(store, records)
    assert "release_fidelity" in _failed(report)
    assert _rule(report, "release_fidelity").details["mismatches"] == [
        f"C1: ['{label}']"
    ]


def test_a_changed_normalized_value_or_total_fails_fidelity(store: Path) -> None:
    records = _records(store)
    phenotype = records[0]["experiment"]["phenotype"]
    phenotype["log2_normalized_count"]["YAL002W"] += 0.5
    phenotype["total_reads"] += 1
    report = _verify(store, records)
    assert _rule(report, "release_fidelity").details["mismatches"] == [
        "A1: ['log2_normalized_count', 'total_reads']"
    ]


def test_a_repeated_and_a_missing_cell_fail_uniqueness(store: Path) -> None:
    records = _records(store)
    records[1] = copy.deepcopy(records[0])
    report = _verify(store, records)
    assert {"cell_uniqueness", "release_fidelity", "release_totals"} <= _failed(report)
    details = _rule(report, "cell_uniqueness").details
    assert (details["duplicated"], details["missing"], details["extra"]) == (
        ["A1"],
        ["A2"],
        [],
    )


def test_an_unreleased_cell_label_is_extra(store: Path) -> None:
    records = _records(store)
    records[3]["experiment"]["phenotype"]["replicate_id"] = "Z9"
    report = _verify(store, records)
    details = _rule(report, "cell_uniqueness").details
    assert (details["missing"], details["extra"]) == (["B2"], ["Z9"])
    assert "release_fidelity" in _failed(report)


def test_an_aggregate_record_fails_uniqueness_and_structure_holds(store: Path) -> None:
    records = _records(store)
    records[0]["experiment"]["phenotype"]["n_cells"] = 2
    report = _verify(store, records)
    assert _rule(report, "cell_uniqueness").details["n_not_one_cell"] == 1
    assert {"cell_uniqueness", "release_fidelity"} <= _failed(report)


def test_a_record_of_another_class_fails_structural(store: Path) -> None:
    records = _records(store)
    records[0]["experiment"]["experiment_type"] = "fitness"
    report = _verify(store, records)
    assert "structural" in _failed(report)
    assert _rule(report, "structural").details["failures"][0]["index"] == 0


def test_a_reference_that_is_not_the_young_group_sum_fails(store: Path) -> None:
    records = _records(store)
    for record in records:
        record["reference"]["phenotype_reference"]["read_count"]["YAL001C"] += 1
    report = _verify(store, records)
    assert _failed(report) == {"reference_fidelity"}
    assert _rule(report, "reference_fidelity").details["differing_fields"] == [
        ["read_count"]
    ]


def test_two_references_fail_reference_fidelity(store: Path) -> None:
    records = _records(store)
    records[4]["reference"]["phenotype_reference"]["n_cells"] = 3
    report = _verify(store, records)
    assert "reference_fidelity" in _failed(report)
    assert _rule(report, "reference_fidelity").details["n_references"] == 2


def test_a_shifted_normalized_file_fails_normalization(
    store: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    records = _records(store)
    read = w.read_normalized_matrix

    def shifted(
        path: str | Path,
    ) -> tuple[list[str], list[str], npt.NDArray[np.float64]]:
        cells, genes, values = read(path)
        return cells, genes, np.roll(values, 1, axis=0)

    monkeypatch.setattr(w, "read_normalized_matrix", shifted)
    report = _verify(store, records)
    assert {"normalization_reproduced", "release_fidelity"} <= _failed(report)
    assert "cell column 0" in _rule(report, "normalization_reproduced").message


def test_a_normalized_feature_outside_the_count_matrix_fails_normalization(
    store: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    records = _records(store)
    read = w.read_normalized_matrix

    def renamed(
        path: str | Path,
    ) -> tuple[list[str], list[str], npt.NDArray[np.float64]]:
        cells, genes, values = read(path)
        return cells, ["YZZ999W", *genes[1:]], values

    monkeypatch.setattr(w, "read_normalized_matrix", renamed)
    normalization = _rule(_verify(store, records), "normalization_reproduced")
    assert normalization.passed is False
    assert normalization.details["unknown_features"] == ["YZZ999W"]
    assert normalization.message == (
        "1 normalized features are not in the count matrix"
    )


def test_a_quote_absent_from_the_paper_fails_sourced_values(
    store: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(w, "PAPER_QUOTES", (*w.PAPER_QUOTES, "a sentence not there"))
    report = _verify(store, _records(store))
    assert _failed(report) == {"sourced_values"}
    sourced = _rule(report, "sourced_values")
    assert sourced.message == f"1/{len(w.PAPER_QUOTES)} sourced values failed audit"
    assert sourced.details["failures"][0].startswith("'a sentence not there'")


def test_phenotype_mismatch_names_each_differing_data_field() -> None:
    expected = {field: 1 for field in v.PHENOTYPE_FIELDS}
    assert v.phenotype_mismatch(dict(expected), expected) == []
    stored = {**expected, "n_cells": 2, "provenance_gaps": ["ignored"]}
    del stored["replicate_id"]
    assert v.phenotype_mismatch(stored, expected) == ["n_cells", "replicate_id"]


def test_expected_cell_phenotype_is_the_loaders_own_phenotype() -> None:
    """The schema-free expectation equals what the loader stores for the same cell."""
    summary = w.CellSummary(
        cell="A1",
        group="2hr",
        total_reads=100,
        spike_in_reads=40,
        n_genes_detected=3,
        generation=1,
    )
    counts = np.array([0, 5, 12])
    values = np.array([0.0, 2.5])
    genes, normalized_genes = ["G1", "G2", "G3"], ["G1", "G2"]
    expected = v.expected_cell_phenotype(
        summary, genes, counts, normalized_genes, values
    )
    stored = w.cell_phenotype(
        summary, genes, counts, normalized_genes, values
    ).model_dump()
    assert v.phenotype_mismatch(stored, expected) == []
    assert set(expected) == set(v.PHENOTYPE_FIELDS)
