# tests/torchcell/verification/test_full_length_single_cell.py
# [[tests.torchcell.verification.test_full_length_single_cell]]
# https://github.com/Mjvolk3/torchcell/tree/main/tests/torchcell/verification/test_full_length_single_cell.py
"""The full-length single-cell verifier on the three-cell Gasch 2017 stand-in.

``_gasch2017_release.py`` builds a three-record store from a five-row matrix; a
synthetic library mirror holds a ``paper.md`` with every quote the loader states.
Every rule passes on that pair, and each failure test edits one stored number (or one
file) and names the rule that catches it with its message.
"""

from __future__ import annotations

import copy
import hashlib
from pathlib import Path
from typing import Any

import pytest

from tests.torchcell.datasets.scerevisiae import _gasch2017_release as rel
from torchcell.datasets.scerevisiae import gasch2017 as g
from torchcell.verification.full_length_single_cell import (
    expected_environments,
    verify_full_length_single_cell_streaming,
)
from torchcell.verification.report import FindingClass, Provenance, VerificationReport
from torchcell.verification.runners import stream_records

PROV = Provenance(source_uri="mini", citation_key=g.CITATION_KEY, sha256="0" * 64)
SGD = {"YAL001C", "YFL014W"}


class _Resolution:
    def __init__(self, name: str) -> None:
        self.status = type("Status", (), {"value": "current"})()
        self.systematic_name = name


class _Genome:
    """Stands in for SCerevisiaeGenome: every name is a current gene of itself."""

    def resolve_gene_name(self, name: str) -> _Resolution:
        return _Resolution(name)


def _store(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, Path]:
    root = rel.install(tmp_path, monkeypatch)
    g.SingleCellNaClGasch2017Dataset(root=str(root))
    library = tmp_path / "library"
    paper = library / g.CITATION_KEY / g.PAPER_MD
    paper.parent.mkdir(parents=True)
    paper.write_text("\n".join(g.PAPER_QUOTES), encoding="utf-8")
    monkeypatch.setattr(
        g, "PAPER_MD_SHA256", hashlib.sha256(paper.read_bytes()).hexdigest()
    )
    return root, library


def _verify(
    root: Path, library: Path, records: Any = None, **overrides: Any
) -> VerificationReport:
    kwargs: dict[str, Any] = {
        "dataset_name": "mini",
        "provenance": PROV,
        "expected_count": rel.N_RECORDS,
        "raw_dir": root / "raw",
        "library_root": library,
        "genome": _Genome(),
        "sgd_genes": SGD,
        "min_feature_containment": 0.6,
    }
    kwargs.update(overrides)
    return verify_full_length_single_cell_streaming(
        records if records is not None else stream_records(str(root)), **kwargs
    )


def _rows(report: VerificationReport) -> dict[str, Any]:
    return {r.name: r for r in report.results}


def _records(root: Path) -> list[dict[str, Any]]:
    """The stored records as independent copies (interned sub-objects are shared)."""
    return [copy.deepcopy(record) for record in stream_records(str(root))]


def test_every_rule_passes_on_the_stand_in_store(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root, library = _store(tmp_path, monkeypatch)
    report = _verify(root, library)
    rows = _rows(report)
    assert report.passed is True
    assert [name for name, r in rows.items() if not r.passed] == []
    assert list(rows) == [
        "structural",
        "count",
        "cell_uniqueness",
        "wild_type_genotype",
        "release_fidelity",
        "reference_fidelity",
        "release_totals",
        "measurement_type_consistent",
        "conditions_documented",
        "sourced_values",
        "provenance_gaps",
        "canonical_gene_names",
        "uncertainty_sanity",
        "compound_identity",
        "media_compound_identity",
        "media_membership",
        "feature_containment",
    ]
    assert rows["structural"].details["n_references"] == 2
    assert rows["release_totals"].details == {
        "stored_values": 15,
        "stored_zeros": 7,
        "released_values": 15,
        "released_zeros": 7,
        "cells_per_condition": {"Unstressed": 2, "Stressed": 1},
    }
    assert rows["conditions_documented"].details["records_per_condition"] == {
        "Stressed": 1,
        "Unstressed": 2,
    }
    assert rows["sourced_values"].details["n_audited"] == 17
    # Q0045 is not in the stand-in gene universe: 2 of 3 released ids are contained
    assert rows["feature_containment"].details == {
        "n_features": 3,
        "n_outside": 1,
        "outside": ["Q0045"],
    }
    assert rows["feature_containment"].finding_class is FindingClass.report


def test_an_edited_value_fails_release_fidelity_by_field(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root, library = _store(tmp_path, monkeypatch)
    records = _records(root)
    records[0]["experiment"]["phenotype"]["normalized_read_count"]["YFL014W"] = 1545.09
    records[1]["experiment"]["phenotype"]["spike_in_normalized_read_count"][
        "ERCC-00002"
    ] = 1.0
    rows = _rows(_verify(root, library, records))
    assert rows["release_fidelity"].passed is False
    assert rows["release_fidelity"].details["n_mismatched"] == 2
    assert rows["release_fidelity"].details["mismatches"] == [
        f"{rel.CELLS[0]}: ['normalized_read_count']",
        f"{rel.CELLS[1]}: ['spike_in_normalized_read_count']",
    ]
    assert rows["reference_fidelity"].passed is True
    assert rows["count"].passed is True


def test_a_dropped_zero_fails_the_totals(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A loader that stored only the nonzero values would lose released entries."""
    root, library = _store(tmp_path, monkeypatch)
    records = _records(root)
    del records[0]["experiment"]["phenotype"]["normalized_read_count"]["YAL001C"]
    rows = _rows(_verify(root, library, records))
    assert rows["release_fidelity"].passed is False
    assert rows["release_totals"].passed is False
    assert rows["release_totals"].details["stored_values"] == 14
    assert rows["release_totals"].details["stored_zeros"] == 6


def test_a_dropped_repeated_or_unknown_cell_fails_the_cell_rules(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root, library = _store(tmp_path, monkeypatch)
    records = _records(root)
    rows = _rows(_verify(root, library, records[:2]))
    assert rows["count"].message == "observed 2, expected 3"
    assert rows["cell_uniqueness"].details["missing"] == [rel.CELLS[2]]
    assert rows["release_totals"].passed is False

    rows = _rows(_verify(root, library, [*records, copy.deepcopy(records[2])]))
    assert rows["cell_uniqueness"].details["duplicated"] == [rel.CELLS[2]]

    renamed = copy.deepcopy(records)
    renamed[1]["experiment"]["phenotype"]["cell_ids"] = ["BY4741_Unstressed_x_BY99"]
    rows = _rows(_verify(root, library, renamed))
    assert rows["cell_uniqueness"].details["extra"] == ["BY4741_Unstressed_x_BY99"]
    assert rows["cell_uniqueness"].details["missing"] == [rel.CELLS[1]]
    assert rows["release_fidelity"].details["mismatches"] == [
        "BY4741_Unstressed_x_BY99: ['absent from the release']"
    ]


def test_a_swapped_environment_or_an_edited_reference_is_caught(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root, library = _store(tmp_path, monkeypatch)
    records = _records(root)
    swapped = copy.deepcopy(records)
    swapped[0]["experiment"]["environment"] = copy.deepcopy(
        records[1]["experiment"]["environment"]
    )
    rows = _rows(_verify(root, library, swapped))
    assert rows["conditions_documented"].passed is False
    assert rows["conditions_documented"].details["n_unmatched_records"] == 1
    assert rows["reference_fidelity"].details["mismatches"] == [
        "Stressed: no reference"
    ]

    edited = copy.deepcopy(records)
    for record in edited[1:]:
        record["reference"]["phenotype_reference"]["normalized_read_count"]["Q0045"] = (
            0.30000000000000004
        )
    rows = _rows(_verify(root, library, edited))
    assert rows["reference_fidelity"].passed is False
    assert rows["reference_fidelity"].details["mismatches"] == [
        "Unstressed: ['normalized_read_count']"
    ]


def test_a_perturbed_genotype_or_a_missing_quote_is_caught(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root, library = _store(tmp_path, monkeypatch)
    records = _records(root)
    records[0]["experiment"]["genotype"]["perturbations"] = [
        {
            "systematic_gene_name": "YAL001C",
            "perturbed_gene_name": "TFC3",
            "perturbation_type": "deletion",
        }
    ]
    rows = _rows(_verify(root, library, records))
    assert rows["wild_type_genotype"].passed is False
    assert rows["wild_type_genotype"].details == {"n_perturbed": 1}

    paper = library / g.CITATION_KEY / g.PAPER_MD
    paper.write_text(
        paper.read_text(encoding="utf-8").replace(g.BACKGROUND_QUOTE, "BY4742"),
        encoding="utf-8",
    )
    monkeypatch.setattr(
        g, "PAPER_MD_SHA256", hashlib.sha256(paper.read_bytes()).hexdigest()
    )
    rows = _rows(_verify(root, library))
    assert rows["sourced_values"].passed is False
    assert rows["sourced_values"].message == "1/17 sourced values failed audit"


def test_feature_containment_reports_and_never_gates(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root, library = _store(tmp_path, monkeypatch)
    report = _verify(root, library, min_feature_containment=0.9)
    rows = _rows(report)
    assert rows["feature_containment"].passed is False
    assert report.passed is True


def test_expected_environments_key_each_condition_once() -> None:
    environments = expected_environments()
    assert sorted(environments.values()) == ["Stressed", "Unstressed"]
    assert len(environments) == 2
