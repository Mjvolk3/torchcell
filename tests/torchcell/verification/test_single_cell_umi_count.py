# tests/torchcell/verification/test_single_cell_umi_count.py
# [[tests.torchcell.verification.test_single_cell_umi_count]]
# https://github.com/Mjvolk3/torchcell/tree/main/tests/torchcell/verification/test_single_cell_umi_count.py
"""The per-cell UMI-count verifier on the miniature Jariani 2020 store.

``_jariani2020_release.py`` builds an eleven-record store from eleven cells; a synthetic
library mirror holds a ``paper.md`` with every quote the loader states. Every rule passes
on that pair, and each failure test edits one stored number (or one file) and names the
rule that catches it with its message.
"""

from __future__ import annotations

import copy
import hashlib
from pathlib import Path
from typing import Any

import pytest

from tests.torchcell.datasets.scerevisiae import _jariani2020_release as rel
from torchcell.datasets.scerevisiae import jariani2020 as j
from torchcell.verification.report import FindingClass, Provenance, VerificationReport
from torchcell.verification.runners import stream_records
from torchcell.verification.single_cell_umi_count import (
    expected_environments,
    verify_single_cell_umi_count_streaming,
)

PROV = Provenance(source_uri="mini", citation_key=j.CITATION_KEY, sha256="0" * 64)
SGD = {"YDL247W-A", "YGR192C"}


def _library(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    library = tmp_path / "library"
    key = library / j.CITATION_KEY
    key.mkdir(parents=True)
    (key / j.PAPER_MD).write_text("\n".join(j.PAPER_QUOTES), encoding="utf-8")
    monkeypatch.setattr(
        j,
        "PAPER_MD_SHA256",
        hashlib.sha256((key / j.PAPER_MD).read_bytes()).hexdigest(),
    )
    return library


def _store(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, Path]:
    root = rel.install(tmp_path, monkeypatch)
    j.ScRnaSeqLagPhaseJariani2020Dataset(root=str(root))
    return root, _library(tmp_path, monkeypatch)


def _verify(
    root: Path, library: Path, records: Any = None, **overrides: Any
) -> VerificationReport:
    kwargs: dict[str, Any] = {
        "dataset_name": "mini",
        "provenance": PROV,
        "expected_count": rel.N_CELLS,
        "raw_dir": root / "raw",
        "library_root": library,
        "sgd_genes": SGD,
    }
    kwargs.update(overrides)
    return verify_single_cell_umi_count_streaming(
        records if records is not None else stream_records(str(root)), **kwargs
    )


def _rows(report: VerificationReport) -> dict[str, Any]:
    return {r.name: r for r in report.results}


def _records(root: Path) -> dict[str, dict[str, Any]]:
    """The stored records keyed by cell barcode (the LMDB yields them in key order)."""
    return {
        r["experiment"]["phenotype"]["cell_barcodes"][0]: copy.deepcopy(r)
        for r in stream_records(str(root))
    }


def test_expected_environments_maps_five_distinct_cultures() -> None:
    assert sorted(expected_environments().values()) == sorted(
        s.label for s in j.SAMPLES
    )


def test_every_rule_passes_on_the_miniature_store(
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
        "release_fidelity",
        "reference_fidelity",
        "release_totals",
        "measurement_type_consistent",
        "feature_universe",
        "samples_documented",
        "sourced_values",
        "provenance_gaps",
        "canonical_gene_names",
        "uncertainty_sanity",
        "compound_identity",
        "media_compound_identity",
        "media_membership",
        "feature_containment",
    ]
    assert rows["structural"].details["n_references"] == 5
    assert rows["cell_uniqueness"].details["n_cells"] == 11
    assert rows["release_totals"].details["record_umis"] == {
        "glucose-6h": 179,
        "glucose-12h": 66,
        "lag-1h": 18,
        "lag-3h": 22,
        "mix-glucose-maltose": 71,
    }
    assert rows["samples_documented"].details["records_per_sample"] == {
        "glucose-12h": 2,
        "glucose-6h": 3,
        "lag-1h": 2,
        "lag-3h": 2,
        "mix-glucose-maltose": 2,
    }
    assert rows["sourced_values"].details["n_audited"] == 21
    assert rows["feature_universe"].details["expected"] == [6, rel.UNIVERSE_SHA256]
    containment = rows["feature_containment"]
    assert containment.finding_class is FindingClass.report
    assert (containment.details["n_features"], containment.details["n_systematic"]) == (
        6,
        1,
    )
    assert "2 on a medium the source does not name" in rows["media_membership"].message


def test_a_changed_count_fails_release_fidelity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root, library = _store(tmp_path, monkeypatch)
    records = _records(root)
    phenotype = records["AAAC-2"]["experiment"]["phenotype"]
    phenotype["umi_count"]["TDH3"] = 79
    phenotype["total_umis"] = 80
    phenotype["cell_total_umis"] = [80]
    rows = _rows(_verify(root, library, records.values()))
    assert rows["structural"].passed is True
    fidelity = rows["release_fidelity"]
    assert fidelity.passed is False
    assert fidelity.details["n_mismatched"] == 1
    assert fidelity.details["mismatches"] == [
        "glucose-6h/AAAC-2: ['umi_count', 'total_umis', 'cell_total_umis']"
    ]
    assert rows["release_totals"].passed is False


def test_a_dropped_cell_fails_count_and_uniqueness(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root, library = _store(tmp_path, monkeypatch)
    records = _records(root)
    del records["ACGT-5"]
    rows = _rows(_verify(root, library, records.values()))
    assert rows["count"].message == "observed 10, expected 11"
    uniqueness = rows["cell_uniqueness"]
    assert uniqueness.passed is False
    assert uniqueness.details["missing"] == ["mix-glucose-maltose/ACGT-5"]
    assert rows["release_totals"].passed is False


def test_a_duplicated_cell_and_a_moved_cell_are_named(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root, library = _store(tmp_path, monkeypatch)
    records = _records(root)
    duplicated = [*records.values(), copy.deepcopy(records["AAAC-1"])]
    rows = _rows(_verify(root, library, duplicated, expected_count=12))
    assert rows["cell_uniqueness"].details["duplicated"] == ["glucose-12h/AAAC-1"]
    moved = _records(root)
    moved["AAAC-2"]["experiment"]["environment"] = copy.deepcopy(
        moved["ACGT-5"]["experiment"]["environment"]
    )
    rows = _rows(_verify(root, library, moved.values()))
    assert rows["release_fidelity"].details["mismatches"] == [
        "glucose-6h/AAAC-2: ['not a released cell of the sample its environment names']"
    ]
    assert rows["samples_documented"].passed is True


def test_an_unknown_environment_and_a_perturbed_genotype_fail(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root, library = _store(tmp_path, monkeypatch)
    records = _records(root)
    records["CCCA-1"]["experiment"]["environment"]["duration_hours"] = 99.0
    rows = _rows(_verify(root, library, records.values()))
    documented = rows["samples_documented"]
    assert documented.passed is False
    assert documented.details["n_unmatched_records"] == 1
    records = _records(root)
    records["AAAG-2"]["experiment"]["genotype"]["perturbations"] = [{"stub": True}]
    rows = _rows(_verify(root, library, records.values()))
    assert rows["structural"].passed is False
    assert rows["cell_uniqueness"].details["n_perturbed"] == 1


def test_a_changed_reference_and_a_stray_key_fail(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root, library = _store(tmp_path, monkeypatch)
    records = _records(root)
    for barcode in ("AAAC-2", "AAAG-2", "AAAT-2"):
        reference = records[barcode]["reference"]["phenotype_reference"]
        reference["umi_count"]["TDH3"] = 173
        reference["total_umis"] = 178
    rows = _rows(_verify(root, library, records.values()))
    assert rows["reference_fidelity"].details["mismatches"] == [
        "glucose-6h: ['umi_count', 'total_umis']"
    ]
    records = _records(root)
    phenotype = records["AAAC-3"]["experiment"]["phenotype"]
    phenotype["umi_count"]["YAL001C"] = phenotype["umi_count"].pop("TDH3")
    rows = _rows(_verify(root, library, records.values()))
    assert rows["feature_universe"].passed is False
    assert rows["feature_universe"].details["stray_keys"] == ["YAL001C"]


def test_a_quote_missing_from_the_paper_fails_sourced_values(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root, library = _store(tmp_path, monkeypatch)
    paper = library / j.CITATION_KEY / j.PAPER_MD
    paper.write_text(
        paper.read_text(encoding="utf-8").replace(j.GEO_QUOTE, ""), encoding="utf-8"
    )
    monkeypatch.setattr(
        j, "PAPER_MD_SHA256", hashlib.sha256(paper.read_bytes()).hexdigest()
    )
    sourced = _rows(_verify(root, library))["sourced_values"]
    assert sourced.passed is False
    assert len(sourced.details["failures"]) == 1
    assert sourced.details["failures"][0].startswith("'Sequencing data have been")
