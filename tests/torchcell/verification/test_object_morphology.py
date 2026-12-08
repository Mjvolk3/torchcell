# tests/torchcell/verification/test_object_morphology.py
# [[tests.torchcell.verification.test_object_morphology]]
# https://github.com/Mjvolk3/torchcell/tree/main/tests/torchcell/verification/test_object_morphology.py
"""The per-object morphology L0-L4 gate, and its runner, on a five-record store.

Hermetic: the store is the Handfield 2013 loader's own build of the synthetic release
``tests/torchcell/datasets/scerevisiae/test_handfield2013.py`` writes (two named wells
with five objects, one unnamed well held out), so nothing reads ``$DATA_ROOT``. The
passing case pins every rule's statistic; each failing case changes the records in one
way and asserts the one rule that fails and the count it reports.

The release's summary for the two named wells, by ``(PlateId, Cell_type)``:
01_001003 has one mother-bud pair (one ``m`` and one ``b`` row), one lone cell and one
artifact; 03_014002 has one daughter. Every synthetic row carries all 100 features
except the artifact, whose three ``nan`` cells are absent (97), and the lone cell of
frame 3 carries the two released infinities.
"""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import pytest

import torchcell.datasets.scerevisiae.handfield2013 as loader
from tests.torchcell.datasets.scerevisiae.test_handfield2013 import (
    N_STORED,
    _build,
    _summary_text,
)
from torchcell.verification import runners
from torchcell.verification.object_morphology import verify_object_morphology_records
from torchcell.verification.report import Provenance, VerificationReport

NAME = "object_features_handfield2013"
RELEASED = {
    ("01_001003", "m"): 1,
    ("01_001003", "b"): 1,
    ("01_001003", "l"): 1,
    ("01_001003", "d"): 0,
    ("01_001003", "a"): 1,
    ("03_014002", "m"): 0,
    ("03_014002", "b"): 0,
    ("03_014002", "l"): 0,
    ("03_014002", "d"): 1,
    ("03_014002", "a"): 0,
}
PROVENANCE = Provenance(
    source_uri="synthetic", citation_key="k", sha256="0" * 64, method="m", page="p"
)


def _verify(records: list[dict[str, Any]], **changes: Any) -> VerificationReport:
    arguments: dict[str, Any] = {
        "dataset_name": NAME,
        "provenance": PROVENANCE,
        "expected_count": N_STORED,
        "released_objects": RELEASED,
        "group_of": loader.well_of,
    }
    arguments.update(changes)
    return verify_object_morphology_records(iter(records), **arguments)


def _result(report: VerificationReport, name: str) -> Any:
    (result,) = [r for r in report.results if r.name == name]
    return result


def _failed(report: VerificationReport) -> list[str]:
    return [r.name for r in report.results if not r.passed]


@pytest.fixture
def store(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> tuple[Path, list[dict[str, Any]]]:
    _, records = _build(tmp_path, monkeypatch)
    return tmp_path / "store", records


def test_released_object_counts_are_the_named_wells_of_the_summary(
    tmp_path: Path,
) -> None:
    path = tmp_path / "Table_Summary.txt"
    path.write_text(_summary_text())
    assert loader.released_object_counts(path) == RELEASED
    assert loader.well_of("01_001003:3:1") == "01_001003"


def test_a_faithful_store_passes_every_rule(
    store: tuple[Path, list[dict[str, Any]]],
) -> None:
    _, records = store
    report = _verify(records)
    assert report.passed
    assert _failed(report) == []
    assert _result(report, "count").details == {"observed": 5, "expected": 5}
    assert _result(report, "object_identity_unique").details["n_distinct"] == 5
    coverage = _result(report, "assay_coverage").details
    assert coverage["assay"] == "handfield2013_gfp_collection_object_features"
    assert coverage["n_assay_features"] == 100
    assert coverage["coverage_strata"] == {"97": 1, "100": 4}
    assert coverage["features_never_stored"] == []
    assert _result(report, "object_values_are_numbers").details == {
        "n_values": 497,
        "n_nan": 0,
        "n_infinite": 2,
    }
    counts = _result(report, "object_counts_match_release").details
    assert counts["n_groups_released"] == counts["n_groups_stored"] == 2
    assert counts["released_objects_by_class"] == {
        "a": 1,
        "b": 1,
        "d": 1,
        "l": 1,
        "m": 1,
    }
    assert _result(report, "object_class_declared").details["records_by_class"] == {
        "a": 1,
        "b": 1,
        "d": 1,
        "l": 1,
        "m": 1,
    }
    assert _result(report, "reference_unmeasured").message == (
        "the reference phenotype of all 5 records is a typed gap"
    )


def test_a_dropped_record_fails_the_count_and_the_release_counts(
    store: tuple[Path, list[dict[str, Any]]],
) -> None:
    _, records = store
    report = _verify(records[:-1])
    assert _failed(report) == ["count", "object_counts_match_release"]
    assert _result(report, "object_counts_match_release").details["wrong"] == [
        {"group": "03_014002", "object_class": "d", "released": 1, "stored": 0}
    ]


def test_a_repeated_and_a_missing_label_fail_identity(
    store: tuple[Path, list[dict[str, Any]]],
) -> None:
    _, records = store
    changed = copy.deepcopy(records)
    changed[1]["experiment"]["phenotype"]["replicate_id"] = "01_001003:0:1"
    changed[4]["experiment"]["phenotype"]["replicate_id"] = None
    identity = _result(_verify(changed), "object_identity_unique")
    assert not identity.passed
    assert identity.message == ("1 records repeat a replicate_id and 1 carry none")
    assert identity.details["repeated"] == ["01_001003:0:1"]


def test_a_second_assay_fails_coverage_and_the_class_rule(
    store: tuple[Path, list[dict[str, Any]]],
) -> None:
    _, records = store
    changed = copy.deepcopy(records)
    changed[0]["experiment"]["phenotype"]["assay"] = "campos2018"
    report = _verify(changed)
    coverage = _result(report, "assay_coverage")
    assert not coverage.passed
    assert coverage.message == (
        "a store carries one assay; found ['campos2018', "
        "'handfield2013_gfp_collection_object_features']"
    )
    assert not _result(report, "object_class_declared").passed


def test_an_unknown_feature_an_empty_profile_and_a_nan_are_named(
    store: tuple[Path, list[dict[str, Any]]],
) -> None:
    _, records = store
    changed = copy.deepcopy(records)
    changed[0]["experiment"]["phenotype"]["morphology"] = {}
    changed[1]["experiment"]["phenotype"]["morphology"]["not_a_column"] = 1.0
    changed[2]["experiment"]["phenotype"]["morphology"]["Width"] = float("nan")
    report = _verify(changed)
    coverage = _result(report, "assay_coverage")
    assert coverage.message == (
        "1 stored features are outside assay "
        "handfield2013_gfp_collection_object_features and 1 records carry no feature"
    )
    assert coverage.details["outside_the_assay"] == ["not_a_column"]
    values = _result(report, "object_values_are_numbers")
    assert (values.passed, values.details["n_nan"]) == (False, 1)


def test_an_undeclared_class_and_a_pooled_record_fail_the_class_rule(
    store: tuple[Path, list[dict[str, Any]]],
) -> None:
    _, records = store
    changed = copy.deepcopy(records)
    changed[0]["experiment"]["phenotype"]["object_class"] = "z"
    changed[1]["experiment"]["phenotype"]["n_samples"] = 2
    result = _result(_verify(changed), "object_class_declared")
    assert not result.passed
    assert result.details["undeclared"] == {"z": 1}
    assert result.details["n_not_one_object"] == 1


def test_a_measured_or_ungapped_reference_fails(
    store: tuple[Path, list[dict[str, Any]]],
) -> None:
    _, records = store
    changed = copy.deepcopy(records)
    changed[0]["reference"]["phenotype_reference"]["morphology"] = {"Width": 1.0}
    changed[1]["reference"]["phenotype_reference"]["provenance_gaps"] = []
    result = _result(_verify(changed), "reference_unmeasured")
    assert not result.passed
    assert result.details == {"n_reference_measured": 1, "n_reference_without_gap": 1}


# --------------------------------------------------------------------------- #
# The runner and the loader's verify_build
# --------------------------------------------------------------------------- #
class _Resolution:
    def __init__(self, name: str) -> None:
        self.status = "current"
        self.systematic_name = name


class _Genome:
    """Stands in for SCerevisiaeGenome: every name is a current gene of itself."""

    def resolve_gene_name(self, name: str) -> _Resolution:
        return _Resolution(name)


def _patch_reference(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(runners, "_sgd_gene_set", lambda data_root: {"YNL088W"})
    monkeypatch.setattr(runners, "_genome", lambda data_root: _Genome())
    monkeypatch.setitem(
        runners.OBJECT_MORPHOLOGY_DATASETS[NAME], "expected_count", N_STORED
    )


def test_runner_reads_the_summary_of_the_store_it_verifies(
    store: tuple[Path, list[dict[str, Any]]], monkeypatch: pytest.MonkeyPatch
) -> None:
    root, _ = store
    _patch_reference(monkeypatch)
    report = runners.verify_object_morphology_dataset(
        NAME, "/unused", abs_root=str(root)
    )
    assert report.dataset_name == NAME
    assert report.passed
    assert _result(report, "object_counts_match_release").passed
    # YBR163W is outside the one-gene universe: a finding, never a gate.
    failing = [r for r in report.results if not r.passed]
    assert failing != []
    assert failing == report.open_findings


def test_verify_build_names_the_registry_entry_and_the_built_root(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[tuple[str, str, str | None]] = []

    def fake(name: str, data_root: str, abs_root: str | None = None) -> str:
        calls.append((name, data_root, abs_root))
        return "report"

    monkeypatch.setattr(runners, "verify_object_morphology_dataset", fake)
    monkeypatch.setenv("DATA_ROOT", "/env-root")
    assert loader.verify_build("/built", data_root="/data") == "report"
    assert loader.verify_build("/built") == "report"
    assert calls == [(NAME, "/data", "/built"), (NAME, "/env-root", "/built")]


def test_run_object_morphology_writes_each_report_and_returns_the_verdict(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _, records = _build(tmp_path, monkeypatch)
    verdicts = iter([_verify(records), _verify(records[:-1])])
    monkeypatch.setattr(
        runners,
        "verify_object_morphology_dataset",
        lambda name, data_root: next(verdicts),
    )
    assert runners.run_object_morphology(str(tmp_path)) is True
    written = (
        tmp_path / "data/torchcell" / NAME / "preprocess" / "verification_report.json"
    )
    assert VerificationReport.model_validate_json(written.read_text()).passed
    assert runners.run_object_morphology(str(tmp_path)) is False
    assert f"-> wrote {written}" in capsys.readouterr().out
