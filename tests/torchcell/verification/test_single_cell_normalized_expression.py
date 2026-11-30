# tests/torchcell/verification/test_single_cell_normalized_expression.py
# [[tests.torchcell.verification.test_single_cell_normalized_expression]]
# https://github.com/Mjvolk3/torchcell/tree/main/tests/torchcell/verification/test_single_cell_normalized_expression.py
"""The single-cell normalized-expression verifier, rule by rule, on the miniature
Nadal-Ribelles 2019 store (three cells over five feature rows) and on copies of its
records with one fact changed, so each rule is shown to hold on the build and to fail
on exactly the defect it names. The runner entry point is driven on the same store.
"""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import pytest

from tests.torchcell.datasets.scerevisiae import _nadal_ribelles2019_release as rel
from torchcell.datasets.scerevisiae import nadal_ribelles2019 as n
from torchcell.verification import runners
from torchcell.verification import single_cell_normalized_expression as v
from torchcell.verification.report import FindingClass, Level, Provenance

PROV = Provenance(source_uri="test://miniature", citation_key=n.CITATION_KEY)
RELEASED: dict[str, dict[str, list[float]]] = {
    "iA1": {
        "YAL001C": [1.0],
        "YAL002W": [0.0, 0.5],
        "SUT001": [2.5],
        "YAL003W, snR18": [0.0],
    },
    "iA2": {
        "YAL001C": [0.25],
        "YAL002W": [0.5, 0.0],
        "SUT001": [0.0],
        "YAL003W, snR18": [1.0],
    },
    "iB1": {
        "YAL001C": [0.0],
        "YAL002W": [4.0, 2.0],
        "SUT001": [0.0],
        "YAL003W, snR18": [0.0],
    },
}
Record = dict[str, Any]


@pytest.fixture
def store(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """The miniature store, built by the loader's own ``process()``."""
    root = rel.install(tmp_path, monkeypatch)
    n.SingleCellExpressionNadalRibelles2019Dataset(root=str(root))
    return root


@pytest.fixture
def records(store: Path) -> list[Record]:
    return list(runners.stream_records(str(store)))


def _verify(records: list[Record], **kw: Any) -> Any:
    kwargs: dict[str, Any] = dict(
        dataset_name="mini",
        provenance=PROV,
        expected_count=3,
        released=RELEASED,
        normalization=n.NORMALIZATION,
        measurement_type=n.MEASUREMENT_TYPE,
    )
    kwargs.update(kw)
    return v.verify_single_cell_normalized_expression_streaming(
        lambda: iter(records), **kwargs
    )


def test_the_miniature_store_passes_every_rule(records: list[Record]) -> None:
    report = _verify(records)
    assert [(r.level, r.name, r.passed) for r in report.results] == [
        (Level.L0, "structural", True),
        (Level.L1, "count", True),
        (Level.L1, "cell_uniqueness", True),
        (Level.L2, "value_fidelity", True),
        (Level.L2, "released_values", True),
        (Level.L2, "cell_unit_lattice", True),
        (Level.L3, "normalization_declared", True),
        (Level.L3, "reference_is_the_mean_of_its_cells", True),
        (Level.L3, "unstated_conditions_are_typed_gaps", True),
    ]
    assert report.passed
    assert all(r.finding_class is FindingClass.gate for r in report.results)
    by_name = {r.name: r for r in report.results}
    assert by_name["value_fidelity"].details["n_values"] == 15
    assert by_name["released_values"].details["n_values_stored"] == 15
    assert by_name["released_values"].details["n_values_released"] == 15
    assert by_name["cell_unit_lattice"].details["max_deviation"] == 0.0
    assert by_name["reference_is_the_mean_of_its_cells"].details[
        "cells_per_reference"
    ] == [1, 2]
    assert by_name["unstated_conditions_are_typed_gaps"].details["gapped"] == {
        "temperature": 3,
        "aerobicity": 3,
    }


def test_count_and_structure_fail_on_a_short_or_invalid_store(
    records: list[Record],
) -> None:
    two = _verify(records[:2], released={k: RELEASED[k] for k in ("iA1", "iA2")})
    assert [r.name for r in two.results if not r.passed] == ["count"]
    assert not two.passed
    short = _verify(records, expected_count=4)
    assert [r.name for r in short.results if not r.passed] == ["count"]
    broken = copy.deepcopy(records)
    broken[0]["experiment"]["phenotype"]["normalized_expression"]["SUT001"] = [-1.0]
    report = _verify(broken)
    assert {"structural", "value_fidelity", "released_values"} <= {
        r.name for r in report.results if not r.passed
    }


def test_cell_uniqueness_refuses_a_repeat_and_a_record_of_two_cells(
    records: list[Record],
) -> None:
    repeated = [*records, copy.deepcopy(records[0])]
    result = v.l1_cell_uniqueness(repeated)
    assert (result.passed, result.details["repeated"]) == (False, ["iA1"])
    pooled = copy.deepcopy(records)
    pooled[1]["experiment"]["phenotype"].update(n_cells=2, cell_ids=["iA2", "iX"])
    result = v.l1_cell_uniqueness(pooled)
    assert (result.passed, result.details["not_single"]) == (False, ["iA2,iX"])
    assert result.details["n_cells"] == 2


def test_released_values_names_each_way_a_store_can_differ(
    records: list[Record],
) -> None:
    held = v.l2_released_values(records, RELEASED)
    assert held.passed
    assert held.message == (
        "all 3 records equal their released columns (15 stored values for 15 released)"
    )
    dropped = v.l2_released_values(records[:2], RELEASED)
    assert not dropped.passed
    assert dropped.details["released_cells_without_a_record"] == ["iB1"]
    extra = v.l2_released_values(records, {k: RELEASED[k] for k in ("iA1", "iA2")})
    assert (extra.passed, extra.details["not_in_release"]) == (False, ["iB1"])
    drifted = copy.deepcopy(records)
    drifted[0]["experiment"]["phenotype"]["normalized_expression"]["YAL002W"] = [
        0.5,
        0.0,
    ]
    result = v.l2_released_values(drifted, RELEASED)
    assert result.details["drifted"] == [{"cell_id": "iA1", "n_features_differing": 1}]
    summed = copy.deepcopy(records)
    summed[2]["experiment"]["phenotype"]["normalized_expression"]["YAL002W"] = [6.0]
    result = v.l2_released_values(summed, RELEASED)
    assert result.details["drifted"] == [{"cell_id": "iB1", "n_features_differing": 1}]
    renamed = copy.deepcopy(records)
    expression = renamed[1]["experiment"]["phenotype"]["normalized_expression"]
    expression["YAL003W"] = expression.pop("YAL003W, snR18")
    result = v.l2_released_values(renamed, RELEASED)
    assert result.details["drifted"] == [
        {"cell_id": "iA2", "why": "feature names differ"}
    ]


def test_cell_unit_lattice_flags_a_value_off_the_cells_unit(
    records: list[Record],
) -> None:
    off = copy.deepcopy(records)
    off[0]["experiment"]["phenotype"]["normalized_expression"]["SUT001"] = [0.75]
    result = v.l2_cell_unit_lattice(off)
    assert not result.passed
    assert result.details["off"] == [{"cell_ids": ["iA1"], "deviation": 0.5}]
    assert result.details["max_deviation"] == 0.5
    empty = copy.deepcopy(records[:1])
    expression = empty[0]["experiment"]["phenotype"]["normalized_expression"]
    for name in expression:
        expression[name] = [0.0] * len(expression[name])
    assert v.l2_cell_unit_lattice(empty).passed


def test_normalization_declared_refuses_another_tag_and_an_empty_store(
    records: list[Record],
) -> None:
    other = copy.deepcopy(records)
    other[2]["experiment"]["phenotype"]["normalization"] = "ercc_efficiency"
    result = v.l3_normalization_declared(
        other, normalization=n.NORMALIZATION, measurement_type=n.MEASUREMENT_TYPE
    )
    assert not result.passed
    assert result.details["declared"] == {
        "deseq2_median_ratio_size_factor / yscrnaseq_normalized_umi_count": 2,
        "ercc_efficiency / yscrnaseq_normalized_umi_count": 1,
    }
    assert not v.l3_normalization_declared(
        [], normalization=n.NORMALIZATION, measurement_type=n.MEASUREMENT_TYPE
    ).passed


def test_reference_rule_refuses_a_wrong_mean_a_missing_cell_and_an_orphan(
    records: list[Record],
) -> None:
    wrong = copy.deepcopy(records)
    for record in wrong[:2]:
        record["reference"]["phenotype_reference"]["normalized_expression"][
            "SUT001"
        ] = [1.5]
    result = v.l3_reference_is_the_mean_of_its_cells(wrong)
    assert not result.passed
    assert result.details["problems"] == [{"reference_cells": 2, "max_abs_delta": 0.25}]
    missing = v.l3_reference_is_the_mean_of_its_cells(records[1:])
    assert missing.details["problems"] == [{"reference_cells": 2, "member_records": 1}]
    orphan = copy.deepcopy(records)
    orphan[2]["reference"] = copy.deepcopy(records[0]["reference"])
    result = v.l3_reference_is_the_mean_of_its_cells(orphan)
    assert (result.passed, result.details["orphans"]) == (False, ["iB1"])
    renamed = copy.deepcopy(records[2:])
    reference = renamed[0]["reference"]["phenotype_reference"]["normalized_expression"]
    reference["OTHER"] = reference.pop("SUT001")
    result = v.l3_reference_is_the_mean_of_its_cells(renamed)
    assert result.details["problems"] == [
        {"reference_cells": 1, "why": "feature names differ"}
    ]
    assert not v.l3_reference_is_the_mean_of_its_cells([]).passed


def test_an_unstated_condition_without_its_gap_is_refused(
    records: list[Record],
) -> None:
    silent = copy.deepcopy(records[:1])
    environment = silent[0]["experiment"]["environment"]
    environment["provenance_gaps"] = [
        gap for gap in environment["provenance_gaps"] if gap["field"] != "aerobicity"
    ]
    result = v.l3_unstated_conditions_are_typed_gaps(silent)
    assert not result.passed
    assert result.details["silent"] == [{"record": 0, "field": "aerobicity"}]
    assert result.details["gapped"] == {"temperature": 1}
    stated = copy.deepcopy(records[:1])
    stated[0]["experiment"]["environment"].update(
        temperature={"value": 30.0}, aerobicity="aerobic", provenance_gaps=[]
    )
    result = v.l3_unstated_conditions_are_typed_gaps(stated)
    assert (result.passed, result.details["gapped"]) == (True, {})


# --------------------------------------------------------------------------- #
# The runner entry point
# --------------------------------------------------------------------------- #
def _runner_report(
    store: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, **spec: Any
) -> Any:
    registry = {
        "mini": {
            "root": "data/torchcell/mini",
            "provenance": PROV,
            "expected_count": 3,
            **spec,
        }
    }
    monkeypatch.setattr(runners, "SINGLE_CELL_NORMALIZED_EXPRESSION_DATASETS", registry)
    monkeypatch.setattr(runners, "_sgd_gene_set", lambda root: {"YAL001C", "YAL002W"})
    return runners.verify_single_cell_normalized_expression_dataset(
        "mini", str(tmp_path / "no-library-here"), abs_root=str(store)
    )


def test_the_runner_rereads_the_release_and_adds_the_geo_and_l4_rows(
    store: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(n, "PAPER_UNDETECTED_ROWS_BY4741", 0)
    monkeypatch.setattr(n, "N_FEATURE_ROWS", 5)
    report = _runner_report(store, tmp_path, monkeypatch)
    assert report.dataset_name == "SingleCellExpressionNadalRibelles2019Dataset"
    assert [r.name for r in report.results][-3:] == [
        "geo_statements_present",
        "paper_undetected_feature_rows",
        "gene_containment_sgd",
    ]
    # no library mirror under this data root, so no provenance_audit row is added
    assert len(report.results) == 12
    assert report.passed
    by_name = {r.name: r for r in report.results}
    assert by_name["released_values"].details["n_values_released"] == 15
    assert by_name["paper_undetected_feature_rows"].message == (
        "0 of 5 released rows are 0 in all 2 BY4741 cells; the paper states 0 of 5"
    )
    containment = by_name["gene_containment_sgd"]
    assert containment.finding_class is FindingClass.report
    assert (containment.passed, containment.details["n_in_sgd"]) == (False, 2)
    assert containment.details["missing_examples"] == ["SUT001", "YAL003W, snR18"]
    assert [r.name for r in report.open_findings] == ["gene_containment_sgd"]


def test_the_runner_fails_on_the_papers_statistic_and_a_missing_geo_statement(
    store: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # the real constants (252 of 7,272) do not describe the miniature
    monkeypatch.setattr(n, "GEO_QUOTES", (n.GEO_CONTENT_QUOTE, "not in the matrix"))
    report = _runner_report(store, tmp_path, monkeypatch)
    failed = {
        r.name: r for r in report.results if not r.passed and r in report.gate_results
    }
    assert sorted(failed) == ["geo_statements_present", "paper_undetected_feature_rows"]
    assert failed["geo_statements_present"].details["missing"] == ["not in the matrix"]
    assert failed["paper_undetected_feature_rows"].details == {
        "undetected": 0,
        "n_rows": 5,
        "paper_undetected": 252,
    }
    assert not report.passed


def test_run_family_writes_each_report_beside_its_store(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from torchcell.verification.report import LevelResult, VerificationReport

    calls: list[tuple[str, str]] = []

    def fake(name: str, data_root: str, abs_root: str | None = None) -> Any:
        calls.append((name, data_root))
        report = VerificationReport(dataset_name=name, provenance=PROV)
        return report.add(
            LevelResult(
                level=Level.L1,
                name="count",
                passed=name == "a",
                message="m",
                details={},
            )
        )

    monkeypatch.setattr(
        runners, "verify_single_cell_normalized_expression_dataset", fake
    )
    monkeypatch.setattr(
        runners,
        "SINGLE_CELL_NORMALIZED_EXPRESSION_DATASETS",
        {"a": {"root": "data/torchcell/a"}, "b": {"root": "data/torchcell/b"}},
    )
    assert runners.run_single_cell_normalized_expression(str(tmp_path)) is False
    assert calls == [("a", str(tmp_path)), ("b", str(tmp_path))]
    for name in ("a", "b"):
        written = tmp_path / "data" / "torchcell" / name / "preprocess"
        assert (written / "verification_report.json").is_file()
    assert "wrote" in capsys.readouterr().out
