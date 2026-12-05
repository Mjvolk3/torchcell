# tests/torchcell/verification/test_runners_readouts.py
"""A store that holds more than one readout is verified per readout and merged.

``ENVIRONMENT_RESPONSE_DATASETS`` entries with a ``readouts`` mapping (Douglas 2012
Table S14: a ratio readout beside a categorical call) run the family's rules on each
readout's records under that readout's declarations; these tests pin the grouping, the
merge and the store-level count row.
"""

from __future__ import annotations

from typing import Any

import pytest

from torchcell.verification import runners
from torchcell.verification.report import (
    FindingClass,
    Level,
    LevelResult,
    Provenance,
    VerificationReport,
)

PROVENANCE = Provenance(source_uri="memory://readouts")


def _record(readout: str, tag: int) -> dict[str, Any]:
    return {
        "experiment": {"phenotype": {"measurement_type": readout}, "tag": tag},
        "reference": {"genome_reference": {"assembly_set": "x"}},
    }


def _report(*results: LevelResult) -> VerificationReport:
    report = VerificationReport(dataset_name="part", provenance=PROVENANCE)
    for result in results:
        report.add(result)
    return report


def _count(observed: int, expected: int) -> LevelResult:
    return LevelResult(
        level=Level.L1,
        name="count",
        passed=observed == expected,
        message=f"observed {observed}, expected {expected}",
        details={"observed": observed, "expected": expected},
    )


def _rule(
    name: str, passed: bool, message: str, level: Level = Level.L3
) -> LevelResult:
    return LevelResult(level=level, name=name, passed=passed, message=message)


def test_records_are_grouped_by_measurement_type_in_store_order() -> None:
    records = [_record("ratio", 0), _record("call", 1), _record("ratio", 2)]
    grouped = runners.records_by_readout(records)
    assert list(grouped) == ["ratio", "call"]
    assert [r["experiment"]["tag"] for r in grouped["ratio"]] == [0, 2]
    assert [r["experiment"]["tag"] for r in grouped["call"]] == [1]


def test_merge_keeps_rule_names_and_names_each_readout() -> None:
    merged = runners.merge_readout_reports(
        "store",
        PROVENANCE,
        {
            "ratio": _report(_count(2, 2), _rule("reference_zero", True, "unit")),
            "call": _report(_count(1, 1), _rule("reference_zero", True, "neutral")),
        },
        observed={"ratio": 2, "call": 1},
        expected_count=3,
    )
    assert merged.dataset_name == "store"
    assert [r.name for r in merged.results] == ["count", "reference_zero"]
    count, reference = merged.results
    assert count.passed
    assert count.level is Level.L1
    assert count.details == {
        "observed": 3,
        "expected": 3,
        "readouts": {
            "ratio": {"observed": 2, "expected": 2},
            "call": {"observed": 1, "expected": 1},
        },
        "undeclared_readouts": {},
    }
    assert count.message == (
        "observed 3, expected 3 (ratio: observed 2, expected 2; call: observed 1, "
        "expected 1); undeclared readouts: {}"
    )
    assert reference.passed
    assert reference.message == "ratio: unit; call: neutral"
    assert merged.passed


def test_a_rule_failing_in_one_readout_fails_the_store() -> None:
    merged = runners.merge_readout_reports(
        "store",
        PROVENANCE,
        {
            "ratio": _report(_count(2, 2), _rule("reference_zero", True, "unit")),
            "call": _report(_count(1, 1), _rule("reference_zero", False, "bad")),
        },
        observed={"ratio": 2, "call": 1},
        expected_count=3,
    )
    assert [r.passed for r in merged.results] == [True, False]
    assert not merged.passed


@pytest.mark.parametrize(
    ("observed", "expected_count", "reports_counts"),
    [
        # a readout the entry does not declare
        ({"ratio": 2, "call": 1, "other": 4}, 3, {"ratio": (2, 2), "call": (1, 1)}),
        # the store total is not the registry's
        ({"ratio": 2, "call": 1}, 4, {"ratio": (2, 2), "call": (1, 1)}),
        # one readout is short even though the total would match
        ({"ratio": 1, "call": 2}, 3, {"ratio": (1, 2), "call": (2, 1)}),
    ],
)
def test_the_store_count_row_fails_on_any_count_drift(
    observed: dict[str, int],
    expected_count: int,
    reports_counts: dict[str, tuple[int, int]],
) -> None:
    merged = runners.merge_readout_reports(
        "store",
        PROVENANCE,
        {name: _report(_count(*pair)) for name, pair in reports_counts.items()},
        observed=observed,
        expected_count=expected_count,
    )
    (count,) = merged.results
    assert not count.passed
    assert count.details["undeclared_readouts"] == {
        name: n for name, n in observed.items() if name not in reports_counts
    }


def test_a_genome_reference_rule_stays_report_class_after_the_merge() -> None:
    merged = runners.merge_readout_reports(
        "store",
        PROVENANCE,
        {
            "ratio": _report(
                _count(1, 1), _rule("current_genome_genes", False, "ho x1", Level.L4)
            )
        },
        observed={"ratio": 1},
        expected_count=1,
    )
    finding = merged.results[1]
    assert finding.finding_class is FindingClass.report
    assert merged.passed


def test_an_entry_with_readouts_verifies_each_under_its_own_declarations(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    records = [_record("ratio", 0), _record("call", 1), _record("ratio", 2)]
    calls: list[dict[str, Any]] = []

    def verify(subset: list[dict[str, Any]], **kwargs: Any) -> VerificationReport:
        calls.append({"n": len(subset), **kwargs})
        return _report(_count(len(subset), kwargs["expected_count"]))

    class Host:
        universe = {"G"}
        label = "stub"

        @staticmethod
        def resolve_gene_name(name: str) -> str:
            return name

    monkeypatch.setattr(runners, "load_records", lambda abs_root: records)
    monkeypatch.setattr(runners, "_dataset_assembly_sets", lambda recs: ("x",))
    monkeypatch.setattr(runners, "_host_for_dataset", lambda *args: Host)
    monkeypatch.setattr(runners, "verify_environment_response_dataset", verify)
    monkeypatch.setattr(
        runners,
        "ENVIRONMENT_RESPONSE_DATASETS",
        {
            "two": {
                "root": "data/torchcell/two",
                "expected_count": 3,
                "readouts": {
                    "ratio": {
                        "expected_count": 2,
                        "reference_unit_scaled": True,
                        "expected_unperturbed": 2,
                    },
                    "call": {"expected_count": 1},
                },
                "background_genes": frozenset(),
                "provenance": PROVENANCE,
            }
        },
    )
    report = runners.verify_environment_response_entry("two", "/nowhere")
    assert report.passed
    assert report.results[0].details["observed"] == 3
    assert [
        (
            c["n"],
            c["expected_count"],
            c["reference_unit_scaled"],
            c["reference_centered"],
            c["expected_unperturbed"],
        )
        for c in calls
    ] == [(2, 2, True, True, 2), (1, 1, False, True, 0)]
    assert {c["dataset_name"] for c in calls} == {"two"}
