# tests/torchcell/verification/test_transcript_boundary.py
# [[tests.torchcell.verification.test_transcript_boundary]]
# https://github.com/Mjvolk3/torchcell/tree/main/tests/torchcell/verification/test_transcript_boundary.py
"""``torchcell.verification.transcript_boundary``: every rule on a hand-built table.

The records are built from schema objects and dumped as a store dumps them: one
record of three calls (a plus-strand gene with both ends and both lengths, a
minus-strand gene whose 5' end is flagged as lying inside the annotation, and a
plus-strand gene with a 3' end only) and a reference that gaps the calls. Each rule is
then broken by one edit to the dumped record or to the caller's oracle.
"""

from __future__ import annotations

import copy
import hashlib
from pathlib import Path
from typing import Any

import pytest

from torchcell.datamodels.schema import (
    Genotype,
    TranscriptBoundaryCall,
    TranscriptBoundaryExperiment,
    TranscriptBoundaryExperimentReference,
)
from torchcell.datasets.scerevisiae import nagalakshmi2008 as n
from torchcell.verification import transcript_boundary as tb
from torchcell.verification.report import (
    Level,
    LevelResult,
    Provenance,
    VerificationReport,
)
from torchcell.verification.sourced import SourcedValue

FLAG = "Potential_AUG_annotation_error"
TABLE = "si/si2.zip::TableS4.xls"
ROWS: list[tb.ReleasedRow] = [
    ("YAL003W", "chrI", 142176, 143162, "+", 142100, 143300, 76, 138, None),
    ("YAL001C", "chrI", 147596, 151168, "-", 151100, 147500, None, 96, FLAG),
    ("YAL002W", "chrI", 143709, 147533, "+", None, 147600, None, 67, None),
]
EXPECTED_ENDS = {
    TABLE: {
        "five_prime_end": 2,
        "three_prime_end": 3,
        "five_prime_utr_length": 1,
        "three_prime_utr_length": 3,
        "five_prime_utr_flag": 1,
    }
}
PROVENANCE = Provenance(
    source_uri="test", citation_key="test", method="hand-built table", page="none"
)
RULES = [
    "structural",
    "count",
    "one_record_per_released_table",
    "call_count",
    "end_counts",
    "provenance_gaps",
    "released_calls",
    "map_is_described",
    "reference_map_is_gapped",
    "one_call_per_gene",
    "utr_lengths_agree_with_ends",
    "flagged_five_prime_ends_lie_inside_the_released_orf",
    "paper_three_prime_gene_count",
]


def _call(row: tb.ReleasedRow) -> TranscriptBoundaryCall:
    return TranscriptBoundaryCall.model_validate(
        dict(zip(tb.CALL_COLUMNS, row, strict=True))
    )


def _record() -> dict[str, Any]:
    environment = n.nagalakshmi_environment()
    experiment = TranscriptBoundaryExperiment(
        dataset_name="test",
        genotype=Genotype(perturbations=[]),
        environment=environment,
        phenotype=n.boundary_phenotype([_call(row) for row in ROWS]),
    )
    reference = TranscriptBoundaryExperimentReference(
        dataset_name="test",
        genome_reference=n.reference_genome(),
        environment_reference=environment,
        phenotype_reference=n.reference_boundary_phenotype(),
    )
    return {"experiment": experiment.model_dump(), "reference": reference.model_dump()}


def _verify(records: list[dict[str, Any]], **update: Any) -> VerificationReport:
    arguments: dict[str, Any] = {
        "dataset_name": "test",
        "provenance": PROVENANCE,
        "expected_count": 1,
        "expected_calls": {TABLE: 3},
        "expected_ends": EXPECTED_ENDS,
        "released": {TABLE: list(ROWS)},
        "inside_flags": frozenset({FLAG}),
        "paper_three_prime_genes": 3,
        **update,
    }
    return tb.verify_transcript_boundary_records(records, **arguments)


def _result(report: VerificationReport, name: str) -> LevelResult:
    (result,) = [r for r in report.results if r.name == name]
    return result


def _failed(report: VerificationReport) -> list[str]:
    return [r.name for r in report.results if not r.passed]


def _calls(record: dict[str, Any]) -> list[dict[str, Any]]:
    calls: list[dict[str, Any]] = record["experiment"]["phenotype"]["boundaries"]
    return calls


def test_a_faithful_table_passes_every_rule_in_order() -> None:
    report = _verify([_record()])
    assert [r.name for r in report.results] == RULES
    assert report.passed is True
    assert [r.level for r in report.results] == [
        Level.L0,
        *[Level.L1] * 5,
        Level.L2,
        *[Level.L3] * 5,
        Level.L4,
    ]
    assert _result(report, "call_count").details == {
        "observed": {TABLE: 3},
        "expected": {TABLE: 3},
    }
    assert _result(report, "end_counts").details["observed"] == EXPECTED_ENDS
    assert _result(report, "released_calls").details["n_compared"] == 3
    lengths = _result(report, "utr_lengths_agree_with_ends").details
    assert (lengths["n_five_prime_lengths"], lengths["n_three_prime_lengths"]) == (1, 3)
    flags = _result(report, "flagged_five_prime_ends_lie_inside_the_released_orf")
    assert flags.details["flags"] == {FLAG: 1}
    assert _result(report, "map_is_described").details["genome_builds"] == [
        n.GENOME_BUILD
    ]
    assert _result(report, "paper_three_prime_gene_count").details == {
        "observed": 3,
        "paper": 3,
    }


def test_the_table_id_names_the_member_of_an_archive() -> None:
    assert tb.table_id({"path": "si/si2.zip", "member": "TableS4.xls"}) == TABLE
    assert tb.table_id({"path": "si/si5.txt", "member": None}) == "si/si5.txt"
    assert tb.table_id(None) == ""


def test_the_distances_are_read_on_the_calls_strand() -> None:
    plus, minus, three_only = (
        dict(zip(tb.CALL_COLUMNS, row, strict=True)) for row in ROWS
    )
    assert (tb.five_prime_distance(plus), tb.three_prime_distance(plus)) == (76, 138)
    # The minus-strand 5' end is 68 bp inside the annotation, below its start codon.
    assert (tb.five_prime_distance(minus), tb.three_prime_distance(minus)) == (-68, 96)
    assert tb.three_prime_distance(three_only) == 67


def test_a_wrong_record_count_fails_l1_count() -> None:
    assert _failed(_verify([_record()], expected_count=2)) == ["count"]


def test_a_table_stored_twice_fails_the_one_record_rule() -> None:
    report = _verify([_record(), _record()], expected_count=2)
    assert _failed(report) == ["one_record_per_released_table"]
    assert _result(report, "one_record_per_released_table").details["repeated"] == [
        TABLE
    ]


def test_a_missing_call_fails_the_counts_the_row_check_and_the_paper_count() -> None:
    record = _record()
    del _calls(record)[2]
    report = _verify([record])
    assert _failed(report) == [
        "call_count",
        "end_counts",
        "released_calls",
        "paper_three_prime_gene_count",
    ]
    assert _result(report, "released_calls").details["length_differs"] == {
        TABLE: {"stored": 2, "released": 3}
    }


def test_a_changed_cell_fails_the_row_check_and_names_the_row() -> None:
    record = _record()
    _calls(record)[0]["chromosome"] = "chrII"
    report = _verify([record])
    assert _failed(report) == ["released_calls"]
    details = _result(report, "released_calls").details
    assert details["n_mismatched"] == 1
    assert details["mismatched"][0]["index"] == 0
    assert details["mismatched"][0]["released"][1] == "chrI"


def test_reordered_calls_fail_the_row_check() -> None:
    record = _record()
    calls = _calls(record)
    calls[0], calls[2] = calls[2], calls[0]
    report = _verify([record])
    assert _failed(report) == ["released_calls"]
    assert _result(report, "released_calls").details["n_mismatched"] == 2


def test_a_released_table_with_no_record_fails_the_row_check() -> None:
    report = _verify([_record()], released={TABLE: list(ROWS), "si/other.xls": []})
    assert _failed(report) == ["released_calls"]
    assert _result(report, "released_calls").details[
        "released_tables_without_record"
    ] == ["si/other.xls"]


def test_no_records_fail_the_counts_and_the_row_check() -> None:
    report = _verify([])
    assert _failed(report) == [
        "count",
        "call_count",
        "end_counts",
        "released_calls",
        "paper_three_prime_gene_count",
    ]
    assert _result(report, "end_counts").message == "no table with calls"


def test_an_unnamed_build_fails_the_description_rule() -> None:
    record = _record()
    record["experiment"]["phenotype"]["genome_build"]["name"] = None
    report = _verify([record])
    assert "map_is_described" in _failed(report)
    assert _result(report, "map_is_described").details["undescribed"] == [0]


@pytest.mark.parametrize("edit", ["calls", "table", "gap"])
def test_a_reference_that_is_not_a_gapped_map_fails(edit: str) -> None:
    record = _record()
    reference = record["reference"]["phenotype_reference"]
    if edit == "calls":
        reference["boundaries"] = copy.deepcopy(_calls(record))
    elif edit == "table":
        reference["call_ref"] = copy.deepcopy(
            record["experiment"]["phenotype"]["call_ref"]
        )
    else:
        reference["provenance_gaps"] = []
    report = _verify([record])
    assert _failed(report) == ["reference_map_is_gapped"]
    assert _result(report, "reference_map_is_gapped").details == {"offending": [0]}


def test_a_gene_called_twice_fails_the_one_call_rule() -> None:
    record = _record()
    _calls(record)[2]["gene"] = "YAL003W"
    rows = [ROWS[0], ROWS[1], ("YAL003W", *ROWS[2][1:])]
    report = _verify([record], released={TABLE: rows})
    assert _failed(report) == ["one_call_per_gene"]
    assert _result(report, "one_call_per_gene").details == {
        "repeated": {TABLE: ["YAL003W"]}
    }


@pytest.mark.parametrize(
    ("index", "column", "side"),
    [
        (0, "five_prime_utr_length", "five_prime"),
        (2, "three_prime_utr_length", "three_prime"),
    ],
)
def test_a_length_that_is_not_the_distance_fails(
    index: int, column: str, side: str
) -> None:
    record = _record()
    _calls(record)[index][column] += 1
    rows = [tb._row(call) for call in _calls(record)]
    report = _verify([record], released={TABLE: rows})
    assert _failed(report) == ["utr_lengths_agree_with_ends"]
    (differing,) = _result(report, "utr_lengths_agree_with_ends").details["differing"]
    assert differing["side"] == side
    assert differing["length"] == differing["distance"] + 1


def test_a_flagged_end_outside_the_annotation_fails() -> None:
    record = _record()
    _calls(record)[1]["five_prime_end"] = 151200
    rows = [tb._row(call) for call in _calls(record)]
    report = _verify([record], released={TABLE: rows})
    assert _failed(report) == ["flagged_five_prime_ends_lie_inside_the_released_orf"]
    details = _result(
        report, "flagged_five_prime_ends_lie_inside_the_released_orf"
    ).details
    assert details["outside"] == [{"table": TABLE, "gene": "YAL001C", "flag": FLAG}]


def test_a_flag_the_caller_does_not_name_fails() -> None:
    report = _verify([_record()], inside_flags=frozenset())
    assert _failed(report) == ["flagged_five_prime_ends_lie_inside_the_released_orf"]
    assert _result(
        report, "flagged_five_prime_ends_lie_inside_the_released_orf"
    ).details["unknown_flags"] == [FLAG]


def test_another_paper_count_fails_l4() -> None:
    assert _failed(_verify([_record()], paper_three_prime_genes=5212)) == [
        "paper_three_prime_gene_count"
    ]


def test_sourced_values_are_audited_only_when_the_library_is_present(
    tmp_path: Path,
) -> None:
    """One audit per value against the mirror; none when the mirror is absent."""
    paper = tmp_path / "test" / "paper.md"
    paper.parent.mkdir()
    paper.write_text("boundaries of 5212 transcribed yeast genes")
    value = SourcedValue(
        value=5212,
        quote="boundaries of 5212 transcribed yeast genes",
        provenance=Provenance(
            source_uri="paper.md",
            citation_key="test",
            sha256=hashlib.sha256(paper.read_bytes()).hexdigest(),
            method="test",
            page="none",
        ),
    )
    absent = _verify(
        [_record()], sourced_values=[value], library_root=tmp_path / "no-library"
    )
    assert [r.name for r in absent.results] == RULES
    present = _verify([_record()], sourced_values=[value], library_root=tmp_path)
    assert [r.name for r in present.results] == [*RULES, "provenance_audit"]
    assert present.passed is True
