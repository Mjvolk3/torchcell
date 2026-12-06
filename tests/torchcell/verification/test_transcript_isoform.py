# tests/torchcell/verification/test_transcript_isoform.py
# [[tests.torchcell.verification.test_transcript_isoform]]
# https://github.com/Mjvolk3/torchcell/tree/main/tests/torchcell/verification/test_transcript_isoform.py
"""The transcript-isoform family gate (#1481): each rule passes on a well-formed store
and fails on the one defect it exists to catch.

Records are built by the Pelechano 2013 loader's own record parts from five released
rows of Supplementary Data 1 and five of Supplementary Data 2, and dumped the way the
loader stores them, so L0 validates real records.
"""

from __future__ import annotations

import copy
from typing import Any

from torchcell.datamodels.schema import (
    TranscriptIsoformExperiment,
    TranscriptIsoformExperimentReference,
)
from torchcell.datasets.scerevisiae import pelechano2013 as p
from torchcell.verification.report import Provenance
from torchcell.verification.transcript_isoform import (
    CALL_FIELDS,
    MinReadsStatistic,
    ReleasedCall,
    call_tuple,
    verify_transcript_isoform_records,
)

TIF_SLICE = (
    "chr strand t5 t3 ypd gal type name\n"
    "1 - 101168 100009 1 0 Covering one intact ORF YAL025C\n"
    "1 - 101151 100022 8 0 Covering one intact ORF YAL025C\n"
    "1 - 101170 100022 28 16 Covering one intact ORF YAL025C\n"
    "1 - 100652 100038 2 0 Overlap 3' of one ORF \n"
    "1 - 34357 32940 1 0 SUT SUT435\n"
)
MTIF_SLICE = (
    "chr strand t5 t3 ypd gal type name\n"
    "1 - 4455 3514 6 0 Intergenic transcripts NA\n"
    "1 - 5312 4996 0 3 Intergenic transcripts NA\n"
    "1 - 7013 6518 0 3 Intergenic transcripts NA\n"
    "1 - 9049 7013 0 2 Covering one intact ORF YAL067C\n"
    "1 - 8000 7018 3 0 Overlap 3' of one ORF YAL067C\n"
)
ROWS = {
    "unique": p.parse_table(TIF_SLICE, 5, "tif slice"),
    "major": p.parse_table(MTIF_SLICE, 5, "mtif slice"),
}
COLUMN_OF_MEDIUM = {
    p.condition_environment(condition).media.name: condition.column
    for condition in p.CONDITIONS
}
PROVENANCE = Provenance(
    source_uri="slice", citation_key=p.CITATION_KEY, sha256="0" * 64, method="slice"
)
#: Unique isoforms of the slice whose ypd + gal reads reach 2: rows 2, 3 and 4.
TWO_READS = MinReadsStatistic(isoform_set_kind="unique", min_reads=2, expected=3)


def _records() -> list[dict[str, Any]]:
    records = []
    for table, condition in p.RECORD_PLAN:
        environment = p.condition_environment(condition)
        experiment = TranscriptIsoformExperiment(
            dataset_name="slice",
            genotype=p.wild_type_genotype(),
            environment=environment,
            phenotype=p.table_phenotype(
                table, condition, ROWS[table.isoform_set_kind.value]
            ),
        )
        reference = TranscriptIsoformExperimentReference(
            dataset_name="slice",
            genome_reference=p.reference_genome(),
            environment_reference=environment,
            phenotype_reference=p.reference_phenotype(table.isoform_set_kind),
        )
        records.append(
            {"experiment": experiment.model_dump(), "reference": reference.model_dump()}
        )
    return records


def _released(record: dict[str, Any]) -> list[ReleasedCall]:
    experiment = record["experiment"]
    column = COLUMN_OF_MEDIUM[experiment["environment"]["media"]["name"]]
    return [
        (
            row.chromosome,
            row.strand,
            row.t5,
            row.t3,
            row.count(column),
            row.annotation_class,
            row.name,
        )
        for row in ROWS[experiment["phenotype"]["isoform_set_kind"]]
    ]


def _verify(
    records: list[dict[str, Any]], statistic: MinReadsStatistic | None = TWO_READS
) -> dict[str, Any]:
    report = verify_transcript_isoform_records(
        iter(records),
        dataset_name="slice",
        provenance=PROVENANCE,
        expected_count=4,
        released_calls=_released,
        min_reads_statistic=statistic,
    )
    return {result.name: result for result in report.results} | {"report": report}


def test_a_well_formed_store_passes_every_rule() -> None:
    out = _verify(_records())
    report = out.pop("report")
    assert report.passed
    assert [(r.level.value, r.name, r.passed) for r in report.results] == [
        (0, "structural", True),
        (1, "count", True),
        (1, "one_record_per_list_and_medium", True),
        (2, "calls_match_release", True),
        (3, "lists_agree_across_samples", True),
        (3, "one_genome_build", True),
        (4, "isoforms_with_min_reads", True),
    ]
    assert out["structural"].details["n_records"] == 4
    assert out["calls_match_release"].details == {"n_calls": 20, "mismatched": []}
    assert out["one_record_per_list_and_medium"].details["repeated"] == []
    assert len(out["one_record_per_list_and_medium"].details["pairs"]) == 4
    assert out["lists_agree_across_samples"].details == {
        "kinds": ["major", "unique"],
        "differing": [],
    }
    assert out["isoforms_with_min_reads"].details == {
        "isoform_set_kind": "unique",
        "min_reads": 2,
        "observed": 3,
        "expected": 3,
    }


def test_the_paper_statistic_is_optional_and_fails_on_another_count() -> None:
    out = _verify(_records(), None)
    assert "isoforms_with_min_reads" not in out and out["report"].passed
    wrong = MinReadsStatistic(isoform_set_kind="unique", min_reads=2, expected=4)
    out = _verify(_records(), wrong)
    assert not out["isoforms_with_min_reads"].passed
    assert "3 unique isoforms with at least 2 reads" in (
        out["isoforms_with_min_reads"].message
    )


def test_call_tuple_reads_the_fields_in_released_order() -> None:
    call = _records()[0]["experiment"]["phenotype"]["isoforms"][3]
    assert call_tuple(call) == (
        "1",
        "-",
        100652,
        100038,
        2,
        "Overlap 3' of one ORF",
        None,
    )
    assert tuple(call) == CALL_FIELDS


def test_a_changed_read_count_fails_value_fidelity_only() -> None:
    records = _records()
    records[1]["experiment"]["phenotype"]["isoforms"][2]["read_count"] = 17
    out = _verify(records)
    assert not out["calls_match_release"].passed
    assert out["calls_match_release"].details["mismatched"] == [
        {"index": 1, "n_stored": 5, "n_released": 5, "n_differing": 1}
    ]
    assert out["lists_agree_across_samples"].passed
    assert out["structural"].passed


def test_a_dropped_call_fails_fidelity_and_list_agreement() -> None:
    records = _records()
    del records[0]["experiment"]["phenotype"]["isoforms"][4]
    out = _verify(records)
    assert out["calls_match_release"].details["mismatched"] == [
        {"index": 0, "n_stored": 4, "n_released": 5, "n_differing": 0}
    ]
    assert not out["lists_agree_across_samples"].passed
    assert out["lists_agree_across_samples"].details["differing"] == ["unique"]


def test_a_moved_coordinate_fails_list_agreement() -> None:
    records = _records()
    records[3]["experiment"]["phenotype"]["isoforms"][0]["three_prime_end"] = 3515
    out = _verify(records)
    assert out["lists_agree_across_samples"].details["differing"] == ["major"]
    assert not out["calls_match_release"].passed


def test_a_repeated_record_fails_count_and_uniqueness() -> None:
    records = _records()
    records.append(copy.deepcopy(records[0]))
    out = _verify(records)
    assert not out["count"].passed
    assert out["one_record_per_list_and_medium"].details["repeated"] == [
        ["unique", p.condition_environment(p.YPD_CONDITION).media.name]
    ]


def test_a_second_genome_build_fails_the_convention() -> None:
    records = _records()
    records[2]["experiment"]["phenotype"]["genome_build"] = "SGD R63"
    out = _verify(records)
    assert not out["one_genome_build"].passed
    assert out["one_genome_build"].message == (
        "genome builds named: ['SGD R63', 'SGD R64']"
    )


def test_a_negative_read_count_fails_structure() -> None:
    records = _records()
    records[0]["experiment"]["phenotype"]["isoforms"][0]["read_count"] = -1
    out = _verify(records)
    assert not out["structural"].passed
    assert out["structural"].details["n_failures"] == 1


def test_an_empty_store_fails() -> None:
    out = _verify([])
    assert not out["report"].passed
    assert [
        name
        for name in (
            "count",
            "one_record_per_list_and_medium",
            "calls_match_release",
            "lists_agree_across_samples",
            "one_genome_build",
            "isoforms_with_min_reads",
        )
        if not out[name].passed
    ] == [
        "count",
        "one_record_per_list_and_medium",
        "calls_match_release",
        "lists_agree_across_samples",
        "one_genome_build",
        "isoforms_with_min_reads",
    ]
