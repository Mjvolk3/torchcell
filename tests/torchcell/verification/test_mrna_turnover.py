# tests/torchcell/verification/test_mrna_turnover.py
# [[tests.torchcell.verification.test_mrna_turnover]]
# https://github.com/Mjvolk3/torchcell/tree/main/tests/torchcell/verification/test_mrna_turnover.py
"""``torchcell.verification.mrna_turnover``: the L0-L3 family gate on toy records.

Each record is a schema-valid ``MRNATurnoverExperiment`` and its reference, dumped the
way a store holds them. A clean two-record store passes every rule; each rule is then
broken on its own and must name what broke: a repeated genotype-environment pair, a
contrast on a reference, two measurement types, a reference on another basis, a record
the schema refuses, and a count off its oracle.
"""

from __future__ import annotations

import copy
from typing import Any

import torchcell.datamodels.schema as s
from torchcell.datamodels.media import YPD_LIQUID
from torchcell.sequence.genome.registry import (
    SGD_S288C_R64,
    SGD_S288C_R64_GENBANK_ACCESSION,
)
from torchcell.verification import mrna_turnover as v
from torchcell.verification.report import Level, Provenance

_PROVENANCE = Provenance(source_uri="toy://release", citation_key="toy2013")


def _contrast() -> s.MRNAContrastStatistics:
    return s.MRNAContrastStatistics(
        fold_change={"YAL001C": 2.0},
        fold_change_normalized={"YAL001C": 1.5},
        log_fold_change={"YAL001C": 0.585},
        t_statistic={"YAL001C": 3.25},
        p_value={"YAL001C": 0.01},
        adjusted_p_value={"YAL001C": 0.04},
        log_odds={"YAL001C": -1.5},
        call={"YAL001C": s.MRNAContrastCall.not_significant},
    )


def _phenotype(*, contrast: bool, rate: float = 0.0625) -> s.MRNATurnoverPhenotype:
    return s.MRNATurnoverPhenotype(
        degradation_rate={"YAL001C": rate},
        total_level={"YAL001C": 8.0, "YAL002W": 2.0},
        labeled_level={"YAL001C": 1.0, "YAL002W": 0.5},
        degradation_rate_contrast=_contrast() if contrast else None,
        measurement_type="toy_labeling",
        rate_time_unit="per_minute",
        labeling_time_minutes=6.0,
        n_replicates=2,
    )


def _record(orf: str, gene: str) -> dict[str, Any]:
    environment = s.Environment(media=YPD_LIQUID, temperature=s.Temperature(value=30.0))
    experiment = s.MRNATurnoverExperiment(
        dataset_name="toy",
        genotype=s.Genotype(
            perturbations=[
                s.KanMxDeletionPerturbation(
                    systematic_gene_name=orf, perturbed_gene_name=gene
                )
            ]
        ),
        environment=environment,
        phenotype=_phenotype(contrast=True),
    )
    reference = s.MRNATurnoverExperimentReference(
        dataset_name="toy",
        genome_reference=s.ReferenceGenome(
            species="Saccharomyces cerevisiae",
            strain="BY4741",
            assembly_set=SGD_S288C_R64,
            assembly_accession=SGD_S288C_R64_GENBANK_ACCESSION,
        ),
        environment_reference=environment,
        phenotype_reference=_phenotype(contrast=False),
    )
    return {"experiment": experiment.model_dump(), "reference": reference.model_dump()}


def _store() -> list[dict[str, Any]]:
    return [_record("YIL079C", "air1"), _record("YAL021C", "ccr4")]


def _verify(records: list[dict[str, Any]], expected_count: int = 2) -> Any:
    return v.verify_mrna_turnover_dataset(
        records,
        dataset_name="toy",
        provenance=_PROVENANCE,
        expected_count=expected_count,
    )


def test_a_clean_store_passes_every_family_rule_in_order() -> None:
    report = _verify(_store())
    assert report.passed
    assert report.dataset_name == "toy"
    assert [(r.level, r.name, r.passed) for r in report.results] == [
        (Level.L0, "structural", True),
        (Level.L1, "count", True),
        (Level.L1, "one_record_per_contrast", True),
        (Level.L1, "provenance_gaps", True),
        (Level.L2, "reference_side_carries_no_contrast", True),
        (Level.L3, "measurement_type_consistent", True),
        (Level.L3, "reference_shares_measurement_basis", True),
    ]
    by_name = {r.name: r for r in report.results}
    assert by_name["structural"].details["n_records"] == 2
    assert by_name["one_record_per_contrast"].details == {"n_pairs": 2, "repeated": []}
    assert by_name["reference_side_carries_no_contrast"].details == {
        "n_references": 2,
        "carrying": [],
    }
    assert by_name["reference_shares_measurement_basis"].details == {
        "n_pairs": 2,
        "differing": [],
    }


def test_a_count_off_its_oracle_and_a_schema_invalid_record_fail() -> None:
    records = _store()
    records[1]["experiment"]["phenotype"]["degradation_rate"] = {}
    report = _verify(records, expected_count=3)
    by_name = {r.name: r for r in report.results}
    assert not report.passed
    assert by_name["count"].details == {"observed": 2, "expected": 3}
    structural = by_name["structural"]
    assert (structural.passed, structural.details["n_failures"]) == (False, 1)
    assert structural.details["failures"][0]["index"] == 1


def test_two_records_of_one_genotype_and_environment_are_a_repeat() -> None:
    records = [_record("YIL079C", "air1"), _record("YIL079C", "air1")]
    result = v._l1_one_record_per_contrast(records)
    assert not result.passed
    assert result.details["n_pairs"] == 1
    assert len(result.details["repeated"]) == 1
    assert result.message == "1 genotype-environment pairs over 2 records; 1 repeated"
    # the same strain in another environment is another contrast
    records[1]["experiment"]["environment"]["temperature"]["value"] = 37.0
    assert v._l1_one_record_per_contrast(records).passed


def test_a_contrast_or_summary_on_a_reference_is_named_by_record_and_field() -> None:
    records = _store()
    sample = records[1]["experiment"]["phenotype"]
    reference = records[1]["reference"]["phenotype_reference"]
    reference["degradation_rate_contrast"] = copy.deepcopy(
        sample["degradation_rate_contrast"]
    )
    reference["global_fold_summary"] = {"condition": "ccr4", "reference": "WT"}
    result = v._l2_reference_side_carries_no_contrast(records)
    assert not result.passed
    assert result.details["carrying"] == [
        {"index": 1, "field": "degradation_rate_contrast"},
        {"index": 1, "field": "global_fold_summary"},
    ]
    assert result.message == "2 reference phenotypes; 2 contrast fields set"


def test_a_reference_on_another_basis_and_mixed_measurement_types_fail() -> None:
    records = _store()
    records[0]["reference"]["phenotype_reference"]["rate_time_unit"] = "per_hour"
    basis = v._l3_reference_shares_measurement_basis(records)
    assert not basis.passed
    assert basis.details["differing"] == [{"index": 0, "field": "rate_time_unit"}]

    records[1]["experiment"]["phenotype"]["measurement_type"] = "other_labeling"
    report = _verify(records)
    by_name = {r.name: r for r in report.results}
    assert not by_name["measurement_type_consistent"].passed
    assert by_name["measurement_type_consistent"].details["measurement_types"] == [
        "other_labeling",
        "toy_labeling",
    ]
    assert by_name["reference_shares_measurement_basis"].details["differing"] == [
        {"index": 0, "field": "rate_time_unit"},
        {"index": 1, "field": "measurement_type"},
    ]
    assert not report.passed
