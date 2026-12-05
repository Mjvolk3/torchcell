# tests/torchcell/verification/test_ribosome_profiling.py
# [[tests.torchcell.verification.test_ribosome_profiling]]
# https://github.com/Mjvolk3/torchcell/tree/main/tests/torchcell/verification/test_ribosome_profiling.py
"""The ribosome-profiling translation family gate (#1318): each rule passes on a
well-formed store and fails on the one defect it exists to catch.

Records are built from the schema classes and dumped the way a loader stores them, so
L0 validates real records: two replicates of one unperturbed strain in one medium.
"""

from __future__ import annotations

import copy
from typing import Any

from torchcell.datamodels.media import YPD_LIQUID
from torchcell.datamodels.schema import (
    Environment,
    Genotype,
    ReferenceGenome,
    RibosomeProfilingTranslationExperiment,
    RibosomeProfilingTranslationExperimentReference,
    RibosomeProfilingTranslationPhenotype,
    Temperature,
)
from torchcell.sequence.genome.registry import (
    SGD_S288C_R64,
    SGD_S288C_R64_GENBANK_ACCESSION,
)
from torchcell.verification.report import Provenance
from torchcell.verification.ribosome_profiling import (
    l2_released_counts,
    verify_ribosome_profiling_dataset,
)
from torchcell.verification.sourced import ProvenanceGap, ProvenanceGapReason

MEASUREMENT_TYPE = "ribosome_profiling_downsampled_orf_read_count"
RELEASED: dict[str | None, dict[str, dict[str, int]]] = {
    "A": {
        "ribosome_footprint_count": {"YAL001C": 12, "YAL002W": 0},
        "mrna_count": {"YAL001C": 30, "YAL002W": 7},
    },
    "B": {
        "ribosome_footprint_count": {"YAL001C": 15, "YAL002W": 1},
        "mrna_count": {"YAL001C": 28, "YAL002W": 9},
    },
}
PROVENANCE = Provenance(
    source_uri="TableS5.xlsx",
    citation_key="mcmanusRibosomeProfilingReveals2013",
    sha256="0" * 64,
    method="test fixture",
)


def _environment() -> Environment:
    return Environment(
        media=YPD_LIQUID,
        temperature=Temperature(value=30.0),
        aerobicity=None,
        provenance_gaps=[
            ProvenanceGap(
                field="aerobicity",
                reason=ProvenanceGapReason.not_reported_by_primary,
                note="no oxygen regime stated",
            )
        ],
    )


def _record(replicate: str) -> dict[str, Any]:
    phenotype = RibosomeProfilingTranslationPhenotype(
        ribosome_footprint_count=RELEASED[replicate]["ribosome_footprint_count"],
        mrna_count=RELEASED[replicate]["mrna_count"],
        measurement_type=MEASUREMENT_TYPE,
        replicate_id=replicate,
    )
    experiment = RibosomeProfilingTranslationExperiment(
        dataset_name="ribosome_profiling_test",
        genotype=Genotype(perturbations=[]),
        environment=_environment(),
        phenotype=phenotype,
    )
    reference = RibosomeProfilingTranslationExperimentReference(
        dataset_name="ribosome_profiling_test",
        genome_reference=ReferenceGenome(
            species="Saccharomyces cerevisiae",
            strain="GSY83",
            assembly_set=SGD_S288C_R64,
            assembly_accession=SGD_S288C_R64_GENBANK_ACCESSION,
        ),
        environment_reference=_environment(),
        phenotype_reference=phenotype.model_copy(),
    )
    return {"experiment": experiment.model_dump(), "reference": reference.model_dump()}


def _records() -> list[dict[str, Any]]:
    return [_record("A"), _record("B")]


def _results(records: list[dict[str, Any]], expected_count: int = 2) -> dict[str, Any]:
    report = verify_ribosome_profiling_dataset(
        records,
        dataset_name="ribosome_profiling_test",
        provenance=PROVENANCE,
        expected_count=expected_count,
    )
    return {result.name: result for result in report.results}


def test_a_well_formed_store_passes_every_rule_in_order() -> None:
    report = verify_ribosome_profiling_dataset(
        _records(),
        dataset_name="ribosome_profiling_test",
        provenance=PROVENANCE,
        expected_count=2,
    )
    assert [(r.level.name, r.name, r.passed) for r in report.results] == [
        ("L0", "structural", True),
        ("L1", "count", True),
        ("L1", "one_record_per_sample", True),
        ("L1", "reference_gene_keys_match", True),
        ("L2", "counts_are_integers", True),
        ("L3", "measurement_type_consistent", True),
    ]
    assert report.passed
    results = {r.name: r for r in report.results}
    assert results["one_record_per_sample"].details == {"n_samples": 2, "n_repeated": 0}
    assert results["counts_are_integers"].details == {"n_values": 8, "bad": []}


def test_count_fails_when_a_replicate_is_missing() -> None:
    results = _results([_record("A")])
    assert not results["count"].passed
    assert results["count"].details == {"observed": 1, "expected": 2}
    assert results["one_record_per_sample"].passed


def test_structural_fails_on_a_negative_count() -> None:
    records = _records()
    records[0]["experiment"]["phenotype"]["ribosome_footprint_count"]["YAL001C"] = -1
    results = _results(records)
    assert not results["structural"].passed
    assert results["structural"].details["n_failures"] == 1


def test_a_replicate_stored_twice_fails_one_record_per_sample() -> None:
    results = _results([_record("A"), _record("A")])
    assert not results["one_record_per_sample"].passed
    assert results["one_record_per_sample"].details == {"n_samples": 1, "n_repeated": 1}
    assert results["one_record_per_sample"].message == (
        "1 samples; 1 stored more than once"
    )


def test_an_empty_store_fails_the_sample_and_integer_rules() -> None:
    results = _results([], expected_count=0)
    assert results["count"].passed
    assert not results["one_record_per_sample"].passed
    assert not results["counts_are_integers"].passed


def test_a_reference_keyed_on_other_genes_fails() -> None:
    records = _records()
    reference = records[1]["reference"]["phenotype_reference"]
    del reference["ribosome_footprint_count"]["YAL002W"]
    results = _results(records)
    assert not results["reference_gene_keys_match"].passed
    assert results["reference_gene_keys_match"].details == {"differing_records": [1]}


def test_a_float_or_bool_count_fails_counts_are_integers() -> None:
    records = _records()
    records[0]["experiment"]["phenotype"]["ribosome_footprint_count"]["YAL001C"] = 12.0
    records[1]["experiment"]["phenotype"]["mrna_count"]["YAL002W"] = True
    results = _results(records)
    assert not results["counts_are_integers"].passed
    assert results["counts_are_integers"].details == {
        "n_values": 8,
        "bad": ["ribosome_footprint_count:YAL001C", "mrna_count:YAL002W"],
    }


def test_mixed_measurement_types_fail() -> None:
    records = _records()
    records[1]["experiment"]["phenotype"]["measurement_type"] = "raw_read_count"
    results = _results(records)
    assert not results["measurement_type_consistent"].passed


def test_released_counts_pass_when_every_cell_matches() -> None:
    result = l2_released_counts(_records(), RELEASED)
    assert (result.level.name, result.name, result.passed) == (
        "L2",
        "released_counts",
        True,
    )
    assert result.details == {"n_values": 8, "mismatches": []}
    assert result.message == "8 released cells compared; 0 differ"


def test_released_counts_name_a_changed_a_missing_and_an_extra_gene() -> None:
    records = _records()
    phenotype_a = records[0]["experiment"]["phenotype"]
    phenotype_a["ribosome_footprint_count"]["YAL001C"] = 13
    del phenotype_a["mrna_count"]["YAL002W"]
    records[1]["experiment"]["phenotype"]["mrna_count"]["YAL003W"] = 4
    result = l2_released_counts(records, RELEASED)
    assert not result.passed
    assert result.details == {
        "n_values": 9,
        "mismatches": [
            "A:ribosome_footprint_count:YAL001C",
            "A:mrna_count:YAL002W",
            "B:mrna_count:YAL003W",
        ],
    }


def test_released_counts_refuse_a_replicate_the_release_does_not_name() -> None:
    records = copy.deepcopy(_records())
    records[1]["experiment"]["phenotype"]["replicate_id"] = "C"
    result = l2_released_counts(records, RELEASED)
    assert not result.passed
    assert result.details["mismatches"] == ["replicate 'C' is not released"]
    assert result.details["n_values"] == 4


def test_released_counts_fail_on_an_empty_store() -> None:
    assert not l2_released_counts([], RELEASED).passed
