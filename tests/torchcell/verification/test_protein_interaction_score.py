# tests/torchcell/verification/test_protein_interaction_score.py
# [[tests.torchcell.verification.test_protein_interaction_score]]
# https://github.com/Mjvolk3/torchcell/tree/main/tests/torchcell/verification/test_protein_interaction_score.py
"""The pooled protein-interaction score verifier's levels, each on hand-built records.

The family's identity is the genotype's own variant statement within one library and
one replicate, so the levels that matter are that key's uniqueness, the store's equality
with the release in both directions, and the phenotype naming the pair the genotype
carries. The end-to-end run over a built store is in
``tests/torchcell/datasets/scerevisiae/test_diss2018.py``; this module holds each level
against hand-built records, so a failure names the rule rather than the dataset (#1401).
"""

from __future__ import annotations

from typing import Any

from torchcell.verification import protein_interaction_score as pis
from torchcell.verification.report import FindingClass, Level


def _record(
    fos: str | None = "1aA",
    jun: str | None = "1aD",
    replicate_id: str | None = "1",
    **phenotype: Any,
) -> dict[str, Any]:
    """One record shaped like a stored one, with the phenotype fields overridden."""
    base: dict[str, Any] = {
        "interaction_score": 0.41,
        "measurement_type": "deeppca_dhfr_pca_ppi_score",
        "score_units": "relative enrichment, wild type = 1",
        "interactor_a": "Fos",
        "interactor_b": "Jun",
        "input_count": 11,
        "output_count": 1,
        "count_unit": "unique UMIs",
        "library_id": "trans",
        "n_samples": None,
        "replicate_id": replicate_id,
        "provenance_gaps": [],
    }
    base.update(phenotype)
    return {
        "experiment": {
            "phenotype": base,
            "genotype": {
                "perturbations": [
                    {"perturbed_gene_name": "FOS", "variant": fos},
                    {"perturbed_gene_name": "JUN", "variant": jun},
                ]
            },
        }
    }


def _key(fos: str, jun: str, replicate_id: str) -> pis.RecordKey:
    return ((("FOS", fos), ("JUN", jun)), "trans", replicate_id)


def test_record_key_reads_the_variants_the_library_and_the_replicate() -> None:
    assert pis.record_key(_record()) == _key("1aA", "1aD", "1")
    # a wild-type zipper has no variant: the key carries the empty string for it
    assert pis.record_key(_record(jun=None, replicate_id="3")) == _key("1aA", "", "3")


def test_uniqueness_is_per_variants_library_and_replicate() -> None:
    distinct = [_record(), _record(replicate_id="2"), _record(jun=None)]
    result = pis._l1_variant_replicate_uniqueness(pis.record_key(r) for r in distinct)
    assert (result.level, result.passed) == (Level.L1, True)
    assert result.details == {"n_records": 3, "n_keys": 3, "duplicates": []}

    repeated = [_record(), _record(interaction_score=0.9)]
    result = pis._l1_variant_replicate_uniqueness(pis.record_key(r) for r in repeated)
    assert result.passed is False
    assert result.message == "1 of 2 records repeat a key"
    assert result.details["duplicates"] == [repr(_key("1aA", "1aD", "1"))]


def test_units_declared_counts_the_assay_and_the_pair() -> None:
    result = pis._l3_units_declared([_record(), _record(replicate_id="2")])
    assert result.passed is True
    assert result.details == {
        "n_records": 2,
        "n_missing": 0,
        "measurement_types": {"deeppca_dhfr_pca_ppi_score": 2},
        "interactor_pairs": {"Fos x Jun": 2},
    }


def test_units_declared_refuses_a_blank_name_and_a_second_assay() -> None:
    blank = pis._l3_units_declared([_record(score_units=" ")])
    assert (blank.passed, blank.details["n_missing"]) == (False, 1)
    mixed = pis._l3_units_declared([_record(), _record(measurement_type="other_pca")])
    assert mixed.passed is False
    assert mixed.details["measurement_types"] == {
        "deeppca_dhfr_pca_ppi_score": 1,
        "other_pca": 1,
    }
    pairs = pis._l3_units_declared([_record(), _record(interactor_b="Fos")])
    assert pairs.passed is False
    assert pairs.details["interactor_pairs"] == {"Fos x Jun": 1, "Fos x Fos": 1}


def test_interactors_are_on_the_genotype_compares_names_case_insensitively() -> None:
    result = pis._l3_interactors_are_on_the_genotype([_record(), _record(jun=None)])
    assert result.passed is True
    assert result.message == "all 2 records carry both interactors on the genotype"

    absent = pis._l3_interactors_are_on_the_genotype(
        [_record(), _record(interactor_b="Myc")]
    )
    assert absent.passed is False
    assert absent.details["n_problems"] == 1
    assert absent.details["problems"] == [
        {"key": repr(_key("1aA", "1aD", "1")), "absent": ["Myc"]}
    ]


def test_replicate_design_is_stated_counts_replicates_and_aggregates() -> None:
    records = [
        _record(),
        _record(replicate_id="2"),
        _record(replicate_id=None, n_samples=3),
    ]
    result = pis._l3_replicate_design_is_stated(records)
    assert result.passed is True
    assert result.details == {
        "n_records": 3,
        "n_per_replicate": 2,
        "n_aggregate": 1,
        "n_neither": 0,
        "records_per_replicate": {"1": 1, "2": 1},
    }
    silent = pis._l3_replicate_design_is_stated([_record(replicate_id=None)])
    assert silent.passed is False
    assert silent.message == "1 of 1 records state neither a replicate nor an n"


def test_score_is_stated_or_gapped_counts_both_honest_forms() -> None:
    gap = [{"field": "interaction_score", "reason": "not_reported_by_primary"}]
    honest = pis._l3_score_is_stated_or_gapped(
        [_record(), _record(interaction_score=None, provenance_gaps=gap)]
    )
    assert honest.passed is True
    assert (honest.details["n_stated"], honest.details["n_gapped"]) == (1, 1)

    wrong = pis._l3_score_is_stated_or_gapped(
        [_record(interaction_score=None), _record(provenance_gaps=gap)]
    )
    assert wrong.passed is False
    assert [p["why"] for p in wrong.details["problems"]] == [
        "an absent score carries no gap",
        "a stated score also carries a gap",
    ]


def test_released_values_passes_when_store_and_release_are_the_same_set() -> None:
    records = [_record(), _record(replicate_id="2", interaction_score=0.42)]
    released: dict[pis.RecordKey, pis.Released] = {
        _key("1aA", "1aD", "1"): (0.41, 11, 1),
        _key("1aA", "1aD", "2"): (0.42, 11, 1),
    }
    result = pis.l2_released_values(records, released)
    assert (result.level, result.passed) == (Level.L2, True)
    assert result.details["max_abs_delta"] == 0.0
    assert (result.details["n_records"], result.details["n_released"]) == (2, 2)


def test_released_values_refuses_drift_an_extra_record_and_a_missing_one() -> None:
    released: dict[pis.RecordKey, pis.Released] = {
        _key("1aA", "1aD", "1"): (0.5, 11, 1),
        _key("1aA", "1aD", "2"): (0.41, 12, 1),
        _key("1aA", "1aD", "3"): (0.43, 13, 3),
    }
    records = [
        _record(),  # the score differs from the release's 0.5
        _record(replicate_id="2"),  # the input count differs from the release's 12
        _record(fos="1bE"),  # a variant the release does not list
    ]
    result = pis.l2_released_values(records, released)
    assert result.passed is False
    assert result.details["n_drifted"] == 2
    assert result.details["n_not_in_release"] == 1
    assert result.details["n_not_stored"] == 1
    assert result.details["not_stored"] == [repr(_key("1aA", "1aD", "3"))]
    assert result.details["not_in_release"] == [repr(_key("1bE", "1aD", "1"))]
    assert [d["counts_agree"] for d in result.details["drifted"]] == [True, False]
    assert result.message == (
        "1 records are not in the release, 2 differ from it and 1 released "
        "measurements are not stored"
    )


def test_released_values_refuses_a_stored_absence_the_release_states() -> None:
    released: dict[pis.RecordKey, pis.Released] = {
        _key("1aA", "1aD", "1"): (0.41, 11, 1)
    }
    result = pis.l2_released_values([_record(interaction_score=None)], released)
    assert result.passed is False
    assert result.details["max_abs_delta"] == float("inf")


def test_count_coverage_reports_rather_than_requires() -> None:
    records = [
        _record(),
        _record(replicate_id="2", input_count=7, output_count=0),
        _record(replicate_id="3", input_count=None, output_count=None),
    ]
    result = pis.l4_count_coverage(records)
    assert (result.level, result.passed) == (Level.L4, True)
    assert result.details == {
        "n_records": 3,
        "n_with_counts": 2,
        "n_zero_output": 1,
        "smallest_input": 7,
    }
    assert result.message == (
        "2 of 3 records carry the release's input and output counts; 1 scores rest "
        "on zero output observations (smallest input 7)"
    )
    none = pis.l4_count_coverage([_record(input_count=None, output_count=None)])
    assert none.message.endswith("0 scores rest on zero output observations")


def test_every_rule_of_the_family_is_a_gate_except_none_named_like_a_genome_rule() -> (
    None
):
    """No rule here compares a released name with the genome, so each one gates."""
    results = [
        pis._l1_variant_replicate_uniqueness([]),
        pis._l3_units_declared([]),
        pis._l3_interactors_are_on_the_genotype([]),
        pis._l3_replicate_design_is_stated([]),
        pis._l3_score_is_stated_or_gapped([]),
        pis.l2_released_values([], {}),
        pis.l4_count_coverage([]),
    ]
    assert {r.finding_class for r in results} == {FindingClass.gate}
    assert all(r.passed for r in results)
