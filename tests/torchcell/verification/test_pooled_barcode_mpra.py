# tests/torchcell/verification/test_pooled_barcode_mpra.py
# [[tests.torchcell.verification.test_pooled_barcode_mpra]]
# https://github.com/Mjvolk3/torchcell/tree/main/tests/torchcell/verification/test_pooled_barcode_mpra.py
"""``torchcell.verification.pooled_barcode_mpra`` level checks on hand-built records.

Each test builds the few records one rule needs (shaped like a stored record's dump)
and asserts the exact verdict, counts and named offenders, so a rule that stopped
looking at its field would fail here rather than pass a real store silently.
"""

from __future__ import annotations

from typing import Any

from torchcell.verification import pooled_barcode_mpra as pbm

SEQUENCE = "ACGTACGTAC"
GAP = {"field": "dna_count", "reason": "not_reported_by_primary"}


def _record(**phenotype: Any) -> dict[str, Any]:
    """One record shaped like a stored one, with the phenotype fields overridden."""
    base: dict[str, Any] = {
        "rna_count": 20,
        "dna_count": 10,
        "sequence_id": "oligo_1",
        "library_id": "TSS",
        "replicate_id": "T_1",
        "reporter_gene": "yEGFP",
        "count_units": "barcode reads summed per oligo",
        "provenance_gaps": [],
    }
    base.update(phenotype)
    return {
        "experiment": {
            "phenotype": base,
            "genotype": {
                "perturbations": [
                    {
                        "promoter_variant_id": base["sequence_id"],
                        "promoter_sequence": SEQUENCE,
                    }
                ]
            },
        }
    }


def test_sample_key_is_library_sequence_and_sample() -> None:
    assert pbm.sample_key(_record()["experiment"]["phenotype"]) == (
        "TSS",
        "oligo_1",
        "T_1",
    )
    assert pbm.COUNT_FIELDS == ("rna_count", "dna_count")


def test_sample_key_uniqueness_keeps_replicates_apart_and_names_a_repeat() -> None:
    a = ("TSS", "oligo_1", "T_1")
    b = ("TSS", "oligo_1", "T_2")
    c = ("Upstream", "oligo_1", "T_1")
    passing = pbm._l1_sample_key_uniqueness([a, b, c])
    assert passing.passed
    assert passing.details == {"n_records": 3, "n_keys": 3, "duplicates": []}
    failing = pbm._l1_sample_key_uniqueness([a, b, a])
    assert not failing.passed
    assert failing.details["duplicates"] == [["TSS", "oligo_1", "T_1"]]
    assert failing.message == "1 of 3 records repeat a (library, sequence, sample)"


def test_units_declared_counts_the_reporters_and_refuses_a_blank() -> None:
    passing = pbm._l3_units_declared([_record(), _record(replicate_id="T_2")])
    assert passing.passed
    assert passing.details == {
        "n_records": 2,
        "n_missing": 0,
        "reporters": {"yEGFP": 2},
    }
    for blank in ({"count_units": " "}, {"reporter_gene": ""}):
        failing = pbm._l3_units_declared([_record(), _record(**blank)])
        assert not failing.passed
        assert failing.details["n_missing"] == 1


def test_sequence_is_the_genotype_reports_the_alphabet_and_never_gates_on_it() -> None:
    odd = _record(sequence_id="oligo_2")
    odd["experiment"]["genotype"]["perturbations"][0]["promoter_sequence"] = "ACGTN"
    result = pbm._l3_sequence_is_the_genotype([_record(), odd])
    assert result.passed
    assert result.details["sequence_lengths"] == {10: 1, 5: 1}
    assert result.details["n_not_acgt"] == 1


def test_sequence_is_the_genotype_refuses_another_id_and_a_second_promoter() -> None:
    other = _record()
    other["experiment"]["genotype"]["perturbations"][0]["promoter_variant_id"] = "x"
    two = _record(sequence_id="oligo_3")
    two["experiment"]["genotype"]["perturbations"] *= 2
    none = _record(sequence_id="oligo_4")
    none["experiment"]["genotype"]["perturbations"] = [{"promoter_sequence": None}]
    result = pbm._l3_sequence_is_the_genotype([_record(), other, two, none])
    assert not result.passed
    assert result.message == "3 of 4 records do not"
    assert result.details["problems"] == [
        {
            "sequence_id": "oligo_1",
            "why": "the genotype's variant id is not the phenotype's sequence id",
        },
        {"sequence_id": "oligo_3", "why": "2 promoter-bearing perturbations"},
        {"sequence_id": "oligo_4", "why": "0 promoter-bearing perturbations"},
    ]


def test_count_is_stated_or_gapped_counts_both_honest_forms_per_field() -> None:
    records = [
        _record(),
        _record(replicate_id="T_3", dna_count=None, provenance_gaps=[GAP]),
        _record(replicate_id="T_2", rna_count=0, dna_count=0),
    ]
    result = pbm._l3_count_is_stated_or_gapped(records)
    assert result.passed
    assert result.details["n_stated"] == {"rna_count": 3, "dna_count": 2}
    assert result.details["n_gapped"] == {"rna_count": 0, "dna_count": 1}


def test_count_is_stated_or_gapped_refuses_a_silent_none_and_a_gapped_value() -> None:
    silent = _record(dna_count=None)
    gapped_value = _record(replicate_id="T_2", provenance_gaps=[GAP])
    result = pbm._l3_count_is_stated_or_gapped([silent, gapped_value])
    assert not result.passed
    assert [(p["field"], p["why"]) for p in result.details["problems"]] == [
        ("dna_count", "an absent count carries no gap"),
        ("dna_count", "a stated count also carries a gap"),
    ]
    assert result.message == "2 counts over 2 records are neither stated nor gapped"


def test_released_counts_matches_the_release_absence_included() -> None:
    records = [
        _record(),
        _record(replicate_id="T_3", rna_count=7, dna_count=None, provenance_gaps=[GAP]),
    ]
    released: dict[pbm.SampleKey, tuple[int | None, int | None]] = {
        ("TSS", "oligo_1", "T_1"): (20, 10),
        ("TSS", "oligo_1", "T_3"): (7, None),
    }
    result = pbm.l2_released_counts(records, released)
    assert result.passed
    assert result.details["n_absent_agree"] == 1
    assert result.details["n_released"] == 2


def test_released_counts_refuses_drift_a_stranger_and_an_unstored_cell() -> None:
    records = [
        _record(rna_count=21),
        _record(replicate_id="T_9"),
        _record(replicate_id="T_3", dna_count=0),
    ]
    released: dict[pbm.SampleKey, tuple[int | None, int | None]] = {
        ("TSS", "oligo_1", "T_1"): (20, 10),
        ("TSS", "oligo_1", "T_3"): (20, None),
        ("TSS", "oligo_2", "T_1"): (1, 1),
    }
    result = pbm.l2_released_counts(records, released)
    assert not result.passed
    assert result.details["not_in_release"] == [["TSS", "oligo_1", "T_9"]]
    assert result.details["drifted"] == [
        {"key": ["TSS", "oligo_1", "T_1"], "stored": [21, 10], "released": [20, 10]},
        {"key": ["TSS", "oligo_1", "T_3"], "stored": [20, 0], "released": [20, None]},
    ]
    assert result.details["n_released_without_record"] == 1
    assert result.message == (
        "3 records differ from the release or are not in it, and 1 released cell "
        "pairs have no record"
    )


def test_sample_coverage_reports_rather_than_requires() -> None:
    records = [
        _record(),
        _record(sequence_id="oligo_2"),
        _record(replicate_id="T_3", dna_count=None, provenance_gaps=[GAP]),
        _record(library_id="Upstream", replicate_id="U_A"),
    ]
    result = pbm.l4_sample_coverage(records)
    assert result.passed
    assert result.details["coverage"] == {
        "TSS": {
            "T_1": {"n_records": 2, "rna_count": 2, "dna_count": 2},
            "T_3": {"n_records": 1, "rna_count": 1, "dna_count": 0},
        },
        "Upstream": {"U_A": {"n_records": 1, "rna_count": 1, "dna_count": 1}},
    }
    assert result.message == (
        "4 records over 2 libraries and 3 samples; 1 samples state no DNA count"
    )
