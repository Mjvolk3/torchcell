# tests/torchcell/verification/test_fusion_fluorescence.py
# [[tests.torchcell.verification.test_fusion_fluorescence]]
# https://github.com/Mjvolk3/torchcell/tree/main/tests/torchcell/verification/test_fusion_fluorescence.py
"""``torchcell.verification.fusion_fluorescence`` on schema-built records.

The records are built with the Breker 2013 loader's own builders from a three-strain
synthetic release (the family's only loader), dumped the way a store holds them, so
every rule is exercised on the record shape it will meet. Each rule is shown to pass on
the faithful records and to fail on the one mutation it exists to catch.
"""

from __future__ import annotations

import copy
from typing import Any

import pytest

from torchcell.datamodels.schema import (
    GfpFluorescenceAbundanceExperiment,
    GfpFluorescenceAbundanceExperimentReference,
    ProteinLocalizationExperiment,
    ProteinLocalizationExperimentReference,
)
from torchcell.datasets.scerevisiae import breker2013 as b
from torchcell.verification import fusion_fluorescence as ff
from torchcell.verification.report import Level, Provenance

PROVENANCE = Provenance(source_uri="synthetic", citation_key="synthetic")
Record = dict[str, Any]


def _cells(
    median: float | None, sd: float | None, localization: str
) -> b.ConditionCells:
    return b.ConditionCells(
        median=median, sd=sd, fold_change=None, localization=localization
    )


def _row(orf: str, gene: str, starvation: b.ConditionCells) -> b.ReleaseRow:
    return b.ReleaseRow(
        orf=orf,
        gene=gene,
        cells={
            "Control": _cells(13.5, 3.78, "below threshold"),
            "Repeat 1": _cells(11.38, 2.79, "below threshold"),
            "Repeat 2": _cells(15.63, 3.42, "below threshold"),
            "DTT": _cells(15.96, 5.95, "cytosol"),
            "H2O2": _cells(17.55, 3.6, "nucleus,cytosol"),
            "Starvation": starvation,
        },
    )


ROWS = [
    _row("YOR367W", "SCP1", _cells(17.07, 5.82, "cytosol")),
    _row("YDL126C", "CDC48", _cells(None, None, "nucleus")),
    _row("YPR188C", "MLC2", _cells(20.16, 6.85, b.TECHNICAL_PROBLEM)),
]


def _records(leaf: str) -> list[Record]:
    """The stored form of every synthetic cell that carries a value on ``leaf``."""
    out: list[Record] = []
    for row in ROWS:
        for spec in b.CONDITIONS:
            culture = b.environment(spec)
            experiment: Any
            reference: Any
            if leaf == ff.INTENSITY:
                intensity = b.abundance_phenotype(row, spec)
                if intensity is None:
                    continue
                experiment = GfpFluorescenceAbundanceExperiment(
                    dataset_name="synthetic",
                    genotype=b.genotype(row),
                    environment=culture,
                    phenotype=intensity,
                )
                reference = GfpFluorescenceAbundanceExperimentReference(
                    dataset_name="synthetic",
                    genome_reference=b.S288C_GENOME,
                    environment_reference=culture,
                    phenotype_reference=intensity,
                )
            else:
                call = b.localization_phenotype(row, spec)
                if call is None:
                    continue
                experiment = ProteinLocalizationExperiment(
                    dataset_name="synthetic",
                    genotype=b.genotype(row),
                    environment=culture,
                    phenotype=call,
                )
                reference = ProteinLocalizationExperimentReference(
                    dataset_name="synthetic",
                    genome_reference=b.S288C_GENOME,
                    environment_reference=culture,
                    phenotype_reference=call,
                )
            out.append(
                {
                    "experiment": experiment.model_dump(),
                    "reference": reference.model_dump(),
                }
            )
    return out


def _report(records: list[Record], leaf: str, expected: int, **kwargs: Any) -> Any:
    return ff.verify_fusion_fluorescence_dataset_streaming(
        lambda: iter(records),
        dataset_name="synthetic",
        provenance=PROVENANCE,
        expected_count=expected,
        experiment_type=leaf,
        localization_vocabulary=b.LOCALIZATION_TERMS,
        **kwargs,
    )


def _by_name(report: Any) -> dict[str, Any]:
    return {result.name: result for result in report.results}


def test_intensity_records_pass_every_rule_of_the_leaf() -> None:
    records = _records(ff.INTENSITY)
    assert len(records) == 17
    report = _report(records, ff.INTENSITY, 17)
    rules = _by_name(report)
    assert report.passed
    assert [name for name in rules][:9] == [
        "structural",
        "count",
        "single_leaf",
        "strain_condition_uniqueness",
        "value_fidelity",
        "uncertainty_is_typed_or_gapped",
        "fusion_is_the_genotype",
        "readout_declared",
        "reference_is_own_measurement",
    ]
    assert "localization_vocabulary" not in rules
    assert rules["strain_condition_uniqueness"].details == {
        "n_records": 17,
        "n_keys": 17,
        "duplicates": [],
    }
    assert rules["uncertainty_is_typed_or_gapped"].details == {
        "n_records": 17,
        "n_with_spread": 17,
        "n_untyped": 0,
        "silent_absences": {},
    }
    assert rules["readout_declared"].details["readouts"] == {
        "microscopy_fluorescence": 17
    }
    assert report.levels_covered >= {Level.L0, Level.L1, Level.L2, Level.L3}


def test_localization_records_pass_and_count_their_terms() -> None:
    records = _records(ff.LOCALIZATION)
    assert len(records) == 17
    report = _report(records, ff.LOCALIZATION, 17)
    rules = _by_name(report)
    assert report.passed
    assert "value_fidelity" not in rules
    assert "uncertainty_is_typed_or_gapped" not in rules
    # 3 strains x 3 SD groups below threshold; DTT cytosol x 3; H2O2 two terms x 3;
    # starvation cytosol once and nucleus once (the third well failed).
    assert rules["localization_vocabulary"].details == {
        "n_records": 17,
        "term_counts": {"below threshold": 9, "cytosol": 7, "nucleus": 4},
        "unknown": [],
    }


def test_gene_universe_adds_report_class_rows_that_do_not_gate() -> None:
    records = _records(ff.INTENSITY)
    without = _by_name(_report(records, ff.INTENSITY, 17))
    report = _report(
        records, ff.INTENSITY, 17, sgd_genes={"YOR367W"}, gene_universe_label="tiny"
    )
    added = [r for r in report.results if r.name not in without]
    assert added
    assert any(not result.passed for result in added)
    assert all(result.finding_class.value == "report" for result in added)
    assert report.passed


def test_an_unknown_leaf_is_refused() -> None:
    with pytest.raises(ValueError, match="'fitness' is not a fusion-library leaf"):
        _report([], "fitness", 0)


def test_count_and_leaf_rules_name_what_is_wrong() -> None:
    records = _records(ff.INTENSITY)
    rules = _by_name(_report(records, ff.INTENSITY, 18))
    assert not rules["count"].passed
    mixed = records + _records(ff.LOCALIZATION)[:1]
    rules = _by_name(_report(mixed, ff.INTENSITY, 18))
    # A mixed store stops at the rule that names it: the leaf's own rules read
    # fields the other leaf's record does not carry.
    assert list(rules) == ["structural", "count", "single_leaf"]
    assert not rules["single_leaf"].passed
    assert rules["single_leaf"].details == {"n_records": 18, "n_off_leaf": 1}
    assert rules["single_leaf"].message == (
        "1 of 18 records are not gfp_fluorescence_abundance"
    )


def test_a_repeated_observation_fails_uniqueness_and_names_the_protein() -> None:
    records = _records(ff.INTENSITY)
    result = ff.l1_strain_condition_uniqueness([*records, copy.deepcopy(records[0])])
    assert not result.passed
    assert result.details == {"n_records": 18, "n_keys": 17, "duplicates": ["YOR367W"]}
    assert result.message == (
        "1 of 18 records repeat a (protein, environment, replicate)"
    )
    # The two SD repeats share a protein and an environment and differ only in the
    # replicate label, so the label is part of the identity.
    control, repeat_1 = records[0], records[1]
    assert control["experiment"]["environment"] == repeat_1["experiment"]["environment"]
    assert ff.strain_condition_key(control) != ff.strain_condition_key(repeat_1)


def _key(record: Record) -> tuple[str, str]:
    return b.record_key(record, b._condition_index())


def test_released_values_hold_in_both_directions() -> None:
    records = _records(ff.INTENSITY)
    released = b.released_abundance(ROWS)
    result = ff.l2_released_values(records, released, _key)
    assert result.passed
    assert result.message == (
        "all 17 records equal their released cells and all 17 released cells are stored"
    )

    drifted = copy.deepcopy(records)
    drifted[0]["experiment"]["phenotype"]["fluorescence_intensity"] = 13.6
    result = ff.l2_released_values(drifted, released, _key)
    assert not result.passed
    assert result.details["drifted"] == [
        {
            "key": "('YOR367W', 'Control')",
            "field": "fluorescence_intensity",
            "stored": 13.6,
            "released": 13.5,
        }
    ]

    result = ff.l2_released_values(records[1:], released, _key)
    assert not result.passed
    assert result.details["released_without_record"] == ["('YOR367W', 'Control')"]

    fewer = {key: value for key, value in released.items() if key[0] != "YPR188C"}
    result = ff.l2_released_values(records, fewer, _key)
    assert not result.passed
    assert len(result.details["not_in_release"]) == 6
    assert result.message == (
        "6 records are not in the release, 0 differ from it and 0 released cells "
        "have no record"
    )

    twice = [*records, copy.deepcopy(records[0])]
    assert not ff.l2_released_values(twice, released, _key).passed


def test_released_localization_terms_compare_as_ordered_lists() -> None:
    records = _records(ff.LOCALIZATION)
    released = b.released_localization(ROWS)
    assert ff.l2_released_values(records, released, _key).passed
    swapped = copy.deepcopy(records)
    two_terms = next(
        r for r in swapped if len(r["experiment"]["phenotype"]["localization"]) == 2
    )
    two_terms["experiment"]["phenotype"]["localization"].reverse()
    result = ff.l2_released_values(swapped, released, _key)
    assert not result.passed
    assert result.details["drifted"][0]["stored"] == ["cytosol", "nucleus"]
    assert result.details["drifted"][0]["released"] == ["nucleus", "cytosol"]


def test_same_never_equates_nan_and_compares_ints_with_floats() -> None:
    assert ff._same(13, 13.0)
    assert not ff._same(float("nan"), float("nan"))
    assert ff._same(["a"], ["a"])
    assert not ff._same(None, 1.0)


def test_a_term_outside_the_vocabulary_fails() -> None:
    records = copy.deepcopy(_records(ff.LOCALIZATION))
    records[0]["experiment"]["phenotype"]["localization"] = ["peroxisome"]
    result = ff.l3_localization_vocabulary(records, b.LOCALIZATION_TERMS)
    assert not result.passed
    assert result.details["unknown"] == ["peroxisome"]
    assert result.message == "1 stored terms are outside the declared vocabulary"
    assert not ff.l3_localization_vocabulary([], b.LOCALIZATION_TERMS).passed


@pytest.mark.parametrize(
    ("mutate", "n_perturbations"),
    [
        (lambda g: g["perturbations"][0].update(systematic_gene_name="YAL001C"), 1),
        (lambda g: g["perturbations"][0].update(tag="mCherry"), 1),
        (lambda g: g["perturbations"].append(dict(g["perturbations"][0])), 2),
        (lambda g: g["perturbations"].clear(), 0),
    ],
    ids=["other_gene", "other_tag", "two_edits", "no_edit"],
)
def test_a_genotype_that_is_not_the_one_fusion_fails(
    mutate: Any, n_perturbations: int
) -> None:
    records = copy.deepcopy(_records(ff.INTENSITY))
    mutate(records[0]["experiment"]["genotype"])
    result = ff.l3_fusion_is_the_genotype(records)
    assert not result.passed
    assert result.details == {
        "n_records": 17,
        "n_wrong": 1,
        "examples": [{"tagged_protein": "YOR367W", "n_perturbations": n_perturbations}],
    }
    assert not ff.l3_fusion_is_the_genotype([]).passed


@pytest.mark.parametrize(
    ("leaf", "field"),
    [
        (ff.INTENSITY, "intensity_units"),
        (ff.INTENSITY, "fluorophore"),
        (ff.LOCALIZATION, "assignment_method"),
        (ff.LOCALIZATION, "readout"),
    ],
)
def test_an_unnamed_readout_field_fails(leaf: str, field: str) -> None:
    records = copy.deepcopy(_records(leaf))
    assert ff.l3_readout_declared(records).passed
    records[0]["experiment"]["phenotype"][field] = " " if field != "readout" else None
    result = ff.l3_readout_declared(records)
    assert not result.passed
    assert result.details["n_missing"] == 1
    assert result.message == "1 of 17 records leave one unset"


def test_an_untyped_spread_or_a_silent_absence_fails() -> None:
    records = copy.deepcopy(_records(ff.INTENSITY))
    records[0]["experiment"]["phenotype"]["fluorescence_intensity_uncertainty_type"] = (
        None
    )
    records[1]["experiment"]["phenotype"]["provenance_gaps"] = [
        gap
        for gap in records[1]["experiment"]["phenotype"]["provenance_gaps"]
        if gap["field"] != "n_samples"
    ]
    result = ff.l3_uncertainty_is_typed_or_gapped(records)
    assert not result.passed
    assert result.details == {
        "n_records": 17,
        "n_with_spread": 17,
        "n_untyped": 1,
        "silent_absences": {"n_samples": 1},
    }
    assert result.message == ("1 spreads have no type and 1 absent fields have no gap")


def test_a_reference_that_is_not_the_record_fails() -> None:
    records = copy.deepcopy(_records(ff.INTENSITY))
    assert ff.l3_reference_is_own_measurement(records).passed
    records[0]["reference"]["phenotype_reference"]["fluorescence_intensity"] = 0.0
    records[1]["reference"]["environment_reference"]["duration_hours"] = 99.0
    result = ff.l3_reference_is_own_measurement(records)
    assert not result.passed
    assert result.details == {"n_records": 17, "n_differ": 2}
    assert not ff.l3_reference_is_own_measurement([]).passed
