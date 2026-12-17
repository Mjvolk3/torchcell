# tests/torchcell/verification/test_protein_fluorescence.py
# [[tests.torchcell.verification.test_protein_fluorescence]]
# https://github.com/Mjvolk3/torchcell/tree/main/tests/torchcell/verification/test_protein_fluorescence.py
"""The protein-fluorescence rules on hand-written records, one failure per rule.

The records are plain dicts shaped like a stored record's ``experiment`` and
``reference``: two strains (YAL001C, YBR002C) read as the mean intensity per cell in
one session. The streaming gate itself runs over real built records in
``tests/torchcell/datasets/scerevisiae/test_valenti2025.py``.
"""

from __future__ import annotations

from typing import Any

from torchcell.verification import protein_fluorescence as pf
from torchcell.verification.report import Level

UNITS = "arbitrary units, 500 ms exposure"
ENVIRONMENT: dict[str, Any] = {"media": {"name": "SD"}, "duration_hours": 0.5}


def _record(
    gene: str = "YAL001C",
    value: float = 300.0,
    sd: float | None = 25.0,
    n: int | None = 40,
    **phenotype: Any,
) -> dict[str, Any]:
    own: dict[str, Any] = {
        "protein_fluorescence": value,
        "protein_fluorescence_uncertainty": sd,
        "protein_fluorescence_uncertainty_type": None if sd is None else "sample_sd",
        "n_samples": n,
        "sample_unit": None if n is None else "cell",
        "quantity": "mean_intensity_per_cell",
        "tagged_protein": gene,
        "reporter_gene": "eGFP",
        "readout": "microscopy_fluorescence",
        "signal_units": UNITS,
    }
    own.update(phenotype)
    control = {
        "protein_fluorescence": 146.0,
        "quantity": "mean_intensity_per_cell",
        "tagged_protein": None,
        "reporter_gene": "eGFP",
        "readout": "microscopy_fluorescence",
        "signal_units": UNITS,
    }
    return {
        "experiment": {"phenotype": own, "environment": dict(ENVIRONMENT)},
        "reference": {"phenotype_reference": control},
    }


def test_reading_key_is_the_gene_quantity_units_and_environment() -> None:
    key = pf.reading_key(_record())
    assert key == (
        "YAL001C",
        "mean_intensity_per_cell",
        UNITS,
        '{"duration_hours": 0.5, "media": {"name": "SD"}}',
    )
    # the same strain in the same medium at another exposure is another reading
    assert pf.reading_key(_record(signal_units="arbitrary units, 1,000 ms")) != key
    assert pf.environment_signature({"b": 1, "a": 2}) == '{"a": 2, "b": 1}'


def test_reading_uniqueness_counts_redundant_records_against_the_declaration() -> None:
    keys = [pf.reading_key(r) for r in (_record(), _record("YBR002C"), _record())]
    undeclared = pf.l1_reading_uniqueness(keys)
    assert (undeclared.level, undeclared.name) == (Level.L1, "reading_uniqueness")
    assert not undeclared.passed
    assert undeclared.details == {
        "n_records": 3,
        "n_keys": 2,
        "n_duplicated": 1,
        "expected_duplicated": 0,
        "duplicates": ["YAL001C / mean_intensity_per_cell"],
    }
    assert pf.l1_reading_uniqueness(keys, expected_duplicated=1).passed
    unique = pf.l1_reading_uniqueness(keys[:2])
    assert unique.passed
    assert unique.message == (
        "2 records over 2 distinct (tagged gene, quantity, units, environment) keys; "
        "0 repeats, 0 declared"
    )
    # a declared repeat the store does not hold fails as well
    assert not pf.l1_reading_uniqueness(keys[:2], expected_duplicated=1).passed


def test_uncertainty_over_cells_requires_what_the_spread_is_over() -> None:
    complete = pf.l2_uncertainty_over_cells(
        [_record(), _record("YBR002C", sd=None, n=None)]
    )
    assert complete.passed
    assert complete.details == {
        "n_records": 2,
        "n_with_uncertainty": 1,
        "n_samples_typed_gap": 0,
        "incomplete": [],
    }
    assert complete.message.startswith("1 of 2 records state a spread")
    for broken in (
        _record(n=None),
        _record(n=0),
        _record(sd=-1.0),
        _record(sample_unit=None),
        _record(protein_fluorescence_uncertainty_type=None),
    ):
        result = pf.l2_uncertainty_over_cells([broken])
        assert not result.passed
        assert result.details["incomplete"] == ["YAL001C"]
        assert result.message == "1+ records state a spread without what it is over"


def test_uncertainty_over_cells_accepts_a_typed_gap_on_the_cell_count() -> None:
    """A release that prints the SD and not the number of cells behind it states the
    count as a typed gap; a gap on another field does not stand in for it.
    """
    gapped = _record(n=None, sample_unit="cell")
    gapped["experiment"]["phenotype"]["provenance_gaps"] = [{"field": "n_samples"}]
    result = pf.l2_uncertainty_over_cells([gapped, _record("YBR002C")])
    assert result.passed
    assert result.details["n_samples_typed_gap"] == 1
    assert "(1 a typed gap instead)" in result.message
    other = _record(n=None, sample_unit="cell")
    other["experiment"]["phenotype"]["provenance_gaps"] = [{"field": "replicate_id"}]
    assert not pf.l2_uncertainty_over_cells([other]).passed
    # a stated count of zero is wrong whatever the gaps say
    zero = _record(n=0)
    zero["experiment"]["phenotype"]["provenance_gaps"] = [{"field": "n_samples"}]
    assert not pf.l2_uncertainty_over_cells([zero]).passed


def test_released_values_consumes_one_released_triplet_per_record() -> None:
    first, second = _record(), _record("YBR002C", 80.0, 5.0, 12)
    released = {
        pf.reading_key(first): [(300.0, 25.0, 40)],
        pf.reading_key(second): [(80.0, 5.0, 12)],
    }
    exact = pf.l2_released_values([first, second], released)
    assert (exact.level, exact.name, exact.passed) == (
        Level.L2,
        "released_values",
        True,
    )
    assert exact.details["n_released"] == 2 and exact.details["n_unconsumed"] == 0
    # the store may hold only what the release holds, and all of it
    missing_row = pf.l2_released_values([first], released)
    assert not missing_row.passed and missing_row.details["n_unconsumed"] == 1
    outside = pf.l2_released_values(
        [first, second], {pf.reading_key(first): [(300.0, 25.0, 40)]}
    )
    assert not outside.passed
    assert outside.details["unknown"] == ["YBR002C / mean_intensity_per_cell"]
    # one released triplet backs one record: a second copy has nothing left to consume
    copied = pf.l2_released_values([first, first, second], released)
    assert not copied.passed and len(copied.details["unknown"]) == 1
    # an ORF the release lists twice is two triplets under one key, in either order
    twice = {pf.reading_key(first): [(300.0, 25.0, 40), (310.0, 20.0, 38)]}
    both = pf.l2_released_values([_record(value=310.0, sd=20.0, n=38), first], twice)
    assert both.passed


def test_released_values_names_a_drifted_center_spread_or_count() -> None:
    record = _record()
    key = pf.reading_key(record)
    for released in (
        (301.0, 25.0, 40),
        (300.0, 24.0, 40),
        (300.0, 25.0, 41),
        (300.0, None, 40),
    ):
        result = pf.l2_released_values([record], {key: [released]})
        assert not result.passed
        assert result.details["drifted"] == [
            {
                "tagged_protein": "YAL001C",
                "stored": (300.0, 25.0, 40),
                "released": released,
            }
        ]
        assert result.details["n_unconsumed"] == 1
    assert pf.l2_released_values(
        [record], {key: [(300.5, 25.0, 40)]}, tolerance=0.5
    ).passed
    bare = _record(sd=None, n=None)
    assert pf.l2_released_values(
        [bare], {pf.reading_key(bare): [(300.0, None, None)]}
    ).passed


def test_units_declared_needs_units_reporter_readout_and_quantity() -> None:
    named = pf.l3_units_declared([_record(), _record("YBR002C")])
    assert named.passed
    assert named.details == {
        "n_records": 2,
        "n_missing": 0,
        "readout_quantity": {"microscopy_fluorescence / mean_intensity_per_cell": 2},
    }
    for field in ("signal_units", "reporter_gene", "readout", "quantity"):
        blank: dict[str, Any] = {field: ""}
        result = pf.l3_units_declared([_record(), _record(**blank)])
        assert not result.passed, field
        assert result.message == "1 of 2 records leave one of them unset"


def test_reference_must_be_the_untagged_control_of_the_same_reading() -> None:
    assert pf.l3_reference_is_the_untagged_control(
        [_record(), _record("YBR002C")]
    ).passed
    tagged = _record()
    tagged["reference"]["phenotype_reference"]["tagged_protein"] = "YAL001C"
    other_quantity = _record()
    other_quantity["reference"]["phenotype_reference"]["quantity"] = (
        "total_intensity_per_cell"
    )
    untagged_record = _record()
    untagged_record["experiment"]["phenotype"]["tagged_protein"] = None
    result = pf.l3_reference_is_the_untagged_control(
        [_record(), tagged, other_quantity, untagged_record]
    )
    assert not result.passed
    assert [m["index"] for m in result.details["mismatched"]] == [1, 2, 3]
    assert result.details["mismatched"][1]["reference_quantity"] == (
        "total_intensity_per_cell"
    )
    assert result.message == (
        "3+ of 4 references are not the untagged control of the record's reading"
    )
