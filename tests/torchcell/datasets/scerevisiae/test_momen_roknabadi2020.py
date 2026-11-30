# tests/torchcell/datasets/scerevisiae/test_momen_roknabadi2020.py
# [[tests.torchcell.datasets.scerevisiae.test_momen_roknabadi2020]]
# https://github.com/Mjvolk3/torchcell/tree/main/tests/torchcell/datasets/scerevisiae/test_momen_roknabadi2020.py
"""Momen-Roknabadi 2020 loader: the semisolid media, the arms, the released counts.

The encoding tests are pure (no build tree, no network). The mirror audit binds each
module-level ``SourcedValue`` to its verbatim quote and skips when the
``torchcell-library`` mirror is not mounted. The real-data tests at the end read the two
pinned Supplementary Data files out of the raw mirror and pin the exact per-sheet record
counts and the exact values of named records; they skip when the mirror is not mounted.
"""

from __future__ import annotations

import math
import os
import os.path as osp
from typing import cast

import pandas as pd
import pytest

from torchcell.datamodels.compound_identity import resolved_compound
from torchcell.datamodels.schema import (
    AssayType,
    ConcentrationUnit,
    EndpointRule,
    MeasurementType,
    PreCultureSource,
    SampleUnit,
    SmallMoleculePerturbation,
)
from torchcell.datasets.scerevisiae import momen_roknabadi2020 as m
from torchcell.verification.sourced import SourcedValue, audit_sourced_value

#: Records stored per released score sheet, measured on the pinned ``si8.xls``:
#: released ORFs x replicate columns minus the cells released as the text 'nan'.
EXPECTED_RECORDS = {
    m.SHEET_INDUCTION: 19546,
    m.SHEET_ADE_ARG_ALL: 31911,
    m.SHEET_ADE_ARG_PAM: 29995,
}
#: Released ORF rows per score sheet.
EXPECTED_ROWS = {
    m.SHEET_INDUCTION: 6618,
    m.SHEET_ADE_ARG_ALL: 6650,
    m.SHEET_ADE_ARG_PAM: 6423,
}
#: Replicate cells released as the text 'nan' (no number) per score sheet.
EXPECTED_EMPTY = {
    m.SHEET_INDUCTION: 308,
    m.SHEET_ADE_ARG_ALL: 1339,
    m.SHEET_ADE_ARG_PAM: 2120,
}
TOTAL_RELEASED_CELLS = 85219
TOTAL_RECORDS = 81452
HIT_LIST_ROWS = 1705


# --------------------------------------------------------------------------- #
# Media and host
# --------------------------------------------------------------------------- #
def test_the_two_screen_media_are_sc_dropouts_gelled_with_agarose() -> None:
    """SC-His drops histidine only; the drop-out arm also drops adenine and arginine."""
    assert [c.name for c in m.SC_HIS_SEMISOLID.dropouts] == ["L-histidine"]
    assert [c.name for c in m.SC_HIS_ADE_ARG_SEMISOLID.dropouts] == [
        "L-histidine",
        "adenine",
        "L-arginine",
    ]
    for media in (m.SC_HIS_SEMISOLID, m.SC_HIS_ADE_ARG_SEMISOLID):
        assert media.state == "solid"
        assert media.is_synthetic is True
        gel = [c for c in media.components if c.compound.name == "agarose"]
        assert len(gel) == 1
        assert gel[0].concentration is not None
        assert gel[0].concentration.value == 0.35
        assert gel[0].concentration.unit == ConcentrationUnit.percent_w_v


def test_the_gelled_state_keeps_the_authors_semisolid_wording() -> None:
    """``Media.state`` has no semisolid member, so the authors' sentence is the quote."""
    assert m.MEDIA_STATE.value == "solid"
    assert "allow the media to gel" in m.MEDIA_STATE.quote
    assert m.MEDIA_STATE.note is not None
    assert "semisolid" in m.MEDIA_STATE.note


def test_the_host_background_is_by4741_pending_brachmann() -> None:
    """The paper names BY4741 and states no genotype, so every allele is a gap."""
    assert m.HOST_GENOME.strain == "BY4741"
    assert m.HOST_GENOME.ploidy == "haploid"
    background = m.HOST_GENOME.background
    assert background is not None
    assert background.name == "BY4741"
    assert background.alleles
    reasons = {gap.reason.value for gap in background.provenance_gaps}
    assert reasons == {"deferred_pending_source_review"}


# --------------------------------------------------------------------------- #
# Arms, sheets and the released labels they are keyed by
# --------------------------------------------------------------------------- #
def test_each_sheet_names_its_treatment_and_control_arm() -> None:
    induction = m.SHEET_SPECS[m.SHEET_INDUCTION]
    assert induction.treatment.label == "SC-His+ATc"
    assert induction.control.label == "SC-His-ATc"
    assert induction.duration_hours == 24.0
    for sheet in (m.SHEET_ADE_ARG_ALL, m.SHEET_ADE_ARG_PAM):
        spec = m.SHEET_SPECS[sheet]
        assert spec.treatment.label == "SC-His-Ade-Arg+ATc"
        assert spec.control.label == "SC-His+ATc"
        assert spec.duration_hours is None


def test_the_two_adenine_arginine_sheets_are_told_apart_by_units() -> None:
    """Same comparison, different guide set: the readout text and screen_id differ."""
    all_guides = m.SHEET_SPECS[m.SHEET_ADE_ARG_ALL]
    pam = m.SHEET_SPECS[m.SHEET_ADE_ARG_PAM]
    assert all_guides.units != pam.units
    assert "ALL of the gene's gRNAs" in all_guides.units
    assert "0-150 bp upstream of the TSS" in pam.units
    assert all_guides.sheet != pam.sheet


@pytest.mark.parametrize(
    ("column", "expected"),
    [
        ("Essential_Dosage_Sensitivity_Depletion_Score_Rep_1", "Rep_1"),
        ("Essential_Dosage_Sensitivity_Depletion_Score _Rep_3", "Rep_3"),
        ("Arg_Ade_Depletion_Score_Rep_5", "Rep_5"),
    ],
)
def test_the_replicate_label_is_the_released_token(column: str, expected: str) -> None:
    assert m.replicate_label(column) == expected


def test_a_column_without_a_replicate_token_is_refused() -> None:
    with pytest.raises(ValueError, match="no replicate token"):
        m.replicate_label("Arg_Ade_Depletion_Score_Average")


def test_arm_replicate_counts_are_read_off_the_released_labels() -> None:
    counts = m.arm_replicate_counts(
        ["SC-His-ATc Rep 1", "SC-His-ATc Rep 2", "SC-His+ATc Rep 1"]
    )
    assert counts == {"SC-His-ATc": 2, "SC-His+ATc": 1}


def test_a_sample_column_that_is_not_arm_rep_k_is_refused() -> None:
    with pytest.raises(ValueError, match="is not '<arm> Rep <k>'"):
        m.arm_replicate_counts(["SC-His+ATc"])


# --------------------------------------------------------------------------- #
# Record shape
# --------------------------------------------------------------------------- #
def _dataset() -> m.CrispriDepletionMomenRoknabadi2020Dataset:
    return m.CrispriDepletionMomenRoknabadi2020Dataset.__new__(
        m.CrispriDepletionMomenRoknabadi2020Dataset
    )


def test_an_induced_arm_carries_the_sourced_atc_dose_and_an_uninduced_one_none() -> (
    None
):
    dataset = _dataset()
    spec = m.SHEET_SPECS[m.SHEET_INDUCTION]
    treated = dataset._environment(spec, spec.treatment)
    control = dataset._environment(spec, spec.control)
    assert control.perturbations == []
    assert len(treated.perturbations) == 1
    atc = cast(SmallMoleculePerturbation, treated.perturbations[0])
    assert atc.compound is not None
    assert atc.compound.name == resolved_compound("anhydrotetracycline").name
    assert atc.concentration.value == 0.25
    assert atc.concentration.unit == ConcentrationUnit.ug_per_ml
    assert treated.media.name == control.media.name


def test_the_drop_out_arm_runs_on_the_adenine_arginine_medium() -> None:
    dataset = _dataset()
    spec = m.SHEET_SPECS[m.SHEET_ADE_ARG_ALL]
    treated = dataset._environment(spec, spec.treatment)
    control = dataset._environment(spec, spec.control)
    assert treated.media.name == m.SC_HIS_ADE_ARG_SEMISOLID.name
    assert control.media.name == m.SC_HIS_SEMISOLID.name
    assert len(control.perturbations) == 1


def test_the_unstated_screen_conditions_are_typed_gaps() -> None:
    """Temperature, aerobicity, vessel, agitation and starting OD are not stated."""
    dataset = _dataset()
    spec = m.SHEET_SPECS[m.SHEET_INDUCTION]
    environment = dataset._environment(spec, spec.treatment)
    assert environment.temperature is None
    assert environment.aerobicity is None
    assert {gap.field for gap in environment.provenance_gaps} == {
        "temperature",
        "aerobicity",
        "auxotroph_supplements",
        "duration_generations",
    }
    culture = environment.culture_format
    assert culture is not None
    assert {gap.field for gap in culture.provenance_gaps} == {
        "vessel",
        "shaking_rpm",
        "inoculum_od600",
    }
    assert culture.working_volume_ul == 250000.0
    assert culture.inoculum_cells_per_strain == 450.0
    assert culture.endpoint == EndpointRule.fixed_duration


def test_the_drop_out_comparison_has_no_stated_exposure_time() -> None:
    dataset = _dataset()
    spec = m.SHEET_SPECS[m.SHEET_ADE_ARG_ALL]
    environment = dataset._environment(spec, spec.treatment)
    assert environment.duration_hours is None
    assert {"duration_hours", "duration_generations"} <= {
        gap.field for gap in environment.provenance_gaps
    }
    culture = environment.culture_format
    assert culture is not None
    assert culture.endpoint is None
    assert "endpoint" in {gap.field for gap in culture.provenance_gaps}


def test_the_pre_culture_is_the_thawed_library_recovered_for_two_hours() -> None:
    dataset = _dataset()
    spec = m.SHEET_SPECS[m.SHEET_INDUCTION]
    pre_culture = dataset._environment(spec, spec.treatment).pre_culture
    assert pre_culture is not None
    assert pre_culture.source == PreCultureSource.thaw_recovery
    assert pre_culture.duration_hours == 2.0
    assert pre_culture.medium is None


def test_a_record_is_one_replicate_with_no_dispersion() -> None:
    dataset = _dataset()
    spec = m.SHEET_SPECS[m.SHEET_ADE_ARG_PAM]
    phenotype = m.CrispriDepletionMomenRoknabadi2020Dataset._phenotype(
        -8.1392, spec, "Rep_1"
    )
    assert phenotype.measurement_type == MeasurementType.z_score
    assert phenotype.assay_type == AssayType.pooled_competitive_growth_barcode
    assert phenotype.environment_response == -8.1392
    assert phenotype.n_samples == 1
    assert phenotype.sample_unit == SampleUnit.biological_replicate
    assert phenotype.replicate_id == "Rep_1"
    assert phenotype.screen_id == m.SHEET_ADE_ARG_PAM
    assert phenotype.environment_response_se is None
    assert {gap.field for gap in phenotype.provenance_gaps} == {
        "environment_response_uncertainty",
        "environment_response_uncertainty_type",
        "environment_response_se",
    }
    assert {gap.reason.value for gap in phenotype.provenance_gaps} == {
        "not_applicable_single_measurement"
    }
    del dataset


def test_the_target_is_stored_as_released_with_no_guide() -> None:
    """A gene-level score names no spacer, so the construct carries the effector only."""
    genotype = m.CrispriDepletionMomenRoknabadi2020Dataset._genotype("YGL234W")
    assert len(genotype.perturbations) == 1
    perturbation = genotype.perturbations[0]
    assert perturbation.perturbation_type == "crispr_interference"
    assert perturbation.systematic_gene_name == "YGL234W"
    assert perturbation.perturbed_gene_name == "YGL234W"
    assert perturbation.crispr.effector == "dCas9-Mxi1"
    assert perturbation.crispr.guide_sequence is None
    assert perturbation.crispr.n_guides is None


def test_the_reference_is_the_control_arms_zero_over_its_released_cultures() -> None:
    dataset = _dataset()
    dataset.name = "CrispriDepletionMomenRoknabadi2020Dataset"
    spec = m.SHEET_SPECS[m.SHEET_INDUCTION]
    environment = dataset._environment(spec, spec.control)
    reference = dataset._reference(spec, environment, 3)
    phenotype = reference.phenotype_reference
    assert phenotype.environment_response == 0.0
    assert phenotype.n_samples == 3
    assert phenotype.replicate_id is None
    assert phenotype.screen_id == m.SHEET_INDUCTION
    assert reference.genome_reference.strain == "BY4741"


# --------------------------------------------------------------------------- #
# Provenance
# --------------------------------------------------------------------------- #
def _library_root() -> str | None:
    data_root = os.environ.get("DATA_ROOT")
    if data_root is None:
        return None
    root = osp.join(data_root, "torchcell-library")
    return root if osp.isdir(root) else None


def test_every_sourced_value_is_backed_by_its_verbatim_quote() -> None:
    root = _library_root()
    if root is None:
        pytest.skip("torchcell-library mirror not mounted")
    values = [value for value in vars(m).values() if isinstance(value, SourcedValue)]
    assert values, "the loader must carry module-level SourcedValues"
    for value in values:
        result = audit_sourced_value(value, root)
        assert result.passed, f"{value.value!r}: {result.message}"


def test_the_media_label_conflict_is_recorded_on_the_uninduced_arm() -> None:
    """The Methods' 'C) SC-His-Arg-Ade without ATc' disagrees with the data's label."""
    assert m.UNINDUCED_ARM.value == "SC-His-ATc"
    assert m.UNINDUCED_ARM.note is not None
    assert "C) SC-His-Arg-Ade without ATc" in m.UNINDUCED_ARM.note


# --------------------------------------------------------------------------- #
# Real data: the pinned Supplementary Data files in the raw mirror
# --------------------------------------------------------------------------- #
def _mirror() -> str | None:
    data_root = os.environ.get("DATA_ROOT")
    if data_root is None:
        return None
    root = osp.join(data_root, m.RAW_DIR_REL, "si")
    files = [m.SCORES_FILENAME, m.FREQUENCY_FILENAME]
    return root if all(osp.isfile(osp.join(root, name)) for name in files) else None


def _scores(sheet: str, header: int | None = 0) -> pd.DataFrame:
    root = _mirror()
    if root is None:
        pytest.skip("the Momen-Roknabadi 2020 raw mirror is not mounted")
    return pd.read_excel(
        osp.join(root, m.SCORES_FILENAME), sheet_name=sheet, header=header
    )


@pytest.mark.parametrize("sheet", list(EXPECTED_RECORDS))
def test_the_released_cells_of_each_sheet_are_what_the_loader_stores(
    sheet: str,
) -> None:
    """Released rows x replicate columns, minus the empty cells, is the record count."""
    frame = _scores(sheet)
    assert [str(name) for name in frame.columns] == m.SHEET_COLUMNS[sheet]
    assert len(frame) == EXPECTED_ROWS[sheet]
    columns = m.replicate_columns(sheet)
    released = len(frame) * len(columns)
    empty = int(frame[columns].isna().sum().sum())
    assert empty == EXPECTED_EMPTY[sheet]
    assert released - empty == EXPECTED_RECORDS[sheet]


@pytest.mark.parametrize("sheet", list(EXPECTED_RECORDS))
def test_every_unstored_replicate_cell_is_the_released_text_nan(sheet: str) -> None:
    """Read with NA parsing off: each unstored cell is 'nan', the rest finite floats.

    So no blank cell, no other missing-value token and no infinite score hides behind
    the count of unstored cells.
    """
    root = _mirror()
    if root is None:
        pytest.skip("the Momen-Roknabadi 2020 raw mirror is not mounted")
    frame = pd.read_excel(
        osp.join(root, m.SCORES_FILENAME),
        sheet_name=sheet,
        keep_default_na=False,
        na_filter=False,
    )
    cells = [value for column in m.replicate_columns(sheet) for value in frame[column]]
    text = [value for value in cells if isinstance(value, str)]
    numbers = [value for value in cells if not isinstance(value, str)]
    assert set(text) == {"nan"}
    assert len(text) == EXPECTED_EMPTY[sheet]
    assert len(numbers) == EXPECTED_RECORDS[sheet]
    assert all(math.isfinite(float(value)) for value in numbers)


def test_the_three_sheets_total_the_builds_record_count() -> None:
    assert sum(EXPECTED_RECORDS.values()) == TOTAL_RECORDS
    assert (
        sum(EXPECTED_RECORDS.values()) + sum(EXPECTED_EMPTY.values())
        == TOTAL_RELEASED_CELLS
    )


@pytest.mark.parametrize("sheet", list(EXPECTED_RECORDS))
def test_no_sheet_repeats_an_orf(sheet: str) -> None:
    frame = _scores(sheet)
    orfs = frame["ORF"].astype(str)
    assert not orfs.duplicated().any()


@pytest.mark.parametrize("sheet", list(EXPECTED_RECORDS))
def test_the_released_average_is_the_stouffer_combination(sheet: str) -> None:
    """Which is why it is not stored: it is a function of the stored records."""
    frame = _scores(sheet)
    reps = frame[m.replicate_columns(sheet)]
    n = reps.notna().sum(axis=1)
    assert int((n == 0).sum()) == 0
    derived = reps.sum(axis=1, skipna=True) / n.pow(0.5)
    deviation = float((derived - frame[m.average_column(sheet)]).abs().max())
    assert deviation < m.STOUFFER_TOLERANCE


@pytest.mark.parametrize(
    ("sheet", "orf", "expected"),
    [
        (m.SHEET_INDUCTION, "YLR075W", [-13.632624, -12.812794, -13.295375]),
        (
            m.SHEET_ADE_ARG_ALL,
            "YGL234W",
            [-12.850731, -13.786302, -14.237905, -4.630743, -4.517676],
        ),
        (
            m.SHEET_ADE_ARG_PAM,
            "YOL058W",
            [-8.139225, -7.123334, -9.347342, -5.34303, -5.314471],
        ),
    ],
)
def test_named_records_hold_the_released_values(
    sheet: str, orf: str, expected: list[float]
) -> None:
    """RPL10 (YLR075W) on induction; ADE5,7 and ARG1 in the adenine/arginine drop-out."""
    frame = _scores(sheet)
    row = frame[frame["ORF"].astype(str) == orf]
    assert len(row) == 1
    values = [float(row.iloc[0][column]) for column in m.replicate_columns(sheet)]
    assert len(values) == len(expected)
    for got, want in zip(values, expected, strict=True):
        assert math.isclose(got, want, rel_tol=0, abs_tol=1e-06)


def test_a_gene_with_a_missing_replicate_stores_only_its_released_cells() -> None:
    """YLR075W in the drop-out sheet releases 3 of 5 replicates, so it stores 3."""
    frame = _scores(m.SHEET_ADE_ARG_ALL)
    row = frame[frame["ORF"].astype(str) == "YLR075W"]
    cells = row[m.replicate_columns(m.SHEET_ADE_ARG_ALL)].iloc[0]
    assert int(cells.isna().sum()) == 2
    assert int(cells.notna().sum()) == 3


def test_the_hit_list_sheet_adds_no_value_and_every_orf_is_stored() -> None:
    hits = _scores(m.SHEET_HITS, header=None)
    assert len(hits) == HIT_LIST_ROWS
    assert hits.shape[1] == 2
    induction = _scores(m.SHEET_INDUCTION)
    stored = set(induction["ORF"].astype(str))
    assert set(hits[0].astype(str)) <= stored


def test_the_arm_replicate_counts_come_from_the_pinned_frequency_table() -> None:
    root = _mirror()
    if root is None:
        pytest.skip("the Momen-Roknabadi 2020 raw mirror is not mounted")
    header = pd.read_csv(osp.join(root, m.FREQUENCY_FILENAME), nrows=0)
    counts = m.arm_replicate_counts([str(name) for name in header.columns][1:])
    assert counts == m.EXPECTED_ARM_REPLICATES
    assert counts[m.SHEET_SPECS[m.SHEET_INDUCTION].control.label] == 3
    assert counts[m.SHEET_SPECS[m.SHEET_ADE_ARG_ALL].control.label] == 5
