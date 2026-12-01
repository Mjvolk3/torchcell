# tests/torchcell/datasets/scerevisiae/test_guo2018.py
"""Guo 2018 loader: the released counts, named values, the contig split, the held-out controls.

The pure tests (layout, the alpha audit, the environments) run anywhere; everything that
reads a supplementary table skips when the sha256-pinned raw mirror is not mounted.
"""

from __future__ import annotations

import os
import os.path as osp
from pathlib import Path

import openpyxl
import pytest

from torchcell.datamodels.media import SC_URA
from torchcell.datamodels.schema import (
    AssayType,
    ConcentrationUnit,
    CrisprDeletionPerturbation,
    GeneAdditionPerturbation,
    MeasurementType,
    ReleasedIdentifierPerturbation,
    SampleUnit,
    SmallMoleculePerturbation,
)
from torchcell.datasets.scerevisiae import guo2018 as g
from torchcell.literature.manifest import ArtifactRecord, Manifest
from torchcell.verification.sourced import SourcedValue, audit_sourced_value


def _si(name: str) -> str | None:
    """Path of one supplementary table in the raw mirror, or None when unmounted."""
    data_root = os.environ.get("DATA_ROOT")
    if data_root is None:
        return None
    path = osp.join(data_root, g.RAW_DIR_REL, "si", name)
    return path if osp.exists(path) else None


def _table(name: str) -> str:
    """The mirror path of one table, skipping the test when the mirror is absent."""
    path = _si(name)
    if path is None:
        pytest.skip("Guo 2018 raw mirror not mounted")
    return path


# --------------------------------------------------------------------------- #
# The released contig layout.
# --------------------------------------------------------------------------- #
def test_the_contig_layout_is_the_methods_own_blocks() -> None:
    assert g.CONTIG_LENGTH == 235
    assert len(g.AMPLICON_HEAD) == 18 and len(g.AMPLICON_TAIL) == 18
    assert len(g.SGTAIL) == 99
    assert g.SGTAIL == g.SGTAIL_SOURCE.value
    assert g.AMPLICON_HEAD == g.AMPLICON_PRIMERS.value[0]
    assert g.AMPLICON_HEAD in g.AMPLICON_PRIMERS.quote
    assert g.AMPLICON_PRIMERS.value[1] == "GCGAATTGGGTACCATGT"


def test_split_guide_donor_returns_the_n20_and_the_80_nt_donor() -> None:
    contig = (
        g.AMPLICON_HEAD
        + "A" * g.GUIDE_LENGTH
        + g.SGTAIL
        + "C" * g.DONOR_LENGTH
        + g.AMPLICON_TAIL
    )
    assert g.split_guide_donor(contig) == ("A" * 20, "C" * 80)


def test_split_guide_donor_refuses_a_contig_without_the_constant_blocks() -> None:
    contig = "T" * g.CONTIG_LENGTH
    with pytest.raises(ValueError, match="constant blocks"):
        g.split_guide_donor(contig)
    with pytest.raises(ValueError, match="235"):
        g.split_guide_donor("ACGT")


def test_normalize_contig_strips_the_one_padded_excel_cell() -> None:
    contig = (
        g.AMPLICON_HEAD
        + "A" * g.GUIDE_LENGTH
        + g.SGTAIL
        + "C" * g.DONOR_LENGTH
        + g.AMPLICON_TAIL
    )
    padded = contig + g.EXCEL_ILLEGAL_ESCAPE * 1279 + g.EXCEL_PRIVATE_USE
    assert len(padded) == 9189
    assert g.normalize_contig(padded) == contig


# --------------------------------------------------------------------------- #
# The Bonferroni call is a function of the released p-value.
# --------------------------------------------------------------------------- #
def test_each_tables_alpha_is_0_05_over_its_targeting_members() -> None:
    assert g.TILING_ALPHA == pytest.approx(0.05 / g.TILING_TESTS, rel=1e-12)
    assert g.SUBSTITUTION_ALPHA == pytest.approx(0.05 / g.SUBSTITUTION_TESTS, rel=1e-12)
    assert g.ORF_ALPHA == pytest.approx(0.05 / g.ORF_TESTS, rel=1e-12)


def _measurement(**kwargs: object) -> g.Measurement:
    base: dict[str, object] = {
        "library": g.LIBRARY_TILING,
        "screen": g.SCREEN_TILING,
        "member_name": "sgs1Δ1_20",
        "target": "SGS1",
        "target_class": None,
        "contig": None,
        "log2_fold_change": -1.0,
        "p_value": 0.5,
        "significance_call": "False",
        "significant": False,
        "is_control": False,
    }
    base.update(kwargs)
    return g.Measurement(**base)  # type: ignore[arg-type]


def test_the_bonferroni_cell_is_parsed_over_a_closed_vocabulary() -> None:
    assert g.parse_significance_call("TRUE**") == ("TRUE**", True)
    assert g.parse_significance_call(True) == ("True", True)
    assert g.parse_significance_call(False) == ("False", False)
    with pytest.raises(ValueError, match="unknown Bonferroni call"):
        g.parse_significance_call("TRUE*")
    with pytest.raises(ValueError, match="unknown Bonferroni call"):
        g.parse_significance_call("yes")


def test_the_starred_calls_of_supplementary_data_1_are_kept_verbatim() -> None:
    """77 of the tiling table's calls are the TEXT 'TRUE**'; the mark is undefined."""
    tiling = g.read_tiling(_table(g.TILING_FILENAME))
    assert g.released_call_spellings(tiling) == {"False": 297, "TRUE**": 77, "True": 7}
    starred = [m for m in tiling if m.significance_call == "TRUE**"]
    assert len(starred) == 77
    assert all(m.significant for m in starred)
    assert all(m.p_value < g.TILING_ALPHA for m in starred)
    # The seven unstarred TRUE rows obey the same identity, so the asterisks state no
    # second threshold: both spellings are exactly p < alpha.
    plain = [m for m in tiling if m.significance_call == "True"]
    assert len(plain) == 7
    assert all(m.p_value < g.TILING_ALPHA for m in plain)
    assert max(m.p_value for m in plain) == 9.25276690963934e-05
    # The other two tables use booleans only.
    assert g.released_call_spellings(
        g.read_substitutions(_table(g.SUBSTITUTION_FILENAME))
    ) == {"False": 463, "True": 65}
    assert g.released_call_spellings(g.read_orf_smorf(_table(g.ORF_FILENAME))) == {
        "False": 2437,
        "True": 203,
    }


def test_the_significance_audit_refuses_a_call_that_is_not_p_below_alpha() -> None:
    good = _measurement(p_value=1e-9, significant=True)
    g.audit_significance_calls([good], g.TILING_ALPHA)
    bad = _measurement(p_value=0.5, significant=True)
    with pytest.raises(RuntimeError, match="Bonferroni call"):
        g.audit_significance_calls([bad], g.TILING_ALPHA)


# --------------------------------------------------------------------------- #
# Released rows, stored records, held-out controls.
# --------------------------------------------------------------------------- #
def test_supplementary_data_1_releases_381_rows_237_of_them_targeting() -> None:
    measurements = g.read_tiling(_table(g.TILING_FILENAME))
    assert len(measurements) == g.TILING_ROWS == 381
    assert sum(1 for m in measurements if not m.is_control) == g.TILING_TESTS == 237
    assert sum(1 for m in measurements if m.is_control) == 144
    assert {m.screen for m in measurements} == {"40 mM HU"}


def test_supplementary_data_2_releases_132_rows_at_four_hu_doses() -> None:
    measurements = g.read_substitutions(_table(g.SUBSTITUTION_FILENAME))
    assert len(measurements) == 4 * g.SUBSTITUTION_ROWS == 528
    assert sum(1 for m in measurements if not m.is_control) == 456
    assert sum(1 for m in measurements if m.is_control) == 72
    assert {m.screen for m in measurements} == {
        "5mM HU",
        "10mM HU",
        "20mM HU",
        "40mM HU",
    }


def test_supplementary_data_3_releases_660_rows_in_four_screens() -> None:
    measurements = g.read_orf_smorf(_table(g.ORF_FILENAME))
    assert len(measurements) == 4 * g.ORF_ROWS == 2640
    assert sum(1 for m in measurements if not m.is_control) == 2488
    assert sum(1 for m in measurements if m.is_control) == 152
    assert {m.screen for m in measurements} == {
        "Essentiality screen",
        "Heat screen",
        "HU screen",
        "FLU screen",
    }
    essentiality = [m for m in measurements if m.screen == "Essentiality screen"]
    classes = {m.target_class for m in essentiality}
    assert classes == {
        "Essential ORFs",
        "Non-essential ORFs",
        "smORFs",
        "No target controls",
    }
    assert sum(1 for m in essentiality if m.target_class == "Essential ORFs") == 42
    assert sum(1 for m in essentiality if m.target_class == "Non-essential ORFs") == 265
    assert sum(1 for m in essentiality if m.target_class == "smORFs") == 315


def test_the_held_out_rows_are_exactly_the_non_targeting_controls() -> None:
    tiling = g.read_tiling(_table(g.TILING_FILENAME))
    controls = [m for m in tiling if m.is_control]
    assert len(controls) == 144
    assert controls[0].member_name == "control_junkguide+junkdonor_1"
    assert all(m.target is None for m in controls)
    orf = g.read_orf_smorf(_table(g.ORF_FILENAME))
    orf_controls = [m for m in orf if m.is_control]
    assert len(orf_controls) == 152
    assert {m.target_class for m in orf_controls} == {"No target controls"}
    assert all(m.contig is None for m in orf_controls)


# --------------------------------------------------------------------------- #
# Named records, value for value.
# --------------------------------------------------------------------------- #
def test_the_first_tiling_member_carries_its_released_values() -> None:
    measurements = g.read_tiling(_table(g.TILING_FILENAME))
    (member,) = [m for m in measurements if m.member_name == "sgs1Δ1_20"]
    assert member.log2_fold_change == -3.9444
    assert member.p_value == 2.02212032195328e-47
    assert member.significant is True
    assert member.target == "SGS1"
    assert member.contig is not None and len(member.contig) == 235
    phenotype = g.phenotype_for(member, g.TILING_ALPHA)
    assert phenotype.environment_response == -3.9444
    assert phenotype.environment_response_p_value == 2.02212032195328e-47
    assert phenotype.measurement_type is MeasurementType.log2_ratio
    assert phenotype.assay_type is AssayType.pooled_competitive_growth_barcode
    assert phenotype.n_samples == 2
    assert phenotype.sample_unit is SampleUnit.biological_replicate
    assert phenotype.screen_id == "40 mM HU"
    assert phenotype.environment_response_p_value_adjusted is None
    assert phenotype.p_value_adjustment_method is None


def test_the_catalytic_k706_substitution_is_depleted_at_every_hu_dose() -> None:
    measurements = g.read_substitutions(_table(g.SUBSTITUTION_FILENAME))
    k706 = {m.screen: m for m in measurements if m.member_name == "Ala_K706"}
    assert set(k706) == {"5mM HU", "10mM HU", "20mM HU", "40mM HU"}
    assert k706["5mM HU"].log2_fold_change == -1.9289
    assert k706["5mM HU"].p_value == 6.42465e-05
    assert k706["40mM HU"].log2_fold_change == -2.9699
    assert k706["40mM HU"].p_value == 1.15109e-11
    assert k706["10mM HU"].significant is False


def test_a_named_orf_and_a_named_smorf_carry_their_released_values() -> None:
    measurements = g.read_orf_smorf(_table(g.ORF_FILENAME))
    by_screen = {
        (m.member_name, m.screen): m
        for m in measurements
        if m.member_name in {"YHR099W", "YBL026W"}
    }
    tra1 = by_screen[("YHR099W", "Essentiality screen")]
    assert tra1.target_class == "Essential ORFs"
    assert tra1.log2_fold_change == -4.1037
    assert tra1.p_value == 6.03514046664819e-12
    assert tra1.significant is True
    smorf = by_screen[("YBL026W", "Essentiality screen")]
    assert smorf.target_class == "smORFs"
    assert smorf.log2_fold_change == -6.3683
    assert by_screen[("YBL026W", "Heat screen")].log2_fold_change == 0.938091394
    assert by_screen[("YBL026W", "FLU screen")].p_value == 0.00155732880381431


def test_the_orf_member_stores_its_spacer_and_donor_on_a_crispr_deletion() -> None:
    measurements = g.read_orf_smorf(_table(g.ORF_FILENAME))
    (member,) = [
        m
        for m in measurements
        if m.member_name == "YHR099W" and m.screen == "Essentiality screen"
    ]
    genotype = g.genotype_for(member)
    deletion = next(
        p for p in genotype.perturbations if isinstance(p, CrisprDeletionPerturbation)
    )
    assert deletion.systematic_gene_name == "YHR099W"
    assert deletion.crispr.effector == "SpCas9"
    assert deletion.crispr.guide_sequence == "AGATCGAGCAATTCGCCAGT"
    assert deletion.donor_sequence is not None
    assert len(deletion.donor_sequence) == 80
    assert deletion.state == "absent"


def test_the_sgs1_member_is_stored_under_the_released_allele_label() -> None:
    member = _measurement(member_name="Ala_H908", library=g.LIBRARY_SUBSTITUTION)
    genotype = g.genotype_for(member)
    released = next(
        p
        for p in genotype.perturbations
        if isinstance(p, ReleasedIdentifierPerturbation)
    )
    assert released.systematic_gene_name == "SGS1"
    assert released.strain_label == "Ala_H908"
    assert released.released_kind == "sequence_allele"
    assert released.crispr is None
    assert released.strain_id == "YAC2563"


def test_every_record_carries_the_cas9_cassette_with_a_typed_placement_gap() -> None:
    genotype = g.genotype_for(_measurement())
    cassette = next(
        p for p in genotype.perturbations if isinstance(p, GeneAdditionPerturbation)
    )
    assert cassette.systematic_gene_name == "cas9"
    assert cassette.integration_locus == "HO"
    assert cassette.construct_name == "AC6218"
    assert cassette.placement is None
    assert "placement" in cassette.gapped_fields()
    assert g.BACKGROUND_GENES == frozenset({"cas9"})


def test_a_control_row_is_never_given_a_genotype() -> None:
    with pytest.raises(ValueError, match="held out"):
        g.genotype_for(_measurement(target=None, is_control=True))


# --------------------------------------------------------------------------- #
# Environments.
# --------------------------------------------------------------------------- #
def test_the_sgs1_screens_are_sc_ura_at_30_c_with_their_hu_dose() -> None:
    test_env, control_env = g.environments_for(g.SCREEN_TILING)
    assert test_env.media is SC_URA
    assert test_env.temperature is not None and test_env.temperature.value == 30.0
    (hu,) = test_env.perturbations
    assert isinstance(hu, SmallMoleculePerturbation)
    assert hu.compound.name == "hydroxyurea"
    assert hu.concentration.value == 40.0
    assert hu.concentration.unit is ConcentrationUnit.millimolar
    assert control_env.perturbations == []
    assert test_env.aerobicity is None
    assert "aerobicity" in test_env.gapped_fields()
    doses = []
    for label, dose, _column in g.SUBSTITUTION_SCREENS:
        env, _ = g.environments_for(label)
        (compound,) = env.perturbations
        assert isinstance(compound, SmallMoleculePerturbation)
        doses.append(compound.concentration.value)
        assert compound.concentration.value == dose
    assert doses == [5.0, 10.0, 20.0, 40.0]


def test_the_four_smorf_screens_carry_the_released_stresses() -> None:
    essentiality_test, essentiality_control = g.environments_for("Essentiality screen")
    assert essentiality_test.perturbations == []
    assert essentiality_test.temperature == essentiality_control.temperature
    assert g.UNPERTURBED_RECORDS == 622
    heat_test, heat_control = g.environments_for("Heat screen")
    assert heat_test.temperature is not None and heat_test.temperature.value == 37.0
    assert (
        heat_control.temperature is not None and heat_control.temperature.value == 30.0
    )
    hu_test, _ = g.environments_for("HU screen")
    (hu,) = hu_test.perturbations
    assert isinstance(hu, SmallMoleculePerturbation)
    assert hu.compound.name == "hydroxyurea"
    assert hu.concentration.value == 100.0
    flu_test, _ = g.environments_for("FLU screen")
    (flu,) = flu_test.perturbations
    assert isinstance(flu, SmallMoleculePerturbation)
    assert flu.compound.name == "fluconazole"
    assert flu.concentration.value == 25.0
    assert flu.concentration.unit is ConcentrationUnit.ug_per_ml


def test_an_unknown_screen_is_refused() -> None:
    with pytest.raises(ValueError, match="unknown screen"):
        g.environments_for("no such screen")


# --------------------------------------------------------------------------- #
# Phenotype provenance.
# --------------------------------------------------------------------------- #
def test_no_dispersion_is_asserted_because_none_is_released() -> None:
    phenotype = g.phenotype_for(_measurement(), g.TILING_ALPHA)
    assert phenotype.environment_response_uncertainty is None
    assert phenotype.environment_response_uncertainty_type is None
    assert phenotype.environment_response_se is None
    assert phenotype.gapped_fields() == {
        "environment_response_uncertainty",
        "environment_response_uncertainty_type",
        "environment_response_se",
    }
    reasons = {gap.reason for gap in phenotype.provenance_gaps}
    assert reasons == {"not_reported_by_primary"}


def test_the_reference_is_the_control_arm_at_log2_fc_zero() -> None:
    reference = g.reference_phenotype(g.LIBRARY_TILING, g.SCREEN_TILING, g.TILING_ALPHA)
    assert reference.environment_response == 0.0
    assert reference.environment_response_p_value is None
    assert reference.n_samples == 2
    assert "FC_i" in (reference.units or "")


def test_the_reference_genome_is_the_parent_the_cas9_cassette_went_into() -> None:
    """YAC2370, not YAC2563: the Cas9 cassette is an edit in the genotype."""
    genome = g.reference_genome()
    assert genome.strain == "YAC2370" == g.PARENT_STRAIN.value
    assert genome.strain != g.BACKGROUND_STRAIN.value
    assert genome.assembly_accession == "GCA_000146045.2"
    assert genome.assembly_accession == g.ASSEMBLY.value
    cassette = g.cas9_cassette()
    assert cassette.integration_locus == "HO"
    assert "YAC2370" in g.PARENT_STRAIN.quote


def test_the_outgrowth_is_the_released_two_days() -> None:
    assert g.DURATION_HOURS.value == 48.0
    assert "grown for 2 d." in g.DURATION_HOURS.quote
    for screen in ("40 mM HU", "Essentiality screen", "Heat screen", "FLU screen"):
        test_env, control_env = g.environments_for(screen)
        assert test_env.duration_hours == 48.0
        assert control_env.duration_hours == 48.0


# --------------------------------------------------------------------------- #
# Dataset classes.
# --------------------------------------------------------------------------- #
def test_each_dataset_class_names_its_own_pinned_table() -> None:
    assert g.CrisprSgs1TilingGuo2018Dataset.table == (
        "si/si4.xlsx",
        "si4.xlsx",
        g.TILING_SHA256,
    )
    assert g.CrisprSgs1SubstitutionGuo2018Dataset.table[1] == "si5.xlsx"
    assert g.CrisprOrfSmorfDeletionGuo2018Dataset.table[1] == "si6.xlsx"
    assert g.CrisprOrfSmorfDeletionGuo2018Dataset.alpha == g.ORF_ALPHA
    for cls in (
        g.CrisprSgs1TilingGuo2018Dataset,
        g.CrisprSgs1SubstitutionGuo2018Dataset,
        g.CrisprOrfSmorfDeletionGuo2018Dataset,
    ):
        instance = cls.__new__(cls)
        assert cls.raw_file_names.fget(instance) == [cls.table[1]]  # type: ignore[attr-defined]


def test_the_record_stream_skips_the_controls_and_keeps_every_target() -> None:
    dataset = g.CrisprSgs1TilingGuo2018Dataset.__new__(g.CrisprSgs1TilingGuo2018Dataset)
    dataset.name = "CrisprSgs1TilingGuo2018Dataset"
    measurements = g.read_tiling(_table(g.TILING_FILENAME))
    records = list(g.CrisprSgs1TilingGuo2018Dataset._records(dataset, measurements))
    assert len(records) == 237
    first_measurement, experiment, reference = records[0]
    assert first_measurement.member_name == "sgs1Δ1_20"
    assert experiment.phenotype.environment_response == -3.9444
    assert reference.phenotype_reference.environment_response == 0.0
    assert experiment.environment.perturbations
    assert reference.environment_reference.perturbations == []


# --------------------------------------------------------------------------- #
# Provenance.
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
    values = [value for value in vars(g).values() if isinstance(value, SourcedValue)]
    assert len(values) >= 15
    for value in values:
        result = audit_sourced_value(value, root)
        assert result.passed, f"{value.value!r}: {result.message}"


# --------------------------------------------------------------------------- #
# The table readers on small workbooks written in each table's column layout, so the
# parsing runs where the raw mirror is not mounted.
# --------------------------------------------------------------------------- #
def _contig(guide: str) -> str:
    """A released-layout contig whose N20 is one repeated base."""
    return (
        g.AMPLICON_HEAD
        + guide * g.GUIDE_LENGTH
        + g.SGTAIL
        + "C" * g.DONOR_LENGTH
        + g.AMPLICON_TAIL
    )


def _write_sheet(path: Path, rows: list[list[object]]) -> str:
    """Write ``rows`` to ``Sheet1`` of a new workbook at ``path``."""
    workbook = openpyxl.Workbook()
    sheet = workbook.active
    assert sheet is not None
    sheet.title = "Sheet1"
    for row in rows:
        sheet.append(row)
    workbook.save(path)
    return str(path)


def _tiling_rows(alpha: float) -> list[list[object]]:
    return [
        ["guide+donor", "contig", "log2FC", "p", "Bonferroni"],
        [None, None, None, None, alpha],
        ["sgs1Δ1_20", _contig("A"), -3.9444, 2.0e-47, "TRUE**"],
        ["sgs1Δ21_40", _contig("G") + g.EXCEL_ILLEGAL_ESCAPE * 3, -0.25, 0.5, False],
        ["control_junkguide+junkdonor_1", _contig("T"), 0.125, 1.0e-6, True],
        [None, None, None, None, None],
    ]


def test_read_tiling_parses_each_row_of_a_written_sheet(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(g, "TILING_ROWS", 3)
    path = _write_sheet(tmp_path / "si4.xlsx", _tiling_rows(g.TILING_ALPHA))
    first, second, control = g.read_tiling(path)
    assert first == g.Measurement(
        library="SGS1 tiling deletion",
        screen="40 mM HU",
        member_name="sgs1Δ1_20",
        target="SGS1",
        target_class=None,
        contig=_contig("A"),
        log2_fold_change=-3.9444,
        p_value=2.0e-47,
        significance_call="TRUE**",
        significant=True,
        is_control=False,
    )
    assert second.contig == _contig("G")
    assert (second.significance_call, second.significant) == ("False", False)
    assert (control.target, control.is_control) == (None, True)
    assert (control.significance_call, control.significant) == ("True", True)
    dataset = g.CrisprSgs1TilingGuo2018Dataset.__new__(g.CrisprSgs1TilingGuo2018Dataset)
    assert dataset.read_measurements(path) == [first, second, control]


def test_read_tiling_refuses_a_row_count_or_alpha_it_does_not_pin(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = _write_sheet(tmp_path / "si4.xlsx", _tiling_rows(g.TILING_ALPHA))
    with pytest.raises(ValueError, match="has 3 rows, expected 381"):
        g.read_tiling(path)
    monkeypatch.setattr(g, "TILING_ROWS", 3)
    wrong_alpha = _write_sheet(tmp_path / "alpha.xlsx", _tiling_rows(0.05))
    with pytest.raises(ValueError, match="header states alpha 0.05"):
        g.read_tiling(wrong_alpha)


def _substitution_rows(first_label: str, second_name: str) -> list[list[object]]:
    """Two members x the four dose blocks at columns 3, 9, 15 and 21."""
    header: list[object] = [None] * 25
    alphas: list[object] = [None] * 25
    members: list[list[object]] = [[None] * 25 for _ in range(2)]
    names = ["Ala_K706", "control_junk_1"]
    for block, (label, _dose, column) in enumerate(g.SUBSTITUTION_SCREENS):
        header[column] = first_label if block == 0 else label
        alphas[column + 3] = g.SUBSTITUTION_ALPHA
        for i, row in enumerate(members):
            row[0] = i + 1
            row[2] = _contig("AG"[i])
            row[3] = names[i]
            row[column] = second_name if (i == 1 and block == 3) else names[i]
            row[column + 1] = -1.0 * (block + 1) if i == 0 else 0.5
            row[column + 2] = 1.0e-9 if i == 0 else 0.25
            row[column + 3] = i == 0
    return [header, alphas, *members]


def test_read_substitutions_reads_the_four_dose_blocks_value_for_value(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(g, "SUBSTITUTION_ROWS", 2)
    path = _write_sheet(
        tmp_path / "si5.xlsx", _substitution_rows("5mM HU", "control_junk_1")
    )
    measurements = g.read_substitutions(path)
    assert [(m.screen, m.member_name) for m in measurements] == [
        ("5mM HU", "Ala_K706"),
        ("5mM HU", "control_junk_1"),
        ("10mM HU", "Ala_K706"),
        ("10mM HU", "control_junk_1"),
        ("20mM HU", "Ala_K706"),
        ("20mM HU", "control_junk_1"),
        ("40mM HU", "Ala_K706"),
        ("40mM HU", "control_junk_1"),
    ]
    k706 = [m for m in measurements if m.member_name == "Ala_K706"]
    assert [m.log2_fold_change for m in k706] == [-1.0, -2.0, -3.0, -4.0]
    assert {(m.target, m.p_value, m.significant) for m in k706} == {
        ("SGS1", 1.0e-9, True)
    }
    controls = [m for m in measurements if m.is_control]
    assert {(m.target, m.p_value, m.significance_call) for m in controls} == {
        (None, 0.25, "False")
    }
    assert {m.contig for m in controls} == {_contig("G")}
    dataset = g.CrisprSgs1SubstitutionGuo2018Dataset.__new__(
        g.CrisprSgs1SubstitutionGuo2018Dataset
    )
    assert dataset.read_measurements(path) == measurements


def test_read_substitutions_refuses_a_misnamed_block_or_member(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rows = _substitution_rows("5mM HU", "control_junk_1")
    path = _write_sheet(tmp_path / "count.xlsx", rows)
    with pytest.raises(ValueError, match="has 2 rows, expected 132"):
        g.read_substitutions(path)
    monkeypatch.setattr(g, "SUBSTITUTION_ROWS", 2)
    header = _write_sheet(
        tmp_path / "header.xlsx", _substitution_rows("5 mM HU", "control_junk_1")
    )
    with pytest.raises(ValueError, match="column 3 is headed '5 mM HU'"):
        g.read_substitutions(header)
    member = _write_sheet(
        tmp_path / "member.xlsx", _substitution_rows("5mM HU", "control_junk_2")
    )
    with pytest.raises(ValueError, match="is 'control_junk_2' in block 40mM HU"):
        g.read_substitutions(member)


def _orf_rows(heat_rows: int) -> list[list[object]]:
    """A named ORF and a control in each of the four blocks; heat lists them reversed."""
    header: list[object] = [None] * 24
    alphas: list[object] = [None] * 24
    members: list[list[object]] = [[None] * 24 for _ in range(2)]
    released = [("YGR098C", "Essential ORFs"), ("control_7", "No target controls")]
    for i, row in enumerate(members):
        row[1] = _contig("AG"[i])
    for label, column, offset in g.ORF_SCREENS:
        header[column] = label
        alphas[column + 4 + offset] = g.ORF_ALPHA
        order = released[::-1] if label == "Heat screen" else released
        for i, (target, target_class) in enumerate(order):
            if label == "Heat screen" and i >= heat_rows:
                continue
            row = members[i]
            row[column] = target
            row[column + 1 + offset] = target_class
            row[column + 2 + offset] = -2.5 if target == "YGR098C" else 0.0625
            row[column + 3 + offset] = 1.0e-12 if target == "YGR098C" else 0.75
            row[column + 4 + offset] = target == "YGR098C"
    return [header, alphas, *members]


def test_read_orf_smorf_reads_each_block_in_its_own_order(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(g, "ORF_ROWS", 2)
    path = _write_sheet(tmp_path / "si6.xlsx", _orf_rows(heat_rows=2))
    measurements = g.read_orf_smorf(path)
    assert [(m.screen, m.member_name) for m in measurements] == [
        ("Essentiality screen", "YGR098C"),
        ("Essentiality screen", "control_7"),
        ("Heat screen", "control_7"),
        ("Heat screen", "YGR098C"),
        ("HU screen", "YGR098C"),
        ("HU screen", "control_7"),
        ("FLU screen", "YGR098C"),
        ("FLU screen", "control_7"),
    ]
    targets = [m for m in measurements if not m.is_control]
    # The contig is joined by name from the essentiality block, whatever the order.
    assert {
        (m.target, m.target_class, m.contig, m.log2_fold_change, m.p_value)
        for m in targets
    } == {("YGR098C", "Essential ORFs", _contig("A"), -2.5, 1.0e-12)}
    assert {m.significance_call for m in targets} == {"True"}
    controls = [m for m in measurements if m.is_control]
    assert {(m.target, m.contig, m.target_class) for m in controls} == {
        (None, None, "No target controls")
    }
    dataset = g.CrisprOrfSmorfDeletionGuo2018Dataset.__new__(
        g.CrisprOrfSmorfDeletionGuo2018Dataset
    )
    assert dataset.read_measurements(path) == measurements


def test_read_orf_smorf_refuses_a_short_block_or_a_misnamed_header(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(g, "ORF_ROWS", 2)
    short = _write_sheet(tmp_path / "short.xlsx", _orf_rows(heat_rows=1))
    with pytest.raises(ValueError, match="Heat screen has 1 rows, expected 2"):
        g.read_orf_smorf(short)
    rows = _orf_rows(heat_rows=2)
    rows[0][13] = "HU"
    header = _write_sheet(tmp_path / "header.xlsx", rows)
    with pytest.raises(ValueError, match="column 13 is headed 'HU'"):
        g.read_orf_smorf(header)


def test_an_orf_member_without_a_released_contig_is_refused() -> None:
    with pytest.raises(ValueError, match="'YGR098C' has no released contig"):
        g.genotype_for(
            _measurement(
                library=g.LIBRARY_ORF_SMORF,
                member_name="YGR098C",
                target="YGR098C",
                contig=None,
            )
        )


def test_the_raw_mirror_manifest_names_each_tables_sha256(tmp_path: Path) -> None:
    mirror = g.raw_mirror_dir(str(tmp_path))
    assert mirror == tmp_path / "torchcell-raw" / g.CITATION_KEY
    mirror.mkdir(parents=True)
    manifest = Manifest(
        citation_key=g.CITATION_KEY,
        files=[
            ArtifactRecord(
                path=g.TILING_REL, role="si_data", bytes=10, sha256=g.TILING_SHA256
            )
        ],
    )
    (mirror / "manifest.json").write_text(manifest.model_dump_json())
    loaded = g.load_manifest(str(tmp_path))
    assert g.manifest_sha256(loaded, g.TILING_REL) == g.TILING_SHA256
    with pytest.raises(KeyError, match="si/si5.xlsx is not in the raw-mirror manifest"):
        g.manifest_sha256(loaded, g.SUBSTITUTION_REL)
