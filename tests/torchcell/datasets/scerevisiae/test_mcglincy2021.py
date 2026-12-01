# tests/torchcell/datasets/scerevisiae/test_mcglincy2021.py
"""McGlincy 2021 CRISPRi loader: the released tables, the placement rule, the counts.

The pure tests build records from literal released rows (the row-shift guard, the spacer
extraction, the two perturbation classes, the phenotype's sign and uncertainty). The
``data``-marked tests re-read the pinned mirrors: every quote is checked against the
pinned ``paper.md``, and Table S4 is counted row by row so the module's frozen oracles
(35,248 released rows, 35,246 records, 39,644 perturbations) are measured and not
asserted from the paper's prose.
"""

from __future__ import annotations

import csv
import os
from pathlib import Path
from typing import Any, cast

import pandas as pd
import pytest

from torchcell.datamodels.schema import (
    AssayType,
    ConcentrationUnit,
    CrisprInterferencePerturbation,
    EukaryoticStrainBackground,
    MeasurementType,
    ReleasedIdentifierPerturbation,
    ReleasedKind,
    SampleUnit,
    SmallMoleculePerturbation,
    UncertaintyType,
)
from torchcell.datasets.scerevisiae import mcglincy2021 as m
from torchcell.literature.manifest import ArtifactRecord, Manifest
from torchcell.verification.sourced import audit_sourced_value

# --------------------------------------------------------------------------- #
# Literal released rows (Table S4 and Table S1), copied from the pinned bytes
# --------------------------------------------------------------------------- #
#: ``YHR019C_02``: one target, a common name, 3 barcodes.
S4_YHR019C_02: dict[str, Any] = {
    "lfcMean": -0.155837774871913,
    "lfcSE": 0.0424292014021855,
    "nbc": 3,
    "Gene1": "DED81",
    "Yorf1": "YHR019C",
    "Offset1": 8.0,
    "StartType1": "TSS",
    "Yorf2": None,
    "Offset2": None,
    "StartType2": None,
    "Yorfs": "YHR019C",
    "TargetLoc": "chrVIII:143581-143604(+)",
    "Oligo": ("tctgggagctgcgattggcaATTACCTTGCTACTTGCGTGgttttagagctagaaatagc"),
}
S1_YHR019C_02: dict[str, Any] = {
    **{
        k: v
        for k, v in S4_YHR019C_02.items()
        if k not in ("lfcMean", "lfcSE", "nbc", "Gene1")
    },
    "Yorf3": None,
    "Offset3": None,
    "StartType3": None,
    "PrimaryGuide": "YHR019C_02",
    "PrimaryGuideSource": "Yorf1",
}

#: ``snR67_00``: a divergent promoter, one systematic and one non-systematic target.
S4_SNR67_00: dict[str, Any] = {
    "lfcMean": 0.287322677725822,
    "lfcSE": 0.253769944761461,
    "nbc": 1,
    "Gene1": "RML2",
    "Yorf1": "YEL050C",
    "Offset1": -175.0,
    "StartType1": "TSS",
    "Yorf2": "snR67",
    "Offset2": -275.0,
    "StartType2": "CDS",
    "Yorfs": "YEL050C,snR67",
    "TargetLoc": "chrV:61066-61089(-)",
    "Oligo": ("tctgggagctgcgattggcaAGATGAATAAGTATATTCTAgttttagagctagaaatagc"),
}
S1_SNR67_00: dict[str, Any] = {
    **{
        k: v
        for k, v in S4_SNR67_00.items()
        if k not in ("lfcMean", "lfcSE", "nbc", "Gene1")
    },
    "Yorf3": None,
    "Offset3": None,
    "StartType3": None,
    "PrimaryGuide": "snR67_00",
    "PrimaryGuideSource": "Yorf2",
}

#: ``Q0010_01``: a measured guide the release assigns no target gene.
S4_Q0010_01: dict[str, Any] = {
    "lfcMean": -0.493795296514905,
    "lfcSE": 0.191599818071398,
    "nbc": 1,
    "Gene1": None,
    "Yorf1": None,
    "Offset1": None,
    "StartType1": None,
    "Yorf2": None,
    "Offset2": None,
    "StartType2": None,
    "Yorfs": None,
    "TargetLoc": "chrM:3670-3693(+)",
    "Oligo": ("tctgggagctgcgattggcaTTTACAATAATAATTATTAAgttttagagctagaaatagc"),
}
S1_Q0010_01: dict[str, Any] = {
    **{
        k: v
        for k, v in S4_Q0010_01.items()
        if k not in ("lfcMean", "lfcSE", "nbc", "Gene1")
    },
    "Yorf3": None,
    "Offset3": None,
    "StartType3": None,
    "PrimaryGuide": "Q0010_01",
    "PrimaryGuideSource": None,
}

#: ``YCL042W_03``: the three-target case Table S4 drops a column for.
S4_YCL042W_03: dict[str, Any] = {
    "lfcMean": 0.00602414828976822,
    "lfcSE": 0.0369524605987315,
    "nbc": 2,
    "Gene1": None,
    "Yorf1": "YCL042W",
    "Offset1": -32.0,
    "StartType1": "CDS",
    "Yorf2": "YCL040W",
    "Offset2": -286.0,
    "StartType2": "CDS",
    "Yorfs": "YCL042W,YCL040W,YCL043C",
    "TargetLoc": "chrIII:50540-50563(+)",
    "Oligo": ("tctgggagctgcgattggcaAATCAAAAAAAACAAAAAACgttttagagctagaaatagc"),
}
S1_YCL042W_03: dict[str, Any] = {
    **{
        k: v
        for k, v in S4_YCL042W_03.items()
        if k not in ("lfcMean", "lfcSE", "nbc", "Gene1")
    },
    "Yorf3": "YCL043C",
    "Offset3": -331.0,
    "StartType3": "CDS",
    "PrimaryGuide": "YCL042W_03",
    "PrimaryGuideSource": "Yorf1",
}


def _row(guide_id: str, s4: dict[str, Any], s1: dict[str, Any]) -> m.GuideRow:
    return m.build_guide_row(guide_id, s4, s1)


# --------------------------------------------------------------------------- #
# Reading the release
# --------------------------------------------------------------------------- #
def test_the_spacer_is_the_uppercase_core_of_the_released_oligo() -> None:
    assert m.spacer_of(str(S4_YHR019C_02["Oligo"])) == "ATTACCTTGCTACTTGCGTG"
    with pytest.raises(m.ReleaseShapeError):
        m.spacer_of("ACGT")


def test_a_guide_id_names_its_target_gene_even_with_a_degen_suffix() -> None:
    assert m.guide_name_target("YOR263C_07") == "YOR263C"
    assert m.guide_name_target("Q0105_03") == "Q0105"
    assert m.guide_name_target("RUF5-1_03_DEGEN") == "RUF5-1"
    with pytest.raises(m.ReleaseShapeError):
        m.guide_name_target("YOR263C")


def test_a_disagreement_between_the_two_released_tables_refuses_the_row() -> None:
    """The guard against a supplementary table shifted against its own index."""
    shifted = {**S1_YHR019C_02, "TargetLoc": "chrVIII:143582-143605(+)"}
    with pytest.raises(m.ReleaseShapeError):
        _row("YHR019C_02", S4_YHR019C_02, shifted)


def test_the_yorf_columns_must_reproduce_the_released_yorfs_field() -> None:
    broken = {**S1_YCL042W_03, "Yorf3": "YCL999W"}
    with pytest.raises(m.ReleaseShapeError):
        _row("YCL042W_03", S4_YCL042W_03, broken)


def test_table_s4_drops_a_third_target_that_table_s1_still_carries() -> None:
    row = _row("YCL042W_03", S4_YCL042W_03, S1_YCL042W_03)
    assert [t.name for t in row.targets] == ["YCL042W", "YCL040W", "YCL043C"]
    assert [t.offset for t in row.targets] == [-32.0, -286.0, -331.0]
    assert [t.start_type for t in row.targets] == ["CDS", "CDS", "CDS"]


# --------------------------------------------------------------------------- #
# The genotype: placement by the released name's form
# --------------------------------------------------------------------------- #
def test_a_systematic_target_goes_on_the_placed_crispri_leaf() -> None:
    row = _row("YHR019C_02", S4_YHR019C_02, S1_YHR019C_02)
    (perturbation,) = m.build_genotype(row).perturbations
    assert isinstance(perturbation, CrisprInterferencePerturbation)
    assert perturbation.systematic_gene_name == "YHR019C"
    assert perturbation.perturbed_gene_name == "DED81"
    assert perturbation.identifier_mapping is None
    assert perturbation.crispr.effector == "dCas9-Mxi1"
    assert perturbation.crispr.guide_sequence == "ATTACCTTGCTACTTGCGTG"
    assert perturbation.crispr.n_guides == 1
    assert "YHR019C_02" in perturbation.description
    assert "chrVIII:143581-143604(+)" in perturbation.description
    assert "8 nt from the TSS start" in perturbation.description


def test_a_divergent_promoter_stores_one_perturbation_per_released_target() -> None:
    row = _row("snR67_00", S4_SNR67_00, S1_SNR67_00)
    first, second = m.build_genotype(row).perturbations
    assert isinstance(first, CrisprInterferencePerturbation)
    assert (first.systematic_gene_name, first.perturbed_gene_name) == (
        "YEL050C",
        "RML2",
    )
    assert isinstance(second, ReleasedIdentifierPerturbation)
    assert second.systematic_gene_name == "snR67"
    assert second.perturbed_gene_name == "snR67"
    assert second.released_kind is ReleasedKind.crispr_interference
    assert second.strain_label == "snR67_00"
    assert second.crispr is not None
    assert second.crispr.guide_sequence == first.crispr.guide_sequence


def test_a_guide_with_no_released_target_is_keyed_by_the_name_its_id_carries() -> None:
    row = _row("Q0010_01", S4_Q0010_01, S1_Q0010_01)
    assert not row.annotated
    (perturbation,) = m.build_genotype(row).perturbations
    assert isinstance(perturbation, CrisprInterferencePerturbation)
    assert perturbation.systematic_gene_name == "Q0010"
    assert "assigns this guide no target gene" in perturbation.description


# --------------------------------------------------------------------------- #
# The phenotype and the environment
# --------------------------------------------------------------------------- #
def test_the_phenotype_is_a_signed_log2_ratio_with_the_released_standard_error() -> (
    None
):
    row = _row("Q0010_01", S4_Q0010_01, S1_Q0010_01)
    phenotype = m.guide_phenotype(row.lfc_mean, row.lfc_se, row.n_barcodes)
    assert phenotype.measurement_type is MeasurementType.log2_ratio
    assert phenotype.assay_type is AssayType.pooled_competitive_growth_barcode
    assert phenotype.environment_response == -0.493795296514905
    assert phenotype.environment_response_uncertainty == 0.191599818071398
    assert (
        phenotype.environment_response_uncertainty_type
        is UncertaintyType.standard_error
    )
    assert phenotype.environment_response_se == 0.191599818071398
    assert phenotype.n_samples == 1
    assert phenotype.sample_unit is SampleUnit.biological_replicate
    assert phenotype.screen_id == m.SCREEN_ID


def test_the_reference_is_the_score_zero_with_the_empty_row_stated() -> None:
    reference = m.reference_phenotype(0.0443673214827499, 0.00500015668641175, 167)
    assert reference.environment_response == 0.0
    # the defined zero is not a measurement: the Empty row's SE and barcode count are
    # stated in units, never attached to the 0
    assert reference.environment_response_uncertainty is None
    assert reference.n_samples is None
    assert [gap.field for gap in reference.provenance_gaps] == ["n_samples"]
    assert str(reference.units).endswith(
        "released Empty row: lfcMean=0.0443673214827499, "
        "lfcSE=0.00500015668641175, nbc=167"
    )
    assert "no guide RNA at all" in str(reference.units)


def test_the_environment_is_induced_minimal_media_with_no_readable_amounts() -> None:
    environment = m.screen_environment()
    assert environment.temperature is not None
    assert environment.temperature.value == 30.0
    assert environment.duration_generations == 11.25
    (inducer,) = environment.perturbations
    assert isinstance(inducer, SmallMoleculePerturbation)
    assert inducer.compound.name == "anhydrotetracycline"
    assert inducer.concentration is not None
    assert inducer.concentration.value == 0.25
    assert inducer.concentration.unit is ConcentrationUnit.ug_per_ml
    assert sorted(environment.media.open_gaps) == ["dextrose", "yeast nitrogen base"]


def test_the_host_is_niy425_with_both_integrations_off_by4741() -> None:
    reference = m.host_reference()
    assert reference.strain == "NIY425"
    background = reference.background
    assert isinstance(background, EukaryoticStrainBackground)
    assert background.parents == ["BY4741", "NIY416"]
    assert [allele.allele_name for allele in background.alleles] == [
        "his3Δ1",
        "leu2Δ0",
        "met15Δ0",
        "ura3Δ0",
    ]
    assert [cassette.marker for cassette in background.integrations] == ["KanMX", None]
    assert background.integrations[0].elements == ["dCas9-Mxi1", "TetR", "KanMX"]
    assert background.integrations[1].elements == ["HIS3", "MET17", "URA3"]


# --------------------------------------------------------------------------- #
# The declared oracles
# --------------------------------------------------------------------------- #
def test_the_retention_arithmetic_is_closed() -> None:
    assert m.EXPECTED_RECORDS + sum(m.EXPECTED_DROPS.values()) == m.EXPECTED_SOURCE_ROWS
    assert (
        m.EXPECTED_SYSTEMATIC_PERTURBATIONS + m.EXPECTED_RELEASED_NAME_PERTURBATIONS
        == m.EXPECTED_PERTURBATIONS
    )
    assert sum(m.EXPECTED_TARGETS_PER_RECORD.values()) == m.EXPECTED_RECORDS
    assert (
        sum(n * k for n, k in m.EXPECTED_TARGETS_PER_RECORD.items())
        == m.EXPECTED_PERTURBATIONS
    )
    assert m.EXPECTED_STORED_BARCODES + 20933 + 167 == m.PAPER_BARCODES
    assert m.PAPER_GUIDES == m.EXPECTED_RECORDS - 23


def test_the_accounting_refuses_a_build_that_lost_rows() -> None:
    accounting = m.BuildAccounting(
        dataset="x",
        released_rows=m.EXPECTED_SOURCE_ROWS,
        kept_records=m.EXPECTED_RECORDS - 1,
        dropped_rows=2,
        dropped_rows_by_reason=dict(m.EXPECTED_DROPS),
        stored_perturbations=m.EXPECTED_PERTURBATIONS,
        stored_systematic_perturbations=m.EXPECTED_SYSTEMATIC_PERTURBATIONS,
        stored_released_name_perturbations=m.EXPECTED_RELEASED_NAME_PERTURBATIONS,
        stored_targets=m.EXPECTED_TARGETS,
        stored_unannotated_records=m.EXPECTED_UNANNOTATED_RECORDS,
        stored_negative=m.EXPECTED_NEGATIVE,
        stored_barcodes=m.EXPECTED_STORED_BARCODES,
        bad_row_barcodes=20933,
        empty_row_barcodes=167,
        held_out_rows={},
        targets_per_record=dict(m.EXPECTED_TARGETS_PER_RECORD),
        paper_guide_count=m.PAPER_GUIDES,
        paper_barcode_count=m.PAPER_BARCODES,
    )
    with pytest.raises(m.ReleaseShapeError):
        accounting.check()


def _pinned_accounting(**changes: Any) -> m.BuildAccounting:
    """The accounting of a build that reproduces every pinned count, plus ``changes``."""
    fields: dict[str, Any] = {
        "dataset": "x",
        "released_rows": m.EXPECTED_SOURCE_ROWS,
        "kept_records": m.EXPECTED_RECORDS,
        "dropped_rows": 2,
        "dropped_rows_by_reason": dict(m.EXPECTED_DROPS),
        "stored_perturbations": m.EXPECTED_PERTURBATIONS,
        "stored_systematic_perturbations": m.EXPECTED_SYSTEMATIC_PERTURBATIONS,
        "stored_released_name_perturbations": m.EXPECTED_RELEASED_NAME_PERTURBATIONS,
        "stored_targets": m.EXPECTED_TARGETS,
        "stored_unannotated_records": m.EXPECTED_UNANNOTATED_RECORDS,
        "stored_negative": m.EXPECTED_NEGATIVE,
        "stored_barcodes": m.EXPECTED_STORED_BARCODES,
        "bad_row_barcodes": 20933,
        "empty_row_barcodes": 167,
        "held_out_rows": {},
        "targets_per_record": dict(m.EXPECTED_TARGETS_PER_RECORD),
        "paper_guide_count": m.PAPER_GUIDES,
        "paper_barcode_count": m.PAPER_BARCODES,
    }
    fields.update(changes)
    return m.BuildAccounting(**fields)


def test_the_accounting_of_a_build_with_every_pinned_count_passes() -> None:
    accounting = _pinned_accounting()
    accounting.check()
    assert (
        accounting.stored_barcodes
        + accounting.bad_row_barcodes
        + accounting.empty_row_barcodes
        == 123506
    )


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        (
            {"dropped_rows_by_reason": {m.DROP_EMPTY: 2, m.DROP_BAD: 0}},
            "drops {'empty_guide_control_row': 2, 'defective_guide_aggregate_row': 0} "
            "are not the pinned",
        ),
        (
            {"stored_released_name_perturbations": 139},
            "39504 systematic \\+ 139 released-name != 39644 perturbations",
        ),
        (
            {"stored_negative": 25439},
            "\\(35246, 39644, 39504, 140, 6639, 3615, 25439, 102406\\) are not the "
            "pinned \\(35246, 39644, 39504, 140, 6639, 3615, 25440, 102406\\)",
        ),
        (
            {"targets_per_record": {1: 30877, 2: 4341, 3: 28}},
            "targets per record \\{1: 30877, 2: 4341, 3: 28\\} are not the pinned",
        ),
        (
            {"bad_row_barcodes": 20932},
            "123505 barcodes over the whole table, not the paper's 123506",
        ),
    ],
)
def test_the_accounting_refuses_each_broken_pin(
    changes: dict[str, Any], message: str
) -> None:
    with pytest.raises(m.ReleaseShapeError, match=f"^x: {message}"):
        _pinned_accounting(**changes).check()


def test_the_accounting_notes_tie_the_rows_and_barcodes_to_the_paper() -> None:
    notes = m.accounting_notes()
    assert len(notes) == 8
    assert notes[0].startswith("35,248 released rows = 35,246 stored guide records")
    assert notes[3] == (
        "the nbc column ties the store to the paper: 102,406 barcodes over the "
        "stored guides + 20,933 (bad) + 167 (Empty) = 123,506, the paper's own "
        "barcode count"
    )


def test_the_publication_is_the_doi_with_no_pubmed_id() -> None:
    pub = m.publication()
    assert pub.doi == "10.1186/s12864-021-07518-0"
    assert pub.doi_url == "https://doi.org/10.1186/s12864-021-07518-0"
    assert pub.pubmed_id is None
    assert pub.pubmed_url is None


# --------------------------------------------------------------------------- #
# Release guards on literal and synthetic rows
# --------------------------------------------------------------------------- #
def test_a_spacer_with_a_non_acgt_base_is_refused() -> None:
    oligo = m.OLIGO_PREFIX + "ATTACCTTGCTACTTGCGTN" + m.OLIGO_SUFFIX
    with pytest.raises(
        m.ReleaseShapeError, match="spacer 'ATTACCTTGCTACTTGCGTN' is not a 20-nt"
    ):
        m.spacer_of(oligo)


def test_a_blank_cell_against_a_filled_one_is_a_disagreement() -> None:
    s1 = {**S1_YHR019C_02, "Yorf2": "YHR020W"}
    with pytest.raises(
        m.ReleaseShapeError,
        match="YHR019C_02: Table S4 Yorf2=None but Table S1 Yorf2='YHR020W'",
    ):
        _row("YHR019C_02", S4_YHR019C_02, s1)


def test_a_blank_yorfs_with_filled_yorf_columns_is_refused() -> None:
    s4 = {**S4_YHR019C_02, "Yorfs": None}
    s1 = {**S1_YHR019C_02, "Yorfs": None}
    with pytest.raises(
        m.ReleaseShapeError, match="YHR019C_02: Yorfs is blank but Yorf columns are not"
    ):
        _row("YHR019C_02", s4, s1)


def test_a_common_name_on_a_guide_with_no_target_is_refused() -> None:
    s4 = {**S4_Q0010_01, "Gene1": "COX1"}
    with pytest.raises(
        m.ReleaseShapeError,
        match="Q0010_01: no target gene but Gene1='COX1' is released",
    ):
        _row("Q0010_01", s4, S1_Q0010_01)


def test_manifest_sha256_returns_the_pin_and_refuses_an_absent_path() -> None:
    manifest = Manifest(
        citation_key=m.CITATION_KEY,
        files=[
            ArtifactRecord(
                path=m.TABLE_S1_REL, role="si_data", bytes=1, sha256="c" * 64
            )
        ],
    )
    assert m.manifest_sha256(manifest, m.TABLE_S1_REL) == "c" * 64
    with pytest.raises(KeyError, match="si/si5.txt is not in the raw-mirror manifest"):
        m.manifest_sha256(manifest, m.TABLE_S4_REL)


def test_linking_refuses_a_pinned_table_absent_from_the_mirror(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mirror = tmp_path / m.RAW_DIR_REL
    mirror.mkdir(parents=True)
    manifest = Manifest(
        citation_key=m.CITATION_KEY,
        files=[
            ArtifactRecord(
                path=m.TABLE_S1_REL, role="si_data", bytes=1, sha256=m.TABLE_S1_SHA256
            ),
            ArtifactRecord(
                path=m.TABLE_S4_REL, role="si_data", bytes=1, sha256=m.TABLE_S4_SHA256
            ),
        ],
    )
    (mirror / "manifest.json").write_text(manifest.model_dump_json())
    monkeypatch.setenv("DATA_ROOT", str(tmp_path))
    raw_dir = tmp_path / "raw"
    with pytest.raises(
        RuntimeError,
        match=f"required raw artifact missing from mirror: {mirror / m.TABLE_S1_REL}",
    ):
        m._link_tables(str(raw_dir))
    assert raw_dir.is_dir()
    assert list(raw_dir.iterdir()) == []


def _write_design(path: Path, n_rows: int, columns: tuple[str, ...]) -> Path:
    """A tab-separated Table S1 of ``n_rows`` guides ``G0..`` with blank cells."""
    frame = pd.DataFrame({column: [""] * n_rows for column in columns})
    frame[columns[0]] = [f"G{i}" for i in range(n_rows)]
    frame.to_csv(path, sep="\t", index=False)
    return path


def test_read_design_table_indexes_the_pinned_rows_by_guide(tmp_path: Path) -> None:
    path = _write_design(
        tmp_path / "si1.txt", m.EXPECTED_DESIGN_ROWS, m.TABLE_S1_COLUMNS
    )
    frame = m.read_design_table(path)
    assert frame.index.name == "Guide"
    assert len(frame) == 61094
    assert frame.index[0] == "G0" and frame.index[-1] == "G61093"
    assert tuple(frame.columns) == m.TABLE_S1_COLUMNS[1:]


def test_read_design_table_refuses_a_changed_header_or_row_count(
    tmp_path: Path,
) -> None:
    renamed = ("Guide", *m.TABLE_S1_COLUMNS[1:-1], "Spacer")
    with pytest.raises(m.ReleaseShapeError, match="Table S1 header is"):
        m.read_design_table(_write_design(tmp_path / "a.txt", 3, renamed))
    with pytest.raises(
        m.ReleaseShapeError, match="Table S1 has 3 rows, not the pinned 61094"
    ):
        m.read_design_table(_write_design(tmp_path / "b.txt", 3, m.TABLE_S1_COLUMNS))


def _write_fitness(path: Path, labels: list[str], columns: tuple[str, ...]) -> Path:
    """A comma-separated Table S4 whose row labels are ``labels``."""
    frame = pd.DataFrame(
        {column: [0.5] * len(labels) for column in columns},
        index=pd.Index(labels, name=""),
    )
    frame.to_csv(path)
    return path


def test_read_fitness_table_keeps_the_pinned_rows_and_the_two_held_out_labels(
    tmp_path: Path,
) -> None:
    labels = [f"G{i}" for i in range(m.EXPECTED_RECORDS)] + [m.ROW_EMPTY, m.ROW_BAD]
    frame = m.read_fitness_table(
        _write_fitness(tmp_path / "si5.txt", labels, m.TABLE_S4_COLUMNS)
    )
    assert len(frame) == 35248
    assert frame.index[-2:].tolist() == ["Empty", "bad"]
    assert frame["lfcMean"].tolist()[-2:] == [0.5, 0.5]


def test_read_fitness_table_refuses_a_changed_shape_or_a_lost_label(
    tmp_path: Path,
) -> None:
    with pytest.raises(m.ReleaseShapeError, match="Table S4 header is"):
        m.read_fitness_table(
            _write_fitness(tmp_path / "a.txt", ["G0"], m.TABLE_S4_COLUMNS[:-1])
        )
    with pytest.raises(
        m.ReleaseShapeError, match="Table S4 has 1 rows, not the pinned 35248"
    ):
        m.read_fitness_table(
            _write_fitness(tmp_path / "b.txt", ["G0"], m.TABLE_S4_COLUMNS)
        )
    labels = [f"G{i}" for i in range(m.EXPECTED_SOURCE_ROWS - 1)] + [m.ROW_EMPTY]
    with pytest.raises(m.ReleaseShapeError, match="Table S4 has no 'bad' row"):
        m.read_fitness_table(
            _write_fitness(tmp_path / "c.txt", labels, m.TABLE_S4_COLUMNS)
        )


# --------------------------------------------------------------------------- #
# The real mirrors (``--data``)
# --------------------------------------------------------------------------- #
def _data_root() -> str:
    from dotenv import load_dotenv

    load_dotenv()
    return os.environ.get("DATA_ROOT", "")


_RAW = Path(_data_root(), m.RAW_DIR_REL)
_LIBRARY = Path(_data_root(), "torchcell-library")


@pytest.mark.data
@pytest.mark.skipif(
    not (_LIBRARY / m.CITATION_KEY / m.PAPER_MD).is_file(),
    reason="McGlincy 2021 literature mirror not on disk",
)
def test_every_sourced_quote_is_in_its_pinned_mirror_file() -> None:
    for name, sourced in m.SOURCED_VALUES.items():
        result = audit_sourced_value(sourced, _LIBRARY)
        assert result.passed, (name, result.message)


@pytest.mark.data
@pytest.mark.skipif(
    not (_RAW / m.TABLE_S4_REL).is_file(), reason="McGlincy 2021 raw mirror not on disk"
)
def test_the_released_tables_hold_exactly_the_pinned_counts() -> None:
    design = m.read_design_table(_RAW / m.TABLE_S1_REL)
    fitness = m.read_fitness_table(_RAW / m.TABLE_S4_REL)
    assert len(design) == m.EXPECTED_DESIGN_ROWS
    assert len(fitness) == m.EXPECTED_SOURCE_ROWS
    guides = fitness.drop(index=[m.ROW_EMPTY, m.ROW_BAD])
    assert len(guides) == m.EXPECTED_RECORDS
    assert int(fitness["nbc"].sum()) == m.PAPER_BARCODES
    assert int(cast(Any, fitness.loc[m.ROW_BAD, "nbc"])) == 20933
    assert int(cast(Any, fitness.loc[m.ROW_EMPTY, "nbc"])) == 167
    assert float(cast(Any, fitness.loc[m.ROW_EMPTY, "lfcMean"])) == 0.0443673214827499
    assert float(cast(Any, fitness.loc[m.ROW_EMPTY, "lfcSE"])) == 0.00500015668641175
    assert float(cast(Any, fitness.loc[m.ROW_BAD, "lfcMean"])) == 1.61020261917265e-05
    assert float(cast(Any, fitness.loc[m.ROW_BAD, "lfcSE"])) == 0.000557023401142679
    assert int((guides["lfcMean"] < 0).sum()) == m.EXPECTED_NEGATIVE
    assert int(guides["Yorfs"].isna().sum()) == m.EXPECTED_UNANNOTATED_RECORDS
    assert set(guides.index) <= set(design.index)


@pytest.mark.data
@pytest.mark.skipif(
    not (_RAW / m.TABLE_S4_REL).is_file(), reason="McGlincy 2021 raw mirror not on disk"
)
def test_every_released_row_builds_and_the_perturbations_are_the_pinned_mix() -> None:
    design = m.read_design_table(_RAW / m.TABLE_S1_REL)
    fitness = m.read_fitness_table(_RAW / m.TABLE_S4_REL)
    guides = fitness.drop(index=[m.ROW_EMPTY, m.ROW_BAD])
    systematic = 0
    released_name = 0
    targets: set[str] = set()
    per_record: dict[int, int] = {}
    for guide_id in guides.index:
        row = m.build_guide_row(
            str(guide_id),
            guides.loc[guide_id].to_dict(),
            design.loc[guide_id].to_dict(),
        )
        perturbations = m.build_genotype(row).perturbations
        per_record[len(perturbations)] = per_record.get(len(perturbations), 0) + 1
        for perturbation in perturbations:
            targets.add(perturbation.systematic_gene_name)
            if isinstance(perturbation, CrisprInterferencePerturbation):
                systematic += 1
            else:
                released_name += 1
    assert systematic == m.EXPECTED_SYSTEMATIC_PERTURBATIONS
    assert released_name == m.EXPECTED_RELEASED_NAME_PERTURBATIONS
    assert systematic + released_name == m.EXPECTED_PERTURBATIONS
    assert len(targets) == m.EXPECTED_TARGETS
    assert dict(sorted(per_record.items())) == m.EXPECTED_TARGETS_PER_RECORD


@pytest.mark.data
@pytest.mark.skipif(
    not (_RAW / m.TABLE_S4_REL).is_file(), reason="McGlincy 2021 raw mirror not on disk"
)
def test_named_records_hold_the_released_values_verbatim() -> None:
    fitness = m.read_fitness_table(_RAW / m.TABLE_S4_REL)
    for guide_id, expected in (
        ("YHR019C_02", S4_YHR019C_02),
        ("snR67_00", S4_SNR67_00),
        ("Q0010_01", S4_Q0010_01),
        ("YCL042W_03", S4_YCL042W_03),
    ):
        released = fitness.loc[guide_id].to_dict()
        for column, value in expected.items():
            got = released[column]
            if value is None:
                assert pd.isna(got), (guide_id, column, got)
            else:
                assert got == value, (guide_id, column, got, value)


@pytest.mark.data
@pytest.mark.skipif(
    not (_RAW / m.TABLE_S4_REL).is_file(), reason="McGlincy 2021 raw mirror not on disk"
)
def test_every_released_decimal_is_read_as_its_own_double() -> None:
    fitness = m.read_fitness_table(_RAW / m.TABLE_S4_REL)
    with open(_RAW / m.TABLE_S4_REL, newline="") as handle:
        released = {row[""]: row for row in csv.DictReader(handle)}
    assert len(released) == m.EXPECTED_SOURCE_ROWS
    for column in ("lfcMean", "lfcSE"):
        parsed = fitness[column].to_dict()
        mismatched = [
            label
            for label, row in released.items()
            if float(row[column]) != parsed[label]
        ]
        assert mismatched == [], (column, len(mismatched), mismatched[:3])
