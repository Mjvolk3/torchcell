# tests/torchcell/datasets/scerevisiae/test_si2017.py
# [[tests.torchcell.datasets.scerevisiae.test_si2017]]
# https://github.com/Mjvolk3/torchcell/tree/main/tests/torchcell/datasets/scerevisiae/test_si2017.py
"""Si 2017 loader: frequency-formula parsing, genotype/medium/phenotype, exact counts.

The parsing and record-building tests run on a synthetic workbook written in the Si 2017
Supplementary Data 2 layout (two header bands, a ``Total`` SUM row, then one gene row per
line with OE/KD read counts), so no build tree, no genome and no network are needed. The
synthetic build test drives ``process()`` end to end with ``read_released_parts`` stubbed
to a tiny part list. The ``data``-marked test builds the real store from the raw mirror
and asserts the released row count and the fold change of a named gene.

Synthetic workbook: genes YAL001C (OE reads before/after 1/9, KD 0/1) and YBR002W (OE
3/0, KD 4/2). Per-mode totals are OE-before 4, KD-before 4, OE-after 9, KD-after 3, and
frequency = (count + 0.5)/total, so, with fold = frequency-after/frequency-before:

- YAL001C OE: (9.5/9)/(1.5/4) = 2.814814814814815
- YAL001C KD: (1.5/3)/(0.5/4) = 4.0
- YBR002W OE: (0.5/9)/(3.5/4) = 0.06349206349206349
- YBR002W KD: (2.5/3)/(4.5/4) = 0.7407407407407407
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import openpyxl
import pytest

from torchcell.datamodels.schema import (
    AssayType,
    GeneAdditionPerturbation,
    Localization,
    MeasurementType,
    MediaComponentRole,
    ReleasedIdentifierPerturbation,
    ReleasedKind,
    SampleUnit,
)
from torchcell.datasets.scerevisiae import si2017 as m
from torchcell.sequence.genome.registry import SCEREVISIAE_CENPK113_7D


def _write_workbook(path: Path) -> None:
    """A synthetic Supplementary Data 2 workbook: 3 header rows then 2 gene rows."""
    workbook = openpyxl.Workbook()
    sheet = workbook.active
    sheet.title = m.SI3_SHEET
    sheet.append(["Frequency of all parts", None, None, None, None])
    sheet.append(["Modulation mode", "Overexpression", "Knockdown", None, None])
    sheet.append(["Total", None, None, None, None])
    # gene, OE read before, KD read before, OE read after, KD read after
    sheet.append(["YAL001C", 1, 0, 9, 1])
    sheet.append(["YBR002W", 3, 4, 0, 2])
    workbook.save(path)


def test_read_released_parts_counts_and_frequency_formula(tmp_path: Path) -> None:
    """Two gene rows yield four parts; frequency and fold match the paper's formula."""
    xlsx = tmp_path / "si3.xlsx"
    _write_workbook(xlsx)
    parts = m.read_released_parts(str(xlsx))
    assert len(parts) == 4
    assert [(p.gene, p.mode) for p in parts] == [
        ("YAL001C", "overexpression"),
        ("YAL001C", "knockdown"),
        ("YBR002W", "overexpression"),
        ("YBR002W", "knockdown"),
    ]
    by_key = {(p.gene, p.mode): p for p in parts}
    assert by_key[("YAL001C", "overexpression")].read_before == 1
    assert by_key[("YAL001C", "overexpression")].read_after == 9
    assert by_key[("YAL001C", "overexpression")].freq_before == (1 + 0.5) / 4
    assert by_key[("YAL001C", "overexpression")].freq_after == (9 + 0.5) / 9
    assert by_key[("YAL001C", "overexpression")].fold_change == pytest.approx(
        2.814814814814815, rel=1e-12
    )
    assert by_key[("YAL001C", "knockdown")].fold_change == 4.0
    assert by_key[("YBR002W", "overexpression")].fold_change == pytest.approx(
        0.06349206349206349, rel=1e-12
    )
    assert by_key[("YBR002W", "knockdown")].fold_change == pytest.approx(
        0.7407407407407407, rel=1e-12
    )


def _part(mode: str) -> m.ReleasedPart:
    return m.ReleasedPart(
        gene="YLR390W-A",
        mode=mode,
        read_before=1,
        read_after=2,
        freq_before=0.1,
        freq_after=0.2,
        fold_change=2.0,
    )


def test_released_target_kind_is_per_modulation_mode() -> None:
    """Overexpression maps to cdna_overexpression, knockdown to rnai_knockdown."""
    oe = m.released_target(_part("overexpression"))
    kd = m.released_target(_part("knockdown"))
    assert isinstance(oe, ReleasedIdentifierPerturbation)
    assert oe.released_kind is ReleasedKind.cdna_overexpression
    assert kd.released_kind is ReleasedKind.rnai_knockdown
    assert oe.systematic_gene_name == "YLR390W-A"
    assert oe.gene_namespace == m.GENE_NAMESPACE
    assert oe.strain_id == m.HOST_STRAIN
    assert oe.strain_label == "overexpression modulation part"


def test_modulation_cassette_is_episomal_added_dna_with_direction() -> None:
    """The cassette is pRS416-borne added DNA: sense for OE, antisense for KD."""
    oe = m.modulation_cassette(_part("overexpression"))
    kd = m.modulation_cassette(_part("knockdown"))
    assert isinstance(oe, GeneAdditionPerturbation)
    assert oe.localization is Localization.episomal_replicon
    assert oe.replicon_statement == "episomal plasmid pRS416"
    assert oe.is_heterologous is False
    assert oe.construct_name is not None and "sense" in oe.construct_name
    assert kd.construct_name is not None and "antisense" in kd.construct_name
    assert oe.placement is None
    assert [g.field for g in oe.provenance_gaps] == ["placement"]


def test_rnai_machinery_is_a_constant_heterologous_integrated_background() -> None:
    """The CAD strain's integrated Dicer/Argonaute pathway is the same for every part."""
    machinery = m.rnai_machinery()
    assert isinstance(machinery, GeneAdditionPerturbation)
    assert machinery.is_heterologous is True
    assert machinery.localization is Localization.chromosomal_integration
    assert machinery.source_organism == "Saccharomyces castellii"


def test_genotype_has_target_cassette_and_machinery() -> None:
    """One record's genotype carries exactly three perturbations of the three kinds."""
    genotype = m.genotype_for(_part("knockdown"))
    kinds = sorted(type(p).__name__ for p in genotype.perturbations)
    assert kinds == [
        "GeneAdditionPerturbation",
        "GeneAdditionPerturbation",
        "ReleasedIdentifierPerturbation",
    ]
    released = [
        p
        for p in genotype.perturbations
        if isinstance(p, ReleasedIdentifierPerturbation)
    ]
    assert len(released) == 1
    assert released[0].released_kind is ReleasedKind.rnai_knockdown


def test_glycerol_medium_replaces_glucose_with_three_percent_glycerol() -> None:
    """The medium's sole carbon source is 3% (w/v) glycerol, uracil is dropped."""
    carbon = [
        c
        for c in m.SI_SC_U_GLYCEROL.components
        if c.role is MediaComponentRole.carbon_source
    ]
    assert len(carbon) == 1
    assert carbon[0].compound.name == "glycerol"
    assert carbon[0].concentration is not None
    assert carbon[0].concentration.value == 3.0
    names = {c.compound.name for c in m.SI_SC_U_GLYCEROL.components}
    assert "D-glucose" not in names
    assert "uracil" not in names


def test_environment_is_aerobic_glycerol_at_thirty_c() -> None:
    """SC-U 3% glycerol, 30 C, aerobic."""
    env = m.environment()
    assert env.aerobicity == "aerobic"
    assert env.temperature is not None
    assert env.temperature.value == 30.0
    assert env.perturbations == []
    assert env.media is m.SI_SC_U_GLYCEROL


def test_synthetic_build_stores_one_record_per_part(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``process()`` stores one EnvironmentResponseExperiment per released part."""
    parts = [_part("overexpression"), _part("knockdown")]
    monkeypatch.setattr(m, "read_released_parts", lambda _path: parts)
    monkeypatch.setattr(m, "verify_raw_files", lambda _dir, _pins: None)

    def fake_download(self: Any) -> None:
        import os

        os.makedirs(self.raw_dir, exist_ok=True)
        (Path(self.raw_dir) / m.SI3_FILENAME).write_bytes(b"synthetic")

    monkeypatch.setattr(
        m.RnaiOverexpressionGlycerolSi2017Dataset, "download", fake_download
    )
    dataset = m.RnaiOverexpressionGlycerolSi2017Dataset(root=str(tmp_path / "build"))
    assert len(dataset) == 2
    phenotype = dataset[0]["experiment"]["phenotype"]
    assert phenotype["measurement_type"] is MeasurementType.abundance_fold_change
    assert phenotype["assay_type"] is AssayType.pooled_competitive_growth_barcode
    assert phenotype["environment_response"] == 2.0
    assert phenotype["sample_unit"] is SampleUnit.pooled


def test_reference_is_the_unenriched_baseline_on_cenpk() -> None:
    """The reference fold change is 1.0 (no enrichment) on the CEN.PK113-7D assembly."""
    dataset = m.RnaiOverexpressionGlycerolSi2017Dataset.__new__(
        m.RnaiOverexpressionGlycerolSi2017Dataset
    )
    dataset.name = "RnaiOverexpressionGlycerolSi2017Dataset"
    reference = dataset._reference(m.environment())
    assert reference.phenotype_reference.environment_response == 1.0
    assert (
        reference.phenotype_reference.measurement_type
        is MeasurementType.abundance_fold_change
    )
    assert reference.genome_reference.strain == m.HOST_STRAIN
    assert reference.genome_reference.assembly_set == SCEREVISIAE_CENPK113_7D


@pytest.mark.data
def test_real_build_row_count_and_named_fold_changes() -> None:
    """The real mirror build stores 12,538 records; YLR390W-A folds match the workbook."""
    import os

    data_root = os.environ.get("DATA_ROOT", "data")
    xlsx = Path(data_root) / m.RAW_DIR_REL / m.SI3_REL
    if not xlsx.exists():
        pytest.skip("Si 2017 raw mirror not mounted")
    parts = m.read_released_parts(str(xlsx))
    assert len(parts) == 12538
    by_key = {(p.gene, p.mode): p for p in parts}
    assert by_key[("YLR390W-A", "overexpression")].fold_change == pytest.approx(
        2998.1078745408427, rel=1e-12
    )
    assert by_key[("YLR390W-A", "knockdown")].fold_change == pytest.approx(
        3.4275290950513897, rel=1e-12
    )
