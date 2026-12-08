# tests/torchcell/datasets/pputida/test_werner2023.py
# [[tests.torchcell.datasets.pputida.test_werner2023]]
# https://github.com/Mjvolk3/torchcell/tree/main/tests/torchcell/datasets/pputida/test_werner2023.py
"""The Werner 2023 beta-ketoadipate titer loader.

Synthetic tests run everywhere: a fixture workbook reproduces the released layout and a
handful of released numbers VERBATIM across all six time-course worksheets plus the
held-out aldehyde sheet, so the reader, the six sheet configs, the two environments, the
phenotype and its typed gaps, the eleven genotypes, the held-out counter, the accounting
and a full end-to-end LMDB build are all exercised with no network and no real
``$DATA_ROOT``. The fixture numbers are the released bytes because the assertions that
pin them are a join back onto the release; invented numbers would exercise the plumbing
while retiring the check.

The ``@pytest.mark.data`` tests read the real ``$DATA_ROOT``: they pin the raw mirror's
recorded workbook digest against :data:`DATA_SHA256` and assert the release is 549
stored rows plus 59 held-out aldehyde cells. They are skipped unless the mirror is
present.
"""

from __future__ import annotations

import hashlib
import os
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import openpyxl
import pytest

import torchcell.datasets.pputida.werner2023 as w
from torchcell.datamodels.schema import (
    ConcentrationUnit,
    HeterologousPathwayPerturbation,
    ProductivityUnit,
    ProductYieldUnit,
    PromoterDrivenGeneIntegrationPerturbation,
    ReferenceGenome,
    ReleasedIdentifierPerturbation,
    SampleUnit,
)
from torchcell.literature.manifest import (
    ArtifactRecord,
    Manifest,
    RetrievalMethod,
    RetrievalRecord,
)

DATA_ROOT = os.environ.get("DATA_ROOT", "")
_MIRROR = (
    Path(DATA_ROOT, "torchcell-raw", w.CITATION_KEY, w.DATA_RELPATH)
    if DATA_ROOT
    else None
)
requires_mirror = pytest.mark.skipif(
    _MIRROR is None or not _MIRROR.exists(),
    reason="the Werner 2023 raw mirror is not deposited under $DATA_ROOT",
)


# --------------------------------------------------------------------------- #
# Synthetic fixture workbook (released layout + released numbers, verbatim)
# --------------------------------------------------------------------------- #
def _pad(values: dict[int, Any], width: int) -> list[Any]:
    """A row of ``width`` cells with ``values`` placed at their 0-based columns."""
    return [values.get(i) for i in range(width)]


def _write_fixture_workbook(path: Path) -> None:
    """Write a workbook with the released column layout and real released numbers."""
    book = openpyxl.Workbook()
    book.remove(book.active)

    cj = book.create_sheet("CJ263 p-coumarate")
    cj.append(_pad({9: "g/L, measured", 14: "Calculated metrics"}, 18))
    cj.append(
        _pad(
            {
                0: "Substrate",
                1: "Feed rate (mmol/h) or strategy",
                2: "Starting Glucose",
                3: "Replicate",
                4: "Strain",
                5: "Bioreactor",
                6: "Sample number",
                7: "Time (h)",
                8: "OD600",
                9: "Glucose",
                10: "Beta-keto-adipate",
                14: "Yield (mol/mol)",
                15: "Productivity (g/L/h)",
            },
            18,
        )
    )
    cj.append(
        _pad(
            {
                0: "pCA",
                1: 9,
                2: "15mM",
                3: 1,
                4: "CJ263",
                5: "Fermentor 1 (F7_2C1)",
                6: 7.01,
                7: 0,
                8: 0.25,
                9: 3.4405,
                10: 0,
                14: 0,
                15: "#DIV/0!",
            },
            18,
        )
    )
    cj.append(
        _pad(
            {
                0: "pCA",
                1: 9,
                2: "15mM",
                3: 1,
                4: "CJ263",
                5: "Fermentor 1 (F7_2C1)",
                6: 7.03,
                7: 7.5,
                8: 4.6,
                9: 0.017,
                10: 1.3398,
                14: 0.5855,
                15: 0.1786,
            },
            18,
        )
    )

    aw = book.create_sheet("AW299 and AW311 p-coumarate")
    aw.append(_pad({7: "g/L, measured", 12: "Calculated metrics"}, 16))
    aw.append(
        _pad(
            {
                0: "Substrate",
                1: "Feed rate",
                2: "Starting Glucose",
                3: "Strain",
                4: "Replicate",
                5: "Time (h)",
                6: "OD 600",
                7: "Glucose",
                8: "B-keto-adipate",
                12: "Yield (mol/mol)",
                13: "Productivity (g/L/h)",
            },
            16,
        )
    )
    aw.append(
        _pad(
            {
                0: "pCA",
                1: 18,
                2: "30mM",
                3: "AW311",
                4: 1,
                5: 11.75,
                6: 9.885,
                7: 0.1204,
                8: 1.0038,
                12: 0.2867,
                13: 0.0854,
            },
            16,
        )
    )
    aw.append(
        _pad(
            {
                0: "pCA",
                1: 21,
                2: "30mM",
                3: "AW299",
                4: 2,
                5: 27.5,
                6: 10.71,
                7: 5.8002,
                8: 15.5215,
                12: 0.4148,
                13: 0.5644,
            },
            16,
        )
    )

    fa = book.create_sheet("CJ263, AW299 and AW311 ferulate")
    fa.append(_pad({7: "g/L,measured", 12: "Calculated metrics"}, 16))
    fa.append(
        _pad(
            {
                0: "Strain",
                1: "Feed ",
                2: "Feed rate",
                3: "Starting Glucose",
                4: "Replicate",
                5: "Time (h)",
                6: "OD 600",
                7: "Glucose",
                8: "Beta-keto-adipate",
                12: "Yield (mol/mol)",
                13: "Productivity (g/L/h)",
            },
            16,
        )
    )
    fa.append(
        _pad(
            {
                0: "CJ263",
                1: "FA",
                2: 21,
                3: "30mM",
                4: 1,
                5: 12,
                6: 10.08,
                7: 0,
                8: 1.4693,
                12: 0.1768,
                13: 0.1224,
            },
            16,
        )
    )
    fa.append(
        _pad(
            {
                0: "AW311",
                1: "FA",
                2: 18,
                3: "30mM",
                4: 2,
                5: 26,
                6: 6.06,
                7: 8.2164,
                8: 3.4324,
                12: 0.1574,
                13: 0.132,
            },
            16,
        )
    )

    mix = book.create_sheet("AW299 and AW311 mixed feed")
    mix.append(_pad({}, 18))
    mix.append(_pad({}, 18))
    mix.append(_pad({7: "g/L, measured", 14: "Calculated metrics"}, 18))
    mix.append(
        _pad(
            {
                0: "Strain",
                1: "Feed ratio",
                2: "Feed rate (mmol/h)",
                3: "Starting Glucose",
                4: "Replicate",
                5: "Time (h)",
                6: "OD600",
                7: "Glucose",
                8: "Beta-keto-adipate",
                14: "Yield (mol/mol)",
                15: "Productivity (g/L/h)",
            },
            18,
        )
    )
    mix.append(
        _pad(
            {
                0: "AW311",
                1: "3:1",
                2: 18,
                3: "30mM",
                4: 1,
                5: 4,
                6: 0.68,
                7: 4.9133,
                8: 0.0,
                14: 0,
                15: 0,
            },
            18,
        )
    )

    lig = book.create_sheet("AW299 lignin")
    lig.append(
        _pad(
            {
                0: "Strain",
                1: "Time (h)",
                2: "OD600",
                3: "Productivity, g/L/h",
                13: "Beta-ketoadipate, measured in solution (g/L)",
            },
            14,
        )
    )
    lig.append(_pad({0: "AW299", 1: 0, 2: 0.575, 3: "#DIV/0!", 13: 0}, 14))
    lig.append(_pad({0: "AW299", 1: 9.3667, 2: 5.96, 3: 0.221, 13: 2.0701}, 14))
    lig.append(_pad({0: "AW299", 1: 18.5333, 2: 8.91, 3: 0.2632, 13: 4.8788}, 14))

    sf = book.create_sheet("Shake flasks")
    sf.append(
        _pad(
            {
                0: "Strain",
                1: "Aromatics",
                2: "BioRep",
                3: "Time (h)",
                4: "SampName",
                5: "(mM)",
                11: "OD600",
            },
            12,
        )
    )
    sf.append(_pad({5: "PCA", 6: "4HBA", 7: "VA", 8: "FA", 9: "pCA", 10: "BKA"}, 12))
    sf.append(
        _pad(
            {
                0: "CJ263",
                1: "20 mM pCA + 20 mM FA",
                2: "A1",
                3: 0,
                4: "90 A-1-0",
                5: 0,
                9: 19.4794,
                10: 0,
                11: 0.107,
            },
            12,
        )
    )
    sf.append(
        _pad(
            {
                0: "CJ263",
                1: "20 mM pCA + 20 mM FA",
                2: "A1",
                3: 6,
                4: "90 A-1-6",
                9: 18.4455,
                10: 2.7237,
                11: 0.32,
            },
            12,
        )
    )
    sf.append(
        _pad(
            {
                0: "AW311",
                1: "20 mM pCA + 20 mM FA",
                2: "E3",
                3: 48,
                4: "90 E-3-48",
                10: 38.0132,
                11: 2.93,
            },
            12,
        )
    )

    ald = book.create_sheet(w.ALDEHYDE_SHEET)
    ald.append(
        _pad(
            {
                0: "Substrate",
                4: "Strain",
                5: "4-Hydroxybenzaldehyde",
                6: "BKA",
                9: "Substrate",
                13: "Strain",
                14: "Vanillin",
                15: "BKA",
            },
            16,
        )
    )
    ald.append(
        _pad(
            {0: "pCA", 4: "AW311", 5: 0, 6: 0, 9: "FA", 13: "AW311", 14: 0, 15: 0.9630},
            16,
        )
    )
    ald.append(
        _pad(
            {
                0: "pCA",
                4: "AW311",
                5: 0,
                6: 26.4802,
                9: "FA",
                13: "AW311",
                14: 0,
                15: 6.0979,
            },
            16,
        )
    )
    ald.append(
        _pad(
            {
                0: "pCA",
                4: "AW311",
                5: 0,
                6: 33.3631,
                9: "FA",
                13: "AW311",
                14: 0,
                15: 1.0750,
            },
            16,
        )
    )
    ald.append(
        _pad(
            {
                0: "Strain",
                1: "Feed ratio",
                2: "Feed rate (mmol/h)",
                3: "Starting Glucose",
                4: "Replicate",
                5: "BKA",
                6: "4-Hydroxybenzaldehyde",
                7: "Vanillin",
            },
            8,
        )
    )
    ald.append(
        _pad({0: "AW299", 1: "3:1", 2: 18, 3: "30mM", 4: 1, 5: 0, 6: 0, 7: 0}, 8)
    )
    ald.append(
        _pad({0: "AW299", 1: "3:1", 2: 18, 3: "30mM", 4: 1, 5: 26.6884, 6: 0, 7: 0}, 8)
    )

    book.save(path)


#: The record count of the synthetic fixture (every sampled, numeric-titer row).
FIXTURE_RECORDS = 13
#: The held-out aldehyde cells of the synthetic fixture: 3 left + 3 right + 2 bottom.
FIXTURE_HELD_OUT = 8


@pytest.fixture
def fixture_path(tmp_path: Path) -> Path:
    """A written synthetic workbook."""
    path = tmp_path / w.DATA_FILENAME
    _write_fixture_workbook(path)
    return path


# --------------------------------------------------------------------------- #
# The reader
# --------------------------------------------------------------------------- #
def test_the_reader_reads_every_sampled_row_of_every_time_course_sheet(
    fixture_path: Path,
) -> None:
    """One record per sampled, numeric-titer row, across all six worksheets."""
    rows = w.read_titer_rows(fixture_path)
    assert len(rows) == FIXTURE_RECORDS
    by_sheet = {
        s: sum(1 for r in rows if r.sheet == s) for s in {r.sheet for r in rows}
    }
    assert by_sheet["CJ263 p-coumarate"] == 2
    assert by_sheet["AW299 lignin"] == 3
    assert by_sheet["Shake flasks"] == 3


def test_a_bioreactor_row_carries_its_released_titer_yield_and_productivity(
    fixture_path: Path,
) -> None:
    """The CJ263 p-coumarate 7.5 h sample keeps its g/L titer, molar yield, productivity."""
    rows = w.read_titer_rows(fixture_path)
    row = next(r for r in rows if r.sheet == "CJ263 p-coumarate" and r.time_h == 7.5)
    assert row.titer == 1.3398
    assert row.titer_unit == "g/L"
    assert row.product_yield == 0.5855
    assert row.productivity == 0.1786
    assert row.starting_glucose_mm == 15.0


def test_a_divide_by_zero_productivity_cell_is_read_as_absent(
    fixture_path: Path,
) -> None:
    """The t=0 CJ263 sample's ``#DIV/0!`` productivity becomes None, not a string."""
    rows = w.read_titer_rows(fixture_path)
    row = next(r for r in rows if r.sheet == "CJ263 p-coumarate" and r.time_h == 0)
    assert row.titer == 0.0
    assert row.product_yield == 0.0
    assert row.productivity is None


def test_a_shake_flask_row_is_in_millimolar_with_no_yield_or_productivity(
    fixture_path: Path,
) -> None:
    """The AW311 48 h shake-flask sample is 38.0132 mM with yield and productivity absent."""
    rows = w.read_titer_rows(fixture_path)
    row = next(r for r in rows if r.sheet == "Shake flasks" and r.strain == "AW311")
    assert row.titer == 38.0132
    assert row.titer_unit == "mM"
    assert row.time_h == 48.0
    assert row.product_yield is None
    assert row.productivity is None
    assert row.starting_glucose_mm is None


def test_the_lignin_sheet_carries_productivity_but_no_yield(fixture_path: Path) -> None:
    """The AW299 lignin 9.3667 h sample keeps its g/L titer and productivity, no yield."""
    rows = w.read_titer_rows(fixture_path)
    row = next(
        r for r in rows if r.sheet == "AW299 lignin" and abs(r.time_h - 9.3667) < 1e-6
    )
    assert row.titer == 2.0701
    assert row.productivity == 0.221
    assert row.product_yield is None
    assert row.substrate == w.SUBSTRATE_LIGNIN


def test_each_row_has_a_distinct_replicate_id(fixture_path: Path) -> None:
    """No two stored rows share a (strain, replicate_id, time, substrate) identity."""
    rows = w.read_titer_rows(fixture_path)
    keys = {(r.strain, r.replicate_id, r.time_h, r.substrate) for r in rows}
    assert len(keys) == len(rows)


# --------------------------------------------------------------------------- #
# Held-out aldehyde sheet
# --------------------------------------------------------------------------- #
def test_the_aldehyde_sheet_is_counted_not_stored(fixture_path: Path) -> None:
    """The aldehyde sheet's BKA cells are counted, and its 4-HBA column is not."""
    assert w.count_held_out_aldehyde(fixture_path) == FIXTURE_HELD_OUT


# --------------------------------------------------------------------------- #
# Genotype
# --------------------------------------------------------------------------- #
def test_the_base_strain_is_a_single_released_deletion() -> None:
    """CJ263 is ``pcaIJ`` deleted, stored under the released symbol, nothing looked up."""
    g = w.strain_genotype("CJ263")
    assert len(g) == 1
    pert = g.perturbations[0]
    assert isinstance(pert, ReleasedIdentifierPerturbation)
    assert pert.systematic_gene_name == "pcaIJ"
    assert pert.perturbed_gene_name == "pcaIJ"
    assert pert.released_kind == "deletion"
    assert pert.identifier_kind == "gene symbol"


def test_the_full_producer_carries_every_released_edit() -> None:
    """AW311 carries its four deletions and its three overexpression integrations."""
    g = w.strain_genotype("AW311")
    names = sorted(p.perturbed_gene_name for p in g.perturbations)
    assert names == ["crc", "lvaE", "pcaHG", "pcaIJ", "pobAR", "praI", "vanAB"]
    by_name = {p.perturbed_gene_name: p for p in g.perturbations}
    assert isinstance(by_name["crc"], ReleasedIdentifierPerturbation)
    assert isinstance(by_name["praI"], HeterologousPathwayPerturbation)
    assert isinstance(by_name["vanAB"], PromoterDrivenGeneIntegrationPerturbation)
    assert isinstance(by_name["pcaHG"], PromoterDrivenGeneIntegrationPerturbation)


def test_the_heterologous_praI_names_its_source_organism() -> None:
    """PraI is from Paenibacillus sp. JJ-1b, integrated at fpvA under Ptac."""
    g = w.strain_genotype("AW164")
    praI = next(p for p in g.perturbations if p.perturbed_gene_name == "praI")
    assert isinstance(praI, HeterologousPathwayPerturbation)
    assert praI.is_heterologous is True
    assert praI.source_organism == "Paenibacillus sp. JJ-1b"
    assert praI.integration_locus == "fpvA"
    assert praI.promoter_name == "Ptac"


def test_the_native_vanAB_is_not_heterologous() -> None:
    """VanAB is a native P. putida gene re-expressed from Ptac at fpvA."""
    g = w.strain_genotype("AW164")
    vanab = next(p for p in g.perturbations if p.perturbed_gene_name == "vanAB")
    assert isinstance(vanab, PromoterDrivenGeneIntegrationPerturbation)
    assert vanab.is_heterologous is False
    assert vanab.source_organism == "Pseudomonas putida KT2440"


def test_every_named_strain_builds_a_genotype() -> None:
    """All eleven strains the data name build a genotype with at least one edit."""
    for strain in w.STRAIN_SPECS:
        assert len(w.strain_genotype(strain)) >= 1


# --------------------------------------------------------------------------- #
# Environment
# --------------------------------------------------------------------------- #
def test_a_bioreactor_environment_states_its_temperature_and_oxygen_regime(
    fixture_path: Path,
) -> None:
    """A fed-batch bioreactor culture is 30 C, aerobic, with its time as the duration."""
    rows = w.read_titer_rows(fixture_path)
    row = next(r for r in rows if r.sheet == "CJ263 p-coumarate" and r.time_h == 7.5)
    env = w.build_environment(row)
    assert env.temperature is not None and env.temperature.value == 30.0
    assert env.aerobicity == "aerobic"
    assert env.duration_hours == 7.5
    assert env.media.name == M9_BIOREACTOR_NAME
    carbon = [
        p for p in env.perturbations if p.perturbation_type == "environment_physical"
    ]
    assert len(carbon) == 1  # the fed p-coumarate


def test_a_shake_flask_environment_gaps_temperature_and_aerobicity(
    fixture_path: Path,
) -> None:
    """A shake flask states no temperature or oxygen regime: both are typed gaps."""
    rows = w.read_titer_rows(fixture_path)
    row = next(r for r in rows if r.sheet == "Shake flasks")
    env = w.build_environment(row)
    assert env.temperature is None
    assert env.aerobicity is None
    gapped = {g.field for g in env.provenance_gaps}
    assert {"temperature", "aerobicity"} <= gapped
    doses = [p for p in env.perturbations if p.perturbation_type == "small_molecule"]
    assert len(doses) == 3  # p-coumarate, ferulate, glucose, each at 20 mM


def test_a_mixed_feed_environment_carries_both_aromatics(fixture_path: Path) -> None:
    """The mixed-feed bioreactor carbon is both p-coumarate and ferulate."""
    rows = w.read_titer_rows(fixture_path)
    row = next(r for r in rows if r.sheet == "AW299 and AW311 mixed feed")
    env = w.build_environment(row)
    carbon = [
        p for p in env.perturbations if p.perturbation_type == "environment_physical"
    ]
    assert len(carbon) == 2


# --------------------------------------------------------------------------- #
# Phenotype and reference
# --------------------------------------------------------------------------- #
M9_BIOREACTOR_NAME = w.M9_BIOREACTOR.name


def test_the_phenotype_stores_one_culture_with_its_replicate_id(
    fixture_path: Path,
) -> None:
    """A per-sample titer has n=1, its replicate id, and the two uncertainty gaps."""
    rows = w.read_titer_rows(fixture_path)
    row = next(r for r in rows if r.sheet == "CJ263 p-coumarate" and r.time_h == 7.5)
    ph = w.build_phenotype(row)
    assert ph.titer == 1.3398
    assert ph.titer_unit == ConcentrationUnit.g_per_l
    assert ph.n_samples == 1
    assert ph.sample_unit == SampleUnit.biological_replicate
    assert ph.replicate_id == row.replicate_id
    assert ph.product_yield == 0.5855
    assert ph.product_yield_unit == ProductYieldUnit.mol_per_mol_substrate
    assert ph.productivity == 0.1786
    assert ph.productivity_unit == ProductivityUnit.g_per_l_per_h
    gapped = {g.field for g in ph.provenance_gaps}
    assert {"titer_uncertainty", "titer_uncertainty_type"} <= gapped


def test_a_shake_flask_phenotype_gaps_yield_and_productivity(
    fixture_path: Path,
) -> None:
    """A shake-flask titer gaps both yield and productivity, neither released."""
    rows = w.read_titer_rows(fixture_path)
    row = next(r for r in rows if r.sheet == "Shake flasks" and r.strain == "AW311")
    ph = w.build_phenotype(row)
    assert ph.titer == 38.0132
    assert ph.titer_unit == ConcentrationUnit.millimolar
    assert ph.product_yield is None
    assert ph.productivity is None
    gapped = {g.field for g in ph.provenance_gaps}
    assert {
        "product_yield",
        "product_yield_unit",
        "productivity",
        "productivity_unit",
    } <= gapped


def test_the_reference_titer_is_a_typed_absence(fixture_path: Path) -> None:
    """No parental titer denominator was released, so the reference titer is None+gap."""
    rows = w.read_titer_rows(fixture_path)
    ref = w.reference_phenotype(rows[0])
    assert ref.titer is None
    assert any(g.field == "titer" for g in ref.provenance_gaps)


# --------------------------------------------------------------------------- #
# Accounting
# --------------------------------------------------------------------------- #
def test_accounting_proves_stored_plus_held_out_equals_the_release() -> None:
    """The check passes when the counts reconcile and raises when they do not."""
    good = w.BuildAccounting(
        dataset="X",
        released_rows=10,
        stored_records=7,
        held_out_aldehyde_rows=3,
        notes=[],
    )
    good.check()
    bad = w.BuildAccounting(
        dataset="X",
        released_rows=10,
        stored_records=7,
        held_out_aldehyde_rows=2,
        notes=[],
    )
    with pytest.raises(RuntimeError, match="accounting mismatch"):
        bad.check()


# --------------------------------------------------------------------------- #
# End-to-end build over a synthetic mirror
# --------------------------------------------------------------------------- #
def _deposit_synthetic_mirror(root: Path, fixture: Path) -> str:
    """Write a synthetic raw mirror (the fixture workbook + manifest); return its hash."""
    digest = hashlib.sha256(fixture.read_bytes()).hexdigest()
    mirror = root / "torchcell-raw" / w.CITATION_KEY
    (mirror / "data").mkdir(parents=True, exist_ok=True)
    (mirror / w.DATA_RELPATH).write_bytes(fixture.read_bytes())
    manifest = Manifest(
        citation_key=w.CITATION_KEY,
        doi=w.DOI,
        title=w.TITLE,
        files=[
            ArtifactRecord(
                path=w.DATA_RELPATH,
                role="raw_data",
                bytes=fixture.stat().st_size,
                sha256=digest,
                source="synthetic",
                retrieval=RetrievalRecord(
                    method=RetrievalMethod.direct_url,
                    source_url="synthetic",
                    retriever="test",
                    params={},
                    sha256=digest,
                    retrieved_at=datetime.now(UTC).isoformat(),
                ),
            )
        ],
        provenance_complete=True,
        created_at=datetime.now(UTC).isoformat(),
    )
    (mirror / "manifest.json").write_text(manifest.model_dump_json(indent=2))
    return digest


def test_a_full_build_stores_one_record_per_row_and_reconciles(
    tmp_path: Path, fixture_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Build end to end over a synthetic mirror; every record is a ProductTiterExperiment."""
    data_root = tmp_path / "data_root"
    digest = _deposit_synthetic_mirror(data_root, fixture_path)
    monkeypatch.setenv("DATA_ROOT", str(data_root))
    monkeypatch.setattr(w, "DATA_SHA256", digest)
    monkeypatch.setattr(w, "EXPECTED_RECORDS", FIXTURE_RECORDS)
    # The reference genome reads the genomes tier, which is not seeded here; the
    # genotypes are genome-free, so a fixed ReferenceGenome exercises process() fully.
    reference_genome = ReferenceGenome(
        species="Pseudomonas putida",
        strain="KT2440",
        ploidy="haploid",
        assembly_set="pputida_KT2440_ASM756v2",
        assembly_accession="GCA_000007565.2",
    )
    monkeypatch.setattr(w, "assembly_reference", lambda strain: reference_genome)

    dataset = w.BetaKetoadipateTiterWerner2023Dataset(root=str(tmp_path / "devstore"))
    assert len(dataset) == FIXTURE_RECORDS

    item = dataset[0]
    experiment = item["experiment"]
    assert experiment["experiment_type"] == "product_titer"
    assert experiment["phenotype"]["product"]["name"] == "beta-ketoadipate"

    accounting = (Path(dataset.preprocess_dir) / "accounting.json").read_text()
    assert '"stored_records": 13' in accounting
    assert '"held_out_aldehyde_rows": 8' in accounting

    # The L0-L4 gate over the same store: every level holds, and the L4 join pairs
    # every stored titer, yield and productivity with its released workbook cell.
    records = [{"experiment": dataset[i]["experiment"]} for i in range(FIXTURE_RECORDS)]
    dataset.close_lmdb()
    report = w.verify_build(dataset.root, str(data_root))
    assert report.passed
    assert [r.name for r in report.results if not r.passed] == []
    l4 = next(
        r for r in report.results if r.name == "stored_values_vs_the_released_workbook"
    )
    assert l4.passed
    assert (Path(dataset.preprocess_dir) / "verification_report.json").exists()

    # A stored value that is not the released one is a disagreement, not a pass.
    records[0]["experiment"]["phenotype"]["titer"] += 1.0
    assert not w._workbook_l4(records, str(data_root)).passed
    # A record that is not a distinct released row is refused outright.
    with pytest.raises(AssertionError, match="not one distinct row"):
        w._workbook_l4([*records, records[0]], str(data_root))
    with pytest.raises(AssertionError, match="have no stored record"):
        w._workbook_l4(records[1:], str(data_root))
    records[1]["experiment"]["phenotype"]["product_yield"] = (
        None
        if records[1]["experiment"]["phenotype"]["product_yield"] is not None
        else 1.0
    )
    with pytest.raises(AssertionError, match="product_yield is stored as"):
        w._workbook_l4(records, str(data_root))


def test_two_strains_with_one_genotype_cannot_be_joined(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    first = next(iter(w.STRAIN_SPECS))
    monkeypatch.setattr(
        w, "STRAIN_SPECS", {**w.STRAIN_SPECS, "twin": w.STRAIN_SPECS[first]}
    )
    with pytest.raises(AssertionError, match="hold the same genotype"):
        w._strain_by_signature()


# --------------------------------------------------------------------------- #
# Real mirror (skipped unless $DATA_ROOT holds the deposit)
# --------------------------------------------------------------------------- #
@requires_mirror
def test_the_raw_workbook_matches_its_pinned_sha256() -> None:
    """The deposited workbook hashes to the module's pin."""
    assert _MIRROR is not None
    digest = hashlib.sha256(_MIRROR.read_bytes()).hexdigest()
    assert digest == w.DATA_SHA256


@requires_mirror
def test_the_release_is_549_stored_rows_and_59_held_out() -> None:
    """The six time-course sheets release 549 sampled rows; the aldehyde sheet 59."""
    assert _MIRROR is not None
    assert len(w.read_titer_rows(_MIRROR)) == w.EXPECTED_RECORDS == 549
    assert w.count_held_out_aldehyde(_MIRROR) == 59
