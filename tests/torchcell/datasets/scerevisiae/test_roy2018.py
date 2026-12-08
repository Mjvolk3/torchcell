# tests/torchcell/datasets/scerevisiae/test_roy2018.py
# [[tests.torchcell.datasets.scerevisiae.test_roy2018]]
# https://github.com/Mjvolk3/torchcell/tree/main/tests/torchcell/datasets/scerevisiae/test_roy2018.py
"""Roy 2018 Supplementary Table 2: the OD600 readings, the released identity, the gaps.

Hermetic tests exercise the header parser, the record builders and a full build over a
tiny fake workbook; ``data`` tests read the deposited ``si3.xlsx`` and the built dev
store.
"""

from __future__ import annotations

import json
import os
import os.path as osp
from collections import Counter
from pathlib import Path

import openpyxl
import pytest

from torchcell.data.experiment_dataset import file_sha256
from torchcell.datamodels.schema import (
    AssayType,
    MeasurementType,
    NamedAllelePerturbation,
    SampleUnit,
    SmallMoleculePerturbation,
)
from torchcell.datasets.scerevisiae import roy2018 as m


# --------------------------------------------------------------------------- #
# Pure helpers
# --------------------------------------------------------------------------- #
def test_parse_header_reads_well_variant_and_dose() -> None:
    assert m._parse_header("A1-A104D-8uM") == m.WellColumn(
        header="A1-A104D-8uM", well="A1", variant="A104D", nppm=True
    )
    assert m._parse_header("E1-A104D") == m.WellColumn(
        header="E1-A104D", well="E1", variant="A104D", nppm=False
    )
    assert m._parse_header("G5-EV") == m.WellColumn(
        header="G5-EV", well="G5", variant="EV", nppm=False
    )
    assert m._parse_header("C5-EV-8uM").nppm is True


def test_parse_header_refuses_unexpected_shapes() -> None:
    with pytest.raises(ValueError, match="unparsable"):
        m._parse_header("A1")
    with pytest.raises(ValueError, match="unexpected concentration"):
        m._parse_header("A1-A104D-16uM")


def test_genotype_variant_is_a_named_allele_on_sec14() -> None:
    [perturbation] = m.genotype("A104D").perturbations
    assert isinstance(perturbation, NamedAllelePerturbation)
    assert perturbation.systematic_gene_name == "YMR079W"
    assert perturbation.perturbed_gene_name == "SEC14"
    assert perturbation.allele_name == "A104D"
    assert perturbation.strain_id == "DHY214"


def test_genotype_ev_is_the_empty_wild_type() -> None:
    assert m.genotype("EV").perturbations == []


def test_phenotype_is_an_absolute_optical_density_with_its_gaps() -> None:
    phenotype = m.phenotype(0.1228, "A1")
    assert phenotype.measurement_type is MeasurementType.optical_density
    assert phenotype.assay_type is AssayType.liquid_od_growth
    assert phenotype.environment_response == 0.1228
    assert phenotype.replicate_id == "A1"
    assert phenotype.n_samples == 1
    assert phenotype.sample_unit is SampleUnit.biological_replicate
    assert phenotype.gapped_fields() == {
        "environment_response_uncertainty",
        "environment_response_se",
    }


def test_reference_reading_is_a_typed_gap() -> None:
    reference = m.reference_phenotype()
    assert reference.environment_response is None
    assert "environment_response" in reference.gapped_fields()


def test_environment_states_media_time_dose_and_gaps_temperature() -> None:
    nppm_env = m.environment(878, nppm=True)
    assert nppm_env.duration_hours == pytest.approx(878 / 3600.0)
    assert nppm_env.media.base_medium == "YPD"
    assert nppm_env.temperature is None
    assert "temperature" in nppm_env.gapped_fields()
    [perturbation] = nppm_env.perturbations
    assert isinstance(perturbation, SmallMoleculePerturbation)
    assert perturbation.compound.name == "4130-1276"
    assert perturbation.compound.inchikey is None
    assert "inchikey" in perturbation.compound.gapped_fields()
    assert perturbation.concentration.value == 8.0
    assert m.environment(878, nppm=False).perturbations == []
    assert str(m.TEMPERATURE_GAP.note).endswith("ranges 29.7-30.2 C")


# --------------------------------------------------------------------------- #
# The hermetic build over a tiny fake workbook
# --------------------------------------------------------------------------- #
#: (header, cycle-1 value, cycle-2 value); C5-EV-8uM first, as the real sheet orders it.
FAKE_WELLS: list[tuple[str, float, float]] = [
    ("C5-EV-8uM", 0.0895, 0.0909),
    ("A1-A104D-8uM", 0.1228, 0.1239),
    ("E1-A104D", 0.0901, 0.0910),
    ("G5-EV", 0.0900, 0.0912),
]
FAKE_SECONDS: tuple[int, int] = (878, 1758)


def _write_fake_workbook(path: Path) -> None:
    """A 4-well x 2-cycle ``OD measurements`` sheet with the sheet's real header shape."""
    workbook = openpyxl.Workbook()
    sheet = workbook.active
    sheet.title = m.OD_SHEET
    sheet.append([*m.META_HEADERS, *(w[0] for w in FAKE_WELLS)])
    for cycle, secs in enumerate(FAKE_SECONDS):
        sheet.append(
            [f"Cycle_{cycle + 1}", secs, f"=B{cycle + 2}/60/60", 30.1]
            + [w[1 + cycle] for w in FAKE_WELLS]
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    workbook.save(str(path))


@pytest.fixture
def fake_mirror(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A data root whose raw mirror holds the tiny fake Supplementary Table 2."""
    data_root = tmp_path / "data_root"
    si3 = data_root / m.RAW_DIR_REL / m.SI3_RELPATH
    _write_fake_workbook(si3)
    sha = file_sha256(si3)
    (data_root / m.RAW_DIR_REL / "manifest.json").write_text(
        json.dumps(
            {"files": [{"path": m.SI3_RELPATH, "role": "si_data", "sha256": sha}]}
        )
    )
    monkeypatch.setattr(m, "SI3_SHA256", sha)
    monkeypatch.setattr(m, "EXPECTED_WELLS", len(FAKE_WELLS))
    monkeypatch.setattr(m, "EXPECTED_CYCLES", len(FAKE_SECONDS))
    monkeypatch.setattr(m, "EXPECTED_RECORDS", len(FAKE_WELLS) * len(FAKE_SECONDS))
    monkeypatch.setattr(m, "EXPECTED_VARIANTS", frozenset({"A104D"}))
    monkeypatch.setenv("DATA_ROOT", str(data_root))
    return data_root


def test_read_od_table_keeps_every_released_cell(fake_mirror: Path) -> None:
    table = m.read_od_table(fake_mirror / m.RAW_DIR_REL / m.SI3_RELPATH)
    assert [w.header for w in table.wells] == [w[0] for w in FAKE_WELLS]
    assert table.seconds == FAKE_SECONDS
    assert table.od[0] == (0.0895, 0.1228, 0.0901, 0.0900)
    assert table.od[1] == (0.0909, 0.1239, 0.0910, 0.0912)


def test_read_od_table_refuses_a_moved_header(
    fake_mirror: Path, tmp_path: Path
) -> None:
    workbook = openpyxl.Workbook()
    sheet = workbook.active
    sheet.title = m.OD_SHEET
    sheet.append(["Cycle_Header", "Seconds", "hours", "Temp", "A1-A104D-8uM"])
    sheet.append(["Cycle_1", 878, "=B2/60/60", 30.1, 0.1])
    bad = tmp_path / "bad.xlsx"
    workbook.save(str(bad))
    with pytest.raises(ValueError, match="unexpected leading headers"):
        m.read_od_table(bad)


def test_hermetic_build_counts_values_and_ledger(
    fake_mirror: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = fake_mirror / m.DATASET_ROOT_REL
    dataset = m.Sec14GrowthRoy2018Dataset(root=str(root))
    assert len(dataset) == len(FAKE_WELLS) * len(FAKE_SECONDS)

    by_key = {}
    for i in range(len(dataset)):
        record = dataset[i]
        experiment = record["experiment"]
        well = experiment["phenotype"]["replicate_id"]
        secs = round(experiment["environment"]["duration_hours"] * 3600.0)
        by_key[(well, secs)] = experiment

    c5 = by_key[("C5", 878)]
    assert c5["phenotype"]["environment_response"] == 0.0895
    assert c5["genotype"]["perturbations"] == []
    assert bool(c5["environment"]["perturbations"]) is True

    a1 = by_key[("A1", 1758)]
    assert a1["phenotype"]["environment_response"] == 0.1239
    [perturbation] = a1["genotype"]["perturbations"]
    assert perturbation["allele_name"] == "A104D"
    assert bool(a1["environment"]["perturbations"]) is True

    e1 = by_key[("E1", 878)]
    assert bool(e1["environment"]["perturbations"]) is False

    ledger = json.loads((root / "preprocess" / "accounting.json").read_text())
    assert ledger["stored_records"] == 8
    assert ledger["released_cells"] == 8
    assert ledger["nppm_wells"] == 2
    assert ledger["no_chemical_wells"] == 2
    assert [entry["count"] for entry in ledger["not_stored"]] == [None, 24]


def test_hermetic_build_and_verify(
    fake_mirror: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from torchcell.verification.report import Level, LevelResult

    root = fake_mirror / m.DATASET_ROOT_REL
    m.Sec14GrowthRoy2018Dataset(root=str(root))
    monkeypatch.setattr(
        m,
        "audit_sourced_value",
        lambda value, library_root: LevelResult(
            level=Level.L3, name="provenance_audit", passed=True, message="stub"
        ),
    )
    report = m.verify_build(str(root), str(fake_mirror))
    assert report.passed, report.summary()
    assert m.main(["verify"]) == 0


def test_build_refuses_a_shape_that_is_not_pinned(
    fake_mirror: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(m, "EXPECTED_WELLS", 5)
    with pytest.raises(RuntimeError, match="4 wells, expected 5"):
        m.Sec14GrowthRoy2018Dataset(root=str(fake_mirror / m.DATASET_ROOT_REL))


def test_manifest_sha256_refuses_a_missing_file(fake_mirror: Path) -> None:
    with pytest.raises(KeyError, match="not in the raw-mirror manifest"):
        m._manifest_sha256(str(fake_mirror), "si/missing.xlsx")


# --------------------------------------------------------------------------- #
# Real-data tests ($DATA_ROOT mirrors)
# --------------------------------------------------------------------------- #
def _data_root() -> str:
    return os.environ.get("DATA_ROOT", "")


@pytest.mark.data
def test_real_table_shape_and_named_values() -> None:
    table = m.read_od_table(Path(_data_root()) / m.RAW_DIR_REL / m.SI3_RELPATH)
    assert len(table.wells) == 84
    assert len(table.seconds) == 89
    assert table.seconds[0] == 878
    assert table.seconds[-1] == 78265
    variants = {w.variant for w in table.wells if w.variant != "EV"}
    assert variants == m.EXPECTED_VARIANTS
    assert sum(1 for w in table.wells if w.nppm) == 42
    index = {w.header: i for i, w in enumerate(table.wells)}
    assert table.od[0][index["C5-EV-8uM"]] == 0.0895
    assert table.od[0][index["A1-A104D-8uM"]] == 0.1228
    assert table.od[-1][index["C5-EV-8uM"]] == 0.8734
    assert table.od[-1][index["H11-E124F"]] == 1.0199
    assert sorted(Counter(w.variant for w in table.wells).items()) == [
        ("A104C", 4), ("A104D", 8), ("A104V", 6), ("A104Y", 8),
        ("E124F", 6), ("E124G", 8), ("E124M", 8), ("E124R", 6),
        ("EV", 8), ("L126C", 6), ("L126E", 8), ("L126I", 8),
    ]  # fmt: skip
    assert sum(len(row) for row in table.od) == 7476


@pytest.mark.data
def test_every_paper_quote_is_verbatim_in_the_mirror() -> None:
    from torchcell.verification.sourced import audit_sourced_value

    library = Path(_data_root()) / "torchcell-library"
    assert all(
        audit_sourced_value(v, library).passed for v in m.SOURCED_VALUES.values()
    )


@pytest.mark.data
def test_dev_store_verifies() -> None:
    root = osp.join(_data_root(), m.DATASET_ROOT_REL)
    if not osp.isdir(osp.join(root, "processed")):
        pytest.skip("sec14_growth_roy2018 dev store not built")
    report = m.verify_build(root, _data_root())
    assert report.passed, report.summary()
