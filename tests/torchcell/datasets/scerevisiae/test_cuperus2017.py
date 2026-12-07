# tests/torchcell/datasets/scerevisiae/test_cuperus2017.py
# [[tests.torchcell.datasets.scerevisiae.test_cuperus2017]]
# https://github.com/Mjvolk3/torchcell/tree/main/tests/torchcell/datasets/scerevisiae/test_cuperus2017.py
"""Cuperus 2017 growth-selection reporter loader, end to end on synthetic files.

``DATA_ROOT`` points into ``tmp_path`` and holds a synthetic raw mirror whose xlsx files
mirror the real sheets (a title row, a header row, then data rows). The released
record-count pins (489,348 random, 11,856 native) are monkeypatched to the synthetic
counts so the real-release shape check still runs.

Two ``data``-marked tests read the REAL raw mirror (run only with ``--data``) and assert
the true released counts and an exact named record, the one check a synthetic fixture
cannot stand in for.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import openpyxl
import pytest

from torchcell.datamodels.schema import (
    Localization,
    ReporterReadout,
    VariableUtrReporterPerturbation,
)
from torchcell.datasets.scerevisiae import cuperus2017 as c
from torchcell.literature.manifest import sha256_file

# --------------------------------------------------------------------------- #
# Synthetic release
# --------------------------------------------------------------------------- #
RANDOM_ROWS = [
    ("ACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTAC", -1.25, 14, 3),
    ("AAAAAAAAAAGACTACAACAGATTGTAGTGGCGGACCAGTGTGCCTTACA", 1.2886634, 14, 49),
    ("TTTTGGGGCCCCAAAATTTTGGGGCCCCAAAATTTTGGGGCCCCAAAATTTT"[:50], 0.0, 100, 100),
]
NATIVE_ROWS = [
    (
        "YAL001C:38:0",
        "AGAGGACGTTTGGTTGAAGCCAACTAGCCACAAGAAAA",
        0.298692484478,
        317,
        364,
    ),
    (
        "YAL002W:50:0",
        "AATAAGTGTAAAATATATATCTGCCGAGACCATTACTCATTACACCTAGA",
        0.539061979336,
        123,
        180,
    ),
    ("YBR026C:21:0", "AATTACATTTGATATAACAAG", -0.481, 50, 20),
]


def _write_xlsx(
    path: Path, sheet: str, title: str, header: list[str], rows: list[tuple[Any, ...]]
) -> None:
    """A workbook shaped like the real SI table: title in A1, header in row 2, data below."""
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = sheet
    ws.append([title])
    ws.append(header)
    for row in rows:
        ws.append(list(row))
    wb.save(path)


def _sha(path: Path) -> str:
    return sha256_file(path)


@pytest.fixture
def data_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A DATA_ROOT whose raw mirror holds the two synthetic xlsx tables."""
    root = tmp_path / "data_root"
    monkeypatch.setenv("DATA_ROOT", str(root))
    monkeypatch.setattr(c, "RANDOM_RECORDS", len(RANDOM_ROWS))
    monkeypatch.setattr(c, "NATIVE_RECORDS", len(NATIVE_ROWS))
    mirror = root / "torchcell-raw" / c.CITATION_KEY / "si"
    mirror.mkdir(parents=True)
    _write_xlsx(
        mirror / "si12.xlsx",
        c.RANDOM_SHEET,
        "Supplemental Table 1. Growth rates of all random UTR sequences.",
        ["Random UTR sequence", "Log2 growth rate", "Input reads", "Selection reads"],
        RANDOM_ROWS,
    )
    _write_xlsx(
        mirror / "si14.xlsx",
        c.NATIVE_SHEET,
        "Supplemental Table 2. Native 5' UTR sequences.",
        [
            "Native UTR",
            "UTR sequence",
            "Growth rate (Log2)",
            "Input reads",
            "Selection reads",
        ],
        NATIVE_ROWS,
    )
    monkeypatch.setattr(c, "RANDOM_SHA256", _sha(mirror / "si12.xlsx"))
    monkeypatch.setattr(c, "NATIVE_SHA256", _sha(mirror / "si14.xlsx"))
    monkeypatch.setattr(c, "RANDOM_RAW_FILES", {c.RANDOM_NAME: c.RANDOM_SHA256})
    monkeypatch.setattr(c, "NATIVE_RAW_FILES", {c.NATIVE_NAME: c.NATIVE_SHA256})
    monkeypatch.setattr(
        c.RandomUtrGrowthCuperus2017Dataset, "_RAW_FILES", c.RANDOM_RAW_FILES
    )
    monkeypatch.setattr(
        c.NativeUtrGrowthCuperus2017Dataset, "_RAW_FILES", c.NATIVE_RAW_FILES
    )
    return root


@pytest.fixture
def random_dataset(data_root: Path) -> c.RandomUtrGrowthCuperus2017Dataset:
    """The built random-library store over the synthetic release."""
    return c.RandomUtrGrowthCuperus2017Dataset(root=str(data_root / "store_random"))


@pytest.fixture
def native_dataset(data_root: Path) -> c.NativeUtrGrowthCuperus2017Dataset:
    """The built native-library store over the synthetic release."""
    return c.NativeUtrGrowthCuperus2017Dataset(root=str(data_root / "store_native"))


# --------------------------------------------------------------------------- #
# Reading the release
# --------------------------------------------------------------------------- #
def test_read_random_keeps_every_sequence_and_values(data_root: Path) -> None:
    """One row per random sequence, the sequence as both id and stored UTR."""
    mirror = c.raw_mirror_dir(str(data_root))
    frame = c.read_random(mirror / c.RANDOM_REL)
    assert len(frame) == len(RANDOM_ROWS)
    assert list(frame["sequence_id"]) == [r[0] for r in RANDOM_ROWS]
    assert list(frame["utr_sequence"]) == [r[0] for r in RANDOM_ROWS]
    assert frame["log2_growth_rate"].iloc[1] == pytest.approx(1.2886634)
    assert int(frame["input_reads"].iloc[0]) == 14
    assert int(frame["selection_reads"].iloc[0]) == 3
    assert set(frame["library_id"]) == {c.RANDOM_LIBRARY_ID}


def test_read_native_keeps_id_and_sequence(data_root: Path) -> None:
    """The native id is the record identity; the UTR-sequence column is the sequence."""
    mirror = c.raw_mirror_dir(str(data_root))
    frame = c.read_native(mirror / c.NATIVE_REL)
    assert len(frame) == len(NATIVE_ROWS)
    assert frame["sequence_id"].iloc[0] == "YAL001C:38:0"
    assert frame["utr_sequence"].iloc[0] == NATIVE_ROWS[0][1]
    assert frame["log2_growth_rate"].iloc[0] == pytest.approx(0.298692484478)
    assert int(frame["input_reads"].iloc[0]) == 317
    assert int(frame["selection_reads"].iloc[0]) == 364
    assert set(frame["library_id"]) == {c.NATIVE_LIBRARY_ID}


def test_read_random_refuses_a_wrong_count(
    data_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A released-count mismatch stops the read rather than storing a short library."""
    monkeypatch.setattr(c, "RANDOM_RECORDS", len(RANDOM_ROWS) + 1)
    with pytest.raises(RuntimeError, match="random rows"):
        c.read_random(c.raw_mirror_dir(str(data_root)) / c.RANDOM_REL)


# --------------------------------------------------------------------------- #
# Medium and genotype
# --------------------------------------------------------------------------- #
def test_selection_medium_is_sc_minus_his_leu_plus_3at() -> None:
    """SD-His-Leu + 1.5 mM 3-AT: histidine and leucine dropped, the inhibitor added."""
    med = c.selection_medium()
    assert med.name == c.MEDIUM_NAME
    assert {d.name for d in med.dropouts} >= {"L-histidine", "L-leucine"}
    inhibitor = [x for x in med.components if x.compound.name == c.SELECTION_AGENT]
    assert len(inhibitor) == 1
    assert inhibitor[0].concentration is not None
    assert inhibitor[0].concentration.value == c.SELECTION_AGENT_MM


def test_genotype_is_a_native_his3_reporter_with_the_utr() -> None:
    """The reporter is an extra NATIVE HIS3 copy whose variable element is the UTR."""
    g = c.genotype("YAL001C:38:0", "AGAGGACG")
    pert = g.perturbations[0]
    assert isinstance(pert, VariableUtrReporterPerturbation)
    assert pert.perturbation_type == "variable_utr_reporter"
    assert pert.is_heterologous is False
    assert pert.perturbed_gene_name == "HIS3"
    assert pert.utr_sequence == "AGAGGACG"
    assert pert.utr_variant_id == "YAL001C:38:0"
    assert pert.localization == Localization.episomal_replicon
    assert pert.placement is None
    assert any(gap.field == "placement" for gap in pert.provenance_gaps)


def test_phenotype_carries_the_typed_gaps() -> None:
    """The enrichment is stored; uncertainty and replicate design are typed gaps."""
    ph = c.phenotype(0.3, 300, 350, "YAL001C:38:0", c.NATIVE_LIBRARY_ID)
    assert ph.log2_growth_rate == 0.3
    assert ph.input_reads == 300
    assert ph.selection_reads == 350
    assert ph.readout == ReporterReadout.growth_selection
    assert ph.reporter_gene == "HIS3"
    assert ph.log2_growth_rate_se is None
    gapped = {gap.field for gap in ph.provenance_gaps}
    assert gapped == {
        "log2_growth_rate_uncertainty",
        "log2_growth_rate_uncertainty_type",
        "n_samples",
        "sample_unit",
    }


# --------------------------------------------------------------------------- #
# Build
# --------------------------------------------------------------------------- #
def _records(dataset: Any) -> list[dict[str, Any]]:
    return [dataset[i] for i in range(len(dataset))]


def test_random_build_stores_every_sequence(
    random_dataset: c.RandomUtrGrowthCuperus2017Dataset,
) -> None:
    """One record per released random sequence, with the right classes and values."""
    assert len(random_dataset) == len(RANDOM_ROWS)
    records = _records(random_dataset)
    seqs = {r["experiment"]["phenotype"]["sequence_id"] for r in records}
    assert seqs == {r[0] for r in RANDOM_ROWS}
    one = next(
        r
        for r in records
        if r["experiment"]["phenotype"]["sequence_id"] == RANDOM_ROWS[1][0]
    )
    exp = one["experiment"]
    assert exp["experiment_type"] == "pooled_growth_selection_reporter"
    assert one["reference"]["experiment_reference_type"] == (
        "pooled_growth_selection_reporter"
    )
    ph = exp["phenotype"]
    assert ph["log2_growth_rate"] == pytest.approx(1.2886634)
    assert ph["input_reads"] == 14
    assert ph["selection_reads"] == 49
    assert ph["library_id"] == c.RANDOM_LIBRARY_ID
    assert ph["readout"] == ReporterReadout.growth_selection.value
    pert = exp["genotype"]["perturbations"][0]
    assert pert["perturbation_type"] == "variable_utr_reporter"
    assert pert["utr_sequence"] == RANDOM_ROWS[1][0]
    assert one["publication"]["pubmed_id"] == c.PAPER_PMID
    # the reference restates the record's own reading (enrichment is within-library)
    assert one["reference"]["phenotype_reference"] == ph


def test_native_build_stores_every_fragment(
    native_dataset: c.NativeUtrGrowthCuperus2017Dataset,
) -> None:
    """One record per released native fragment, keyed by its released id."""
    assert len(native_dataset) == len(NATIVE_ROWS)
    records = _records(native_dataset)
    by_id = {r["experiment"]["phenotype"]["sequence_id"]: r for r in records}
    assert set(by_id) == {r[0] for r in NATIVE_ROWS}
    rec = by_id["YAL001C:38:0"]["experiment"]
    assert rec["phenotype"]["log2_growth_rate"] == pytest.approx(0.298692484478)
    assert rec["phenotype"]["input_reads"] == 317
    assert rec["phenotype"]["selection_reads"] == 364
    assert rec["genotype"]["perturbations"][0]["utr_sequence"] == NATIVE_ROWS[0][1]
    assert rec["phenotype"]["library_id"] == c.NATIVE_LIBRARY_ID


def test_build_environment_is_the_selection_medium(
    native_dataset: c.NativeUtrGrowthCuperus2017Dataset,
) -> None:
    """Every record carries SD-His-Leu + 1.5 mM 3-AT at 30 C, aerobic."""
    rec = native_dataset[0]["experiment"]
    assert rec["environment"]["media"]["name"] == c.MEDIUM_NAME
    assert rec["environment"]["temperature"]["value"] == 30.0
    assert rec["environment"]["aerobicity"] == "aerobic"


# --------------------------------------------------------------------------- #
# Real release (run only with --data)
# --------------------------------------------------------------------------- #
def _real_mirror_file(rel: str) -> Path | None:
    root = os.environ.get("DATA_ROOT")
    if not root:
        return None
    path = Path(root) / "torchcell-raw" / c.CITATION_KEY / rel
    return path if path.exists() else None


@pytest.mark.data
def test_real_random_release_count() -> None:
    """The real random table holds exactly 489,348 distinct sequences."""
    path = _real_mirror_file(c.RANDOM_REL)
    if path is None:
        pytest.skip("random raw-mirror file not present")
    frame = c.read_random(path)
    assert len(frame) == 489348
    assert frame["sequence_id"].is_unique


@pytest.mark.data
def test_real_native_release_count_and_named_record() -> None:
    """The real native table holds 11,856 fragments; a named record matches exactly."""
    path = _real_mirror_file(c.NATIVE_REL)
    if path is None:
        pytest.skip("native raw-mirror file not present")
    frame = c.read_native(path).set_index("sequence_id")
    assert len(frame) == 11856
    row = frame.loc["YAL001C:38:0"].to_dict()
    assert row["utr_sequence"] == "AGAGGACGTTTGGTTGAAGCCAACTAGCCACAAGAAAA"
    assert row["log2_growth_rate"] == pytest.approx(0.298692484478)
    assert int(row["input_reads"]) == 317
    assert int(row["selection_reads"]) == 364
