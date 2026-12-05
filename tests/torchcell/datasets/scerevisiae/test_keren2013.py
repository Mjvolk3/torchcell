# tests/torchcell/datasets/scerevisiae/test_keren2013.py
# [[tests.torchcell.datasets.scerevisiae.test_keren2013]]
# https://github.com/Mjvolk3/torchcell/tree/main/tests/torchcell/datasets/scerevisiae/test_keren2013.py
"""Keren 2013 promoter-activity loader on a synthetic workbook, plus mirror checks.

The synthetic workbook has the release's layout (Table S1 with its trailing
failed-construction block, Table S3 with its title row) and four strains by ten
conditions: one ``NaN`` cell, one integer 0 cell, one ``NoSeq`` strain, one strain whose
sequence carries ``N`` and one integer ``internalID``. The tests that read the real
mirror are skipped where it is not mounted.
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
from typing import Any

import openpyxl
import pandas as pd
import pytest

from torchcell.datamodels.schema import (
    ConcentrationUnit,
    PromoterActivityExperiment,
    PromoterActivityExperimentReference,
    PromoterDrivenGeneIntegrationPerturbation,
    SmallMoleculePerturbation,
)
from torchcell.datasets.scerevisiae import keren2013 as k
from torchcell.verification.sourced import ProvenanceGapReason

#: (ORF, internalID, alias, Seq) of the synthetic library.
LIBRARY: list[tuple[str, Any, str, str]] = [
    ("YAL003W", "2271-GlobalL_GL3_31", "EFB1", "ACGTACGTAC"),
    ("YBL027W", 37, "RPL19B", "TTTTGGGGCC"),
    ("YDR510W", "2241-GlobalL_GL2_32", "SMT3", "NoSeq"),
    ("YBR117C", "1500-ML_M1_30", "TKL2", "ACGTNACGT"),
]
#: Table S3 rows: ten cells per strain, in the sheet's column order.
ACTIVITY: dict[str, list[Any]] = {
    "YAL003W": [1.008065, 0.982082, 1.075822, 0.474341, 0.711866, 0.395647]
    + [0.43729, 0.631146, 0.218194, 0.126525],
    "YBL027W": [0.5, "NaN", 0.25, 0.125, 0.0625, 0.03125, 0.75, 0.375, 0.1875, 0.09],
    "YDR510W": [0.0115, 0, 0.0034, 0.0121, 0.004, 0.0046, 0.0058, 0.011, 0.0048]
    + [0.0033],
    "YBR117C": [2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 5.5, 6.0, 6.5],
}
N_RECORDS = 39


def _write_workbook(
    path: Path,
    *,
    library: list[tuple[str, Any, str, str]] | None = None,
    activity: dict[str, list[Any]] | None = None,
    aliases: dict[str, str] | None = None,
    library_header: tuple[str, ...] = k.LIBRARY_HEADER,
    activity_header: tuple[str, ...] = (*k.ACTIVITY_ID_HEADER, *k.CONDITION_HEADERS),
) -> Path:
    library = LIBRARY if library is None else library
    activity = ACTIVITY if activity is None else activity
    names = {orf: alias for orf, _, alias, _ in LIBRARY} | (aliases or {})
    workbook = openpyxl.Workbook()
    s1 = workbook.active
    assert s1 is not None
    s1.title = k.LIBRARY_SHEET
    s1.append(["Supplementary table 1. Yeast library strains"])
    s1.append(list(library_header))
    for orf, internal_id, alias, seq in library:
        s1.append(
            [orf, internal_id, alias, "no call", "NoInfo", "Unique", seq, "F", "R"]
        )
    s1.append([])
    s1.append(["Promoters that failed construction"])
    s1.append(["YPL281C"])
    s3 = workbook.create_sheet(k.ACTIVITY_SHEET)
    s3.append(["Supplementary table 3. Yeast promoter activity values"])
    s3.append([*activity_header, "Cluster"])
    for orf, cells in activity.items():
        s3.append([names[orf], orf, *cells, 1])
    workbook.save(path)
    return path


@pytest.fixture
def counts(monkeypatch: pytest.MonkeyPatch) -> None:
    """Rebind the release counts to the synthetic workbook's."""
    monkeypatch.setattr(k, "EXPECTED_PROMOTERS", 4)
    monkeypatch.setattr(k, "EXPECTED_CELLS", 40)
    monkeypatch.setattr(k, "EXPECTED_RECORDS", N_RECORDS)
    monkeypatch.setattr(k, "EXPECTED_UNMEASURED_CELLS", 1)


@pytest.fixture
def data_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, counts: None) -> Path:
    """A DATA_ROOT whose raw mirror holds the synthetic workbook, pins rebound."""
    root = tmp_path / "data_root"
    monkeypatch.setenv("DATA_ROOT", str(root))
    mirror = root / "torchcell-raw" / k.CITATION_KEY / "si"
    mirror.mkdir(parents=True)
    workbook = _write_workbook(mirror / k.TABLES_NAME)
    digest = hashlib.sha256(workbook.read_bytes()).hexdigest()
    monkeypatch.setattr(k, "TABLES_SHA256", digest)
    monkeypatch.setattr(k, "RAW_FILES", {k.TABLES_NAME: digest})
    return root


@pytest.fixture
def dataset(data_root: Path) -> k.PromoterReporterKeren2013Dataset:
    """The built store over the synthetic release."""
    return k.PromoterReporterKeren2013Dataset(root=str(data_root / "store"))


def _records(dataset: k.PromoterReporterKeren2013Dataset) -> list[dict[str, Any]]:
    return [dataset[i] for i in range(len(dataset))]


# --------------------------------------------------------------------------- #
# Reading the workbook
# --------------------------------------------------------------------------- #
def test_read_library_stops_at_the_blank_row_and_keeps_cells_verbatim(
    tmp_path: Path,
) -> None:
    """Four strains; the failed-construction block below the blank row is not one."""
    library = k.read_library(_write_workbook(tmp_path / "w.xlsx"))
    assert library["orf"].tolist() == ["YAL003W", "YBL027W", "YDR510W", "YBR117C"]
    assert library["internal_id"].tolist() == [
        "2271-GlobalL_GL3_31",
        "37",
        "2241-GlobalL_GL2_32",
        "1500-ML_M1_30",
    ]
    assert library["released_sequence"].tolist() == [s for *_, s in LIBRARY]


def test_read_activities_is_one_row_per_cell_in_sheet_order(tmp_path: Path) -> None:
    """Forty cells; the NaN string is the one absent value and 0 stays 0."""
    cells = k.read_activities(_write_workbook(tmp_path / "w.xlsx"))
    assert len(cells) == 40
    assert cells["condition"].tolist()[:10] == list(k.CONDITION_HEADERS)
    assert cells["activity"].tolist()[:3] == [1.008065, 0.982082, 1.075822]
    absent = cells[cells["activity"].isna()]
    assert absent[["orf", "condition"]].values.tolist() == [["YBL027W", "Fructose"]]
    zero = cells[(cells["orf"] == "YDR510W") & (cells["condition"] == "Fructose")]
    assert zero["activity"].tolist() == [0.0]


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"library_header": ("ORF", "ID")}, "Table S1 header"),
        ({"activity_header": ("Alias", "ORF", "Glucose")}, "Table S3 header"),
        (
            {"library": [("YAL003W", "a", "EFB1", "ACGT"), ("YAL003W", "b", "X", "A")]},
            "repeats a value of orf",
        ),
        ({"library": [("YAL003W", None, "EFB1", "ACGT")]}, "has a blank cell"),
        ({"activity": {"YAL003W": ["n/a"] * 10}}, "holds 'n/a'"),
        ({"activity": {"YAL003W": [True] * 10}}, "holds True"),
        ({"activity": {"YAL003W": [None] * 10}}, "holds None"),
    ],
)
def test_a_workbook_laid_out_differently_is_refused(
    tmp_path: Path, kwargs: dict[str, Any], match: str
) -> None:
    """A changed header, a repeated ORF, a blank cell or an unknown cell raises."""
    path = _write_workbook(tmp_path / "w.xlsx", **kwargs)
    with pytest.raises(k.SheetLayoutError, match=match):
        k.read_library(path)
        k.read_activities(path)


def test_read_activities_refuses_a_row_with_no_promoter_and_a_repeated_orf(
    tmp_path: Path,
) -> None:
    """A Table S3 row without identifiers, or an ORF listed twice, raises."""
    path = _write_workbook(tmp_path / "w.xlsx")
    workbook = openpyxl.load_workbook(path)
    workbook[k.ACTIVITY_SHEET].append([None, None, *([1.0] * 10)])
    workbook.save(path)
    with pytest.raises(k.SheetLayoutError, match="no promoter"):
        k.read_activities(path)
    path = _write_workbook(tmp_path / "v.xlsx")
    workbook = openpyxl.load_workbook(path)
    workbook[k.ACTIVITY_SHEET].append(["EFB1", "YAL003W", *([1.0] * 10)])
    workbook.save(path)
    with pytest.raises(k.SheetLayoutError, match="repeats an ORF"):
        k.read_activities(path)


def test_read_release_refuses_sheets_that_disagree(
    tmp_path: Path, counts: None
) -> None:
    """A strain in one sheet only, another alias, or other counts all raise."""
    missing = _write_workbook(tmp_path / "a.xlsx", library=LIBRARY[:3])
    with pytest.raises(k.SheetLayoutError, match="same ORFs"):
        k.read_release(missing)
    renamed = _write_workbook(tmp_path / "b.xlsx", aliases={"YAL003W": "OTHER"})
    with pytest.raises(k.SheetLayoutError, match="disagree on an alias"):
        k.read_release(renamed)
    fewer = _write_workbook(
        tmp_path / "c.xlsx",
        library=LIBRARY[:2],
        activity={orf: ACTIVITY[orf] for orf in ("YAL003W", "YBL027W")},
    )
    with pytest.raises(k.SheetLayoutError, match="release counts"):
        k.read_release(fewer)


def test_read_release_joins_each_cell_to_its_library_strain(
    tmp_path: Path, counts: None
) -> None:
    """Every cell carries its strain's internalID and released sequence."""
    release = k.read_release(_write_workbook(tmp_path / "w.xlsx"))
    assert len(release) == 40
    row = release[(release["orf"] == "YBL027W") & (release["condition"] == "Ethanol")]
    assert row[["alias", "internal_id", "released_sequence", "activity"]].values[
        0
    ].tolist() == ["RPL19B", "37", "TTTTGGGGCC", 0.09]


# --------------------------------------------------------------------------- #
# The store
# --------------------------------------------------------------------------- #
def test_the_store_holds_one_record_per_numeric_cell(
    dataset: k.PromoterReporterKeren2013Dataset, data_root: Path
) -> None:
    """Thirty-nine records for forty cells; the NaN cell is in the ledger, not a record."""
    assert len(dataset) == N_RECORDS
    assert dataset.organism.value == "scerevisiae"
    assert dataset.experiment_class is PromoterActivityExperiment
    assert dataset.reference_class is PromoterActivityExperimentReference
    assert dataset.raw_file_names == [k.TABLES_NAME]
    records = _records(dataset)
    values = [r["experiment"]["phenotype"]["promoter_activity"] for r in records]
    expected = [
        float(cell)
        for cells in ACTIVITY.values()
        for cell in cells
        if not isinstance(cell, str)
    ]
    assert values == expected
    assert {r["experiment"]["experiment_type"] for r in records} == {
        "promoter_activity"
    }
    preprocess = data_root / "store" / "preprocess"
    unmeasured = pd.read_csv(preprocess / "unmeasured_cells.csv")
    assert unmeasured.values.tolist() == [["YBL027W", "RPL19B", 37, "Fructose"]]
    assert len(pd.read_csv(preprocess / "data.csv")) == N_RECORDS
    promoters = pd.read_csv(preprocess / "promoters.csv")
    assert promoters["released_sequence"].tolist() == [s for *_, s in LIBRARY]
    assert promoters["sequence_stored"].tolist() == [True, True, False, False]


def test_a_named_record_carries_the_released_identity_and_value(
    dataset: k.PromoterReporterKeren2013Dataset,
) -> None:
    """EFB1 in ethanol: the alias, the ORF, the value and the reading identifier."""
    record = _records(dataset)[9]
    phenotype = record["experiment"]["phenotype"]
    assert phenotype["promoter_activity"] == 0.126525
    assert phenotype["promoter_name"] == "EFB1"
    assert phenotype["promoter_gene"] == "YAL003W"
    assert phenotype["well_id"] == "Ethanol|2271-GlobalL_GL3_31"
    assert phenotype["reporter_gene"] == "Venus"
    assert phenotype["readout"] == "plate_reader_fluorescence"
    assert phenotype["activity_units"] == k.ACTIVITY_UNITS
    assert phenotype["promoter_activity_se"] is None
    assert phenotype["n_samples"] is None
    assert [g["field"] for g in phenotype["provenance_gaps"]] == [
        "promoter_activity_uncertainty",
        "promoter_activity_uncertainty_type",
        "n_samples",
        "sample_unit",
    ]
    assert record["publication"]["doi"] == "10.1038/msb.2013.59"


def test_the_released_zero_is_stored_as_zero(
    dataset: k.PromoterReporterKeren2013Dataset,
) -> None:
    """The integer 0 cell (SMT3 in fructose) is a record whose value is 0.0."""
    hits = [
        r["experiment"]["phenotype"]
        for r in _records(dataset)
        if r["experiment"]["phenotype"]["well_id"] == "Fructose|2241-GlobalL_GL2_32"
    ]
    assert [h["promoter_activity"] for h in hits] == [0.0]


def test_reading_identifiers_are_unique(
    dataset: k.PromoterReporterKeren2013Dataset,
) -> None:
    """One record per (condition, library strain)."""
    ids = [r["experiment"]["phenotype"]["well_id"] for r in _records(dataset)]
    assert len(set(ids)) == N_RECORDS


def test_the_genotype_is_the_reporter_with_its_promoter_and_the_mcherry_control(
    dataset: k.PromoterReporterKeren2013Dataset,
) -> None:
    """Venus under the strain's promoter with its sequence, plus TEF2-mCherry."""
    record = _records(dataset)[0]
    reporter, control = record["experiment"]["genotype"]["perturbations"]
    assert reporter["perturbation_type"] == "promoter_driven_gene_integration"
    assert reporter["systematic_gene_name"] == "Venus"
    assert reporter["promoter_name"] == "EFB1"
    assert reporter["promoter_sequence"] == "ACGTACGTAC"
    assert reporter["integration_locus"] == "HIS3 locus"
    assert reporter["localization"] == "chromosomal_integration"
    assert reporter["placement"] is None
    assert [g["field"] for g in reporter["provenance_gaps"]] == ["placement"]
    assert control["systematic_gene_name"] == "mCherry"
    assert control["promoter_name"] == "TEF2"
    assert control["promoter_sequence"] is None


@pytest.mark.parametrize(
    ("released", "reason", "fragment"),
    [
        ("NoSeq", ProvenanceGapReason.not_released_by_primary, "'NoSeq'"),
        (
            "ACGTNACGT",
            ProvenanceGapReason.deferred_pending_source_review,
            "9-character Seq carrying ['N']",
        ),
    ],
)
def test_a_sequence_that_is_not_plain_dna_is_a_typed_gap(
    released: str, reason: ProvenanceGapReason, fragment: str
) -> None:
    """``NoSeq`` and an N-carrying sequence leave promoter_sequence None with a gap."""
    assert k.storable_sequence(released) is None
    reporter = k.reporter_genotype("X", released).perturbations[0]
    assert isinstance(reporter, PromoterDrivenGeneIntegrationPerturbation)
    assert reporter.promoter_sequence is None
    gap = reporter.provenance_gaps[-1]
    assert (gap.field, gap.reason) == ("promoter_sequence", reason)
    assert gap.note is not None and fragment in gap.note
    assert k.storable_sequence("ACGT") == "ACGT"


def test_the_reference_restates_the_reading_on_the_pinned_strain(
    dataset: k.PromoterReporterKeren2013Dataset,
) -> None:
    """Same reading, same environment, Y8205 on the S288C assembly."""
    for record in _records(dataset)[:12]:
        reference = record["reference"]
        assert reference["phenotype_reference"] == record["experiment"]["phenotype"]
        assert reference["environment_reference"] == record["experiment"]["environment"]
        assert reference["genome_reference"]["strain"] == "Y8205"
        assert reference["genome_reference"]["species"] == "Saccharomyces cerevisiae"


# --------------------------------------------------------------------------- #
# Conditions
# --------------------------------------------------------------------------- #
def test_the_ten_conditions_are_the_sheet_columns_in_order() -> None:
    """Ten headers, unique, in Table S3's column order."""
    assert k.CONDITION_HEADERS == (
        "Glucose",
        "Fructose",
        "Sorbitol 1M",
        "Growth at 39o",
        "NaCl 1M",
        "Glucose lacking amino acids",
        "Galactose lacking amino acids",
        "Galactose",
        "Glycerol",
        "Ethanol",
    )


@pytest.mark.parametrize(
    ("header", "carbon", "base", "temperature", "supplement"),
    [
        ("Glucose", "D-glucose", "SC", 30.0, None),
        ("Fructose", "fructose", "SC", 30.0, None),
        ("Sorbitol 1M", "D-glucose", "SC", 30.0, "sorbitol"),
        ("Growth at 39o", "D-glucose", "SC", 39.0, None),
        ("NaCl 1M", "D-glucose", "SC", 30.0, "sodium chloride"),
        ("Glucose lacking amino acids", "D-glucose", "YNB", 30.0, None),
        ("Galactose lacking amino acids", "galactose", "YNB", 30.0, None),
        ("Galactose", "galactose", "SC", 30.0, None),
        ("Glycerol", "glycerol", "SC", 30.0, None),
        ("Ethanol", "ethanol", "SC", 30.0, None),
    ],
)
def test_each_condition_is_its_stated_medium_temperature_and_osmolyte(
    header: str, carbon: str, base: str, temperature: float, supplement: str | None
) -> None:
    """The carbon source at 2%, the base medium, the temperature and the 1 M edit."""
    condition = next(c for c in k.CONDITIONS if c.header == header)
    env = k.condition_environment(condition)
    carbons = [c for c in env.media.components if c.role.value == "carbon_source"]
    assert [c.compound.name for c in carbons] == [carbon]
    assert carbons[0].concentration is not None
    assert (carbons[0].concentration.value, carbons[0].concentration.unit) == (
        2.0,
        ConcentrationUnit.percent,
    )
    assert env.media.base_medium == base
    assert env.temperature is not None and env.temperature.value == temperature
    edits = [p.compound.name for p in env.perturbations]  # type: ignore[union-attr]
    assert edits == ([] if supplement is None else [supplement])
    for edit in env.perturbations:
        assert isinstance(edit, SmallMoleculePerturbation)
        assert (edit.concentration.value, edit.concentration.unit) == (
            1.0,
            ConcentrationUnit.molar,
        )
    names = [c.compound.name for c in env.media.components]
    if base == "SC":
        assert names[:2] == ["yeast nitrogen base (YNB)", "amino acids"]
        amounts = [
            c.concentration.value
            for c in env.media.components[:2]
            if c.concentration is not None
        ]
        assert amounts == [6.9, 1.6]
    else:
        assert names[:3] == ["yeast nitrogen base (YNB)", "L-leucine", "histidine"]
        assert all(c.concentration is None for c in env.media.components[:3])
    assert env.media.provenance[-1].quote == condition.description


# --------------------------------------------------------------------------- #
# Download and pins
# --------------------------------------------------------------------------- #
def test_download_refuses_a_missing_or_altered_mirror_file(
    data_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """No mirror file, or one with other bytes, stops the build before any record."""
    monkeypatch.setattr(k, "RAW_FILES", {k.TABLES_NAME: "0" * 64})
    with pytest.raises(RuntimeError, match="recorded sha256"):
        k.PromoterReporterKeren2013Dataset(root=str(data_root / "altered"))
    os.rename(
        data_root / "torchcell-raw" / k.CITATION_KEY,
        data_root / "torchcell-raw" / "moved",
    )
    with pytest.raises(RuntimeError, match="raw mirror file not found"):
        k.PromoterReporterKeren2013Dataset(root=str(data_root / "missing"))


def test_the_dataset_hooks_the_base_class_does_not_use(
    dataset: k.PromoterReporterKeren2013Dataset,
) -> None:
    """``download`` is idempotent, ``preprocess_raw`` is the identity."""
    dataset.download()
    frame = pd.DataFrame({"a": [1]})
    assert dataset.preprocess_raw(frame) is frame
    with pytest.raises(NotImplementedError):
        dataset.create_experiment()


def test_the_pins_and_counts_are_the_release_s() -> None:
    """The recorded sha256 and the counted release: 859 x 10 = 8,413 + 177."""
    assert k.RAW_FILES == {
        "si2.xlsx": "df8963a15f24b4f0892fb72c28f00524ca13108f40998e8d8d35df2cdf8359cc"
    }
    assert k.EXPECTED_PROMOTERS * len(k.CONDITIONS) == k.EXPECTED_CELLS == 8590
    assert k.EXPECTED_RECORDS + k.EXPECTED_UNMEASURED_CELLS == k.EXPECTED_CELLS
    assert (k.EXPECTED_RECORDS, k.EXPECTED_UNMEASURED_CELLS) == (8413, 177)


def test_every_sourced_value_names_a_text_artifact_by_sha256() -> None:
    """Each quote is anchored to the paper or SI OCR text of this citation key."""
    assert len(k.SOURCED_VALUES) == 14
    for name, value in k.SOURCED_VALUES.items():
        assert value.provenance.citation_key == k.CITATION_KEY, name
        assert value.provenance.sha256 and len(value.provenance.sha256) == 64, name
        assert value.provenance.source_uri in {"paper.md", "si/si1.md"}, name
        assert value.quote.strip(), name


# --------------------------------------------------------------------------- #
# The verifier
# --------------------------------------------------------------------------- #
class _Resolution:
    def __init__(self, systematic_name: str | None) -> None:
        self.systematic_name = systematic_name


class _Genome:
    """Stands in for the S288C genome: YBR117C is the one name it does not know."""

    def resolve_gene_name(self, name: str) -> _Resolution:
        return _Resolution(None if name == "YBR117C" else name)


@pytest.fixture
def family(
    data_root: Path,
    dataset: k.PromoterReporterKeren2013Dataset,
    monkeypatch: pytest.MonkeyPatch,
) -> list[str]:
    """The runner family over the synthetic store at its registry root; the genome
    and the SGD gene universe are stubs, and the returned list logs their data roots.
    """
    from torchcell.verification import runners

    spec = dict(runners.PROMOTER_ACTIVITY_DATASETS["promoter_reporter_keren2013"])
    spec["expected_count"] = N_RECORDS
    monkeypatch.setattr(
        runners, "PROMOTER_ACTIVITY_DATASETS", {"promoter_reporter_keren2013": spec}
    )
    calls: list[str] = []

    def genome(root: str) -> _Genome:
        calls.append(root)
        return _Genome()

    def sgd(root: str) -> set[str]:
        calls.append(root)
        return {"YAL003W", "YBL027W", "YDR510W"}

    monkeypatch.setattr(runners, "_genome", genome)
    monkeypatch.setattr(runners, "_sgd_gene_set", sgd)
    return calls


def test_the_family_verifier_passes_and_lists_genome_rules_as_findings(
    data_root: Path, family: list[str]
) -> None:
    """L0 to L4 on the built store: every gate holds, the released numbers are the
    stored ones, and the ORF the stub genome does not know is a finding, not a failure.
    """
    from torchcell.verification import runners
    from torchcell.verification.report import FindingClass

    report = runners.verify_promoter_activity_dataset(
        "promoter_reporter_keren2013", str(data_root), abs_root=str(data_root / "store")
    )
    assert family == [str(data_root), str(data_root)]
    assert [r.name for r in report.results] == [
        "structural",
        "count",
        "reading_uniqueness",
        "value_fidelity",
        "units_declared",
        "promoter_gene_is_a_locus",
        "reference_is_the_control_reading",
        "released_values",
        "gene_containment_sgd",
    ]
    assert report.dataset_name == "PromoterReporterKeren2013Dataset"
    by_name = {r.name: r for r in report.results}
    released = by_name["released_values"]
    assert released.passed is True
    assert (released.details["n_records"], released.details["n_released"]) == (39, 39)
    assert released.details["largest_difference"] == 0.0
    locus = by_name["promoter_gene_is_a_locus"]
    assert locus.passed is False
    assert locus.details["not_a_locus"] == ["YBR117C"]
    containment = by_name["gene_containment_sgd"]
    assert containment.passed is False
    assert containment.details["overlap"] == 0.75
    assert {r.name for r in report.results if not r.passed} == {
        "promoter_gene_is_a_locus",
        "gene_containment_sgd",
    }
    assert all(
        r.finding_class is FindingClass.report for r in report.results if not r.passed
    )
    assert report.passed is True


def test_the_family_verifier_audits_every_sourced_value_when_the_library_is_there(
    data_root: Path, family: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """With a library mirror under the data root, one audit row per sourced value."""
    from torchcell.verification import runners
    from torchcell.verification.report import Level, LevelResult

    (data_root / "torchcell-library").mkdir()
    audited: list[tuple[Any, str]] = []

    def audit(value: Any, library_root: str) -> LevelResult:
        audited.append((value, library_root))
        return LevelResult(
            level=Level.L3, name="provenance_audit", passed=True, message="m"
        )

    monkeypatch.setattr("torchcell.verification.sourced.audit_sourced_value", audit)
    report = runners.verify_promoter_activity_dataset(
        "promoter_reporter_keren2013", str(data_root), abs_root=str(data_root / "store")
    )
    library = str(data_root / "torchcell-library")
    assert audited == [(value, library) for value in k.SOURCED_VALUES.values()]
    names = [r.name for r in report.results]
    assert names[-len(audited) :] == ["provenance_audit"] * len(k.SOURCED_VALUES)


def test_the_runner_and_the_loader_entry_point_write_the_report(
    data_root: Path,
    family: list[str],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """``run_promoter_activity`` and ``run_verification`` read the registry root and
    write ``preprocess/verification_report.json`` there.
    """
    import json

    from torchcell.verification import runners

    registry_root = data_root / k.DATASET_ROOT_REL
    registry_root.parent.mkdir(parents=True)
    (data_root / "store").rename(registry_root)
    written = registry_root / "preprocess" / "verification_report.json"

    assert runners.run_promoter_activity(str(data_root)) is True
    out = capsys.readouterr().out
    assert f"  -> wrote {written}\n" in out
    first = json.loads(written.read_text())
    assert first["dataset_name"] == "PromoterReporterKeren2013Dataset"
    assert len(first["results"]) == 9

    written.unlink()
    report = k.run_verification()
    assert report.passed is True
    assert json.loads(written.read_text())["results"] == first["results"]
    explicit = k.run_verification(str(data_root))
    assert [r.name for r in explicit.results] == [r["name"] for r in first["results"]]


# --------------------------------------------------------------------------- #
# The real mirror (skipped where it is not mounted)
# --------------------------------------------------------------------------- #
_DATA_ROOT = os.environ.get("DATA_ROOT", "")
_WORKBOOK = Path(_DATA_ROOT) / "torchcell-raw" / k.CITATION_KEY / k.TABLES_REL
_LIBRARY = Path(_DATA_ROOT) / "torchcell-library" / k.CITATION_KEY
needs_mirror = pytest.mark.skipif(
    not (_DATA_ROOT and _WORKBOOK.exists() and (_LIBRARY / "paper.md").exists()),
    reason="the Keren 2013 mirror is not mounted",
)


@needs_mirror
def test_the_real_release_counts_and_named_cells() -> None:
    """859 strains, 8,590 cells, 8,413 numbers; three named cells read back exactly."""
    assert hashlib.sha256(_WORKBOOK.read_bytes()).hexdigest() == k.TABLES_SHA256
    release = k.read_release(_WORKBOOK)
    assert len(release) == 8590
    assert int(release["activity"].notna().sum()) == 8413
    keyed = release.set_index(["orf", "condition"])
    assert keyed.loc[("YAL003W", "Glucose"), "activity"] == 1.008065
    assert keyed.loc[("YBR020W", "Galactose"), "activity"] == 3.852101
    assert keyed.loc[("YLR044C", "Ethanol"), "activity"] == 0.123648
    assert pd.isna(keyed.loc[("YAL021C", "Fructose"), "activity"])
    assert keyed.loc[("YDR026C", "Fructose"), "activity"] == 0.0
    assert keyed.loc[("YAL003W", "Glucose"), "internal_id"] == "2271-GlobalL_GL3_31"
    sequences = release.drop_duplicates("orf")["released_sequence"]
    assert sum(k.storable_sequence(s) is None for s in sequences) == 12
    assert int((sequences == "NoSeq").sum()) == 2


@needs_mirror
def test_every_quote_is_in_the_pinned_mirror_bytes() -> None:
    """Paper and SI quotes are substrings of the pinned OCR; Table S2 rows match."""
    for name, value in k.SOURCED_VALUES.items():
        source = _LIBRARY / value.provenance.source_uri
        data = source.read_bytes()
        assert hashlib.sha256(data).hexdigest() == value.provenance.sha256, name
        assert value.quote in data.decode("utf-8"), name
    workbook = openpyxl.load_workbook(_WORKBOOK, read_only=True)
    rows = {
        (row[0], row[1]) for row in workbook[k.MEDIA_SHEET].iter_rows(values_only=True)
    }
    for condition in k.CONDITIONS:
        assert (condition.media_name, condition.description) in rows, condition.header
