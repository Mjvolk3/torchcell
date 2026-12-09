# tests/torchcell/datasets/scerevisiae/test_chica2026.py
# [[tests.torchcell.datasets.scerevisiae.test_chica2026]]
# https://github.com/Mjvolk3/torchcell/tree/main/tests/torchcell/datasets/scerevisiae/test_chica2026.py
"""Hermetic build of the Chica 2026 autophagy imaging loader on a synthetic sheet.

The workbook is written with openpyxl into ``<root>/raw/`` so PyG never calls
``download()``. The default sheet has 13 data rows over two time points
(``Starvation`` 0 and ``Replenishment`` 3):

    row  plate      pos  ORF        Gene  Type  ctl  phase          cells
    0    KO  1      A01  -          WT    KO    +    Starvation     100
    1    KO  1      A02  -          WT    KO    +    Starvation     300
    2    KO  1      B01  YAL001C    TFC3  KO         Starvation     50
    3    DAmP  1    B02  YDL140C    -     DAmP       Starvation     1    (LO_err empty)
    4    DAmP  1    A05  YGL180W    ATG1  DAmP  +    Starvation     40
    5    DAmP  1    A01  YEL074W    -     DAmP  +    Starvation     60
    6    KO  22     H09  YLR287-A   -     KO         Starvation     70
    7    KO  17     B05  -          -     -          Starvation     10   (held out)
    8    KO Mix 2   A02  -          -     KO    +    Starvation     20   (held out)
    9    KO  1      A01  -          WT    KO    +    Replenishment  200
    10   KO  1      B01  YAL001C    TFC3  KO         Replenishment  80   (LO_30 pair empty)
    11   KO  3      E10  YML009c    -     KO         Replenishment  90
    12   KO  1      A09  YDL077C    VAM6  KO    +    Replenishment  30

13 released = 11 stored + 2 held out. The pooled WT reference at ``Starvation`` 0 is
the cell-weighted mean of rows 0 and 1: P1_30 = (2 x 100 + 6 x 300) / 400 = 5.0.
"""

from __future__ import annotations

import math
import os
from collections import Counter
from pathlib import Path
from typing import Any

import openpyxl
import pandas as pd
import pytest
from pydantic import ValidationError

from torchcell.data import Organism
from torchcell.datamodels.schema import (
    EXPERIMENT_REFERENCE_TYPE_MAP,
    EXPERIMENT_TYPE_MAP,
    AutophagyImagingExperiment,
    AutophagyImagingExperimentReference,
    AutophagyImagingPhenotype,
    MarkerDeletionPerturbation,
    MatingType,
    ReleasedIdentifierPerturbation,
    SampleUnit,
    SgaDampPerturbation,
    SgaKanMxDeletionPerturbation,
)
from torchcell.datasets.scerevisiae import chica2026 as m
from torchcell.verification.sourced import ProvenanceGapReason


@pytest.fixture(autouse=True)
def _no_tc_data_url(monkeypatch: pytest.MonkeyPatch) -> None:
    """Every build here reads ``raw/``, never the tc-data endpoint."""
    monkeypatch.delenv("TC_DATA_URL", raising=False)


def _row(
    plate: str,
    position: str,
    orf: str | None,
    gene: str | None,
    kind: str | None,
    phase: str,
    time: int,
    cells: int,
    control: bool = False,
    p30: float = 10.0,
    lo30: float | None = -2.0,
    lo_err30: float | None = 1.5,
    lo_err22: float | None = 1.25,
    time_real: float | None = None,
) -> list[Any]:
    """One sheet row: model 22 is model 30 plus one, the binary column half of P1."""
    return [
        plate,
        position,
        orf,
        gene,
        kind,
        phase,
        time,
        float(time) if time_real is None else time_real,
        p30,
        p30 / 2,
        p30 / 4,
        lo30,
        lo_err30,
        p30 + 1,
        (p30 + 1) / 2,
        (p30 + 1) / 4,
        -1.0,
        lo_err22,
        cells,
        "+" if control else None,
    ]


S, R = m.STARVATION, m.REPLENISHMENT
ROWS: list[list[Any]] = [
    _row("KO  1", "A01", None, "WT", "KO", S, 0, 100, True, p30=2.0),
    _row("KO  1", "A02", None, "WT", "KO", S, 0, 300, True, p30=6.0),
    _row("KO  1", "B01", "YAL001C", "TFC3", "KO", S, 0, 50),
    _row(
        "DAmP  1", "B02", "YDL140C", None, "DAmP", S, 0, 1, lo_err30=None, lo_err22=None
    ),
    _row("DAmP  1", "A05", "YGL180W", "ATG1", "DAmP", S, 0, 40, True),
    _row("DAmP  1", "A01", "YEL074W", None, "DAmP", S, 0, 60, True),
    _row("KO  22", "H09", "YLR287-A", None, "KO", S, 0, 70),
    _row("KO  17", "B05", None, None, None, S, 0, 10),
    _row("KO Mix 2", "A02", None, None, "KO", S, 0, 20, True),
    _row("KO  1", "A01", None, "WT", "KO", R, 3, 200, True, p30=8.0, time_real=2.95),
    _row("KO  1", "B01", "YAL001C", "TFC3", "KO", R, 3, 80, lo30=None, lo_err30=None),
    _row("KO  3", "E10", "YML009c", None, "KO", R, 3, 90),
    _row("KO  1", "A09", "YDL077C", "VAM6", "KO", R, 3, 30, True),
]


def _write(raw: Path, rows: list[list[Any]], header: tuple[str, ...]) -> None:
    workbook = openpyxl.Workbook()
    readme = workbook.active
    readme.title = "Readme"
    sheet = workbook.create_sheet(m.SHEET)
    sheet.append(list(header))
    for row in rows:
        sheet.append(row)
    sheet.append([None] * len(header))
    workbook.save(raw / m.DATA_FILENAME)


def _root(
    tmp_path: Path, rows: list[list[Any]] = ROWS, header: tuple[str, ...] = m.COLUMNS
) -> Path:
    root = tmp_path / "autophagy_imaging_chica2026"
    (root / "raw").mkdir(parents=True)
    _write(root / "raw", rows, header)
    return root


@pytest.fixture(scope="module")
def built(tmp_path_factory: pytest.TempPathFactory) -> Any:
    """The default sheet built once; yields ``(dataset, root)``."""
    root = _root(tmp_path_factory.mktemp("chica"))
    monkey = pytest.MonkeyPatch()
    monkey.delenv("TC_DATA_URL", raising=False)
    dataset = m.AutophagyImagingChica2026Dataset(root=str(root))
    yield dataset, root
    dataset.close_lmdb()
    monkey.undo()


def test_counts_released_stored_and_held_out(built: Any) -> None:
    """13 released rows are 11 records and 2 held-out rows, and the ledger says so."""
    dataset, root = built
    assert len(dataset) == 11
    assert dataset.organism is Organism.scerevisiae
    assert dataset.raw_file_names == [m.DATA_FILENAME]
    assert dataset.experiment_class is AutophagyImagingExperiment
    assert dataset.reference_class is AutophagyImagingExperimentReference
    ledger = pd.read_csv(root / "preprocess" / "release_ledger.csv")
    assert dict(zip(ledger["quantity"], ledger["count"], strict=True)) == {
        "released_rows": 13,
        "stored_records": 11,
        "held_out_no_released_identity": 2,
    }
    held = pd.read_csv(root / "preprocess" / "held_out.csv", keep_default_na=False)
    assert held[["plate", "position", "control"]].values.tolist() == [
        ["KO  17", "B05", False],
        ["KO Mix 2", "A02", True],
    ]
    assert len(pd.read_csv(root / "preprocess" / "data.csv")) == 11


def test_a_library_deletion_record(built: Any) -> None:
    """Row 2: a kanMX4 deletion in the SGA progeny background, in SD-N at 0 h."""
    dataset, _ = built
    item = dataset[2]
    experiment = AutophagyImagingExperiment.model_validate(item["experiment"])
    reference = AutophagyImagingExperimentReference.model_validate(item["reference"])
    (perturbation,) = experiment.genotype.perturbations  # type: ignore[union-attr]
    assert type(perturbation) is SgaKanMxDeletionPerturbation
    assert perturbation.systematic_gene_name == "YAL001C"
    assert perturbation.perturbed_gene_name == "TFC3"
    assert perturbation.strain_id == "KO  1|B01"
    phenotype = experiment.phenotype
    assert dict(phenotype.autophagy_percent) == {"22": 11.0, "30": 10.0}
    assert phenotype.autophagy_percent_expected_sd == {"22": 2.75, "30": 2.5}
    assert phenotype.autophagy_classified_percent == {"22": 5.5, "30": 5.0}
    assert phenotype.autophagy_log_odds == {"22": -1.0, "30": -2.0}
    assert phenotype.autophagy_log_odds_sd == {"22": 1.25, "30": 1.5}
    assert (phenotype.n_samples, phenotype.sample_unit) == (50, SampleUnit.cell)
    assert phenotype.replicate_id == "KO  1|B01"
    assert phenotype.plate_control is False
    assert phenotype.acquisition_time_hours == 0.0
    assert phenotype.provenance_gaps == []
    environment = experiment.environment
    assert environment.media == m.SDN_CHICA2026
    assert environment.duration_hours == 0.0
    assert environment.temperature is not None
    assert environment.temperature.value == 30.0
    assert environment.pre_culture is not None
    assert environment.pre_culture.medium == m.SC_CHICA2026
    assert environment.pre_culture.duration_hours == 8.0
    assert reference.genome_reference.strain == m.PROGENY_STRAIN
    assert reference.environment_reference == environment
    assert item["publication"]["doi"] == m.DOI


def test_the_reference_pools_the_wild_type_wells_by_cells(built: Any) -> None:
    """Starvation 0 h: (2 x 100 + 6 x 300) / 400 = 5.0 for model 30, 6.0 for 22."""
    dataset, _ = built
    reference = AutophagyImagingExperimentReference.model_validate(
        dataset[2]["reference"]
    )
    pooled = reference.phenotype_reference
    assert pooled.autophagy_percent == {"22": 6.0, "30": 5.0}
    assert pooled.autophagy_percent_expected_sd == {"22": 1.5, "30": 1.25}
    assert pooled.autophagy_classified_percent == {"22": 3.0, "30": 2.5}
    assert pooled.autophagy_log_odds is None
    assert pooled.autophagy_log_odds_sd is None
    assert pooled.gapped_fields() == {"autophagy_log_odds", "autophagy_log_odds_sd"}
    assert (pooled.n_samples, pooled.replicate_id, pooled.plate_control) == (
        400,
        None,
        None,
    )
    later = AutophagyImagingExperimentReference.model_validate(dataset[8]["reference"])
    assert later.phenotype_reference.autophagy_percent == {"22": 9.0, "30": 8.0}
    assert later.phenotype_reference.n_samples == 200


def test_wild_type_wells_are_unperturbed_records_on_jey11511(built: Any) -> None:
    """Rows 0, 1 and 9: no perturbation, the MATalpha reporter strain as background."""
    dataset, _ = built
    for index, cells in ((0, 100), (1, 300), (7, 200)):
        item = dataset[index]
        assert item["experiment"]["genotype"]["perturbations"] == []
        assert item["experiment"]["phenotype"]["n_samples"] == cells
        assert item["experiment"]["phenotype"]["plate_control"] is True
        background = item["reference"]["genome_reference"]["background"]
        assert background["name"] == m.WT_STRAIN
        assert background["mating_type"] == MatingType.alpha
    replenished = AutophagyImagingExperiment.model_validate(dataset[7]["experiment"])
    assert replenished.environment.media == m.SC_CHICA2026
    assert replenished.environment.duration_hours == 3.0
    assert replenished.environment.pre_culture is not None
    assert replenished.environment.pre_culture.medium == m.SDN_CHICA2026
    assert replenished.environment.pre_culture.duration_hours == 12.0
    assert replenished.phenotype.acquisition_time_hours == 2.95


def test_damp_controls_and_released_identifiers(built: Any) -> None:
    """The remaining genotype rules, one record each."""
    dataset, _ = built

    def one(index: int) -> tuple[Any, str]:
        item = dataset[index]
        experiment = AutophagyImagingExperiment.model_validate(item["experiment"])
        (perturbation,) = experiment.genotype.perturbations  # type: ignore[union-attr]
        return perturbation, item["reference"]["genome_reference"]["strain"]

    damp, strain = one(3)
    assert type(damp) is SgaDampPerturbation
    assert (damp.systematic_gene_name, damp.perturbed_gene_name) == (
        "YDL140C",
        "YDL140C",
    )
    assert damp.strain_id == "DAmP  1|B02"
    assert strain == m.PROGENY_STRAIN
    atg1, strain = one(4)
    assert type(atg1) is SgaKanMxDeletionPerturbation
    assert atg1.systematic_gene_name == "YGL180W"
    assert strain == m.PROGENY_STRAIN
    marker, strain = one(5)
    assert type(marker) is MarkerDeletionPerturbation
    assert (marker.systematic_gene_name, marker.marker) == ("YEL074W", "his3MX6")
    assert strain == m.BY_REPORTER_STRAIN
    for index, name in ((6, "YLR287-A"), (9, "YML009c")):
        released, strain = one(index)
        assert type(released) is ReleasedIdentifierPerturbation
        assert released.systematic_gene_name == name
        assert released.cassette == "kanMX4"
        assert strain == m.PROGENY_STRAIN
    vam6, _ = one(10)
    assert (type(vam6), vam6.perturbed_gene_name) == (
        SgaKanMxDeletionPerturbation,
        "VAM6",
    )


def test_released_empty_log_odds_cells_are_typed_gaps(built: Any) -> None:
    """A one-cell well has no log-odds s.d.; an empty model-30 pair is a per-key gap."""
    dataset, _ = built
    single = AutophagyImagingPhenotype.model_validate(
        dataset[3]["experiment"]["phenotype"]
    )
    assert single.autophagy_log_odds == {"22": -1.0, "30": -2.0}
    assert single.autophagy_log_odds_sd is None
    (gap,) = single.provenance_gaps
    assert (gap.field, gap.reason, gap.keys) == (
        "autophagy_log_odds_sd",
        ProvenanceGapReason.not_applicable_single_measurement,
        [],
    )
    partial = AutophagyImagingPhenotype.model_validate(
        dataset[8]["experiment"]["phenotype"]
    )
    assert partial.autophagy_log_odds == {"22": -1.0}
    assert partial.autophagy_log_odds_sd == {"22": 1.25}
    assert [(g.field, g.reason, g.keys) for g in partial.provenance_gaps] == [
        ("autophagy_log_odds", ProvenanceGapReason.not_reported_by_primary, ["30"]),
        ("autophagy_log_odds_sd", ProvenanceGapReason.not_reported_by_primary, ["30"]),
    ]


def _refused(tmp_path: Path, rows: list[list[Any]], message: str) -> None:
    root = _root(tmp_path, rows)
    with pytest.raises(RuntimeError) as err:
        m.AutophagyImagingChica2026Dataset(root=str(root))
    assert message in str(err.value)
    assert not (root / "preprocess" / "release_ledger.csv").exists()


WT = ROWS[0]


@pytest.mark.parametrize(
    ("rows", "message"),
    [
        ([WT, WT], "1 rows repeat a (Plate, Position, Phase, Time) key"),
        (
            [WT, _row("KO  1", "B01", "YAL001C", "TFC3", "KO", "Recovery", 0, 5)],
            "unknown Phase 'Recovery'",
        ),
        (
            [WT, _row("KO  1", "B01", None, "ATG1", "KO", S, 0, 5)],
            "well KO  1|B01 has no ORF and Gene 'ATG1'",
        ),
        (
            [WT, _row("KO  1", "B01", "YAL001C", "TFC3", None, S, 0, 5)],
            "well KO  1|B01 (YAL001C) has Type None",
        ),
        (
            [WT, _row("KO  1", "B01", "YAL001C", "TFC3", "KO", S, 0, 5, True)],
            "control well KO  1|B01 names 'YAL001C'",
        ),
        (
            [WT, _row("KO  1", "B01", "YLR287-A", None, "DAmP", S, 0, 5)],
            "'YLR287-A' is not a systematic name and its Type is DAmP",
        ),
        (
            [_row("KO  1", "B01", "YAL001C", "TFC3", "KO", S, 0, 5)],
            "no WT well to pool into a reference",
        ),
        ([WT[:8] + ["high"] + WT[9:]], "row 2 column P1_30 is not a number: 'high'"),
        ([WT[:8] + [None] + WT[9:]], "row 2 has an empty P1_30 cell"),
        ([WT[:19] + ["x"]], "row 2 Plate_controls is 'x', not '+' or empty"),
        ([WT[:6] + [0.5] + WT[7:]], "row 2 Time/NCells is not whole"),
        ([[None] + WT[1:]], "row 2 lacks Plate/Position/Phase"),
    ],
)
def test_a_sheet_the_rules_do_not_cover_is_refused_before_anything_is_written(
    tmp_path: Path, rows: list[list[Any]], message: str
) -> None:
    """Each unexpected shape raises by name; none of them occurs in the pinned sheet."""
    _refused(tmp_path, rows, message)


def test_a_changed_header_is_refused(tmp_path: Path) -> None:
    """The columns are read by position, so the header must be the pinned one."""
    header = (*m.COLUMNS[:-1], "Controls")
    root = _root(tmp_path, ROWS, header)
    with pytest.raises(RuntimeError, match="header is"):
        m.AutophagyImagingChica2026Dataset(root=str(root))


def test_backgrounds_state_the_reporters_and_their_gaps() -> None:
    """Three typed backgrounds; the progeny's mating type is the one unstated fact."""
    wt, progeny, by = (
        m.wt_background(),
        m.progeny_background(),
        m.by_reporter_background(),
    )
    for background in (wt, progeny, by):
        assert [c.name for c in background.integrations] == [
            "natNT2:GPDpr-mNG–ATG8",
            "PEP4–mCherry:hphMX6",
        ]
        assert [c.locus_systematic_gene_name for c in background.integrations] == [
            "YBL078C",
            "YPL154C",
        ]
        assert all(c.gapped_fields() == {"placement"} for c in background.integrations)
        assert m.genome_reference(background).strain == background.name
    assert [a.allele_name for a in wt.alleles] == [
        "can1Δ::STE2pr-Sp_his5",
        "lyp1Δ",
        "his3Δ1",
        "leu2Δ0",
        "ura3Δ0",
        "met15Δ0",
    ]
    assert (wt.mating_type, by.mating_type) == (MatingType.alpha, MatingType.a)
    assert progeny.mating_type is None
    assert progeny.gapped_fields() == {"mating_type"}
    assert len(progeny.alleles) == 6
    assert [a.allele_name for a in by.alleles] == list(m._BY_ALLELES)


def test_media_recipes() -> None:
    """The two media carry the amounts the Methods print, in g/L."""
    assert [
        (c.compound.name, c.concentration.value)  # type: ignore[union-attr]
        for c in m.SC_CHICA2026.components
    ] == [
        ("yeast nitrogen base (with ammonium sulfate, w/o amino acids)", 6.9),
        ("D-glucose", 20.0),
        ("Complete Supplement Mixture (Formedium)", 0.79),
    ]
    assert [
        c.concentration.value  # type: ignore[union-attr]
        for c in m.SDN_CHICA2026.components
    ] == [1.9, 20.0]
    assert [c.name for c in m.SDN_CHICA2026.dropouts] == ["ammonium sulfate"]


# --------------------------------------------------------------------------- #
# The schema leaf
# --------------------------------------------------------------------------- #
def _phenotype(**changes: Any) -> AutophagyImagingPhenotype:
    fields: dict[str, Any] = {
        "autophagy_percent": {"30": 10.0, "22": 11.0},
        "autophagy_percent_expected_sd": {"30": 2.5, "22": 2.75},
        "autophagy_classified_percent": {"30": 5.0, "22": 5.5},
        "autophagy_log_odds": {"30": -2.0, "22": -1.0},
        "autophagy_log_odds_sd": {"30": 1.5, "22": 1.25},
        "n_samples": 50,
        "sample_unit": SampleUnit.cell,
        "acquisition_time_hours": 1.05,
        "plate_control": False,
        "replicate_id": "KO  1|B01",
    }
    return AutophagyImagingPhenotype(**{**fields, **changes})


def test_phenotype_round_trips_with_sorted_classifier_keys() -> None:
    """Keys are sorted, the dump revalidates, and the type maps name the pair."""
    phenotype = _phenotype()
    assert list(phenotype.autophagy_percent) == ["22", "30"]
    assert AutophagyImagingPhenotype.model_validate(phenotype.model_dump()) == phenotype
    assert "replicate_id='KO  1|B01'" in repr(phenotype)
    assert phenotype[phenotype.label_name] == {"22": 11.0, "30": 10.0}
    assert phenotype.label_statistic_name == "autophagy_percent_expected_sd"
    assert EXPERIMENT_TYPE_MAP["autophagy_imaging"] is AutophagyImagingExperiment
    assert (
        EXPERIMENT_REFERENCE_TYPE_MAP["autophagy_imaging"]
        is AutophagyImagingExperimentReference
    )


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"autophagy_percent": {}}, "autophagy_percent cannot be empty"),
        ({"autophagy_percent": {"30": 100.5, "22": 1.0}}, "must be finite and in"),
        ({"autophagy_percent": {"30": math.nan, "22": 1.0}}, "must be finite and in"),
        ({"autophagy_percent_expected_sd": {"30": 50.5}}, "must be finite and in"),
        ({"autophagy_log_odds_sd": {"30": -0.1}}, "must be finite and in"),
        ({"autophagy_log_odds": {"7": 1.0}}, "names classifier '7'"),
        ({"autophagy_log_odds": {}}, "is empty; use None with a ProvenanceGap"),
        ({"autophagy_log_odds": None}, "carries no ProvenanceGap"),
        ({"n_samples": None}, "carries no ProvenanceGap"),
        ({"sample_unit": None}, "set together or not at all"),
        ({"n_samples": 0}, "n_samples must be >= 1"),
        ({"acquisition_time_hours": -1.0}, "acquisition_time_hours must be finite"),
        ({"replicate_id": " "}, "replicate_id cannot be empty"),
        (
            {
                "autophagy_percent": {" ": 1.0},
                "autophagy_percent_expected_sd": {" ": 1},
            },
            "empty classifier label",
        ),
    ],
)
def test_phenotype_refuses(changes: dict[str, Any], message: str) -> None:
    """Out-of-range values, stray classifier keys and silent absences are refused."""
    with pytest.raises(ValidationError) as err:
        _phenotype(**changes)
    assert message in str(err.value)


# --------------------------------------------------------------------------- #
# download, main, and the pinned sources
# --------------------------------------------------------------------------- #
def test_download_copies_the_pinned_workbook_from_the_raw_mirror(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``download`` reads ``$DATA_ROOT/torchcell-raw/<key>/data`` and verifies the pin."""
    from torchcell.data import file_sha256

    data_root = tmp_path / "root"
    mirror = data_root / m.RAW_MIRROR_REL / "data"
    mirror.mkdir(parents=True)
    _write(mirror, ROWS, m.COLUMNS)
    monkeypatch.setattr("dotenv.load_dotenv", lambda *a, **k: False)
    monkeypatch.setenv("DATA_ROOT", str(data_root))
    monkeypatch.setattr(m, "DATA_SHA256", file_sha256(mirror / m.DATA_FILENAME))
    dataset = m.AutophagyImagingChica2026Dataset(root=str(tmp_path / "build"))
    assert len(dataset) == 11
    dataset.close_lmdb()
    assert m.raw_mirror_dir() == str(data_root / m.RAW_MIRROR_REL)

    (mirror / m.DATA_FILENAME).unlink()
    with pytest.raises(RuntimeError, match="raw mirror file not found"):
        m.AutophagyImagingChica2026Dataset(root=str(tmp_path / "absent"))


def test_main_builds_the_dataset_under_data_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """``main`` builds under ``$DATA_ROOT/data/torchcell/autophagy_imaging_chica2026``."""
    root = _root(tmp_path / "data" / "torchcell")
    monkeypatch.setattr("dotenv.load_dotenv", lambda *a, **k: False)
    monkeypatch.setenv("DATA_ROOT", str(tmp_path))
    m.main()
    assert "len = 11\n" in capsys.readouterr().out
    assert (root / "processed" / "lmdb").is_dir()


_LIBRARY = Path(os.environ.get("DATA_ROOT", "/nonexistent")) / "torchcell-library"
_PAPER = _LIBRARY / m.CITATION_KEY / m.PAPER_MD
_RAW = Path(os.environ.get("DATA_ROOT", "/nonexistent")) / m.RAW_MIRROR_REL


def test_sourced_values_are_complete() -> None:
    """Every quote is non-empty and pinned to the paper's OCR text."""
    assert len(m.SOURCED_VALUES) == 17
    for sourced in m.SOURCED_VALUES.values():
        assert sourced.provenance.sha256 == m.PAPER_MD_SHA256
        assert sourced.provenance.source_uri == "paper.md"
    assert m.SOURCED_VALUES["temperature"].value == 30.0
    assert m.JEY12519_GENOTYPE.provenance.sha256 == m.STRAINS_SHA256


@pytest.mark.skipif(not _PAPER.exists(), reason="library mirror not mounted")
def test_every_quote_is_verbatim_in_the_pinned_paper_text() -> None:
    """The OCR text has the pinned sha256 and holds every quote."""
    from torchcell.data import file_sha256

    assert file_sha256(_PAPER) == m.PAPER_MD_SHA256
    text = _PAPER.read_text(encoding="utf-8")
    missing = [k for k, v in m.SOURCED_VALUES.items() if v.quote not in text]
    assert missing == []


#: (background, perturbation class) -> records, counted on the pinned sheet.
EXPECTED_STRAIN_COUNTS = {
    (m.PROGENY_STRAIN, "SgaKanMxDeletionPerturbation"): 106_901,
    (m.PROGENY_STRAIN, "SgaDampPerturbation"): 14_550,
    (m.PROGENY_STRAIN, "ReleasedIdentifierPerturbation"): 58,
    (m.BY_REPORTER_STRAIN, "MarkerDeletionPerturbation"): 678,
    (m.WT_STRAIN,): 3_662,
}


@pytest.mark.data
@pytest.mark.skipif(not (_RAW / m.DATA_REL).exists(), reason="raw mirror not mounted")
def test_the_pinned_sheet_counts() -> None:
    """The pinned sheet: 126,198 rows, 125,849 identified, 349 held out, 3,662 WT."""
    from torchcell.data import file_sha256

    assert file_sha256(_RAW / m.DATA_REL) == m.DATA_SHA256
    rows = list(m.read_rows(str(_RAW / m.DATA_REL)))
    assert len(rows) == 126_198
    kept = [r for r in rows if m.is_identified(r)]
    assert (len(kept), len(rows) - len(kept)) == (125_849, 349)
    assert len({(r.plate, r.position) for r in rows}) == 6_476
    assert sum(r.orf is None for r in kept) == 3_662
    counts = Counter(
        (s.background, *(type(p).__name__ for p in s.genotype.perturbations))
        for s in map(m.strain_of, kept)
    )
    assert counts == EXPECTED_STRAIN_COUNTS
    first = rows[0]
    assert (first.plate, first.position, first.orf, first.n_cells) == (
        "DAmP  1",
        "A01",
        "YEL074W",
        159,
    )
    assert first.p1["30"] == 1.13387004058387
    assert first.lo["22"] == -7.45072362495781
    assert sum("30" not in r.lo for r in rows) == 19
    assert sum("30" not in r.lo_err for r in rows) == 23
    assert sum("22" not in r.lo_err for r in rows) == 4
